from __future__ import annotations
import math
import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering

try:
    from sklearn.cluster import HDBSCAN as _SkHDBSCAN  # sklearn >= 1.3
    _HAS_HDBSCAN = True
except Exception:
    _HAS_HDBSCAN = False

MAX_DEPTH = 4
JUNK_LABELS = {"Junk", "Generic"}
COHESION_KEEP = 0.5      # >= => tópico cohesivo: no fragmentar
COHESIVE_CEILING_FACTOR = 3  # ni cohesivo se permite > factor * target

def _prepare_matrix(embeddings):
    X = np.asarray(embeddings, dtype=np.float32)
    X_centered = X - X.mean(axis=0)
    norms = np.linalg.norm(X_centered, axis=1, keepdims=True)
    norms[norms < 1e-9] = 1.0
    return X_centered / norms

def _dbscan_labels(X, eps, min_samples):
    return DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=1).fit(X).labels_

def _coarse_labels(X, eps, min_samples, use_hdbscan: bool = True):
    if float(np.linalg.norm(X - X.mean(axis=0))) < 1e-6:
        return np.zeros(len(X), dtype=np.int32)
    if use_hdbscan and _HAS_HDBSCAN and len(X) >= max(min_samples * 2, 10):
        h = _SkHDBSCAN(min_cluster_size=max(min_samples, 5),
                       min_samples=min_samples, metric="euclidean")
        return h.fit_predict(X)
    return _dbscan_labels(X, eps, min_samples)

def _groups_from_labels(labels):
    groups = {}
    for idx, lab in enumerate(labels):
        if lab == -1: continue
        groups.setdefault(int(lab), []).append(idx)
    return list(groups.values())

def _is_degenerate(idxs, X):
    """True si los puntos son (casi) identicos: dispersion intra ~ 0."""
    v = X[idxs]
    return float(np.linalg.norm(v - v.mean(axis=0))) < 1e-6

def _cohesion(idxs, X):
    v = X[idxs]
    if _is_degenerate(idxs, X):
        return 1.0                       # puntos identicos -> maximamente cohesivo
    c = v.mean(axis=0); n = np.linalg.norm(c)
    if n > 1e-9: c = c / n
    return float((v @ c).mean())

def _natural_split(idxs, X, eps, min_samples):
    """Sub-DBSCAN más estricto. Devuelve subgrupos que CUBREN TODOS los idxs
    (reasignando el ruido al subgrupo más cercano), o None si no hay >=2 subgrupos."""
    sub_labels = _dbscan_labels(X[idxs], eps * 0.8, max(2, min_samples - 1))
    local_groups = _groups_from_labels(sub_labels)
    if len(local_groups) < 2:
        return None
    sub_global = [[idxs[i] for i in g] for g in local_groups]
    assigned = {ix for g in sub_global for ix in g}
    leftovers = [ix for ix in idxs if ix not in assigned]
    if leftovers:
        cents = []
        for g in sub_global:
            c = X[g].mean(axis=0); n = np.linalg.norm(c)
            cents.append(c / n if n > 1e-9 else c)
        C = np.vstack(cents)
        for ix in leftovers:
            sub_global[int((C @ X[ix]).argmax())].append(ix)
    # Si tras reasignar un subgrupo es todo el conjunto, no hubo split real
    if max(len(g) for g in sub_global) >= len(idxs):
        return None
    return sub_global

def _hard_split(idxs, X, target_max_size, min_samples):
    n = len(idxs)
    k = max(2, math.ceil(n / target_max_size)); k = min(k, n)
    sub_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X[idxs])
    buckets = {}
    for local_i, lab in enumerate(sub_labels):
        buckets.setdefault(int(lab), []).append(idxs[local_i])
    groups = list(buckets.values())
    # Fusionar fragmentos < min_samples en el bucket grande mas cercano (sin singletons ni perdida)
    big = [g for g in groups if len(g) >= min_samples]
    small = [g for g in groups if len(g) < min_samples]
    if not big:
        return [[ix for g in groups for ix in g]]   # todo pequeno -> un solo grupo
    if small:
        cents = []
        for g in big:
            c = X[g].mean(axis=0); nn = np.linalg.norm(c)
            cents.append(c / nn if nn > 1e-9 else c)
        C = np.vstack(cents)
        for g in small:
            gc = X[g].mean(axis=0); nn = np.linalg.norm(gc); gc = gc / nn if nn > 1e-9 else gc
            big[int((C @ gc).argmax())].extend(g)
    return big

def _refine(idxs, X, eps, min_samples, target_max_size, depth):
    if len(idxs) <= target_max_size:
        return [idxs]
    if _is_degenerate(idxs, X):
        return [idxs]    # puntos identicos: no tiene sentido (ni es posible) partirlos
    # 1) intento natural (sin perder miembros)
    if depth < MAX_DEPTH:
        sub = _natural_split(idxs, X, eps, min_samples)
        if sub is not None:
            out = []
            for g in sub:
                out.extend(_refine(g, X, eps, min_samples, target_max_size, depth + 1))
            return out
    # 2) no parte de forma natural: ¿es un tópico cohesivo?
    ceiling = target_max_size * COHESIVE_CEILING_FACTOR
    if _cohesion(idxs, X) >= COHESION_KEEP and len(idxs) <= ceiling:
        return [idxs]   # un único insight legítimo (no fragmentar en tarjetas duplicadas)
    # 3) incohesivo (pozo de gravedad) o patológicamente grande -> split duro garantizado
    out = []
    for s in _hard_split(idxs, X, target_max_size, min_samples):
        out.extend(_refine(s, X, eps, min_samples, target_max_size, depth + 1))
    return out

def _pack_cluster(cluster_id, parent_id, idxs, X, chunks):
    vecs = X[idxs]; centroid = vecs.mean(axis=0); cn = np.linalg.norm(centroid)
    if cn > 1e-9: centroid = centroid / cn
    sims = (vecs @ centroid).tolist()
    ranked = sorted(zip(idxs, sims), key=lambda p: p[1], reverse=True)
    center_idx = ranked[0][0]
    lc = {}
    for i in idxs:
        for lbl in chunks[i].get("labels", []): lc[lbl] = lc.get(lbl, 0) + 1
    top_labels = sorted(lc, key=lc.__getitem__, reverse=True)[:3]
    members = [{"id": chunks[i]["id"], "text": chunks[i]["chunk_text"],
                "message_id": chunks[i]["message_id"], "labels": chunks[i].get("labels", []),
                "score": round(float(s), 4)} for i, s in ranked]
    return {"cluster_id": cluster_id, "parent_id": parent_id, "size": len(idxs),
            "centroid_text": chunks[center_idx]["chunk_text"], "labels": top_labels,
            "examples": members[:5], "members": members}

def bounded_cluster(chunks, eps, min_samples, target_max_size=30, max_clusters=20, prune_junk=False, use_hdbscan=True):
    work = [c for c in chunks if not (c.get("labels") and set(c["labels"]).issubset(JUNK_LABELS))] \
        if prune_junk else list(chunks)
    if len(work) < min_samples:
        return []
    X = _prepare_matrix([c["embedding"] for c in work])
    base = _groups_from_labels(_coarse_labels(X, eps, min_samples, use_hdbscan))
    refined, parents, next_parent = [], [], 0
    for g in base:
        parts = _refine(g, X, eps, min_samples, target_max_size, depth=0)
        pid = f"topic-{next_parent}" if len(parts) > 1 else None
        if len(parts) > 1: next_parent += 1
        for p in parts:
            refined.append(p); parents.append(pid)
    order = sorted(range(len(refined)), key=lambda i: len(refined[i]), reverse=True)[:max_clusters]
    return [_pack_cluster(cid, parents[ridx], refined[ridx], X, work)
            for cid, ridx in enumerate(order)]
