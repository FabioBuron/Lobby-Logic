import math
import numpy as np
from clustering_core import bounded_cluster, _prepare_matrix, _hard_split, COHESION_KEEP

rng = np.random.default_rng(42)
DIM = 16

def _blob(center, n, label="Bug", base_id=0, spread=0.5):
    cv = [0.0] * DIM
    for j, val in enumerate(center): cv[j] = val
    embs = [(np.array(cv) + rng.normal(0, spread, DIM)).tolist() for _ in range(n)]
    return [{"id": f"c{base_id+i}", "chunk_text": f"texto {base_id+i}",
             "message_id": f"m{base_id+i}", "labels": [label],
             "embedding": e} for i, e in enumerate(embs)]

def test_tres_blobs_separados():
    data = _blob([10,0],12,"Bug",0) + _blob([0,10],10,"Performance",100) + _blob([-10,-10],8,"Suggestion",200)
    cl = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=30)
    assert len(cl) == 3
    assert sorted(x["size"] for x in cl) == [8,10,12]

def _gravity_well(seed=3):
    """2 sub-topicos cercanos + puente disperso => la base los fusiona en UN lump incohesivo."""
    rng = np.random.default_rng(seed)
    def pts(center, n, spread, base_id, label):
         cv = [0.0]*DIM
         for j, v in enumerate(center): cv[j] = v
         return [{"id": f"g{base_id+i}", "chunk_text": f"texto {base_id+i}",
                  "message_id": f"mg{base_id+i}", "labels": [label],
                  "embedding": (np.array(cv)+rng.normal(0, spread, DIM)).tolist()} for i in range(n)]
    data = pts([2,0],30,0.15,0,"Bug") + pts([0,2],30,0.15,100,"Performance")
    for i in range(10):
         t = (i+1)/11.0
         data += pts([2*(1-t),2*t],1,0.5,500+i,"Generic")
    return data  # 70 puntos

def test_bounded_no_megacluster():
    # POZO DE GRAVEDAD real: la base fusiona ~70 puntos de 2 topicos en 1 cluster
    # incohesivo (cohesion ~0.02). El algoritmo debe DESHACER la fusion.
    data = _gravity_well()
    target = 30
    cl = bounded_cluster(data, eps=1.2, min_samples=3, target_max_size=target, max_clusters=99)
    assert cl
    assert all(c["size"] < 70 for c in cl)                 # el lump NO se devuelve entero
    # Invariante de DISENO: cada grupo es manejable (<=target) O genuinamente cohesivo.
    for c in cl:
         coh = float(np.mean([m["score"] for m in c["members"]]))   # score = sim al centroide
         assert c["size"] <= target or coh >= 0.5
         assert c["size"] <= target * 3                     # ceiling cohesivo
    ids = [m["id"] for c in cl for m in c["members"]]
    assert len(ids) == len(set(ids))                       # sin duplicados
    assert len(ids) >= 68                                  # la base puede descartar outliers

def test_membership_preserved():
    data = _blob([10,0],30,"Bug",0) + _blob([0,10],30,"Bug",100) + _blob([-10,-10],30,"Bug",200)
    cl = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=25, max_clusters=99)
    ids = [m["id"] for x in cl for m in x["members"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {f"c{i}" for i in list(range(30)) + list(range(100,130)) + list(range(200,230))}

def test_determinismo():
    data = _blob([10,0],40,"Bug",0) + _blob([-10,-10],40,"Bug",100)
    r1 = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=20)
    r2 = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=20)
    assert [c["size"] for c in r1] == [c["size"] for c in r2]
    assert [c["centroid_text"] for c in r1] == [c["centroid_text"] for c in r2]

def test_contrato_members():
    data = _blob([10,0],12,"Bug",0) + _blob([-10,-10],10,"Performance",100)
    cl = bounded_cluster(data, eps=0.5, min_samples=3)
    assert cl
    for x in cl:
         assert isinstance(x["members"], list)
         assert len(x["examples"]) <= 5
         assert x["size"] == len(x["members"])
         assert all({"id","text","message_id","score"} <= set(m) for m in x["members"])

def test_poda_junk():
    real = _blob([10,0],20,"Bug",0)
    junk = _blob([-10,-10],40,"Junk",100)
    sin = bounded_cluster(real+junk, eps=0.5, min_samples=3, prune_junk=False)
    con = bounded_cluster(real+junk, eps=0.5, min_samples=3, prune_junk=True)
    assert sum(c["size"] for c in con) < sum(c["size"] for c in sin)
    for x in con:
         for m in x["members"]:
              assert not set(m["labels"]).issubset({"Junk","Generic"})

def test_min_samples_insuficiente():
    assert bounded_cluster(_blob([10,0],2,"Bug",0), eps=0.5, min_samples=3) == []

def test_max_clusters_y_orden():
    data = []
    for k in range(6):
         c = [0.0]*2; c[0] = 0; 
         data += _blob([10*math.cos(k), 10*math.sin(k)], 5+k, "Bug", k*1000, spread=0.4)
    cl = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=30, max_clusters=3)
    assert len(cl) <= 3
    sizes = [c["size"] for c in cl]
    assert sizes == sorted(sizes, reverse=True)

def test_hard_split_garantiza_k():
    embs = [(np.array([0.0]*8) + rng.normal(0,1,8)).tolist() for _ in range(50)]
    X = _prepare_matrix(embs)
    parts = _hard_split(list(range(50)), X, target_max_size=10, min_samples=3)
    assert len(parts) == math.ceil(50/10)
    assert sum(len(p) for p in parts) == 50

def test_natural_split_no_pierde_miembros():
    """REGRESIÓN: el split natural debe reasignar el ruido, no descartarlo."""
    rng2 = np.random.default_rng(7)
    def pts(center, n, spread):
         cv = [0.0]*DIM
         for j, v in enumerate(center): cv[j] = v
         return [(np.array(cv)+rng2.normal(0, spread, DIM)).tolist() for _ in range(n)]
    embs = pts([10,0],22,0.12) + pts([0,10],22,0.12)
    for i in range(6):
         t = (i+1)/7.0; embs += pts([10*(1-t),10*t],1,0.6)  # puente disperso
    from clustering_core import _prepare_matrix, _refine
    X = _prepare_matrix(embs); idxs = list(range(len(embs)))
    parts = _refine(idxs, X, eps=1.0, min_samples=3, target_max_size=30, depth=0)
    assert sum(len(p) for p in parts) == len(idxs)           # CERO miembros perdidos
    flat = [ix for p in parts for ix in p]
    assert sorted(flat) == idxs                              # exactamente los mismos

def test_topico_homogeneo_no_se_fragmenta():
    """Un tópico cohesivo grande NO debe trocearse en tarjetas duplicadas."""
    rng2 = np.random.default_rng(9)
    base = rng2.normal(0, 1, 64)
    homo = [{"id": f"h{i}", "chunk_text": "mismo tema "*3, "message_id": f"mh{i}",
             "labels": ["Bug"], "embedding": (base+rng2.normal(0,0.05,64)).tolist()} for i in range(80)]
    anchor = [{"id": f"a{i}", "chunk_text": "otro", "message_id": f"ma{i}",
                "labels": ["Junk"], "embedding": rng2.normal(8,1,64).tolist()} for i in range(8)]
    cl = bounded_cluster(homo+anchor, eps=0.6, min_samples=3, target_max_size=30, max_clusters=99)
    big = [c for c in cl if c["size"] >= 30]
    assert len(big) == 1 and big[0]["size"] == 80   # un único insight de 80, no 6 trozos

def test_parent_id_namespaced():
    """parent_id no debe colisionar con cluster_id (espacios distintos)."""
    rng2 = np.random.default_rng(13)
    def pts(center, n, spread):
         cv=[0.0]*DIM
         for j,v in enumerate(center): cv[j]=v
         return [{"id":f"p{center[0]}_{i}","chunk_text":f"t{i}","message_id":f"mp{center[0]}_{i}",
                  "labels":["Bug"],"embedding":(np.array(cv)+rng2.normal(0,spread,DIM)).tolist()} for i in range(n)]
    data = pts([10,0],50,0.15) + pts([-10,-10],10,0.15)
    cl = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=30, max_clusters=99)
    for c in cl:
         assert c["parent_id"] is None or isinstance(c["parent_id"], str)

def test_vectores_identicos_un_solo_insight():
    """REGRESIÓN: 40 comentarios identicos/duplicados => UN insight de 40, no 40 singletons."""
    base = [1.0]*DIM
    data = [{"id": f"d{i}", "chunk_text": "gg buen juego", "message_id": f"md{i}",
             "labels": ["Appreciation"], "embedding": list(base)} for i in range(40)]
    cl = bounded_cluster(data, eps=0.5, min_samples=3, target_max_size=10, max_clusters=99)
    assert len(cl) == 1
    assert cl[0]["size"] == 40

def test_sin_singletons_ni_fragmentos_menores_que_min_samples():
    """Ningún grupo devuelto puede ser menor que min_samples (salvo dataset trivial)."""
    rng2 = np.random.default_rng(21)
    data = []
    idc = 0
    for center in ([2,0],[0,2]):
         cv=[0.0]*DIM
         for j,v in enumerate(center): cv[j]=v
         for _ in range(35):
              data.append({"id":f"s{idc}","chunk_text":f"t{idc}","message_id":f"ms{idc}",
                           "labels":["Bug"],"embedding":(np.array(cv)+rng2.normal(0,0.15,DIM)).tolist()}); idc+=1
    for i in range(12):
         t=(i+1)/13.0; cv=[2*(1-t),2*t]+[0.0]*(DIM-2)
         data.append({"id":f"s{idc}","chunk_text":f"t{idc}","message_id":f"ms{idc}",
                      "labels":["Generic"],"embedding":(np.array(cv)+rng2.normal(0,0.5,DIM)).tolist()}); idc+=1
    cl = bounded_cluster(data, eps=1.2, min_samples=4, target_max_size=30, max_clusters=99)
    for c in cl:
         assert c["size"] >= 4, f"fragmento menor que min_samples: {c['size']}"
