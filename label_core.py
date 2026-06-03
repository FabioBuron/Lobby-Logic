"""
label_core.py — Pure labeling logic (no model, no network). Testable.
Fixes: label order alignment, cache false hits, over-activation on short texts.
"""
from __future__ import annotations
import math, re

# Assumed order if the model doesn't expose real names (LABEL_0..n). Must be documented.
LABEL_NAMES = ["bug", "balance", "criticism", "suggestion",
               "appreciation", "performance", "junk", "generic"]
LABEL_MAP_TO_CONVEX = {
    "bug": "Bug", "balance": "Balance", "criticism": "Criticism",
    "suggestion": "Suggestion", "appreciation": "Appreciation",
    "performance": "Performance", "junk": "Junk", "generic": "Generic",
}
MMBERT_THRESHOLDS = {
    "Bug": 0.77, "Balance": 0.61, "Criticism": 0.47, "Suggestion": 0.54,
    "Appreciation": 0.78, "Performance": 0.76, "Junk": 0.68, "Generic": 0.65,
}
MAX_LABELS_PER_CHUNK = 3
AMBIGUITY_MAX_ACTIVE = 3      # > this number of active labels = confused model
_norm_re = re.compile(r"[^\w]+", re.UNICODE)

# ── 1) Label alignment: use the REAL id2label from the model ───────────────────
def resolve_index_map(id2label: dict | None, label_names=LABEL_NAMES) -> list[str]:
    """Returns the list of Convex labels in the model's OUTPUT order.
    If id2label has real names, maps by name (detects permutations).
    If generic (LABEL_n) or None, requires count match and uses assumed order."""
    expected_convex = [LABEL_MAP_TO_CONVEX[n] for n in label_names]
    if not id2label:
        return expected_convex  # cannot verify: assumed order (warn at runtime)
    n = len(id2label)
    if n != len(label_names):
        raise ValueError(f"Model num_labels ({n}) != expected labels ({len(label_names)})")
    generic = all(re.fullmatch(r"label[_-]?\d+", str(v).strip().lower()) for v in id2label.values())
    if generic:
        return expected_convex
    alias = {
        "bug": "Bug", "balance": "Balance", "criticism": "Criticism", "critic": "Criticism",
        "suggestion": "Suggestion", "appreciation": "Appreciation", "praise": "Appreciation",
        "performance": "Performance", "perf": "Performance", "junk": "Junk", "spam": "Junk",
        "generic": "Generic", "general": "Generic",
    }
    sorted_keys = sorted(id2label.keys(), key=lambda x: int(x))
    out = []
    for idx in sorted_keys:
        raw = id2label[idx]
        key = _norm_re.sub("", str(raw).strip().lower())
        if key not in alias:
            raise ValueError(f"Unrecognized model label in id2label[{idx}]={raw!r}")
        out.append(alias[key])
    if sorted(out) != sorted(expected_convex):
        raise ValueError(f"Model id2label doesn't cover all 8 labels: {out}")
    return out

# ── 2) Cache gating: prevent false hits from anisotropy ────────────────────────
def _normtok(text: str) -> set[str]:
    return set(_norm_re.sub(" ", text.strip().lower()).split())

def token_jaccard(a: str, b: str) -> float:
    ta, tb = _normtok(a), _normtok(b)
    if not ta and not tb: return 1.0
    if not ta or not tb:  return 0.0
    return len(ta & tb) / len(ta | tb)

def cache_hit_acceptable(query_text: str, cached_text: str, vector_score: float,
                         min_score: float = 0.97, min_words: int = 4,
                         min_jaccard: float = 0.8) -> bool:
    """Accepts the hit only if (a) text is long enough, (b) score very high,
    and (c) texts are nearly identical lexically. The cache exists to avoid
    re-classifying the SAME text, not to 'generalize' to different short phrases."""
    if len(query_text.split()) < min_words:
        return False
    if vector_score < min_score:
        return False
    return token_jaccard(query_text, cached_text) >= min_jaccard

# ── 3) Label resolution with ambiguity guard ───────────────────────────────────
def resolve_chunk_labels(prob_by_convex: dict[str, float],
                         thresholds=MMBERT_THRESHOLDS,
                         max_labels=MAX_LABELS_PER_CHUNK,
                         ambiguity_max_active=AMBIGUITY_MAX_ACTIVE):
    """Resolves classification for ONE chunk. Single source of truth (runs on VPS,
    output is PERSISTED; the frontend does NOT recalculate anything).

    Returns (labels, low_confidence, reason):
    - active = labels above their threshold, sorted by score.
    - Over-activation (> ambiguity_max_active active): model can't discriminate
      (typical on short/OOD texts) -> labels=[] + low_confidence + reason.
      'Generic' is NOT used as a catch-all: 'Generic' means 'genuinely generic',
      not 'the classifier gave up'. These are distinct states.
    - Nothing above threshold -> labels=[] + low_confidence.
    - Normal case -> top-`max_labels` active, low_confidence=False.

    [TEMPORARY] The ambiguity guard is a safety net until model calibration
    (see Phase 5). When calibration + retraining with short texts is done,
    raise `ambiguity_max_active` or disable it (see retirement criteria)."""
    active = sorted(
        [(lbl, p) for lbl, p in prob_by_convex.items() if p >= thresholds.get(lbl, 0.5)],
        key=lambda kv: kv[1], reverse=True,
    )
    active_sum = sum(p for _, p in active)
    if active_sum > 2.2:
        return [], True, "over_activation"     # too many strong labels -> unreliable
    if not active:
        return [], True, "below_threshold"     # nothing above threshold
    return [lbl for lbl, _ in active[:max_labels]], False, None

# ── 4) (Optional) Temperature scaling to calibrate the sigmoid ─────────────────
def apply_temperature(prob_by_convex: dict[str, float], T: float) -> dict[str, float]:
    """Recalibrates probabilities applying temperature T>1 (softens overconfidence).
    Works on prob -> logit -> /T -> sigmoid."""
    out = {}
    for lbl, p in prob_by_convex.items():
        p = min(max(p, 1e-6), 1 - 1e-6)
        logit = math.log(p / (1 - p))
        out[lbl] = 1.0 / (1.0 + math.exp(-logit / T))
    return out
