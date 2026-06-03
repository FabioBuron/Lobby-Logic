import pytest
from label_core import (resolve_index_map, cache_hit_acceptable, token_jaccard, MMBERT_THRESHOLDS,
                        resolve_chunk_labels, apply_temperature,
                        LABEL_MAP_TO_CONVEX, LABEL_NAMES)

# Real profiles observed in user captures (confidence_scores).
JOGO_TOP   = {"Performance":.98,"Suggestion":.98,"Bug":.97,"Criticism":.94,
              "Appreciation":.92,"Balance":.79,"Junk":.01,"Generic":.30}
VERY_FUN   = {"Appreciation":.99,"Suggestion":.98,"Performance":.98,"Bug":.83,
              "Criticism":.46,"Junk":.31,"Balance":.20,"Generic":.30}
VERY_BAD   = {"Performance":.99,"Suggestion":.99,"Appreciation":.97,"Bug":.84,
              "Balance":.53,"Criticism":.21,"Junk":.01,"Generic":.20}
PAR_HORAS  = {"Suggestion":1.0,"Bug":.94,"Performance":.94,"Appreciation":.94,
              "Balance":.50,"Criticism":.23,"Junk":.20,"Generic":.30}
# GOOD chunks (from long reviews) that must NOT be affected.
GOOD_BUG   = {"Bug":.99,"Appreciation":.40,"Generic":.17,"Criticism":.09,
              "Performance":.09,"Junk":.02,"Suggestion":.01,"Balance":.01}
GOOD_BAL   = {"Balance":.97,"Criticism":.67,"Generic":.07,"Suggestion":.00,
              "Performance":.00,"Bug":.00,"Appreciation":.00,"Junk":.00}
GOOD_JUNK  = {"Junk":.97,"Generic":.12,"Performance":.01,"Bug":.00,
              "Balance":.00,"Criticism":.00,"Appreciation":.00,"Suggestion":.00}

PATOLOGICOS = [JOGO_TOP, VERY_FUN, VERY_BAD, PAR_HORAS]
BUENOS      = [GOOD_BUG, GOOD_BAL, GOOD_JUNK]

# ── Label alignment ───────────────────────────────────────────────────────────
def test_id2label_none_usa_orden_asumido():
    m = resolve_index_map(None)
    assert m == ["Bug","Balance","Criticism","Suggestion","Appreciation","Performance","Junk","Generic"]

def test_id2label_generico_label_n():
    g = {i: f"LABEL_{i}" for i in range(8)}
    assert resolve_index_map(g)[0] == "Bug"

def test_id2label_permutado_se_reordena():
    # Model emits in different order -> map must reflect MODEL order
    model_order = ["appreciation","bug","balance","criticism","suggestion","performance","junk","generic"]
    g = {i: name for i, name in enumerate(model_order)}
    m = resolve_index_map(g)
    assert m[0] == "Appreciation" and m[1] == "Bug"   # index 0 of model = Appreciation

def test_id2label_count_mismatch_falla():
    with pytest.raises(ValueError):
        resolve_index_map({0:"bug",1:"balance"})   # only 2

def test_id2label_etiqueta_desconocida_falla():
    g = {i: f"LABEL_{i}" for i in range(8)}; g[0] = "sentiment_positive"
    with pytest.raises(ValueError):
        resolve_index_map(g)

# ── Cache gating (anti-anisotropy) ─────────────────────────────────────────────
def test_cache_rechaza_texto_corto():
    assert cache_hit_acceptable("very bad game", "very fun game", 0.99) is False  # <4 words

def test_cache_rechaza_distinto_significado_aunque_vector_alto():
    assert cache_hit_acceptable("the game crashes every single round badly",
                                "i really love playing this with my friends", 0.99) is False

def test_cache_acepta_texto_casi_identico_y_largo():
    assert cache_hit_acceptable("the game crashes on every single map",
                                "the game crashes on every map", 0.98) is True

def test_cache_rechaza_score_bajo():
    assert cache_hit_acceptable("the game crashes on every single map",
                                "the game crashes on every single map", 0.90) is False

# ── Resolution with ambiguity guard ────────────────────────────────────────────
def test_patologicos_abstienen_no_sobrecargan_generic():
    for prof in PATOLOGICOS:
        labels, low, reason = resolve_chunk_labels(prof)
        assert labels == [] and low is True and reason == "over_activation"
        assert "Generic" not in labels   # Generic is NOT used as catch-all

def test_buenos_se_conservan():
    assert resolve_chunk_labels(GOOD_BUG) == (["Bug"], False, None)
    assert resolve_chunk_labels(GOOD_BAL) == (["Balance","Criticism"], False, None)
    assert resolve_chunk_labels(GOOD_JUNK) == (["Junk"], False, None)

def test_max_3_etiquetas_pero_alta_suma_se_abstiene():
    prof = {"Bug":.99,"Balance":.95,"Criticism":.90,"Junk":.0,"Generic":.0,
            "Suggestion":.0,"Appreciation":.0,"Performance":.0}  # 3 active (sum = 2.84)
    labels, low, reason = resolve_chunk_labels(prof)
    assert labels == [] and low is True and reason == "over_activation"

def test_max_3_etiquetas_dentro_del_umbral():
    prof = {"Bug":.80,"Balance":.70,"Criticism":.60,"Junk":.0,"Generic":.0,
            "Suggestion":.0,"Appreciation":.0,"Performance":.0}  # sum = 2.1
    labels, low, reason = resolve_chunk_labels(prof)
    assert labels == ["Bug","Balance","Criticism"] and low is False and reason is None

def test_nada_supera_umbral_es_lowconf():
    prof = {k:0.3 for k in MMBERT_THRESHOLDS}
    assert resolve_chunk_labels(prof) == ([], True, "below_threshold")


# ── Temperature scaling reduces over-activation ───────────────────────────────
def test_temperature_reduce_activaciones():
    def n_active(p): return sum(1 for l,v in p.items() if v>=__import__('label_core').MMBERT_THRESHOLDS[l])
    antes = n_active(JOGO_TOP)
    despues = n_active(apply_temperature(JOGO_TOP, T=3.0))
    assert despues < antes                            # T>1 softens overconfidence
def test_temperature_conserva_senal_fuerte():
    # A Bug 0.99 stays above threshold after moderate T
    assert apply_temperature(GOOD_BUG, T=2.0)["Bug"] >= 0.77
