import numpy as np, pandas as pd, pytest
import ml_model as ml

def panel(mom, n_sym=6, seed=0):
    return ml.build_panel({f"S{i}": ml.synthetic_history(1500, seed + i, mom) for i in range(n_sym)}, 5)

def test_features_use_only_past():
    h = ml.synthetic_history(300, 1); f1 = ml.make_features(h)
    h2 = h.copy(); h2.loc[250:, "close"] *= 1.5            # change the future
    f2 = ml.make_features(h2)
    cols = ml.FEATURES
    assert np.allclose(f1.loc[:249, cols].fillna(0), f2.loc[:249, cols].fillna(0))

def test_no_label_leak_purge():
    p = panel(0.0, 3)
    bt = ml.walk_forward(p, horizon=5, n_folds=4, min_train_days=300)
    assert bt.metrics["folds"] == 4 and len(bt.oos) > 0
    assert bt.oos["date"].min() > p["date"].min()

def test_random_walk_has_no_edge():
    bt = ml.walk_forward(panel(0.0), n_folds=4, min_train_days=300)
    assert 0.46 < bt.metrics["auc"] < 0.54
    assert not bt.verdict.startswith("WEAK")

def test_planted_pattern_is_learned():
    p = ml.build_panel({f"S{i}": ml.synthetic_history(1500, i, 0.35) for i in range(6)}, 1)
    bt = ml.walk_forward(p, horizon=1, n_folds=4, min_train_days=300)
    assert bt.metrics["auc"] > 0.55

def test_predict_today_and_not_enough_data():
    p = panel(0.0, 3)
    t = ml.predict_today(ml.train_final(p), p)
    assert len(t) == 3 and t["p_up"].between(0, 1).all()
    with pytest.raises(ValueError):
        ml.walk_forward(ml.build_panel({"A": ml.synthetic_history(200)}, 5))

def test_fetch_history_parse_and_error():
    class R:
        def __init__(s, j): s.j = j
        def json(s): return s.j
    class S:
        def __init__(s, j): s.j = j
        def get(s, *a, **k): return R(s.j)
    ts = list(range(1700000000, 1700000000 + 86400 * 3, 86400))
    j = {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{"open": [1, 2, 3], "high": [2, 3, 4], "low": [1, 1, 2], "close": [1.5, None, 3], "volume": [10, 20, 30]}]}}]}}
    df = ml.fetch_history("TCS", session=S(j))
    assert len(df) == 2 and ml.yahoo_symbol("NIFTY") == "^NSEI" and ml.yahoo_symbol("tcs") == "TCS.NS"
    with pytest.raises(RuntimeError):
        ml.fetch_history("X", session=S({"chart": {"result": None}}))


def test_fetch_many_parallel_cache_and_failures():
    calls = []
    def fake(sym, years):
        calls.append(sym)
        if sym == "BAD":
            raise RuntimeError("blocked")
        return ml.synthetic_history(150, hash(sym) % 100)
    store, seen = {}, []
    hs, failed = ml.fetch_many(["A", "B", "BAD", "C"], 5, workers=3, store=store, fetcher=fake, progress=lambda d, n, s: seen.append((d, n)))
    assert sorted(hs) == ["A", "B", "C"] and len(failed) == 1 and "BAD" in failed[0] and seen[-1] == (4, 4)
    n = len(calls)
    hs2, _ = ml.fetch_many(["A", "B", "C"], 5, store=store, fetcher=fake)
    assert len(calls) == n and sorted(hs2) == ["A", "B", "C"]      # served from cache
