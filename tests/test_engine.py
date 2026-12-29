import json, math, os, sys, zipfile, io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import fo_engine as E
import ai

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data")


@pytest.fixture(scope="module")
def data():
    b = E.parse_bhav(open(f"{D}/fo_bhav.csv", "rb").read())
    lots = E.parse_lots(open(f"{D}/fo_mktlots.csv").read())
    return b, lots, E.scan(b, lots)


def test_matches_independent_expected_values(data):
    b, lots, df = data
    exp = json.load(open(f"{D}/fo_expected.json"))
    assert b.date == "2026-12-08"
    for sym, e in exp.items():
        r = df[df.symbol == sym].iloc[0]
        assert r.pcr_oi == pytest.approx(e["pcr_oi"], rel=1e-9), sym
        assert r.max_pain == e["max_pain"] and r.support == e["support"] and r.resistance == e["resistance"], sym
        assert r.atm_strike == e["atm"] and r.opt_expiry == e["opt_expiry"] and r.lot == e["lot"], sym
        assert abs(r.atm_iv - e["iv"]) < 0.7, (sym, r.atm_iv)
        assert bool(r.is_index) == bool(e["is_index"]) and r.fut_close == e["fut_close"] and r.buildup == e["buildup"], sym


def test_bias_and_levels(data):
    _, _, df = data
    sbin = df[df.symbol == "SBIN"].iloc[0]
    assert sbin.bias == "bullish" and sbin.score == 5 and sbin.stop == 790 and sbin.target == 830 and sbin.rr == pytest.approx(3.0)
    tcs = df[df.symbol == "TCS"].iloc[0]
    assert tcs.bias == "bearish" and tcs.stop == 3400 and tcs.target == 3150
    assert df[df.symbol == "ITC"].iloc[0].bias == "neutral"


def test_iv_roundtrip():
    F, K, T, r = 100.0, 105.0, 30 / 365, 0.07
    for call in (True, False):
        px = E.black76(F, K, T, r, 0.31, call)
        assert E.implied_vol(px, F, K, T, r, call) == pytest.approx(0.31, abs=1e-6)
    assert E.implied_vol(0.0, F, K, T, r, True) is None
    assert E.implied_vol(1.0, F, 50.0, T, r, True) is None      # below intrinsic


def test_trade_ideas_filters_and_sizing(data):
    _, _, df = data
    t = E.trade_ideas(df, min_score=2, capital=500000, risk_pct=1)
    assert set(t.action) == {"BUY", "SELL"}
    assert set(t[t.action == "BUY"].symbol) == {"HDFCBANK", "NIFTY", "RELIANCE", "SBIN"}
    assert set(t[t.action == "SELL"].symbol) == {"BANKNIFTY", "TCS"}
    sbin = t[t.symbol == "SBIN"].iloc[0]
    assert sbin.risk_per_lot == 10 * 750 and sbin.lots == math.floor(5000 / 7500)   # 0 lots: one lot risks more than 1% of 5 lakh
    assert t.iloc[0].symbol == "SBIN" or t.iloc[0].conviction_rank == t.conviction_rank.max()
    assert set(E.trade_ideas(df, kind="Index").symbol) == {"NIFTY", "BANKNIFTY"}
    assert set(E.trade_ideas(df, min_score=4).symbol) == {"NIFTY", "RELIANCE", "SBIN"}
    assert set(E.trade_ideas(df, min_rr=2.0).symbol) == {"SBIN"}
    assert set(E.trade_ideas(df, max_contract_value=1_000_000).symbol) == {"HDFCBANK", "RELIANCE", "SBIN", "TCS"}    # lot values: RELIANCE 6.25L, HDFCBANK 9.35L, SBIN 6L, TCS 5.8L; index lots are ~17-19L
    assert E.trade_ideas(df, min_score=9).empty


def test_option_chain_and_zip_upload(data):
    b, _, _ = data
    ch = E.option_chain(b.frame, "RELIANCE", b.date)
    assert {"strike", "ce_oi", "pe_oi"} <= set(ch.columns) and ch.attrs["expiry"] == "2026-12-29" and ch["strike"].is_monotonic_increasing
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.csv", open(f"{D}/fo_bhav.csv", "rb").read())
    assert E.parse_bhav(buf.getvalue()).frame.shape == b.frame.shape


def test_bad_file_rejected():
    with pytest.raises(ValueError):
        E.parse_bhav(b"a,b\n1,2\n")


def test_expired_contracts_ignored(data):
    b, lots, _ = data
    a = E.compute_underlying("RELIANCE", b.frame[b.frame.sym == "RELIANCE"], "2027-01-01", lots)   # after the Dec expiry
    assert a["fut_expiry"] == "2027-01-26" and a["opt_expiry"] != "2026-12-29"


def test_ai_context_and_call(data):
    _, _, df = data
    row = df[df.symbol == "SBIN"].iloc[0].to_dict()
    ctx = ai.idea_context(row, E.analyze(row)["checks"])
    assert ctx["engine_action"].startswith("BUY") and len(ctx["signals"]) == 5 and json.dumps(ctx)

    class C:
        class messages:
            seen = {}
            @staticmethod
            def create(**kw):
                C.messages.seen = kw
                return type("R", (), {"content": [type("B", (), {"type": "text", "text": "ok text"})()]})()
    out = ai.ask_claude(ctx, "Explain.", "k", language="Hindi", client=C())
    assert out == "ok text" and "Hindi" in C.messages.seen["system"] and "SBIN" in C.messages.seen["messages"][0]["content"]
    assert C.messages.seen["model"] == ai.DEFAULT_MODEL


def test_fetch_live_with_fake_session():
    import datetime as dt
    class R:
        def __init__(s, code, content=b"", text=""): s.status_code, s.content, s.text, s.ok = code, content, text, code == 200
    class S:
        def __init__(s): s.headers, s.urls = {}, []
        def get(s, url, timeout=0):
            s.urls.append(url)
            if "fo_mktlots" in url: return R(200, text=open(f"{D}/fo_mktlots.csv").read())
            return R(200, open(f"{D}/fo_bhav.csv", "rb").read()) if "20261207" in url else R(404)
    s = S()
    b, lots, log = E.fetch_live(session=s, now=dt.datetime(2026, 12, 9, 10, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))))
    assert b.date == "2026-12-08" and "RELIANCE" in lots and any("20261209" in u for u in s.urls) and any("404" in l for l in log)
    class Dead(S):
        def get(s, url, timeout=0): return R(403)
    with pytest.raises(RuntimeError, match="upload"):
        E.fetch_live(session=Dead(), days_back=3)
