import glob, json, os, pytest
import site_client as sc
import fo_engine as fe

class R:
    def __init__(s, text, code=200): s.text, s.status_code = text, code
    def json(s): return json.loads(s.text)
class S:
    def __init__(s, resp): s.resp, s.calls = resp, []
    def get(s, url, params=None, **k): s.calls.append((url, params)); return s.resp

def test_bot_challenge_detected():
    with pytest.raises(sc.SiteError, match="bot challenge"):
        sc.fetch_export("https://x.test", "t", S(R("<html><script>aes.js</script></html>")))

def test_bad_token():
    with pytest.raises(sc.SiteError, match="token"):
        sc.fetch_export("https://x.test", "t", S(R('{"ok":false,"error":"login required","token":1}', 401)))

def test_missing_config():
    with pytest.raises(sc.SiteError):
        sc.fetch_export("", "")

@pytest.mark.skipif(not os.environ.get("EXPORT_JSON"), reason="needs PHP export (EXPORT_JSON)")
def test_parity_with_php():
    d = json.load(open(os.environ["EXPORT_JSON"]))
    s = S(R(json.dumps(d)))
    date, df = sc.fetch_export("https://x.test", "t", s)
    assert s.calls[0][1]["token"] == "t" and date == d["trade_date"]
    for r in d["rows"]:
        x = df[df.symbol == r["symbol"]].iloc[0]
        assert (x.score, x.bias) == (r["score"], r["bias"]), r["symbol"]
