import news

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>TCS profit jumps, brokerages upgrade stock</title><pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate><source>ET</source><link>http://a</link></item>
<item><title>Infosys loss narrows in Q2</title><pubDate>Mon, 21 Dec 2026 09:00:00 GMT</pubDate><link>http://b</link></item>
<item><title>Firm faces fraud probe, shares plunge</title><link>http://c</link></item></channel></rss>"""

class R:
    content = RSS
class S:
    def get(self, *a, **k): return R()

def test_parse_and_score():
    it = news.fetch_news("TCS", session=S())
    assert [i["score"] for i in it] == [3.0, 0.0, -3.0]
    assert it[0]["date"] == "2026-12-21" and it[0]["source"] == "ET"

def test_summary_and_agreement():
    assert news.summarize([{"score": 2.0}, {"score": 1.0}])["label"] == "positive"
    assert news.summarize([])["n"] == 0
    assert news.agreement("bullish", "negative").startswith("⚠️")
    assert news.agreement("bearish", "negative").startswith("✅")

def test_feed_error():
    import pytest
    class B:
        def get(self, *a, **k): raise OSError("blocked")
    with pytest.raises(RuntimeError):
        news.fetch_news("X", session=B())
