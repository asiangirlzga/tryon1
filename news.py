"""Key-free news check: Google News RSS headlines + a simple word-list sentiment score. A rough helper, not a decision-maker."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
POS = {"profit", "profits", "jumps", "surges", "surge", "rallies", "rally", "gains", "upgrade", "upgrades", "upgraded", "beats", "beat", "record", "wins", "win", "order", "orders",
       "bags", "growth", "strong", "buy", "outperform", "dividend", "bonus", "expansion", "soars", "rises", "higher", "approval", "approved", "recovers", "boost"}
NEG = {"loss", "losses", "falls", "fall", "plunges", "plunge", "slumps", "slump", "downgrade", "downgrades", "downgraded", "misses", "miss", "fraud", "probe", "raid", "penalty",
       "fine", "weak", "sell", "underperform", "default", "cuts", "cut", "lower", "ban", "scam", "crash", "tumbles", "declines", "decline", "resigns", "warning", "lawsuit", "debt"}
NEGATORS = {"no", "not", "narrows", "narrow", "denies", "denied"}   # "loss narrows" is not bad news: such headlines are marked uncertain


def headline_score(title: str) -> float:
    words = re.findall(r"[a-z']+", title.lower())
    pos, neg = sum(w in POS for w in words), sum(w in NEG for w in words)
    if any(w in NEGATORS for w in words) and (pos or neg):
        return 0.0
    return float(pos - neg)


def fetch_news(name_or_symbol: str, limit: int = 12, session=None, timeout: int = 15) -> list[dict]:
    import requests
    s = session or requests.Session()
    q = quote_plus(f"{name_or_symbol} share NSE")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = s.get(url, headers={"User-Agent": UA}, timeout=timeout)
        root = ET.fromstring(r.content)
    except Exception as e:
        raise RuntimeError(f"News feed unavailable ({type(e).__name__}).") from e
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        try:
            when = parsedate_to_datetime(it.findtext("pubDate")).strftime("%Y-%m-%d")
        except Exception:
            when = ""
        out.append({"date": when, "title": title, "source": (it.findtext("source") or ""), "link": (it.findtext("link") or ""), "score": headline_score(title)})
        if len(out) >= limit:
            break
    return out


def summarize(items: list[dict]) -> dict:
    if not items:
        return {"n": 0, "net": 0.0, "label": "no news found"}
    net = sum(i["score"] for i in items)
    avg = net / len(items)
    label = "positive" if avg >= 0.3 else ("negative" if avg <= -0.3 else "mixed / neutral")
    return {"n": len(items), "net": net, "avg": round(avg, 2), "label": label}


def agreement(bias: str, news_label: str) -> str:
    """Compare engine bias (bullish/bearish/neutral) with the news label."""
    if bias == "bullish":
        return {"positive": "✅ news agrees", "negative": "⚠️ news is against it"}.get(news_label, "➖ news inconclusive")
    if bias == "bearish":
        return {"negative": "✅ news agrees", "positive": "⚠️ news is against it"}.get(news_label, "➖ news inconclusive")
    return "➖ no direction to compare"
