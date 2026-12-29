"""Read F&O data from the PHP "Value Investing" site (api.php?action=fo_export / fo_chain, protected by a secret token)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fo_engine import analyze

UA = "Mozilla/5.0 (compatible; fo-streamlit-ai/1.0)"


class SiteError(RuntimeError):
    pass


def _get_json(base_url: str, params: dict, session=None, timeout: int = 40) -> dict:
    import requests
    s = session or requests.Session()
    url = base_url.rstrip("/") + "/api.php"
    try:
        r = s.get(url, params=params, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=timeout)
    except Exception as e:  # network error
        raise SiteError(f"Could not reach the site: {e}") from e
    body = r.text.lstrip()
    try:
        data = r.json()
    except ValueError:
        # free hosts (InfinityFree etc.) often answer bots with an HTML/JS challenge page
        hint = ("The host returned an HTML page instead of JSON (probably a bot challenge such as 'aes.js / __test cookie'). "
                "Use 'Upload' or 'Live NSE' as the data source, or move the site to a host that allows server-to-server requests.")
        if body[:1] == "<":
            raise SiteError(hint)
        raise SiteError(f"Unexpected response (HTTP {r.status_code}): {body[:120]!r}")
    if r.status_code == 401 or (isinstance(data, dict) and data.get("ok") is False and "token" in str(data).lower()):
        raise SiteError("The site rejected the token. Check SITE_TOKEN and 'sync_token' in config.php.")
    if not isinstance(data, dict) or not data.get("ok", False):
        raise SiteError(f"Site error: {str(data)[:160]}")
    return data


def fetch_export(base_url: str, token: str, session=None) -> tuple[str, pd.DataFrame]:
    """Returns (trade_date, DataFrame shaped like fo_engine.scan(), re-scored here by the Python engine)."""
    if not base_url or not token:
        raise SiteError("Set SITE_URL and SITE_TOKEN (Streamlit secrets or sidebar).")
    data = _get_json(base_url, {"action": "fo_export", "token": token}, session)
    rows = data.get("rows") or []
    if not rows:
        raise SiteError("The site has no F&O data yet. Run the F&O update in its admin panel first.")
    out = []
    for r in rows:
        a = dict(r)
        a["is_index"] = bool(a.get("is_index"))
        an = analyze(a)
        a.update(score=an["score"], bias=an["bias"], bull=an["bull"], bear=an["bear"], stop=an["stop"], target=an["target"], rr=an["rr"])
        out.append(a)
    df = pd.DataFrame(out)
    df["type"] = np.where(df["is_index"], "Index", "Stock")
    return str(data.get("trade_date") or df["trade_date"].iloc[0]), df


def fetch_chain(base_url: str, token: str, symbol: str, session=None) -> pd.DataFrame:
    """Columns: strike, ce_oi, pe_oi, ce_chg_oi, pe_chg_oi (nearest expiry)."""
    data = _get_json(base_url, {"action": "fo_chain", "token": token, "symbol": symbol}, session)
    df = pd.DataFrame(data.get("rows") or [])
    if df.empty:
        return pd.DataFrame(columns=["strike", "ce_oi", "pe_oi", "ce_chg_oi", "pe_chg_oi"])
    df["strike"] = df["strike"].astype(float)
    p = df.pivot_table(index="strike", columns="opt", values=["oi", "chg_oi"], aggfunc="sum").fillna(0)
    res = pd.DataFrame({"strike": p.index})
    for o, k in (("CE", "ce"), ("PE", "pe")):
        res[f"{k}_oi"] = p["oi"][o].values if o in p["oi"] else 0
        res[f"{k}_chg_oi"] = p["chg_oi"][o].values if o in p["chg_oi"] else 0
    res.attrs["expiry"] = data.get("expiry")
    return res
