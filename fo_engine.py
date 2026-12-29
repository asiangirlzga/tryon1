"""F&O engine: NSE F&O bhavcopy -> futures buildup, PCR, max pain, support/resistance, implied volatility,
a rule-based bullish/bearish score and trade ideas. No Streamlit imports, so it is unit-testable.

Everything here is deterministic and rule-based. It is a screening aid, not investment advice.
"""
from __future__ import annotations

import io
import math
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

RISK_FREE = 0.07  # used in Black-76 for implied volatility
LOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
BHAV_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")

BUILDUP_LABEL = {
    "long_buildup": "Long buildup", "short_buildup": "Short buildup", "short_covering": "Short covering",
    "long_unwinding": "Long unwinding", "neutral": "No clear buildup",
}
_FUT, _OPT = ("STF", "IDF"), ("STO", "IDO")


# ----------------------------------------------------------------------------------------------
# Black-76 implied volatility
# ----------------------------------------------------------------------------------------------
def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def black76(F: float, K: float, T: float, r: float, v: float, call: bool) -> float:
    s = v * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * v * v * T) / s
    d2 = d1 - s
    df = math.exp(-r * T)
    return df * (F * _ncdf(d1) - K * _ncdf(d2)) if call else df * (K * _ncdf(-d2) - F * _ncdf(-d1))


def implied_vol(price: float, F: float, K: float, T: float, r: float, call: bool) -> Optional[float]:
    """Bisection. Returns None when the price is below intrinsic or no volatility in (1%, 400%) fits."""
    if not (price and price > 0 and F > 0 and K > 0 and T > 0):
        return None
    intrinsic = math.exp(-r * T) * max(0.0, (F - K) if call else (K - F))
    if price <= intrinsic + 1e-6:
        return None
    lo, hi = 0.01, 4.0
    if price > black76(F, K, T, r, hi, call):
        return None
    for _ in range(70):
        mid = (lo + hi) / 2
        if black76(F, K, T, r, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


# ----------------------------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------------------------
def _iso(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    out = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    miss = out.isna() & s.ne("") & s.ne("nan")
    if miss.any():
        out[miss] = pd.to_datetime(s[miss], dayfirst=True, errors="coerce")
    return out.dt.strftime("%Y-%m-%d")


def unzip_if_needed(data: bytes) -> bytes:
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return z.read(z.namelist()[0])
    return data


def parse_lots(text: str) -> dict[str, dict]:
    """fo_mktlots.csv -> {SYMBOL: {'name', 'lot'}} (first positive numeric column after SYMBOL = current month lot)."""
    out: dict[str, dict] = {}
    rows = [ln for ln in text.splitlines() if ln.strip()]
    if not rows:
        return out
    hdr = [h.strip().upper() for h in rows[0].split(",")]
    if "SYMBOL" not in hdr:
        return out
    for ln in rows[1:]:
        cells = [c.strip() for c in ln.split(",")]
        rec = dict(zip(hdr, cells))
        sym = rec.get("SYMBOL", "").upper()
        if not sym:
            continue
        lot = 0
        for k, v in rec.items():
            if k in ("UNDERLYING", "SYMBOL"):
                continue
            try:
                if int(float(v)) > 0:
                    lot = int(float(v))
                    break
            except ValueError:
                continue
        out[sym] = {"name": rec.get("UNDERLYING") or sym, "lot": lot}
    return out


@dataclass
class Bhav:
    date: str
    frame: pd.DataFrame          # one row per contract, normalised columns
    source: str = ""
    log: list[str] = field(default_factory=list)


def parse_bhav(data: bytes, source: str = "") -> Bhav:
    """NSE UDiFF F&O bhavcopy (csv or csv.zip) -> normalised frame. Raises ValueError if it is not that file."""
    raw = unzip_if_needed(data)
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    df.columns = [c.strip().upper() for c in df.columns]
    need = {"TCKRSYMB", "FININSTRMTP", "XPRYDT", "CLSPRIC"}
    if not need <= set(df.columns):
        raise ValueError("This does not look like an NSE UDiFF F&O bhavcopy (missing columns: "
                         + ", ".join(sorted(need - set(df.columns))) + ")")
    df = df[df["FININSTRMTP"].isin(_FUT + _OPT)].copy()
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
    f = pd.DataFrame({
        "sym": df["TCKRSYMB"].str.strip().str.upper(),
        "tp": df["FININSTRMTP"],
        "exp": _iso(df["XPRYDT"]),
        "strike": num("STRKPRIC"),
        "opt": df.get("OPTNTP", pd.Series("", index=df.index)).str.strip().str.upper(),
        "name": df.get("FININSTRMNM", pd.Series("", index=df.index)).str.strip(),
        "close": num("CLSPRIC"), "prev": num("PRVSCLSGPRIC"), "undl": num("UNDRLYGPRIC"),
        "oi": num("OPNINTRST").fillna(0.0), "chg_oi": num("CHNGINOPNINTRST").fillna(0.0),
        "vol": num("TTLTRADGVOL").fillna(0.0), "lot": num("NEWBRDLOTQTY"),
    })
    date = _iso(df["TRADDT"]).dropna().iloc[0] if "TRADDT" in df.columns and _iso(df["TRADDT"]).notna().any() else None
    f = f[(f["sym"] != "") & f["exp"].notna() & f["close"].notna()].reset_index(drop=True)
    if f.empty or not date:
        raise ValueError("The file has no usable futures/options rows or no trade date.")
    return Bhav(date=date, frame=f, source=source)


# ----------------------------------------------------------------------------------------------
# Per-underlying computation
# ----------------------------------------------------------------------------------------------
def _days(a: str, b: str) -> int:
    return round((datetime.strptime(b, "%Y-%m-%d") - datetime.strptime(a, "%Y-%m-%d")).days)


def option_chain(frame: pd.DataFrame, sym: str, td: str, expiry: Optional[str] = None) -> pd.DataFrame:
    """Nearest-expiry option chain: strike | ce_oi | pe_oi | ce_chg_oi | pe_chg_oi | ce_ltp | pe_ltp | ce_vol | pe_vol."""
    o = frame[(frame["sym"] == sym) & frame["tp"].isin(_OPT) & (frame["exp"] >= td)]
    if o.empty:
        return pd.DataFrame()
    e = expiry or sorted(o["exp"].unique())[0]
    o = o[o["exp"] == e]
    ce = o[o["opt"] == "CE"].drop_duplicates("strike", keep="last").set_index("strike")
    pe = o[o["opt"] == "PE"].drop_duplicates("strike", keep="last").set_index("strike")
    ch = pd.DataFrame({"ce_oi": ce["oi"], "pe_oi": pe["oi"], "ce_chg_oi": ce["chg_oi"], "pe_chg_oi": pe["chg_oi"],
                       "ce_ltp": ce["close"], "pe_ltp": pe["close"], "ce_vol": ce["vol"], "pe_vol": pe["vol"]}).sort_index()
    ch.index.name = "strike"
    ch.attrs["expiry"] = e
    return ch.fillna(0.0).reset_index()


def compute_underlying(sym: str, g: pd.DataFrame, td: str, lots: Optional[dict] = None, rate: float = RISK_FREE) -> dict:
    lots = lots or {}
    is_index = bool(g["tp"].isin(("IDF", "IDO")).any())
    lot_s = g["lot"].dropna()
    lot_s = lot_s[lot_s > 0]
    lot = int(lot_s.iloc[-1]) if len(lot_s) else (lots.get(sym, {}).get("lot") or None)
    sp = g["undl"].dropna()
    sp = sp[sp > 0]
    fut = (g[g["tp"].isin(_FUT) & (g["exp"] >= td)].drop_duplicates("exp", keep="last").sort_values("exp"))
    near = fut.iloc[0] if len(fut) else None
    nxt = fut.iloc[1] if len(fut) > 1 else None
    spot = float(sp.iloc[-1]) if len(sp) else (float(near["close"]) if near is not None else None)
    name = lots.get(sym, {}).get("name") or (g["name"][g["tp"].isin(_FUT)].iloc[-1] if g["tp"].isin(_FUT).any() else sym)
    name = " ".join(str(name).split()).removesuffix(" FUT") if name else sym

    a: dict = {"symbol": sym, "name": name, "is_index": is_index, "lot": lot, "spot": spot, "trade_date": td,
               "fut_expiry": None, "fut_close": None, "fut_chg_pct": None, "fut_oi": None, "fut_oi_chg_pct": None, "fut_volume": None,
               "buildup": "neutral", "basis_pct": None, "ann_basis_pct": None, "rollover_pct": None,
               "opt_expiry": None, "days_to_exp": None, "pcr_oi": None, "pcr_vol": None, "max_pain": None, "atm_strike": None,
               "atm_iv": None, "straddle": None, "support": None, "resistance": None, "ce_oi": None, "pe_oi": None}
    if near is not None:
        a.update(fut_expiry=near["exp"], fut_close=float(near["close"]), fut_oi=float(near["oi"]), fut_volume=float(near["vol"]))
        if near["prev"] and near["prev"] > 0:
            a["fut_chg_pct"] = (near["close"] / near["prev"] - 1) * 100
        oi_prev = near["oi"] - near["chg_oi"]
        if oi_prev > 0:
            a["fut_oi_chg_pct"] = near["chg_oi"] / oi_prev * 100
        p, o = a["fut_chg_pct"], a["fut_oi_chg_pct"]
        if p is not None and o is not None and abs(p) >= 0.3 and abs(o) >= 1.0:
            a["buildup"] = ("long_buildup" if o > 0 else "short_covering") if p > 0 else ("short_buildup" if o > 0 else "long_unwinding")
        if spot:
            a["basis_pct"] = (near["close"] / spot - 1) * 100
            a["ann_basis_pct"] = a["basis_pct"] * 365 / max(1, _days(td, near["exp"]))
        if nxt is not None and (near["oi"] + nxt["oi"]) > 0:
            a["rollover_pct"] = nxt["oi"] / (near["oi"] + nxt["oi"]) * 100

    ch = option_chain(g.assign(sym=sym), sym, td)
    if len(ch) and spot:
        e = ch.attrs["expiry"]
        dte = _days(td, e)
        a.update(opt_expiry=e, days_to_exp=dte)
        ce = dict(zip(ch["strike"], ch["ce_oi"]))
        pe = dict(zip(ch["strike"], ch["pe_oi"]))
        K = sorted(ch["strike"])
        sc, sp_ = sum(ce.values()), sum(pe.values())
        a["ce_oi"], a["pe_oi"] = sc, sp_
        a["pcr_oi"] = sp_ / sc if sc > 0 else None
        cv, pv = ch["ce_vol"].sum(), ch["pe_vol"].sum()
        a["pcr_vol"] = pv / cv if cv > 0 else None
        best, best_k = None, None                                    # max pain
        for x in K:
            pain = sum(max(0.0, x - s) * oi for s, oi in ce.items()) + sum(max(0.0, s - x) * oi for s, oi in pe.items())
            if best is None or pain < best:
                best, best_k = pain, x
        a["max_pain"] = best_k
        atm = None
        for x in K:
            if atm is None or abs(x - spot) < abs(atm - spot):
                atm = x
        a["atm_strike"] = atm
        bs = br = None                                                # support = max PE OI at/below spot; resistance = max CE OI at/above spot
        for x in K:
            if x <= spot and (bs is None or pe.get(x, 0) >= pe.get(bs, 0)):
                bs = x
            if x >= spot and (br is None or ce.get(x, 0) > ce.get(br, 0)):
                br = x
        a["support"], a["resistance"] = bs, br
        T = max(0.5, float(dte)) / 365
        same = fut[fut["exp"] == e]
        F = float(same["close"].iloc[0]) if len(same) else spot * math.exp(rate * T)
        row = ch[ch["strike"] == atm].iloc[0]
        c, p = (row["ce_ltp"] or None), (row["pe_ltp"] or None)
        ivs = [v for v in (implied_vol(c, F, atm, T, rate, True) if c else None,
                           implied_vol(p, F, atm, T, rate, False) if p else None) if v is not None]
        a["atm_iv"] = sum(ivs) / len(ivs) * 100 if ivs else None
        a["straddle"] = float(c + p) if (c and p) else None
    a["contract_value"] = spot * lot if (spot and lot) else None
    return a


# ----------------------------------------------------------------------------------------------
# Rule-based analysis
# ----------------------------------------------------------------------------------------------
def _f(v, d=2, suffix=""):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:,.{d}f}{suffix}"


def analyze(a: dict) -> dict:
    """Five signals (futures buildup, PCR, support/resistance, futures premium, max pain) -> bias, levels."""
    checks, bull, bear = [], 0, 0
    spot = a.get("spot")

    def add(name, value, sig, why):
        nonlocal bull, bear
        checks.append({"signal": name, "value": value, "points": sig, "reading": why})
        bull += max(sig, 0)
        bear += max(-sig, 0)

    bu = a.get("buildup") or "neutral"
    sig = {"long_buildup": 2, "short_covering": 1, "short_buildup": -2, "long_unwinding": -1}.get(bu, 0)
    add("Futures buildup", f"{BUILDUP_LABEL[bu]} (price {_f(a.get('fut_chg_pct'), 2, '%')}, OI {_f(a.get('fut_oi_chg_pct'), 2, '%')})", sig, {
        "long_buildup": "Price and OI both rose: fresh buying (favours bulls).",
        "short_covering": "Price rose but OI fell: shorts covering (mildly bullish).",
        "short_buildup": "Price fell and OI rose: fresh selling (favours bears).",
        "long_unwinding": "Price and OI both fell: longs exiting (mildly bearish).",
        "neutral": "No big move in price/OI, no clear signal."}[bu])

    pcr = a.get("pcr_oi")
    sig = 0 if pcr is None else (1 if pcr >= 1.2 else (-1 if pcr <= 0.7 else 0))
    add("PCR (OI), nearest expiry", _f(pcr), sig,
        "No options data." if pcr is None else ("High put OI: strong support below (bullish)." if pcr >= 1.2 else
                                                ("High call OI: heavy resistance above (bearish)." if pcr <= 0.7 else "PCR balanced (0.7 to 1.2).")))

    s, r = a.get("support"), a.get("resistance")
    ds = (spot - s) / spot * 100 if spot and s else None
    dr = (r - spot) / spot * 100 if spot and r else None
    near_s, near_r = ds is not None and ds <= 2.0, dr is not None and dr <= 2.0
    sig = 1 if (near_s and not near_r) else (-1 if (near_r and not near_s) else 0)
    why = (f"Price is near support ({_f(ds, 1, '%')} above): limited downside to the OI wall." if sig == 1 else
           f"Price is near resistance ({_f(dr, 1, '%')} below): hard to push higher." if sig == -1 else "Price sits between the two OI walls.")
    add("Support / resistance (max-OI strikes)", f"Support {_f(s, 0)} · Resistance {_f(r, 0)}", sig, why)

    ab = a.get("ann_basis_pct")
    sig = 0 if ab is None else (1 if ab >= 9 else (-1 if ab <= 3 else 0))
    add("Futures premium (annualised)", _f(ab, 1, "%"), sig,
        "No futures data." if ab is None else ("High premium: longs are aggressive (bullish)." if ab >= 9 else
                                               ("Low/negative premium: shorts dominate (bearish)." if ab <= 3 else "Around normal cost of carry.")))

    mp, dte = a.get("max_pain"), a.get("days_to_exp")
    sig, why = 0, "Expiry is far or data missing, so the effect is small."
    if mp and spot and dte is not None and dte <= 10:
        if spot > mp * 1.02:
            sig, why = -1, "Price is above max pain: a pull downward is possible into expiry."
        elif spot < mp * 0.98:
            sig, why = 1, "Price is below max pain: a pull upward is possible into expiry."
        else:
            why = "Price is around max pain."
    add("Max pain", _f(mp, 0) + (f" ({dte} days)" if dte is not None else ""), sig, why)

    diff = bull - bear
    bias = "bullish" if diff >= 2 else ("bearish" if diff <= -2 else "neutral")
    stop = target = rr = None
    if bias == "bullish":
        stop = s if (s and s < spot) else spot * 0.98
        target = r if (r and r > spot) else spot * 1.03
    elif bias == "bearish":
        stop = r if (r and r > spot) else spot * 1.02
        target = s if (s and s < spot) else spot * 0.97
    if stop and target and spot:
        risk, rew = abs(spot - stop), abs(target - spot)
        rr = rew / risk if risk > 0 else None
    return {"checks": checks, "bull": bull, "bear": bear, "score": diff, "bias": bias, "stop": stop, "target": target, "rr": rr}


def scan(bhav: Bhav, lots: Optional[dict] = None) -> pd.DataFrame:
    rows = []
    f = bhav.frame
    for sym, g in f.groupby("sym", sort=True):
        a = compute_underlying(sym, g, bhav.date, lots)
        an = analyze(a)
        a.update(score=an["score"], bias=an["bias"], bull=an["bull"], bear=an["bear"], stop=an["stop"], target=an["target"], rr=an["rr"])
        rows.append(a)
    df = pd.DataFrame(rows)
    df["type"] = np.where(df["is_index"], "Index", "Stock")
    return df


# ----------------------------------------------------------------------------------------------
# Trade ideas
# ----------------------------------------------------------------------------------------------
def conviction(score: int, rr: Optional[float], liquid: bool = True) -> str:
    s = abs(score)
    if s >= 4 and rr is not None and rr >= 1.5 and liquid:
        return "High"
    if s >= 3 and rr is not None and rr >= 1.0:
        return "Medium"
    return "Low"


def trade_ideas(df: pd.DataFrame, min_score: int = 2, min_rr: float = 0.0, kind: str = "All",
                max_contract_value: Optional[float] = None, min_fut_oi_lots: float = 0.0,
                capital: Optional[float] = None, risk_pct: float = 1.0) -> pd.DataFrame:
    """BUY = bullish bias, SELL = bearish bias. Levels are on the underlying price; lots are sized so the stop-loss costs <= risk_pct of capital."""
    d = df[df["bias"].isin(["bullish", "bearish"]) & (df["score"].abs() >= min_score)].copy()
    if kind in ("Stock", "Index"):
        d = d[d["type"] == kind]
    if max_contract_value:
        d = d[d["contract_value"].fillna(np.inf) <= max_contract_value]
    if min_fut_oi_lots:
        lots_oi = d["fut_oi"] / d["lot"].replace(0, np.nan)
        d = d[lots_oi.fillna(0) >= min_fut_oi_lots]
    if min_rr:
        d = d[d["rr"].fillna(0) >= min_rr]
    if d.empty:
        return d.assign(action=[], conviction=[], instrument=[], lots=[], risk_per_lot=[], conviction_rank=[])
    d["action"] = np.where(d["bias"] == "bullish", "BUY", "SELL")
    d["instrument"] = np.where(d["bias"] == "bullish", "Long futures / buy CE / bull call spread", "Short futures / buy PE / bear put spread")
    d["risk_per_lot"] = (d["spot"] - d["stop"]).abs() * d["lot"]
    liquid = (d["fut_oi"] / d["lot"].replace(0, np.nan)).fillna(0) >= 500
    d["conviction"] = [conviction(int(s), rr if pd.notna(rr) else None, bool(lq)) for s, rr, lq in zip(d["score"], d["rr"], liquid)]
    d["conviction_rank"] = d["conviction"].map({"High": 3, "Medium": 2, "Low": 1})
    if capital and risk_pct:
        budget = capital * risk_pct / 100
        d["lots"] = np.floor(budget / d["risk_per_lot"].replace(0, np.nan)).fillna(0).astype(int)
    else:
        d["lots"] = np.nan
    d["abs_score"] = d["score"].abs()
    return d.sort_values(["conviction_rank", "abs_score", "rr"], ascending=[False, False, False]).drop(columns="abs_score")


# ----------------------------------------------------------------------------------------------
# Live data (NSE archives). NSE may block cloud IPs: the app offers upload / demo as fallbacks.
# ----------------------------------------------------------------------------------------------
def recent_weekdays(n: int = 12, now: Optional[datetime] = None) -> list[datetime]:
    ist = timezone(timedelta(hours=5, minutes=30))
    now = now or datetime.now(ist)
    return [d for d in (now - timedelta(days=i) for i in range(n)) if d.weekday() < 5]


def fetch_live(days_back: int = 12, session=None, now: Optional[datetime] = None) -> tuple[Bhav, dict, list[str]]:
    import requests
    s = session or requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"})
    log: list[str] = []
    lots: dict = {}
    try:
        r = s.get(LOTS_URL, timeout=30)
        if r.ok and r.text.strip():
            lots = parse_lots(r.text)
            log.append(f"Lot-size file: {len(lots)} underlyings")
        else:
            log.append(f"Lot-size file not available (HTTP {r.status_code}); lots will come from the bhavcopy")
    except requests.RequestException as e:
        log.append(f"Lot-size file failed: {type(e).__name__}")
    last_err = "no file found"
    for d in recent_weekdays(days_back, now):
        url = BHAV_URL.format(ymd=d.strftime("%Y%m%d"))
        try:
            r = s.get(url, timeout=90)
        except requests.RequestException as e:
            last_err = type(e).__name__
            log.append(f"{d:%d-%b-%Y}: {last_err}")
            continue
        if r.status_code == 200 and r.content:
            try:
                b = parse_bhav(r.content, source=f"NSE live ({url.rsplit('/', 1)[-1]})")
                log.append(f"F&O bhavcopy {b.date}: {b.frame['sym'].nunique()} underlyings")
                return b, lots, log
            except ValueError as e:
                last_err = str(e)
        else:
            last_err = f"HTTP {r.status_code}"
            log.append(f"{d:%d-%b-%Y}: HTTP {r.status_code}")
    raise RuntimeError(f"Could not download the NSE F&O bhavcopy ({last_err}). NSE often blocks cloud servers; "
                       "upload the file in the sidebar or use the demo data.")
