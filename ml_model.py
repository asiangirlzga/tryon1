"""Trainable price-direction model (no LLM): Yahoo daily data -> features -> walk-forward training -> cost-aware backtest -> today's probabilities.
Educational. Markets are noisy: the app reports honestly when the model shows no reliable edge after costs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
INDEX_MAP = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "FINNIFTY": "NIFTY_FIN_SERVICE.NS", "MIDCPNIFTY": "NIFTY_MID_SELECT.NS"}
FEATURES = ["ret1", "ret5", "ret10", "ret20", "rsi14", "d_sma20", "d_sma50", "vol_ratio", "vol20", "range_pct", "gap"]


def yahoo_symbol(sym: str) -> str:
    sym = sym.upper().strip()
    return INDEX_MAP.get(sym, f"{sym}.NS")


def fetch_history(symbol: str, years: int = 5, session=None, timeout: int = 25) -> pd.DataFrame:
    """Daily OHLCV from Yahoo's chart endpoint. Raises RuntimeError with a clear message on failure."""
    import requests
    s = session or requests.Session()
    ys = yahoo_symbol(symbol)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ys}"
    try:
        r = s.get(url, params={"range": f"{years}y", "interval": "1d"}, headers={"User-Agent": UA}, timeout=timeout)
        j = r.json()
        res = j["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({"date": pd.to_datetime(res["timestamp"], unit="s").normalize(), "open": q["open"], "high": q["high"],
                           "low": q["low"], "close": q["close"], "volume": q["volume"]})
    except Exception as e:
        raise RuntimeError(f"Yahoo data for {symbol} unavailable ({type(e).__name__}). Try later or use CSV upload.") from e
    df = df.dropna(subset=["close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df["volume"] = df["volume"].fillna(0)
    return df


def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up, dn = d.clip(lower=0).rolling(n).mean(), (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Only information available at the close of each row's date."""
    c = df["close"]
    f = pd.DataFrame({"date": df["date"], "close": c})
    for n in (1, 5, 10, 20):
        f[f"ret{n}"] = c.pct_change(n)
    f["rsi14"] = _rsi(c)
    f["d_sma20"] = c / c.rolling(20).mean() - 1
    f["d_sma50"] = c / c.rolling(50).mean() - 1
    f["vol_ratio"] = df["volume"] / df["volume"].rolling(20).mean().replace(0, np.nan)
    f["vol20"] = c.pct_change().rolling(20).std()
    f["range_pct"] = (df["high"] - df["low"]) / c
    f["gap"] = df["open"] / c.shift(1) - 1
    return f


def build_panel(histories: dict[str, pd.DataFrame], horizon: int = 5) -> pd.DataFrame:
    """Stack all symbols. label = 1 if close after `horizon` days is higher. Last `horizon` rows per symbol have no label yet."""
    parts = []
    for sym, h in histories.items():
        if len(h) < 120:
            continue
        f = make_features(h)
        f["fwd_ret"] = f["close"].shift(-horizon) / f["close"] - 1
        f["symbol"] = sym
        parts.append(f)
    if not parts:
        return pd.DataFrame(columns=["date", "symbol", *FEATURES, "fwd_ret"])
    p = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    return p.dropna(subset=FEATURES).sort_values(["date", "symbol"]).reset_index(drop=True)


def _model() -> HistGradientBoostingClassifier:
    # small, regularised model: deliberately weak to limit overfitting
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=80, l2_regularization=1.0, random_state=0)


def labelled(p: pd.DataFrame) -> pd.DataFrame:
    return p.dropna(subset=["fwd_ret"]).assign(y=lambda d: (d["fwd_ret"] > 0).astype(int))


@dataclass
class Backtest:
    oos: pd.DataFrame          # out-of-sample predictions (date, symbol, p_up, fwd_ret, y)
    trades: pd.DataFrame       # signals taken with net return
    metrics: dict
    equity: pd.DataFrame       # date, equity (growth of 1)
    verdict: str


def walk_forward(p: pd.DataFrame, horizon: int = 5, n_folds: int = 5, min_train_days: int = 400,
                 hi: float = 0.55, lo: float = 0.45, cost: float = 0.001) -> Backtest:
    """Expanding window by DATE with a purge gap of `horizon` days so no training label looks into the test period."""
    d = labelled(p)
    dates = np.array(sorted(d["date"].unique()))
    if len(dates) < min_train_days + n_folds * 20:
        raise ValueError(f"Not enough history: {len(dates)} trading days (need about {min_train_days + n_folds * 20}).")
    edges = np.linspace(min_train_days, len(dates), n_folds + 1).astype(int)
    outs = []
    for i in range(n_folds):
        t0, t1 = dates[edges[i]], dates[edges[i + 1] - 1]
        cutoff = dates[max(edges[i] - horizon - 1, 0)]          # purge gap
        tr, te = d[d["date"] <= cutoff], d[(d["date"] >= t0) & (d["date"] <= t1)]
        if tr["y"].nunique() < 2 or te.empty:
            continue
        m = _model().fit(tr[FEATURES], tr["y"])
        o = te[["date", "symbol", "fwd_ret", "y"]].copy()
        o["p_up"] = m.predict_proba(te[FEATURES])[:, 1]
        o["fold"] = i
        outs.append(o)
    oos = pd.concat(outs, ignore_index=True)
    sig = np.where(oos["p_up"] >= hi, 1, np.where(oos["p_up"] <= lo, -1, 0))
    oos["side"] = sig
    tr_ = oos[oos["side"] != 0].copy()
    tr_["net"] = tr_["side"] * tr_["fwd_ret"] - cost
    try:
        auc = float(roc_auc_score(oos["y"], oos["p_up"]))
    except ValueError:
        auc = float("nan")
    base_up = float(oos["y"].mean())
    n = len(tr_)
    hit = float((tr_["net"] > 0).mean()) if n else float("nan")
    avg = float(tr_["net"].mean()) if n else float("nan")
    # equity: the day's average trade return spread over `horizon` overlapping slots of capital
    daily = tr_.groupby("date")["net"].mean().reindex(sorted(oos["date"].unique())).fillna(0) / horizon
    eq = (1 + daily).cumprod()
    dd = float((eq / eq.cummax() - 1).min()) if len(eq) else float("nan")
    metrics = {"oos_rows": int(len(oos)), "auc": auc, "base_up_rate": base_up, "trades": int(n), "hit_rate": hit, "avg_net_return_pct": avg * 100 if n else float("nan"),
               "total_return_pct": float(eq.iloc[-1] - 1) * 100 if len(eq) else float("nan"), "max_drawdown_pct": dd * 100, "cost_pct_per_trade": cost * 100,
               "buy_hold_avg_fwd_ret_pct": float(oos["fwd_ret"].mean()) * 100, "horizon": horizon, "folds": int(oos["fold"].nunique())}
    if n < 100:
        verdict = "NOT ENOUGH TRADES: too few signals to judge. Add more symbols or years."
    elif auc > 0.52 and avg > 0 and metrics["total_return_pct"] > 0:
        verdict = "WEAK EDGE: positive after costs in out-of-sample tests. Still unproven. Paper-trade first."
    else:
        verdict = "NO RELIABLE EDGE: after costs the out-of-sample results are not positive. Do not trade on these signals."
    return Backtest(oos, tr_, metrics, eq.rename("equity").reset_index().rename(columns={"index": "date"}), verdict)


def train_final(p: pd.DataFrame):
    d = labelled(p)
    return _model().fit(d[FEATURES], d["y"])


def predict_today(model, p: pd.DataFrame) -> pd.DataFrame:
    """Latest row of every symbol (the labels of those rows are not known yet)."""
    last = p.sort_values("date").groupby("symbol").tail(1).copy()
    last["p_up"] = model.predict_proba(last[FEATURES])[:, 1]
    return last[["symbol", "date", "close", "p_up", "rsi14", "ret5", "d_sma20"]].sort_values("p_up", ascending=False).reset_index(drop=True)


def synthetic_history(n: int = 1800, seed: int = 0, momentum: float = 0.0) -> pd.DataFrame:
    """Test helper: random walk; momentum > 0 plants a real, learnable pattern."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = momentum * r[i - 1] + rng.normal(0, 0.012)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    return pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=n), "open": o, "high": np.maximum(o, c) * 1.004,
                         "low": np.minimum(o, c) * 0.996, "close": c, "volume": rng.integers(1_000_000, 2_000_000, n).astype(float)})


def fetch_many(symbols: list[str], years: int = 5, workers: int = 8, store: Optional[dict] = None, ttl: int = 6 * 3600,
               progress=None, fetcher=None) -> tuple[dict, list[str]]:
    """Parallel download. `store` is a shared dict {(sym, years): (timestamp, df)} used as a cache. Returns (histories, failures)."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    fetcher = fetcher or fetch_history
    store = store if store is not None else {}
    hs, failed, now = {}, [], time.time()
    todo = []
    for s in symbols:
        hit = store.get((s, years))
        if hit and now - hit[0] < ttl:
            hs[s] = hit[1]
        else:
            todo.append(s)
    done = len(hs)
    if progress:
        progress(done, len(symbols), "")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(fetcher, s, years): s for s in todo}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                df = fu.result()
                hs[s] = df
                store[(s, years)] = (time.time(), df)
            except Exception as e:                      # one bad symbol must not stop the rest
                failed.append(f"{s}: {e}")
            done += 1
            if progress:
                progress(done, len(symbols), s)
    return hs, failed
