"""F&O AI Signals: BUY / SELL ideas for NSE stock and index F&O (rule engine + optional Claude explanation). Educational only."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai
import fo_engine as fe
import ml_model as ml
import news as nw
import site_client as sc

HERE = Path(__file__).parent
st.set_page_config(page_title="F&O AI Signals", page_icon="🤖", layout="wide")


def secret(name: str, default: str = "") -> str:
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return str(v or os.environ.get(name) or default)


# ---------------------------------------------------------------- data loading (cached)
@st.cache_data(ttl=900, show_spinner="Fetching NSE bhavcopy…")
def load_live():
    bhav, lots, log = fe.fetch_live()
    return bhav, lots, log


@st.cache_data(show_spinner="Reading file…")
def load_upload(bhav_bytes: bytes, name: str, lots_text: str | None):
    bhav = fe.parse_bhav(bhav_bytes, name)
    return bhav, (fe.parse_lots(lots_text) if lots_text else {})


@st.cache_data
def load_demo():
    bhav = fe.parse_bhav((HERE / "sample_data/fo_bhav.csv").read_bytes(), "demo sample")
    lots = fe.parse_lots((HERE / "sample_data/fo_mktlots.csv").read_text(encoding="utf-8"))
    return bhav, lots


@st.cache_data(show_spinner="Scanning…")
def run_scan(_bhav, _lots, key: str):
    return fe.scan(_bhav, _lots)


@st.cache_data(ttl=900, show_spinner="Reading your website…")
def load_site(url: str, token: str):
    return sc.fetch_export(url, token)


@st.cache_data(ttl=900)
def site_chain(url: str, token: str, symbol: str):
    return sc.fetch_chain(url, token, symbol)


# ---------------------------------------------------------------- sidebar
qp = st.query_params
embed = str(qp.get("embed", "")).lower() == "true"
st.sidebar.title("🤖 F&O AI Signals")
has_site = bool(secret("SITE_URL") and secret("SITE_TOKEN"))
sources = ["Demo sample", "Upload file", "Live NSE"] + (["My website"] if has_site else ["My website (set SITE_URL/SITE_TOKEN)"])
default_src = 3 if has_site else 0
src = st.sidebar.radio("Data source", sources, index=default_src)

df: pd.DataFrame | None = None
date = ""
bhav = lots = None
site_url, site_tok = secret("SITE_URL"), secret("SITE_TOKEN")
try:
    if src == "Demo sample":
        bhav, lots = load_demo()
        df, date = run_scan(bhav, lots, "demo"), bhav.date
    elif src == "Upload file":
        up = st.sidebar.file_uploader("NSE F&O bhavcopy (.csv or .zip)", type=["csv", "zip"])
        lt = st.sidebar.file_uploader("Lot sizes fo_mktlots.csv (optional)", type=["csv"])
        if up:
            bhav, lots = load_upload(up.getvalue(), up.name, lt.getvalue().decode("utf-8", "ignore") if lt else None)
            df, date = run_scan(bhav, lots, up.name + str(len(up.getvalue()))), bhav.date
        else:
            st.info("Upload the NSE F&O bhavcopy file (UDiFF format), or pick Demo sample.")
    elif src == "Live NSE":
        bhav, lots, log = load_live()
        df, date = run_scan(bhav, lots, bhav.source), bhav.date
    elif src == "My website":
        site_url = st.sidebar.text_input("Site URL", site_url)
        site_tok = st.sidebar.text_input("Token", site_tok, type="password")
        date, df = load_site(site_url, site_tok)
    else:
        st.info("Add SITE_URL and SITE_TOKEN in Streamlit secrets to read data from your PHP site.")
except (ValueError, RuntimeError) as e:       # SiteError is a RuntimeError
    st.error(f"{e}")
    df = None

st.sidebar.divider()
kind = st.sidebar.selectbox("Instrument type", ["All", "Stock", "Index"])
min_score = st.sidebar.slider("Minimum score (of 5)", 2, 5, 2)
min_rr = st.sidebar.select_slider("Minimum risk:reward", options=[0.0, 1.0, 1.5, 2.0], value=0.0)
min_oi = st.sidebar.number_input("Min futures OI (lots)", 0, 100000, 0, step=100)
max_cv = st.sidebar.number_input("Max contract value ₹ (0 = any)", 0, 100_000_000, 0, step=50_000)
capital = st.sidebar.number_input("Your capital ₹", 0, 1_000_000_000, 500_000, step=50_000)
risk_pct = st.sidebar.select_slider("Risk per trade %", options=[0.5, 1.0, 2.0], value=1.0)

st.sidebar.divider()
api_key = secret("ANTHROPIC_API_KEY") or st.sidebar.text_input("Anthropic API key (optional, session only)", type="password")
language = st.sidebar.selectbox("AI reply language", ["English", "Hindi"])
model = secret("ANTHROPIC_MODEL", ai.DEFAULT_MODEL)

if not embed:
    st.title("🤖 F&O AI Signals")
st.caption("Rule-based screening of end-of-day NSE F&O data; Claude only explains it. "
           "**Educational, not investment advice.** F&O leverage can lose more than your capital.")

if df is None or df.empty:
    st.stop()

ideas = fe.trade_ideas(df, min_score, min_rr, kind, max_cv or None, float(min_oi), capital or None, risk_pct)
buys, sells = ideas[ideas["action"] == "BUY"], ideas[ideas["action"] == "SELL"]
m = st.columns(4)
m[0].metric("Data date", date)
m[1].metric("Underlyings", len(df))
m[2].metric("BUY ideas", len(buys))
m[3].metric("SELL ideas", len(sells))

SHOW = {"symbol": "Symbol", "type": "Type", "conviction": "Conviction", "score": "Score", "spot": "Spot", "stop": "Stop", "target": "Target",
        "rr": "R:R", "lot": "Lot", "lots": "Lots (risk)", "contract_value": "Lot value ₹", "buildup": "Buildup", "pcr_oi": "PCR"}


def table(d: pd.DataFrame):
    if d.empty:
        st.write("No ideas for these filters.")
        return
    t = d[[c for c in SHOW if c in d.columns]].rename(columns=SHOW).copy()
    st.dataframe(t, hide_index=True, width="stretch",
                 column_config={"R:R": st.column_config.NumberColumn(format="%.2f"), "Spot": st.column_config.NumberColumn(format="%.2f"),
                                "Stop": st.column_config.NumberColumn(format="%.0f"), "Target": st.column_config.NumberColumn(format="%.0f"),
                                "PCR": st.column_config.NumberColumn(format="%.2f"), "Lot value ₹": st.column_config.NumberColumn(format="%.0f")})


tab1, tab2, tab3, tab5, tab4 = st.tabs(["💡 Trade ideas", "🔎 Scanner", "🧠 Deep dive", "🧪 ML मॉडल", "ℹ️ Method"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🟢 BUY (long futures / buy CE / bull call spread)")
        table(buys)
    with c2:
        st.subheader("🔴 SELL (short futures / buy PE / bear put spread)")
        table(sells)
    st.caption("Stop and target are on the underlying price. Lots = capital × risk% ÷ (|spot − stop| × lot size); 0 means one lot already risks more than your limit.")
    if api_key and not ideas.empty and st.button("🤖 AI market brief"):
        with st.spinner("Claude is reading the signals…"):
            try:
                pl = ai.brief_context(buys.head(5).to_dict("records"), sells.head(5).to_dict("records"), date)
                st.markdown(ai.ask_claude(pl, "Write a short brief of today's strongest BUY and SELL ideas and the common risks.", api_key, language, model))
            except Exception as e:
                st.error(f"AI call failed: {e}")

with tab2:
    st.dataframe(df[["symbol", "name", "type", "bias", "score", "spot", "lot", "buildup", "pcr_oi", "support", "resistance", "max_pain", "ann_basis_pct", "atm_iv", "fut_oi"]],
                 hide_index=True, width="stretch")

with tab3:
    syms = sorted(df["symbol"])
    pre = str(qp.get("symbol", "")).upper()
    sym = st.selectbox("Underlying", syms, index=syms.index(pre) if pre in syms else 0)
    row = df[df["symbol"] == sym].iloc[0].to_dict()
    an = fe.analyze(row)
    verdict = {"bullish": "🟢 BUY bias", "bearish": "🔴 SELL bias"}.get(an["bias"], "⚪ WAIT (no clear direction)")
    st.subheader(f"{sym}: {verdict} · score {an['score']:+d}")
    if an["stop"]:
        st.write(f"Spot **{row['spot']:.2f}** · Stop **{an['stop']:.0f}** · Target **{an['target']:.0f}** · R:R **{an['rr']:.2f}**")
    st.dataframe(pd.DataFrame(an["checks"]).rename(columns={"signal": "Signal", "value": "Reading", "points": "Points", "reading": "Why"}),
                 hide_index=True, width="stretch")
    chain = pd.DataFrame()
    try:
        if src == "My website":
            chain = site_chain(site_url, site_tok, sym)
        elif bhav is not None:
            chain = fe.option_chain(bhav.frame, sym, bhav.date)
    except Exception as e:
        st.warning(f"Option chain unavailable: {e}")
    if len(chain):
        fig = go.Figure()
        fig.add_bar(x=chain["strike"], y=chain["ce_oi"], name="Call OI", marker_color="#c0392b")
        fig.add_bar(x=chain["strike"], y=chain["pe_oi"], name="Put OI", marker_color="#1e8449")
        fig.add_vline(x=row["spot"], line_dash="dash", annotation_text="spot")
        fig.update_layout(barmode="group", title=f"Open interest by strike (expiry {chain.attrs.get('expiry')})", height=380, margin=dict(t=50, b=10))
        st.plotly_chart(fig, width="stretch")
    if api_key:
        if st.button("🤖 Explain with AI", key="explain"):
            with st.spinner("Claude is thinking…"):
                try:
                    st.markdown(ai.ask_claude(ai.idea_context(row, an["checks"]), "Explain this signal to a retail trader.", api_key, language, model))
                except Exception as e:
                    st.error(f"AI call failed: {e}")
    else:
        st.caption("Add ANTHROPIC_API_KEY in secrets (or the sidebar) to enable AI explanations.")

@st.cache_resource
def hist_store() -> dict:
    return {}


with tab5:
    st.subheader("🧪 ML मॉडल: डेटा लाओ → ट्रेन करो → बैकटेस्ट → आज की संभावनाएँ")
    st.caption("यह LLM नहीं, एक छोटा gradient-boosting मॉडल है जो पिछले भाव/volume से सीखता है कि अगले N दिन में भाव ऊपर जाने की संभावना कितनी है। "
               "नतीजा walk-forward (अनदेखे दौर पर) और खर्च काटकर दिखता है। **कोई गारंटी नहीं।**")
    default = [x for x in ["NIFTY", "BANKNIFTY"] if x in set(df["symbol"])] + list(ideas["symbol"].head(8)) if not ideas.empty else list(df["symbol"].head(6))
    all_syms = sorted(df["symbol"])
    use_all = st.checkbox(f"✅ सभी symbols ({len(all_syms)}) इस्तेमाल करें", value=False,
                          help="ज़्यादा symbols = ज़्यादा भरोसेमंद जाँच। पहली बार डेटा लाने में कुछ मिनट लगते हैं; दोबारा 6 घंटे तक तुरंत।")
    if use_all:
        pick = all_syms
        st.caption(f"{len(pick)} symbols चुने गए। पहली बार डेटा आने में कुछ मिनट लग सकते हैं।")
    else:
        pick = st.multiselect("Symbols (ज़्यादा symbols = ज़्यादा भरोसेमंद जाँच, पर धीमा)", all_syms, default=list(dict.fromkeys(default))[:10])
    c1, c2, c3, c4 = st.columns(4)
    years = c1.slider("साल का इतिहास", 3, 10, 5)
    horizon = c2.select_slider("कितने दिन आगे (N)", options=[1, 3, 5, 10], value=5)
    cost_pct = c3.number_input("खर्च प्रति ट्रेड % (brokerage+slippage)", 0.0, 1.0, 0.10, step=0.05)
    thr = c4.slider("सिग्नल सीमा (BUY ≥ x, SELL ≤ 1−x)", 0.52, 0.65, 0.55, step=0.01)
    synth = st.checkbox("Yahoo की जगह नकली (synthetic) डेटा से सिर्फ़ टेस्ट करें", value=False,
                        help="अगर Yahoo आपके सर्वर से ब्लॉक हो। इससे सिर्फ़ ऐप का चलना जाँचा जाता है, असली नतीजे नहीं।")
    if st.button("📥 डेटा लाओ और ट्रेन करो", type="primary", disabled=not pick):
        prog = st.progress(0.0, text="डेटा आ रहा है…")
        if synth:
            hs, failed = {sy: ml.synthetic_history(1500, i) for i, sy in enumerate(pick)}, []
        else:
            hs, failed = ml.fetch_many(pick, years, store=hist_store(),
                                       progress=lambda d, n, s: prog.progress(d / max(n, 1), text=f"{d}/{n} {s}"))
        prog.empty()
        if failed:
            with st.expander(f"⚠️ {len(failed)} symbols का डेटा नहीं मिला (बाकी से काम चला)"):
                st.write("\n".join(failed[:50]))
        if not hs:
            st.error("किसी भी symbol का डेटा नहीं मिला।")
        else:
            try:
                with st.spinner("मॉडल ट्रेन और बैकटेस्ट हो रहा है…"):
                    panel = ml.build_panel(hs, horizon)
                    bt = ml.walk_forward(panel, horizon=horizon, hi=thr, lo=1 - thr, cost=cost_pct / 100)
                    model = ml.train_final(panel)
                    st.session_state["ml"] = {"bt": bt, "today": ml.predict_today(model, panel), "synth": synth, "horizon": horizon}
            except ValueError as e:
                st.error(str(e))
    R = st.session_state.get("ml")
    if R:
        bt, today = R["bt"], R["today"]
        if R["synth"]:
            st.info("⚠️ ये नकली डेटा के नतीजे हैं: सिर्फ़ ऐप का परीक्षण, असली बाज़ार के बारे में कुछ नहीं बताते।")
        (st.success if bt.verdict.startswith("WEAK") else st.error if bt.verdict.startswith("NO RELIABLE") else st.warning)(bt.verdict)
        mt = bt.metrics
        k = st.columns(5)
        k[0].metric("AUC (0.5 = अंदाज़ा)", f"{mt['auc']:.3f}")
        k[1].metric("ट्रेड", mt["trades"])
        k[2].metric("जीत का अनुपात", "-" if mt["trades"] == 0 else f"{mt['hit_rate'] * 100:.1f}%")
        k[3].metric("औसत नेट/ट्रेड", "-" if mt["trades"] == 0 else f"{mt['avg_net_return_pct']:.2f}%")
        k[4].metric("अधिकतम गिरावट", f"{mt['max_drawdown_pct']:.1f}%")
        if len(bt.equity):
            fg = go.Figure(go.Scatter(x=bt.equity["date"], y=bt.equity["equity"], mode="lines", name="equity"))
            fg.update_layout(title="Out-of-sample equity (खर्च काटकर, 1 से शुरू)", height=320, margin=dict(t=50, b=10))
            st.plotly_chart(fg, width="stretch")
        st.caption(f"{mt['folds']} walk-forward दौर · हर दौर में मॉडल सिर्फ़ उससे पहले के डेटा पर ट्रेन (बीच में {R['horizon']} दिन का अंतर) · "
                   f"ट्रेड खर्च {mt['cost_pct_per_trade']:.2f}% · औसत बाज़ार चाल (N दिन) {mt['buy_hold_avg_fwd_ret_pct']:.2f}%")
        st.markdown("#### आज की संभावनाएँ (भाव ऊपर जाने की)")
        eng = df.set_index("symbol")[["bias", "score"]].rename(columns={"bias": "engine_bias", "score": "engine_score"})
        tv = today.join(eng, on="symbol")
        tv["model_view"] = tv["p_up"].map(lambda p: "BUY" if p >= thr else ("SELL" if p <= 1 - thr else "WAIT"))
        tv["engine_vs_model"] = [("✅ दोनों सहमत" if (b == "bullish" and m == "BUY") or (b == "bearish" and m == "SELL") else
                                  "⚠️ उलटे" if (b == "bullish" and m == "SELL") or (b == "bearish" and m == "BUY") else "➖") for b, m in zip(tv["engine_bias"], tv["model_view"])]
        st.dataframe(tv.rename(columns={"p_up": "P(ऊपर)"}), hide_index=True, width="stretch",
                     column_config={"P(ऊपर)": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})
        if not bt.verdict.startswith("WEAK"):
            st.caption("बैकटेस्ट में भरोसेमंद फ़ायदा नहीं दिखा, इसलिए ऊपर की संभावनाओं पर ट्रेड न करें; इन्हें सिर्फ़ जानकारी मानें।")

    st.markdown("#### 📰 न्यूज़ जाँच (बिना key)")
    nsym = st.selectbox("Symbol", sorted(df["symbol"]), key="news_sym")
    if st.button("खबरें लाओ"):
        try:
            items = nw.fetch_news(nsym)
            sm = nw.summarize(items)
            eb = df[df["symbol"] == nsym].iloc[0]["bias"]
            st.write(f"न्यूज़ का रुख: **{sm['label']}** ({sm['n']} हेडलाइन) · इंजन: **{eb}** · {nw.agreement(eb, sm['label'])}")
            st.dataframe(pd.DataFrame(items)[["date", "title", "source", "score", "link"]], hide_index=True, width="stretch",
                         column_config={"link": st.column_config.LinkColumn("link")})
            st.caption("शब्द-गिनती वाला स्कोर मोटा अंदाज़ा है (व्यंग्य/संदर्भ नहीं समझता); फ़ैसला हेडलाइन पढ़कर लें।")
        except RuntimeError as e:
            st.warning(str(e))

with tab4:
    st.markdown("""
**Five rule-based checks** (each ±1 or ±2 points): futures buildup (price × open interest), PCR, nearest max-OI support/resistance,
annualised futures premium, and max pain near expiry. Score ≥ +2 → BUY bias, ≤ −2 → SELL bias.
Stop/target come from the OI walls (or 2%/3% fallback). **Conviction**: High = |score| ≥ 4, R:R ≥ 1.5 and liquid;
Medium = |score| ≥ 3 and R:R ≥ 1; otherwise Low.

**Claude** (optional) only explains the numbers; it never changes the signal, stop or target.

**Limits:** end-of-day data, no news/earnings, no backtest. NSE may block cloud IPs: then upload the bhavcopy or use the demo.
Not investment advice.""")
