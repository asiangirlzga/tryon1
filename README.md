# F&O AI Signals (Streamlit)
BUY / SELL ideas for NSE stock and index F&O from end-of-day bhavcopy (5-signal rule engine) with an optional Claude explanation.
Educational only, not investment advice.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py
Data source (sidebar): Demo sample, Upload (.csv/.zip bhavcopy), Live NSE (may be blocked from cloud IPs), or My website.

## 🧪 ML tab (trainable model, no LLM) and key-free news
- Fetches daily history from Yahoo (5-10 years), builds features (returns, RSI, SMA distance, volume, volatility), trains a small gradient-boosting model
  to estimate P(price higher in N days), and backtests it **walk-forward** (train only on the past, purge gap of N days) with trading costs.
- The verdict is honest: it says "NO RELIABLE EDGE" unless out-of-sample results are positive after costs. Even then: paper-trade first.
- News check uses Google News RSS + a word-list score (no API key). It is a rough helper only.
- Yahoo/Google may block cloud IPs; the tab then shows a warning. The synthetic-data checkbox only tests that the app runs.

## Sync with your PHP site (Value Investing)
1. In the PHP `config.php` set `sync_token` to a long random string (and optionally `streamlit_url` to this app's URL to embed it in `signals.php`).
2. Secrets (`.streamlit/secrets.toml`, or Community Cloud > Settings > Secrets), see `secrets.toml.example`:
   `SITE_URL`, `SITE_TOKEN`, optional `ANTHROPIC_API_KEY`.
3. Choose **My website** as the data source. Deep link: `?symbol=TCS`; embed: `?embed=true`.
If the host answers with an HTML bot-challenge page the app says so; use Upload or Live NSE then.

## Deploy on Streamlit Community Cloud
Push this folder to GitHub (secrets file is git-ignored), then share.streamlit.io > New app > `app.py`.

## Tests
    python -m pytest -q tests      # set EXPORT_JSON=<php fo_export.json> for the PHP parity test
