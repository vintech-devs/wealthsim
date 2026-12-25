# WealthSim Deployment Guide

## 1. Deploy to Streamlit Community Cloud (Recommended — Free & Fast)

WealthSim is pre-optimized for **Streamlit Community Cloud** (1 GB RAM free tier):
- Bounded `@st.cache_data` caching (`max_entries` + `ttl`) so switching tabs, strategies, or Real/Nominal basis is instant and memory-safe.
- Cloud-safe live Yahoo Finance refresh (falls back gracefully in-memory without failing on read-only containers).
- Minimal client toolbar & disabled usage telemetry in `.streamlit/config.toml`.
- Pre-built CSVs and Excel workbook committed in `data/` for instant cold starts.

### Step-by-Step Deployment
1. **Push this project to a GitHub repository:**
   ```bash
   git init
   git add .
   git commit -m "Deploy WealthSim Streamlit dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/WealthSim.git
   git push -u origin main
   ```
   > Make sure `data/processed/*.csv` and `data/wealthsim_market_data.xlsx` are **included** in the repo (they are not ignored by `.gitignore`).

2. **Open [share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **Create app** → **Yup, I have an app**.
4. Configure:
   - **Repository:** `<your-username>/WealthSim`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** `3.12` (or `3.13` / `3.11`)
5. Click **Deploy!** Your public URL will be live in ~1–2 minutes.

### Updating Your Deployed App
Every `git push` to `main` automatically redeploys your Streamlit Community Cloud app.

---

## 2. Local Development
```bash
pip install -r requirements.txt
python -m src.data_pipeline
streamlit run app.py
```

## 3. Docker Container
```bash
docker build -t wealthsim:latest .
docker run --rm -p 8501:8501 wealthsim:latest
```
Then open `http://localhost:8501`.

## 4. Power BI & Excel Integration
- **Excel:** Open `data/wealthsim_market_data.xlsx` directly or export run-specific workbooks from the **Reports & Export** tab.
- **Power BI:** Use **Get Data → Text/CSV** or **Excel Workbook** to load:
  - `data/processed/asset_prices_monthly.csv`
  - `data/processed/asset_returns_monthly.csv`
  - `wealthsim_strategy_comparison.csv`
  - `wealthsim_ledger_<strategy>.csv`
