# FIN330 TERMINAL
### Stock Trend Analysis & Portfolio Performance Dashboard Using Python
**FIN 330: Data Analytics in Finance · Final Project**  
**Team:** Izzy Schutts · Trenton Cosley · Tommy Mercer

**Live app:** https://fin330-terminal.streamlit.app  
**Notebook:** [`FIN330_Final_Project.ipynb`](FIN330_Final_Project.ipynb) (open in Google Colab → *Runtime → Run all*)  
**Original version:** [fin330-final-project](https://github.com/tommy4mercer/fin330-final-project) · https://fin330-stock-dashboard.streamlit.app

A Bloomberg-terminal-style Streamlit app that analyzes any US stock (Part 1) and any five-stock portfolio against a benchmark (Part 2), using live Yahoo Finance data through `yfinance`.

---

## What's inside

| Screen | Highlights |
|---|---|
| **Header** | Live New York clock and market status · scrolling **ticker tape of the 100 largest US companies**, re-ranked by live market cap · strip with the S&P 500, Dow, Nasdaq, Russell 2000, VIX, 10-year yield, crude oil, gold, bitcoin and the dollar index |
| **Stock Analysis** | Any ticker · 6 months of daily data · candlesticks with 20/50-day MAs, optional Bollinger Bands, volume · 14-day RSI panel with 30/70 bands · indicator tiles · rule-by-rule **signal matrix** · **Buy / Sell / Hold** with a written justification and upgrade/downgrade price triggers · rolling 20-day volatility vs the 25%/40% thresholds · relative strength vs SPY · daily signal history and a backtest of the rule · company profile · data preparation log · CSV export |
| **Portfolio** | Five editable tickers and weights (validated to total 100%) · preset portfolios · any benchmark ETF · risk-free rate · starting capital · total, annualized and **relative** return · annualized volatility · **Sharpe**, Sortino, beta, Jensen's alpha, max drawdown, VaR, tracking error · daily return table for each stock, the portfolio and the benchmark · growth of $X · exact return attribution and risk contribution · drawdowns · rolling 3-month risk · correlation matrix · risk/return map · return distribution · auto-written interpretation · CSV exports |
| **Efficient Frontier** | 12,000-portfolio Monte Carlo efficient frontier, capital market line, max-Sharpe and min-variance weights compared with yours |
| **Market Monitor** | Top-100 heat map (size = market cap, color = day change) · top gainers and losers · cap-weighted sector performance · market breadth · sortable full table |
| **Methodology** | Every formula, plus a **rubric crosswalk** showing where each grading criterion is covered |

## Rubric coverage

| Criterion | Where |
|---|---|
| P1.1 Data collection & preparation (20) | Stock Analysis header, data expander (6-month `yfinance` download, closing series, prep log, CSV) · Notebook §1.1 |
| P1.2 Moving averages & trend (30) | Stock Analysis: tiles, main chart, signal matrix · Notebook §1.2–1.3 |
| P1.3 RSI & momentum (25) | Stock Analysis: RSI tile and panel · Notebook §1.4 |
| P1.4 Volatility & recommendation (30) | Stock Analysis: volatility tile and chart, recommendation box, analyst note · Notebook §1.5–1.6 |
| P1.5 Implementation & interpretation (20) | Stock Analysis: analyst note · Notebook §1.7–1.9 |
| P2.1 Construction & data (25) | Portfolio: construction panel · Notebook §2.1–2.2 |
| P2.2 Returns & performance (30) | Portfolio: tiles, daily returns table, growth chart · Notebook §2.3–2.4 |
| P2.3 Risk & risk-adjusted performance (30) | Portfolio: risk table, rolling chart · Notebook §2.4, §3.1 |
| P2.4 Benchmark comparison & interpretation (25) | Portfolio: verdict bar and interpretation · Notebook §2.5–2.8 |
| P2.5 Notebook & presentation (15) | This repo's notebook and the live app |

## Methodology (same formulas in the app and the notebook)
* **Data basis:** Part 1 uses actual closing prices (split-adjusted, not dividend-adjusted), as charting sites do. Part 2 uses closes adjusted for dividends and splits, so every return is a total return.
* **Moving averages:** 20- and 50-day simple averages of the closing price
* **Trend:** Strong Uptrend if Price > MA20 > MA50; Strong Downtrend if Price < MA20 < MA50; otherwise Mixed
* **RSI (14):** RS = average gain / average loss over 14 days; RSI = 100 − 100 / (1 + RS). Overbought > 70, Oversold < 30. Wilder's smoothed RSI (what most charting sites show) is displayed alongside for reference
* **Volatility:** standard deviation of the last 20 daily returns × √252. High > 40%, Medium > 25%, otherwise Low
* **Recommendation:** Buy = Strong Uptrend and not Overbought; Sell = Strong Downtrend and not Oversold; otherwise Hold
* **Portfolio return:** r_p = Σ wᵢ rᵢ (constant weights); total return = Π(1 + r) − 1
* **Sharpe ratio:** (mean daily return × 252 − risk-free rate) / annualized volatility
* **Beta:** shown two ways: 5 years of monthly returns (the convention behind published betas) and 1 year of daily returns (the project window)
* **Top-100 ticker tape:** live market caps for ~270 US-headquartered large caps, ranked, top 100 kept

## Run it

### Locally
```bash
git clone https://github.com/tommy4mercer/fin330-terminal.git
cd fin330-terminal
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

### Google Colab (notebook)
Open `FIN330_Final_Project.ipynb` in Colab (*File → Open notebook → GitHub*, paste the repo URL) and choose *Runtime → Run all*.

### Streamlit Community Cloud (deploy / redeploy)
1. Push this repo to GitHub.
2. Go to https://share.streamlit.io → **Create app** → *Deploy a public app from GitHub*.
3. Repository `tommy4mercer/fin330-terminal`, branch `main`, main file `app.py`.
4. Optional: under *Advanced settings* pick Python 3.12 or 3.13.

Every push to `main` redeploys the app automatically.

## Project structure
```
app.py                      Streamlit app (UI, charts, narratives)
analytics.py                Calculation engine (all formulas, shared logic)
tickers.py                  Top-100 universe, market indices, benchmarks
FIN330_Final_Project.ipynb  Google Colab notebook with outputs and written interpretation
requirements.txt            Pinned dependencies
.streamlit/config.toml      Dark terminal theme
```

## Notes
* Data comes from Yahoo Finance via `yfinance` and may be delayed; results change each time the app runs.
* The Buy/Sell/Hold output is a rules-based classroom model, **not investment advice**.
