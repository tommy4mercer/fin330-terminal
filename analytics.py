"""Financial analytics engine for the FIN 330 terminal.

Every formula the project requires lives here, in plain pandas/numpy, so the
Streamlit app and the Colab notebook compute exactly the same numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# --------------------------------------------------------------------------
# PART 1 - INDIVIDUAL STOCK ANALYSIS
# --------------------------------------------------------------------------

def moving_averages(close: pd.Series) -> tuple[pd.Series, pd.Series]:
    """20-day and 50-day simple moving averages of the closing price."""
    return close.rolling(20).mean(), close.rolling(50).mean()


def classify_trend(price: float, ma20: float, ma50: float) -> str:
    """Strong Uptrend: P > MA20 > MA50 | Strong Downtrend: P < MA20 < MA50."""
    if price > ma20 > ma50:
        return "Strong Uptrend"
    if price < ma20 < ma50:
        return "Strong Downtrend"
    return "Mixed Trend"


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """14-day RSI from daily price changes (simple-average method).

    RS  = average gain / average loss over the window
    RSI = 100 - 100 / (1 + RS)
    """
    change = close.diff()
    avg_gain = change.clip(lower=0).rolling(window).mean()
    avg_loss = (-change.clip(upper=0)).rolling(window).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    # No losses in the window -> RSI is 100 by definition
    out[(avg_loss == 0) & avg_gain.notna()] = 100.0
    return out


def rsi_wilder(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's smoothed RSI (the version most charting sites display).

    Seeds with the simple average of the first 14 gains/losses, then
    avg_t = (avg_{t-1} x 13 + value_t) / 14.
    """
    change = close.diff()
    gain, loss = change.clip(lower=0), (-change.clip(upper=0))
    avg_g, avg_l = gain.copy() * np.nan, loss.copy() * np.nan
    if len(close) <= window:
        return avg_g
    avg_g.iloc[window] = gain.iloc[1:window + 1].mean()
    avg_l.iloc[window] = loss.iloc[1:window + 1].mean()
    for i in range(window + 1, len(close)):
        avg_g.iloc[i] = (avg_g.iloc[i - 1] * (window - 1) + gain.iloc[i]) / window
        avg_l.iloc[i] = (avg_l.iloc[i - 1] * (window - 1) + loss.iloc[i]) / window
    return 100 - 100 / (1 + avg_g / avg_l)


def classify_rsi(value: float) -> str:
    if value > 70:
        return "Overbought"
    if value < 30:
        return "Oversold"
    return "Neutral"


def rolling_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    """Rolling annualized volatility = std(daily returns) x sqrt(252)."""
    return close.pct_change().rolling(window).std() * np.sqrt(TRADING_DAYS)


def annualized_volatility(close: pd.Series, window: int = 20) -> float:
    """20-day annualized volatility using the most recent 20 daily returns."""
    return float(close.pct_change().dropna().tail(window).std() * np.sqrt(TRADING_DAYS))


def classify_volatility(vol: float) -> str:
    if vol > 0.40:
        return "High"
    if vol > 0.25:
        return "Medium"
    return "Low"


def recommend(trend: str, rsi_signal: str) -> str:
    """Combine trend and momentum into one call.

    Buy  : Strong Uptrend and RSI not Overbought (trend up, room to run)
    Sell : Strong Downtrend and RSI not Oversold (trend down, not washed out)
    Hold : anything else (signals disagree or are stretched)
    """
    if trend == "Strong Uptrend" and rsi_signal != "Overbought":
        return "Buy"
    if trend == "Strong Downtrend" and rsi_signal != "Oversold":
        return "Sell"
    return "Hold"


def analyze_stock(close: pd.Series) -> dict:
    """Run the full Part 1 pipeline on a closing-price series."""
    close = close.dropna()
    ma20, ma50 = moving_averages(close)
    rsi_series = rsi(close)
    vol_series = rolling_volatility(close)

    price = float(close.iloc[-1])
    m20, m50 = float(ma20.iloc[-1]), float(ma50.iloc[-1])
    trend = classify_trend(price, m20, m50)
    rsi_now = float(rsi_series.iloc[-1])
    rsi_sig = classify_rsi(rsi_now)
    vol = annualized_volatility(close)
    risk = classify_volatility(vol)
    rec = recommend(trend, rsi_sig)

    return {
        "close": close, "ma20": ma20, "ma50": ma50, "rsi": rsi_series,
        "vol_series": vol_series, "price": price, "ma20_now": m20, "ma50_now": m50,
        "trend": trend, "rsi_now": rsi_now, "rsi_signal": rsi_sig,
        "rsi_wilder": float(rsi_wilder(close).iloc[-1]),
        "vol": vol, "risk": risk, "rec": rec,
        "period_return": price / float(close.iloc[0]) - 1,
        "high": float(close.max()), "low": float(close.min()),
        "prev_close": float(close.iloc[-2]) if len(close) > 1 else price,
    }


def signal_history(close: pd.Series) -> pd.DataFrame:
    """Apply the trend / RSI / recommendation rules to every day in the sample."""
    ma20, ma50 = moving_averages(close)
    r = rsi(close)
    df = pd.DataFrame({"Close": close, "MA20": ma20, "MA50": ma50, "RSI": r}).dropna()
    df["Trend"] = [classify_trend(p, a, b) for p, a, b in zip(df.Close, df.MA20, df.MA50)]
    df["RSI Signal"] = df.RSI.map(classify_rsi)
    df["Rec"] = [recommend(t, s) for t, s in zip(df.Trend, df["RSI Signal"])]
    return df


def backtest_signals(close: pd.Series) -> pd.DataFrame:
    """Hold the stock only on days after a Buy signal (no look-ahead).

    Signal at the close of day t decides the position for day t+1.
    """
    hist = signal_history(close)
    ret = close.pct_change().reindex(hist.index)
    ret.iloc[0] = 0.0  # both strategies start at $1 on the first day with a signal
    position = (hist.Rec == "Buy").astype(float).shift(1).fillna(0)
    out = pd.DataFrame({
        "Buy & Hold": (1 + ret.fillna(0)).cumprod(),
        "Signal Strategy": (1 + (ret * position).fillna(0)).cumprod(),
        "Position": position,
    })
    return out


# --------------------------------------------------------------------------
# PART 2 - PORTFOLIO PERFORMANCE
# --------------------------------------------------------------------------

def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def portfolio_returns(stock_returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Daily portfolio return = sum(weight_i x return_i)  (constant weights)."""
    return stock_returns.dot(weights)


def total_return(r: pd.Series) -> float:
    return float((1 + r).prod() - 1)


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def perf_stats(r: pd.Series, rf: float, bench: pd.Series | None = None) -> dict:
    """Return / risk / risk-adjusted statistics for one daily-return series."""
    r = r.dropna()
    n = len(r)
    tot = total_return(r)
    vol = float(r.std() * np.sqrt(TRADING_DAYS))
    ann_mean = float(r.mean() * TRADING_DAYS)
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    out = {
        "Total Return": tot,
        "Annualized Return": (1 + tot) ** (TRADING_DAYS / n) - 1 if n else np.nan,
        "Annualized Volatility": vol,
        # Course formula: (mean daily return x 252 - rf) / annualized volatility
        "Sharpe Ratio": (ann_mean - rf) / vol if vol else np.nan,
        "Sortino Ratio": (ann_mean - rf) / downside if downside else np.nan,
        "Max Drawdown": max_drawdown(r),
        "VaR 95% (1-day)": float(np.percentile(r, 5)),
        "Best Day": float(r.max()),
        "Worst Day": float(r.min()),
        "% Up Days": float((r > 0).mean()),
    }
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        rr = r.reindex(b.index)
        cov = np.cov(rr, b)
        beta = cov[0, 1] / cov[1, 1]
        b_mean = float(b.mean() * TRADING_DAYS)
        active = rr - b
        te = float(active.std() * np.sqrt(TRADING_DAYS))
        out.update({
            "Beta": float(beta),
            "Alpha (Jensen)": ann_mean - (rf + beta * (b_mean - rf)),
            "Correlation": float(np.corrcoef(rr, b)[0, 1]),
            "Tracking Error": te,
            "Information Ratio": float(active.mean() * TRADING_DAYS / te) if te else np.nan,
        })
    return out


def return_contributions(stock_returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Exact contribution of each holding to the portfolio's total return.

    With constant weights, wealth evolves as W_t = W_{t-1} (1 + sum w_i r_i,t),
    so holding i contributes sum_t W_{t-1} w_i r_i,t. Contributions add up
    exactly to the portfolio total return.
    """
    port = stock_returns.dot(weights)
    wealth_prev = (1 + port).cumprod().shift(1).fillna(1.0)
    contrib = stock_returns.mul(weights, axis=1).mul(wealth_prev, axis=0).sum()
    return contrib


def risk_contributions(stock_returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Share of portfolio variance coming from each holding (sums to 100%)."""
    cov = stock_returns.cov().values * TRADING_DAYS
    port_var = weights @ cov @ weights
    mrc = cov @ weights
    return pd.Series(weights * mrc / port_var, index=stock_returns.columns)


def diversification_ratio(stock_returns: pd.DataFrame, weights: np.ndarray) -> float:
    """Weighted-average stock volatility / portfolio volatility (>1 = diversification benefit)."""
    vols = stock_returns.std().values * np.sqrt(TRADING_DAYS)
    port_vol = stock_returns.dot(weights).std() * np.sqrt(TRADING_DAYS)
    return float(weights @ vols / port_vol)


def rolling_metrics(r: pd.Series, rf: float, window: int = 63) -> pd.DataFrame:
    vol = r.rolling(window).std() * np.sqrt(TRADING_DAYS)
    sharpe = (r.rolling(window).mean() * TRADING_DAYS - rf) / vol
    return pd.DataFrame({"Volatility": vol, "Sharpe": sharpe})


def random_portfolios(stock_returns: pd.DataFrame, rf: float, n: int = 8000, seed: int = 330) -> pd.DataFrame:
    """Monte Carlo of long-only portfolios for the efficient-frontier view."""
    rng = np.random.default_rng(seed)
    mu = stock_returns.mean().values * TRADING_DAYS
    cov = stock_returns.cov().values * TRADING_DAYS
    w = rng.dirichlet(np.ones(len(mu)) * 0.6, size=n)
    ret = w @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    df = pd.DataFrame(w, columns=stock_returns.columns)
    df["Return"], df["Volatility"] = ret, vol
    df["Sharpe"] = (ret - rf) / vol
    return df


def point_stats(stock_returns: pd.DataFrame, weights: np.ndarray, rf: float) -> tuple[float, float, float]:
    mu = stock_returns.mean().values * TRADING_DAYS
    cov = stock_returns.cov().values * TRADING_DAYS
    ret = float(weights @ mu)
    vol = float(np.sqrt(weights @ cov @ weights))
    return ret, vol, (ret - rf) / vol
