"""FIN 330 TERMINAL — Stock Trend Analysis & Portfolio Performance Dashboard.

Team: Izzy Schutts, Trenton Cosley, Tommy Mercer
Run locally:  streamlit run app.py
"""
from __future__ import annotations

import html
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import analytics as an
import os

from tickers import BENCHMARKS, EXTRA, INDICES, TOP_100, TOTAL_SHARES, UNIVERSE

KNOWN = {**EXTRA, **UNIVERSE}

st.set_page_config(page_title="FIN330 TERMINAL", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

# ==========================================================================
# DESIGN SYSTEM
# ==========================================================================
AMBER, ORANGE, GREEN, RED = "#FF9F1C", "#FB8B1E", "#00D46A", "#FF3D3D"
CYAN, YELLOW, MAGENTA, WHITE = "#2EC4F1", "#F7D046", "#C77DFF", "#E6E6E6"
MUTED, GRID, PANEL, BORDER, BLACK = "#7A7A7A", "#1A1A1A", "#0A0A0A", "#262626", "#000000"
FONT = "'IBM Plex Mono', 'JetBrains Mono', Consolas, monospace"
SERIES = [AMBER, CYAN, GREEN, MAGENTA, YELLOW, "#FF7AA2", "#7FDBFF"]

pio.templates["terminal"] = go.layout.Template(layout=dict(
    paper_bgcolor=BLACK, plot_bgcolor="#050505",
    font=dict(family=FONT, color=WHITE, size=11),
    # Title pinned to the very top of the figure; the legend gets its own row just above
    # the plot area (y=1.02). The 66px top margin leaves room for both without overlap.
    title=dict(font=dict(color=AMBER, size=12), x=0.01, xanchor="left",
               y=1, yref="container", yanchor="top", pad=dict(t=8)),
    xaxis=dict(gridcolor=GRID, zerolinecolor="#333", linecolor=BORDER, tickfont=dict(color=MUTED), automargin=True),
    yaxis=dict(gridcolor=GRID, zerolinecolor="#333", linecolor=BORDER, tickfont=dict(color=MUTED), automargin=True),
    colorway=SERIES,
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.02, x=0,
                font=dict(size=10, color=WHITE)),
    margin=dict(l=8, r=8, t=66, b=8),
    hoverlabel=dict(bgcolor="#111111", bordercolor=AMBER, font=dict(family=FONT, color=WHITE)),
    hovermode="x unified",
))
pio.templates.default = "terminal"
PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, .stTextInput input, .stSelectbox, .stNumberInput input,
button, .stTabs, .stDataFrame, label, p, span, div {{ font-family: {FONT} !important; }}
.material-symbols-rounded, [data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ background: {BLACK}; }}
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
.block-container {{ padding: 0.4rem 1.1rem 2rem 1.1rem !important; max-width: 100% !important; }}
h1,h2,h3,h4 {{ color: {AMBER} !important; letter-spacing: .5px; }}
p, li {{ color: {WHITE}; }}
a {{ color: {CYAN} !important; }}
hr {{ border-color: {BORDER} !important; }}

/* function-key tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 3px; border-bottom: 2px solid {ORANGE}; background: {BLACK}; }}
.stTabs [data-baseweb="tab"] {{ background: #151515; color: {AMBER}; border-radius: 0; padding: 6px 16px;
  height: 34px; font-weight: 600; font-size: 12.5px; border: 1px solid {BORDER}; border-bottom: none; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 12.5px; color: inherit; }}
.stTabs [data-baseweb="tab"]:hover {{ background: #262626; color: #fff; }}
.stTabs [aria-selected="true"] {{ background: {ORANGE} !important; color: #000 !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* inputs */
.stTextInput input, .stNumberInput input, [data-baseweb="select"] > div {{
  background: #0D0D0D !important; color: {YELLOW} !important; border: 1px solid #3A3A3A !important;
  border-radius: 0 !important; font-weight: 600; }}
label, .stWidgetLabel p {{ color: {MUTED} !important; font-size: 11px !important; text-transform: uppercase;
  letter-spacing: .8px; }}
.stButton button, .stDownloadButton button {{ background: #141414; color: {AMBER}; border: 1px solid {ORANGE};
  border-radius: 0; font-weight: 600; font-size: 12px; }}
.stButton button:hover, .stDownloadButton button:hover {{ background: {ORANGE}; color: #000; border-color: {ORANGE}; }}
[data-testid="stExpander"] {{ border: 1px solid {BORDER} !important; border-radius: 0 !important; background: {PANEL}; }}
[data-testid="stExpander"] summary p {{ color: {AMBER} !important; font-weight: 600; }}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {{ border: 1px solid {BORDER}; }}
[data-testid="stAlert"] {{ border-radius: 0 !important; }}

/* panels & tiles */
.ph {{ display:flex; justify-content:space-between; align-items:center; background: linear-gradient(90deg,#1b1206,#0a0a0a);
  border-left: 4px solid {ORANGE}; border-bottom: 1px solid {BORDER}; padding: 5px 10px; margin: 14px 0 8px 0; }}
.ph .t {{ color: {AMBER}; font-weight: 700; font-size: 13px; letter-spacing: 1px; }}
.ph .c {{ background:{ORANGE}; color:#000; font-weight:700; padding:1px 6px; margin-right:8px; font-size:11px; }}
.ph .r {{ color: {MUTED}; font-size: 11px; }}
.tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 6px; margin: 4px 0 6px 0; }}
.tile {{ background: {PANEL}; border: 1px solid {BORDER}; border-top: 2px solid #333; padding: 8px 10px 7px 10px; }}
.tile .l {{ color: {MUTED}; font-size: 10.5px; letter-spacing: .9px; text-transform: uppercase; }}
.tile .v {{ font-size: 21px; font-weight: 700; margin-top: 2px; white-space: nowrap; }}
.tile .s {{ font-size: 11px; color: {MUTED}; margin-top: 1px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.box {{ background:{PANEL}; border:1px solid {BORDER}; padding: 10px 12px; }}
.rule {{ display:flex; justify-content:space-between; padding: 5px 0; border-bottom: 1px dashed #1f1f1f; font-size: 12px; }}
.rule .k {{ color:{MUTED}; }} .rule .v {{ font-weight: 600; }}
.rec {{ text-align:center; padding: 12px 6px; border: 2px solid; margin-bottom: 8px; }}
.rec .big {{ font-size: 40px; font-weight: 800; letter-spacing: 6px; line-height: 1.1; }}
.rec .sm {{ font-size: 11px; color:{MUTED}; letter-spacing: 1px; }}
.verdict {{ border:1px solid {BORDER}; border-left: 6px solid; background:{PANEL}; padding: 10px 14px; margin: 6px 0 10px 0;
  font-size: 14px; font-weight: 600; letter-spacing:.4px; }}
.note {{ background:{PANEL}; border:1px solid {BORDER}; padding: 12px 16px; font-size: 13px; line-height: 1.65; color:{WHITE}; }}
.note b {{ color: {AMBER}; }}
.note .nh {{ color:{CYAN} !important; margin: 10px 0 2px 0; font-size: 12.5px; letter-spacing: 1px; text-transform: uppercase; }}
table.tt {{ width:100%; border-collapse: collapse; font-size: 12px; }}
table.tt th {{ color:{AMBER}; text-align:right; font-weight:600; border-bottom:1px solid {ORANGE}; padding: 5px 8px;
  font-size: 11px; letter-spacing:.6px; white-space:nowrap; }}
table.tt th:first-child, table.tt td:first-child {{ text-align:left; }}
table.tt td {{ text-align:right; padding: 4px 8px; border-bottom: 1px solid #161616; color:{WHITE}; white-space:nowrap; }}
table.tt tr:hover td {{ background:#141414; }}
table.tt tr.hl td {{ background:#1a1206; font-weight:700; }}
.secname {{ display:flex; align-items:baseline; gap: 14px; flex-wrap: wrap; margin: 8px 0 2px 0; }}
.secname .tk {{ background:{ORANGE}; color:#000; font-weight:800; font-size: 20px; padding: 1px 10px; }}
.secname .eq {{ color:{YELLOW}; font-weight:700; font-size: 13px; }}
.secname .nm {{ color:{WHITE}; font-size: 17px; font-weight:600; }}
.secname .meta {{ color:{MUTED}; font-size: 12px; }}
.secname .px {{ margin-left:auto; font-size: 26px; font-weight: 700; }}
.status {{ margin-top: 22px; border-top: 1px solid {ORANGE}; padding: 6px 4px; color:{MUTED}; font-size: 11px;
  display:flex; justify-content:space-between; flex-wrap: wrap; gap: 8px; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ==========================================================================
# FORMAT HELPERS
# ==========================================================================
def pct(x, d=2, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"


def money(x, d=2):
    return "—" if x is None or np.isnan(x) else f"${x:,.{d}f}"


def num(x, d=2):
    return "—" if x is None or np.isnan(x) else f"{x:,.{d}f}"


def big_money(x):
    if not x or np.isnan(x):
        return "—"
    for div, s in [(1e12, "T"), (1e9, "B"), (1e6, "M")]:
        if abs(x) >= div:
            return f"${x / div:,.2f}{s}"
    return f"${x:,.0f}"


def tone(x, neutral=WHITE):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return neutral
    return GREEN if x > 0 else RED if x < 0 else neutral


SIGNAL_COLORS = {
    "Strong Uptrend": GREEN, "Strong Downtrend": RED, "Mixed Trend": YELLOW,
    "Overbought": RED, "Oversold": GREEN, "Neutral": YELLOW,
    "High": RED, "Medium": YELLOW, "Low": GREEN,
    "Buy": GREEN, "Sell": RED, "Hold": YELLOW,
}


def panel(code: str, title: str, right: str = ""):
    st.markdown(f'<div class="ph"><div><span class="t">{title}</span></div>'
                f'<span class="r">{right}</span></div>', unsafe_allow_html=True)


def tiles(items: list[tuple]):
    """items: (label, value, sub, color)."""
    cells = "".join(
        f'<div class="tile" style="border-top-color:{c}"><div class="l">{l}</div>'
        f'<div class="v" style="color:{c}">{v}</div><div class="s">{s}</div></div>'
        for l, v, s, c in items)
    st.markdown(f'<div class="tiles">{cells}</div>', unsafe_allow_html=True)


def html_table(df: pd.DataFrame, fmt: dict, colored: set = frozenset(), highlight: set = frozenset(),
               signal_cols: set = frozenset()) -> str:
    head = "<tr><th>" + "</th><th>".join([html.escape(str(df.index.name or ""))] +
                                       [html.escape(str(c)) for c in df.columns]) + "</th></tr>"
    rows = []
    for idx, r in df.iterrows():
        cells = [f"<td style='color:{AMBER};font-weight:600'>{html.escape(str(idx))}</td>"]
        for c in df.columns:
            v = r[c]
            txt = fmt.get(c, lambda z: html.escape(str(z)))(v)
            if c in colored:
                col = tone(v)
            elif c in signal_cols:
                col = SIGNAL_COLORS.get(v, WHITE)
            else:
                col = WHITE
            cells.append(f"<td style='color:{col}'>{txt}</td>")
        cls = " class='hl'" if idx in highlight else ""
        rows.append(f"<tr{cls}>" + "".join(cells) + "</tr>")
    return f"<table class='tt'>{head}{''.join(rows)}</table>"


def show(fig, height=None):
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, config=PLOT_CFG)


# ==========================================================================
# DATA LAYER (Yahoo Finance via yfinance, cached)
# ==========================================================================
def _download_close(tickers: list[str], period: str) -> pd.DataFrame:
    """Batch download adjusted closes; retry any tickers that came back empty."""
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False, threads=True)
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].rename(columns={"Close": tickers[0]})
    missing = [t for t in tickers if t not in close or close[t].dropna().empty]
    if missing:
        retry = yf.download(missing, period=period, auto_adjust=True, progress=False, threads=False)
        if not retry.empty:
            rc = retry["Close"] if isinstance(retry.columns, pd.MultiIndex) else retry[["Close"]].rename(columns={"Close": missing[0]})
            for t in rc:
                close[t] = rc[t]
    return close


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def market_caps(tickers: tuple[str, ...]) -> dict:
    def one(t):
        try:
            fi = yf.Ticker(t).fast_info
            if t in TOTAL_SHARES:  # multi-class: count every share class, not just the listed one
                return t, float(fi["lastPrice"]) * TOTAL_SHARES[t]
            return t, float(fi["marketCap"] or 0)
        except Exception:
            return t, 0.0
    with ThreadPoolExecutor(max_workers=16) as ex:
        return dict(ex.map(one, tickers))


@st.cache_data(ttl=300, show_spinner=False)
def load_tape() -> pd.DataFrame:
    caps = market_caps(tuple(UNIVERSE))
    ranked = sorted(UNIVERSE, key=lambda t: caps.get(t, 0), reverse=True)[:100]
    close = _download_close(ranked, "5d")
    rows = []
    for rank, t in enumerate(ranked, 1):
        if t not in close:
            continue
        s = close[t].dropna()
        if len(s) < 2:
            continue
        last, prev = float(s.iloc[-1]), float(s.iloc[-2])
        rows.append({"Rank": rank, "Ticker": t, "Name": UNIVERSE[t][0], "Sector": UNIVERSE[t][1],
                     "Price": last, "Change": last - prev, "Change %": last / prev - 1,
                     "Market Cap": caps.get(t, np.nan)})
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def load_indices() -> pd.DataFrame:
    close = _download_close(list(INDICES), "5d")
    rows = []
    for t, name in INDICES.items():
        if t not in close:
            continue
        s = close[t].dropna()
        if len(s) < 2:
            continue
        rows.append({"Name": name, "Last": float(s.iloc[-1]), "Change %": float(s.iloc[-1] / s.iloc[-2] - 1)})
    return pd.DataFrame(rows)


@st.cache_data(ttl=900, show_spinner=False)
def load_history(ticker: str, period: str = "6mo") -> pd.DataFrame:
    # auto_adjust=False -> "Close" is the actual closing price (split-adjusted only),
    # the same series charting sites use for moving averages and RSI.
    df = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    if df.empty:
        return df
    df.index = df.index.tz_localize(None).normalize()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


@st.cache_data(ttl=86400, show_spinner=False)
def load_info(ticker: str) -> dict:
    """Company profile with layered fallbacks.

    Yahoo's quoteSummary service (Ticker.info) often refuses requests from cloud
    hosts such as Streamlit Community Cloud, so each field falls back to sources
    that keep working there: the search endpoint (name, sector, industry),
    fast_info (market cap, 52-week range, volume, shares) and price history
    (trailing dividend yield). Beta is computed separately from 1 year of prices.
    """
    out: dict = {}
    skip_remote = os.environ.get("FIN330_SIMULATE_BLOCKED") == "1"  # local testing of the fallbacks
    tk = yf.Ticker(ticker)

    # 1) Full profile (works locally, often blocked in the cloud)
    if not skip_remote:
        try:
            info = tk.info or {}
            if info.get("longName") or info.get("shortName"):
                for k in ["longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE",
                          "longBusinessSummary", "exchange", "fullTimeEmployees"]:
                    if info.get(k) not in (None, ""):
                        out[k] = info[k]
        except Exception:
            pass

    # 2) Name / sector / industry / exchange from the search endpoint
    if not skip_remote and not (out.get("longName") and out.get("sector")):
        try:
            for q in yf.Search(ticker, max_results=5, news_count=0, lists_count=0, raise_errors=False).quotes:
                if str(q.get("symbol", "")).upper() == ticker.upper():
                    for src, dst in [("longname", "longName"), ("shortname", "longName"), ("sector", "sector"),
                                     ("industry", "industry"), ("exchDisp", "exchange")]:
                        if q.get(src) and not out.get(dst):
                            out[dst] = str(q[src]).replace("�", "—")
                    break
        except Exception:
            pass

    # 3) Built-in fallback for name and sector
    if ticker in KNOWN:
        out.setdefault("longName", KNOWN[ticker][0])
        out.setdefault("sector", KNOWN[ticker][1])

    # 4) Market data that works everywhere
    try:
        fi = tk.fast_info
        out.setdefault("marketCap", fi["marketCap"])
        out["yearHigh"], out["yearLow"] = fi["yearHigh"], fi["yearLow"]
        out["avgVolume"] = fi["threeMonthAverageVolume"]
        out["shares"] = fi["shares"]
        out.setdefault("exchange", fi["exchange"])
    except Exception:
        pass

    # 5) Forward dividend yield = latest regular dividend x payments per year (the
    #    convention Nasdaq and Yahoo quote). One-time specials are reported separately.
    try:
        h = tk.history(period="1y", auto_adjust=False)
        if not h.empty:
            d = h["Dividends"][h["Dividends"] > 0] if "Dividends" in h else pd.Series(dtype=float)
            if len(d):
                med = float(d.median())
                special_mask = (d > 2.5 * med) if len(d) >= 2 else pd.Series(False, index=d.index)
                regular, specials = d[~special_mask], d[special_mask]
                n = len(regular)
                freq = 12 if n >= 10 else 4 if n >= 3 else n  # monthly / quarterly / semi-annual / annual
                annual = float(regular.iloc[-1]) * freq if n else 0.0
                out["divAnnual"] = annual
                out["divYield"] = annual / float(h["Close"].iloc[-1])
                out["divSpecial"] = float(specials.sum())
            else:
                out["divAnnual"], out["divYield"], out["divSpecial"] = 0.0, 0.0, 0.0
            out.setdefault("yearHigh", float(h["High"].max()))
            out.setdefault("yearLow", float(h["Low"].min()))
    except Exception:
        pass
    return out


@st.cache_data(ttl=900, show_spinner=False)
def beta_1y(ticker: str) -> float:
    """Beta of daily returns vs SPY over the last year (same method as the portfolio tab)."""
    try:
        px = load_closes(tuple(sorted({ticker, "SPY"})), "1y")[[ticker, "SPY"]].dropna()
        r = px.pct_change().dropna()
        return float(np.cov(r[ticker], r["SPY"])[0, 1] / r["SPY"].var())
    except Exception:
        return np.nan


@st.cache_data(ttl=86400, show_spinner=False)
def betas_5y_monthly(tickers: tuple[str, ...], bench: str = "SPY", weights: tuple[float, ...] | None = None) -> dict:
    """Long-term beta: 5 years of monthly returns vs the benchmark.

    This is the convention behind the beta published on Yahoo Finance and most quote
    sites. With weights given, also returns the beta of the (monthly rebalanced) portfolio.
    Needs at least 24 months of history; otherwise the beta is NaN.
    """
    try:
        data = yf.download(list(tickers) + [bench], period="5y", interval="1mo", auto_adjust=True,
                           progress=False, threads=True)["Close"]
        r = data.pct_change(fill_method=None)
        out = {}
        for t in tickers:
            d = r[[t, bench]].dropna()
            out[t] = float(np.cov(d[t], d[bench])[0, 1] / d[bench].var()) if len(d) >= 24 else np.nan
        if weights is not None:
            d = r[list(tickers) + [bench]].dropna()
            if len(d) >= 24:
                pr = d[list(tickers)].values @ np.array(weights)
                out["PORTFOLIO"] = float(np.cov(pr, d[bench])[0, 1] / d[bench].var())
            else:
                out["PORTFOLIO"] = np.nan
        out[bench] = 1.0
        return out
    except Exception:
        return {}


@st.cache_data(ttl=900, show_spinner=False)
def load_closes(tickers: tuple[str, ...], period: str = "1y") -> pd.DataFrame:
    return _download_close(list(tickers), period)


# ==========================================================================
# HEADER: brand bar + live clock + top-100 ticker tape + market strip
# ==========================================================================
def render_header(tape: pd.DataFrame, idx: pd.DataFrame):
    items = []
    for r in tape.itertuples():
        c = GREEN if r.Change >= 0 else RED
        arrow = "▲" if r.Change >= 0 else "▼"
        items.append(
            f'<span class="ti"><span class="rk">{r.Rank}</span><b>{html.escape(r.Ticker)}</b> '
            f'<span class="p">{r.Price:,.2f}</span> '
            f'<span style="color:{c}">{arrow} {r.Change:+,.2f} ({r._7:+.2%})</span></span>')
    track = "".join(items) or '<span class="ti">MARKET DATA UNAVAILABLE — PRESS REFRESH</span>'
    strip = "".join(
        f'<div class="ix"><span class="n">{html.escape(r.Name)}</span>'
        f'<span class="l">{r.Last:,.2f}</span>'
        f'<span style="color:{GREEN if r._3 >= 0 else RED}">{r._3:+.2%}</span></div>'
        for r in idx.itertuples())
    adv = int((tape["Change %"] > 0).sum()) if len(tape) else 0
    dec = int((tape["Change %"] < 0).sum()) if len(tape) else 0
    secs = max(len(tape), 20) * 2.4

    st.html(f"""
<style>
.hdr {{ font-family:{FONT}; }}
.hdr .top {{ display:flex; align-items:center; justify-content:space-between; background:{ORANGE};
  color:#000; padding: 4px 10px; font-weight:700; font-size: 13px; letter-spacing: 1px; }}
.hdr .brand {{ font-size: 17px; font-weight: 800; letter-spacing: 3px; }}
.hdr .brand span {{ background:#000; color:{ORANGE}; padding: 0 6px; margin-right: 6px; }}
.hdr .mid {{ font-size: 11.5px; font-weight:600; }}
.hdr .right {{ display:flex; gap: 14px; align-items:center; font-size: 12.5px; }}
.hdr .pill {{ background:#000; padding: 1px 8px; font-size: 11.5px; }}
.hdr .tape {{ overflow:hidden; white-space:nowrap; background:#050505; border-bottom: 1px solid #262626;
  border-top: 1px solid #262626; padding: 6px 0; position: relative; }}
.hdr .tape:before, .hdr .tape:after {{ content:""; position:absolute; top:0; width:60px; height:100%; z-index:2; }}
.hdr .tape:before {{ left:0; background: linear-gradient(90deg,#000,transparent); }}
.hdr .tape:after {{ right:0; background: linear-gradient(270deg,#000,transparent); }}
.hdr .track {{ display:inline-block; animation: tape {secs:.0f}s linear infinite; }}
.hdr .tape:hover .track {{ animation-play-state: paused; }}
@keyframes tape {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
.hdr .ti {{ margin: 0 22px; font-size: 13px; color:{WHITE}; }}
.hdr .ti b {{ color:{AMBER}; }}
.hdr .ti .p {{ color:#fff; }}
.hdr .ti .rk {{ color:#555; font-size: 10px; margin-right: 4px; }}
.hdr .strip {{ display:flex; flex-wrap:wrap; gap: 0; background:#000; border-bottom: 2px solid {ORANGE}; }}
.hdr .ix {{ flex: 1 1 120px; display:flex; flex-direction:column; padding: 4px 10px; border-right:1px solid #1d1d1d; font-size: 12px; }}
.hdr .ix .n {{ color:{MUTED}; font-size: 10px; letter-spacing: 1px; }}
.hdr .ix .l {{ color:#fff; font-weight: 600; }}
</style>
<div class="hdr">
  <div class="top">
    <div class="brand"><span>FIN330</span>TERMINAL</div>
    <div class="mid">EQUITY ANALYTICS &amp; PORTFOLIO MONITOR &nbsp;|&nbsp; SCHUTTS · COSLEY · MERCER</div>
    <div class="right">
      <span class="pill" style="color:{GREEN}">ADV {adv}</span>
      <span class="pill" style="color:{RED}">DEC {dec}</span>
      <span class="pill" id="mkt">● ---</span>
      <span id="clk">NEW YORK --:--:--</span>
    </div>
  </div>
  <div class="tape"><div class="track">{track}{track}</div></div>
  <div class="strip">{strip}</div>
</div>
<script>
(function() {{
  function tick() {{
    const now = new Date();
    const ny = new Date(now.toLocaleString('en-US', {{ timeZone: 'America/New_York' }}));
    const t = ny.toLocaleTimeString('en-US', {{ hour12: false }});
    const d = ny.toLocaleDateString('en-US', {{ weekday: 'short', month: 'short', day: '2-digit', year: 'numeric' }}).toUpperCase();
    const c = document.getElementById('clk'); if (c) c.textContent = d + '  ' + t + ' ET';
    const mins = ny.getHours() * 60 + ny.getMinutes(), wd = ny.getDay();
    let s = 'CLOSED', col = '{RED}';
    if (wd > 0 && wd < 6) {{
      if (mins >= 570 && mins < 960) {{ s = 'MARKET OPEN'; col = '{GREEN}'; }}
      else if (mins >= 240 && mins < 570) {{ s = 'PRE-MARKET'; col = '{YELLOW}'; }}
      else if (mins >= 960 && mins < 1200) {{ s = 'AFTER HOURS'; col = '{YELLOW}'; }}
    }}
    const m = document.getElementById('mkt'); if (m) {{ m.textContent = '● ' + s; m.style.color = col; }}
  }}
  tick(); setInterval(tick, 1000);
}})();
</script>
""", unsafe_allow_javascript=True)


# ==========================================================================
# PART 1 — EQUITY ANALYSIS (EQS)
# ==========================================================================
def stock_narrative(t: str, a: dict) -> str:
    p, m20, m50 = a["price"], a["ma20_now"], a["ma50_now"]
    rsi_v, vol = a["rsi_now"], a["vol"]
    rel = lambda x, y: "above" if x > y else "below"
    parts = [f"<div class='nh'>Trend</div>{t} last closed at <b>{money(p)}</b>, {rel(p, m20)} its 20-day moving average "
             f"of <b>{money(m20)}</b> ({pct(p / m20 - 1)}) and {rel(p, m50)} its 50-day moving average of "
             f"<b>{money(m50)}</b> ({pct(p / m50 - 1)}). The 20-day MA is {rel(m20, m50)} the 50-day MA. "]
    if a["trend"] == "Strong Uptrend":
        parts.append("Price, short-term and long-term averages are stacked in bullish order "
                     "(Price &gt; 20MA &gt; 50MA), so the stock is in a <b>Strong Uptrend</b>: buyers are in control "
                     "on both time frames.")
    elif a["trend"] == "Strong Downtrend":
        parts.append("Price, short-term and long-term averages are stacked in bearish order "
                     "(Price &lt; 20MA &lt; 50MA), so the stock is in a <b>Strong Downtrend</b>: sellers are in "
                     "control on both time frames.")
    else:
        if m20 > m50:
            parts.append("The longer-term structure is still positive (20MA above 50MA), but price has slipped "
                         "below the short-term average, so the trend is <b>Mixed</b>: a pullback inside an uptrend.")
        else:
            parts.append("The longer-term structure is negative (20MA below 50MA), but price is trading above the "
                         "short-term average, so the trend is <b>Mixed</b>: a bounce inside a downtrend.")

    w_sig = an.classify_rsi(a["rsi_wilder"])
    parts.append(f"<div class='nh'>Momentum (RSI 14)</div>RSI is <b>{rsi_v:.1f}</b>, which reads <b>{a['rsi_signal']}</b> "
                 f"(Wilder's smoothed RSI, the version most charting sites show, is {a['rsi_wilder']:.1f}"
                 + (", the same classification). " if w_sig == a["rsi_signal"] else f", which would read {w_sig}). "))
    if a["rsi_signal"] == "Overbought":
        parts.append("The stock has rallied hard in a short time; the odds of a pause or pullback are elevated, "
                     "so chasing it here carries extra risk.")
    elif a["rsi_signal"] == "Oversold":
        parts.append("Selling has been intense and may be exhausted; oversold readings often come before a "
                     "relief bounce, so it is a poor moment to initiate a short/sell.")
    else:
        lean = "closer to oversold" if rsi_v < 50 else "closer to overbought"
        parts.append(f"Momentum is not stretched in either direction (it sits {lean}), so it does not override "
                     "the trend signal.")

    parts.append(f"<div class='nh'>Risk (20-day annualized volatility)</div>Volatility is <b>{vol:.1%}</b>, classified "
                 f"as <b>{a['risk']}</b> risk. ")
    parts.append({"Low": "Daily swings are modest; position sizing can be normal and stop-losses can be tight.",
                  "Medium": "Swings are meaningful; size positions moderately and allow wider stops.",
                  "High": "Swings are large; size positions small, because a normal move can be several percent "
                          "a day."}[a["risk"]])

    parts.append(f"<div class='nh'>Recommendation: {a['rec'].upper()}</div>")
    if a["rec"] == "Buy":
        parts.append("The trend is strongly up and RSI is not overbought, so momentum still has room to run. "
                     f"The call would be invalidated by a close back below the 20-day MA ({money(m20)}).")
    elif a["rec"] == "Sell":
        parts.append("The trend is strongly down and RSI is not oversold, so there is room for further downside. "
                     f"The call would be reversed by a close back above the 20-day MA ({money(m20)}).")
    else:
        why = ("the trend is mixed, so the indicators disagree on direction"
               if a["trend"] == "Mixed Trend" else
               f"the trend is strong but RSI is {a['rsi_signal'].lower()}, so the move looks stretched")
        parts.append(f"We rate it <b>Hold</b> because {why}. ")
        if a["trend"] == "Mixed Trend":
            if m20 > m50:
                parts.append(f"<b>Upgrade trigger:</b> a close above the 20-day MA ({money(m20)}, "
                             f"{pct(m20 / p - 1)} away) would restore a Strong Uptrend and a Buy. "
                             f"<b>Downgrade trigger:</b> the 20-day MA crossing below the 50-day MA ({money(m50)}) "
                             "with price beneath both.")
            else:
                parts.append(f"<b>Downgrade trigger:</b> a close below the 20-day MA ({money(m20)}, "
                             f"{pct(m20 / p - 1)} away) would confirm a Strong Downtrend and a Sell. "
                             f"<b>Upgrade trigger:</b> the 20-day MA crossing above the 50-day MA ({money(m50)}) "
                             "with price above both.")
    return '<div class="note">' + "".join(parts) + "</div>"


def page_stock(tape: pd.DataFrame):
    order = list(tape["Ticker"]) if len(tape) else list(TOP_100)
    names = {t: v[0] for t, v in KNOWN.items()}
    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 1.1])
    with c1:
        pick = st.selectbox("SECURITY  ·  type any ticker", order,
                            index=order.index("KO") if "KO" in order else 0,
                            format_func=lambda t: f"{t}  ·  {names.get(t, 'US EQUITY')}",
                            accept_new_options=True, key="eq_ticker")
    with c2:
        show_bb = st.toggle("Bollinger Bands", value=False)
    with c3:
        show_vol = st.toggle("Volume", value=True)
    with c4:
        candles = st.toggle("Candlesticks", value=True)
    ticker = str(pick).strip().upper()

    with st.spinner(f"Loading {ticker} …"):
        hist = load_history(ticker, "6mo")
    if hist.empty:
        st.error(f"No Yahoo Finance data for **{ticker}**. Check the symbol and try again.")
        return
    if len(hist) < 55:
        st.error(f"**{ticker}** has only {len(hist)} trading days of history (since {hist.index[0]:%b %d, %Y}). "
                 "The 50-day moving average needs at least 55, so this stock is too new to analyze.")
        return
    close = hist["Close"]
    a = an.analyze_stock(close)
    info = load_info(ticker)
    day_chg = a["price"] / a["prev_close"] - 1

    name = info.get("longName") or names.get(ticker, ticker)
    meta = " · ".join(x for x in [info.get("sector"), info.get("industry"), info.get("exchange")] if x)
    st.markdown(
        f'<div class="secname"><span class="tk">{html.escape(ticker)}</span><span class="eq">US EQUITY</span>'
        f'<span class="nm">{html.escape(name)}</span><span class="meta">{html.escape(meta)}</span>'
        f'<span class="px" style="color:{tone(day_chg)}">{money(a["price"])} '
        f'<span style="font-size:15px">{pct(day_chg)}</span></span></div>', unsafe_allow_html=True)

    panel("EQS", "INDICATOR SNAPSHOT",
          f"6M DAILY · {len(close)} SESSIONS · {close.index[0]:%d %b %Y} → {close.index[-1]:%d %b %Y}")
    sc = SIGNAL_COLORS
    tiles([
        ("Current Price", money(a["price"]), f"6M return {pct(a['period_return'])}", tone(a["period_return"])),
        ("20-Day MA", money(a["ma20_now"]), f"price {pct(a['price'] / a['ma20_now'] - 1)} vs MA", CYAN),
        ("50-Day MA", money(a["ma50_now"]), f"price {pct(a['price'] / a['ma50_now'] - 1)} vs MA", MAGENTA),
        ("Trend", a["trend"].replace("Strong ", "").upper(), a["trend"], sc[a["trend"]]),
        ("RSI (14)", f"{a['rsi_now']:.1f}", f"{a['rsi_signal']} · Wilder {a['rsi_wilder']:.1f}", sc[a["rsi_signal"]]),
        ("Volatility 20D Ann.", f"{a['vol']:.1%}", f"{a['risk']} risk", sc[a["risk"]]),
        ("Recommendation", a["rec"].upper(), "trend + momentum model", sc[a["rec"]]),
    ])

    left, right = st.columns([2.35, 1])
    with left:
        rows = 3 if show_vol else 2
        heights = [0.6, 0.15, 0.25] if show_vol else [0.72, 0.28]
        fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=heights)
        if candles:
            fig.add_trace(go.Candlestick(x=hist.index, open=hist.Open, high=hist.High, low=hist.Low, close=hist.Close,
                                         name=ticker, increasing_line_color=GREEN, decreasing_line_color=RED,
                                         increasing_fillcolor=GREEN, decreasing_fillcolor=RED), 1, 1)
        else:
            fig.add_trace(go.Scatter(x=close.index, y=close, name="Close", line=dict(color=WHITE, width=1.6)), 1, 1)
        fig.add_trace(go.Scatter(x=close.index, y=a["ma20"], name="20D MA", line=dict(color=CYAN, width=1.6)), 1, 1)
        fig.add_trace(go.Scatter(x=close.index, y=a["ma50"], name="50D MA", line=dict(color=MAGENTA, width=1.6)), 1, 1)
        if show_bb:
            sd = close.rolling(20).std()
            fig.add_trace(go.Scatter(x=close.index, y=a["ma20"] + 2 * sd, name="BB Upper",
                                     line=dict(color="#666", width=1, dash="dot")), 1, 1)
            fig.add_trace(go.Scatter(x=close.index, y=a["ma20"] - 2 * sd, name="BB Lower", fill="tonexty",
                                     fillcolor="rgba(120,120,120,0.08)", line=dict(color="#666", width=1, dash="dot")), 1, 1)
        fig.add_hline(y=a["price"], line=dict(color=AMBER, width=1, dash="dash"), row=1, col=1,
                      annotation_text=f" LAST {a['price']:.2f}", annotation_font_color=AMBER,
                      annotation_position="right")
        if show_vol:
            vcol = [GREEN if c >= o else RED for o, c in zip(hist.Open, hist.Close)]
            fig.add_trace(go.Bar(x=hist.index, y=hist.Volume, name="Volume", marker_color=vcol, opacity=0.55,
                                 showlegend=False), 2, 1)
        r_row = rows
        fig.add_trace(go.Scatter(x=close.index, y=a["rsi"], name="RSI 14", line=dict(color=YELLOW, width=1.5)), r_row, 1)
        fig.add_hrect(y0=70, y1=100, fillcolor=RED, opacity=0.08, line_width=0, row=r_row, col=1)
        fig.add_hrect(y0=0, y1=30, fillcolor=GREEN, opacity=0.08, line_width=0, row=r_row, col=1)
        fig.add_hline(y=70, line=dict(color=RED, width=1, dash="dot"), row=r_row, col=1)
        fig.add_hline(y=30, line=dict(color=GREEN, width=1, dash="dot"), row=r_row, col=1)
        fig.update_yaxes(range=[0, 100], row=r_row, col=1, tickvals=[30, 50, 70], title_text="RSI")
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], rangeslider_visible=False)
        fig.update_layout(title=f"{ticker} · PRICE, 20/50-DAY MOVING AVERAGES & 14-DAY RSI", height=640,
                          xaxis_rangeslider_visible=False)
        show(fig)

    with right:
        rec_c = sc[a["rec"]]
        st.markdown(f'<div class="rec" style="border-color:{rec_c}"><div class="sm">MODEL RECOMMENDATION</div>'
                    f'<div class="big" style="color:{rec_c}">{a["rec"].upper()}</div>'
                    f'<div class="sm">{a["trend"].upper()} · RSI {a["rsi_signal"].upper()} · {a["risk"].upper()} RISK</div></div>',
                    unsafe_allow_html=True)

        def chk(ok):
            return f"<span style='color:{GREEN if ok else RED}'>{'✔ TRUE' if ok else '✖ FALSE'}</span>"
        p, m20, m50 = a["price"], a["ma20_now"], a["ma50_now"]
        rules = [
            ("Price > 20D MA", chk(p > m20)), ("20D MA > 50D MA", chk(m20 > m50)),
            ("Price < 20D MA", chk(p < m20)), ("20D MA < 50D MA", chk(m20 < m50)),
            ("RSI > 70 (overbought)", chk(a["rsi_now"] > 70)), ("RSI < 30 (oversold)", chk(a["rsi_now"] < 30)),
            ("Vol > 40% (high)", chk(a["vol"] > 0.40)), ("Vol > 25% (medium)", chk(a["vol"] > 0.25)),
        ]
        st.markdown('<div class="box"><div style="color:#FF9F1C;font-weight:700;font-size:12px;margin-bottom:4px">'
                    'SIGNAL MATRIX · RULE CHECKS</div>' +
                    "".join(f'<div class="rule"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in rules)
                    + "</div>", unsafe_allow_html=True)

        lv = pd.DataFrame({"Level": [a["high"], m20, m50, p, a["low"]]},
                          index=["6M High", "20D MA", "50D MA", "Last", "6M Low"]).sort_values("Level", ascending=False)
        lv.index.name = "KEY LEVELS"
        lv["vs Last"] = lv["Level"] / p - 1
        st.markdown('<div style="height:8px"></div>' +
                    html_table(lv, {"Level": money, "vs Last": pct}, colored={"vs Last"}, highlight={"Last"}),
                    unsafe_allow_html=True)

        prof = [("Market Cap", big_money(info.get("marketCap") or np.nan))]
        if info.get("trailingPE"):
            prof.append(("P/E (TTM)", num(info["trailingPE"])))
        if info.get("forwardPE"):
            prof.append(("Fwd P/E", num(info["forwardPE"])))
        if "divYield" in info:
            prof.append(("Div. Yield (fwd)", f"{info['divYield']:.2%}" + (f"  (${info['divAnnual']:.2f}/yr)" if info["divAnnual"] else "")))
            if info.get("divSpecial"):
                prof.append(("Special Div. (12M)", f"${info['divSpecial']:.2f}"))
        b5 = betas_5y_monthly((ticker,)).get(ticker, np.nan) if ticker != "SPY" else 1.0
        prof.append(("Beta (5Y monthly)", num(b5)))
        prof.append(("Beta (1Y daily)", num(beta_1y(ticker))))
        if info.get("yearLow") and info.get("yearHigh"):
            prof.append(("52W Range", f"{info['yearLow']:,.2f} – {info['yearHigh']:,.2f}"))
        if info.get("avgVolume"):
            prof.append(("Avg Volume (3M)", f"{info['avgVolume'] / 1e6:,.1f}M"))
        if info.get("shares"):
            prof.append(("Shares Out.", f"{info['shares'] / 1e9:,.2f}B"))
        if info.get("sector"):
            prof.append(("Sector", html.escape(str(info["sector"]))))
        st.markdown('<div class="box" style="margin-top:8px"><div style="color:#FF9F1C;font-weight:700;font-size:12px;'
                    'margin-bottom:4px">COMPANY PROFILE</div>' +
                    "".join(f'<div class="rule"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in prof)
                    + "</div>", unsafe_allow_html=True)

    # ---- secondary analytics row
    c1, c2, c3 = st.columns(3)
    with c1:
        vs = a["vol_series"]
        fig = go.Figure(go.Scatter(x=vs.index, y=vs, name="20D Ann. Vol", line=dict(color=ORANGE, width=1.8),
                                   fill="tozeroy", fillcolor="rgba(251,139,30,0.10)"))
        fig.add_hline(y=0.40, line=dict(color=RED, dash="dot"), annotation_text="HIGH 40%",
                      annotation_font_color=RED)
        fig.add_hline(y=0.25, line=dict(color=YELLOW, dash="dot"), annotation_text="MEDIUM 25%",
                      annotation_font_color=YELLOW)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        fig.update_layout(title="ROLLING 20-DAY ANNUALIZED VOLATILITY", showlegend=False)
        show(fig, 320)
    with c2:
        spy = load_history("SPY", "6mo")["Close"] if ticker != "SPY" else close
        both = pd.concat([close.rename(ticker), spy.rename("SPY")], axis=1).dropna()
        norm = both / both.iloc[0] * 100
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=norm.index, y=norm[ticker], name=ticker, line=dict(color=AMBER, width=2)))
        if ticker != "SPY":
            fig.add_trace(go.Scatter(x=norm.index, y=norm["SPY"], name="SPY", line=dict(color=CYAN, width=1.5)))
        fig.add_hline(y=100, line=dict(color="#444", dash="dot"))
        rs = norm[ticker].iloc[-1] - norm["SPY"].iloc[-1]
        fig.update_layout(title=f"RELATIVE PERFORMANCE VS SPY (=100) · {rs:+.1f} PTS")
        show(fig, 320)
    with c3:
        bt = an.backtest_signals(close)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt.index, y=bt["Buy & Hold"], name="Buy & Hold", line=dict(color=CYAN, width=1.5)))
        fig.add_trace(go.Scatter(x=bt.index, y=bt["Signal Strategy"], name="Rule (BUY only)",
                                 line=dict(color=GREEN, width=2)))
        fig.update_layout(title="RULE BACKTEST · GROWTH OF $1")
        show(fig, 320)

    hist_sig = an.signal_history(close)
    fig = go.Figure()
    for rec, col in [("Buy", GREEN), ("Hold", YELLOW), ("Sell", RED)]:
        m = hist_sig[hist_sig.Rec == rec]
        fig.add_trace(go.Scatter(x=m.index, y=m.Close, mode="markers", name=rec.upper(),
                                 marker=dict(color=col, size=7, symbol="square")))
    fig.add_trace(go.Scatter(x=hist_sig.index, y=hist_sig.Close, name="Close", line=dict(color="#555", width=1),
                             showlegend=False))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(title="DAILY RECOMMENDATION HISTORY (SAME RULES APPLIED EACH DAY)")
    show(fig, 260)

    panel("ANR", "ANALYST NOTE · WHAT THE ANALYSIS SUGGESTS", "AUTO-GENERATED FROM LIVE INDICATORS")
    st.markdown(stock_narrative(ticker, a), unsafe_allow_html=True)
    if info.get("longBusinessSummary"):
        with st.expander("BUSINESS DESCRIPTION"):
            st.write(info["longBusinessSummary"])

    with st.expander("DATA PREPARATION LOG & INDICATOR TABLE"):
        raw = yf_rows = len(hist)
        st.markdown(
            f"- Source: Yahoo Finance via `yfinance`, `period='6mo'`, daily bars, **actual closing prices** (split-adjusted, not dividend-adjusted, matching charting sites)  \n"
            f"- Sessions downloaded: **{yf_rows}** · rows with missing close removed: **{raw - len(close)}**  \n"
            f"- Window: **{close.index[0]:%Y-%m-%d} → {close.index[-1]:%Y-%m-%d}**  \n"
            f"- First valid 20D MA on row 20, 50D MA on row 50, RSI on row 15 (rolling windows need history)")
        tbl = pd.DataFrame({"Close": close, "Daily Return": close.pct_change(), "20D MA": a["ma20"],
                            "50D MA": a["ma50"], "RSI 14": a["rsi"], "20D Ann. Vol": a["vol_series"]})
        tbl.index = tbl.index.strftime("%Y-%m-%d")
        tbl.index.name = "Date"
        st.dataframe(tbl.iloc[::-1], column_config={
            "Close": st.column_config.NumberColumn(format="$%.2f"),
            "Daily Return": st.column_config.NumberColumn(format="percent"),
            "20D MA": st.column_config.NumberColumn(format="$%.2f"),
            "50D MA": st.column_config.NumberColumn(format="$%.2f"),
            "RSI 14": st.column_config.NumberColumn(format="%.1f"),
            "20D Ann. Vol": st.column_config.NumberColumn(format="percent")}, height=360)
        st.download_button("⬇ DOWNLOAD CSV", tbl.to_csv().encode(), f"{ticker}_6mo_indicators.csv", "text/csv")


# ==========================================================================
# PART 2 — PORTFOLIO DASHBOARD (PORT)
# ==========================================================================
PRESETS = {
    "Course Portfolio · Consumer & Retail": (["KO", "AMZN", "WMT", "COST", "TGT"], [20, 20, 20, 20, 20]),
    "Mega-Cap Tech": (["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN"], [20, 20, 20, 20, 20]),
    "Sector Balanced": (["JPM", "JNJ", "XOM", "MSFT", "WMT"], [20, 20, 20, 20, 20]),
    "Dividend Defensives": (["PG", "JNJ", "KO", "PEP", "MCD"], [25, 20, 20, 20, 15]),
    "High Conviction Growth": (["NVDA", "META", "AVGO", "NFLX", "LLY"], [30, 20, 20, 15, 15]),
}


def beta_sentence(beta: float, bench: str, lt_beta: float = np.nan) -> str:
    lt = ""
    if not np.isnan(lt_beta):
        lt = (f" Over the longer run (5 years of monthly returns, the measure most quote sites publish) its beta is "
              f"<b>{lt_beta:.2f}</b>"
              + (", so this year's market sensitivity was unusually low." if lt_beta - beta > 0.25 else
                 ", similar to this year's reading." if abs(lt_beta - beta) <= 0.25 else
                 ", so this year's market sensitivity was unusually high."))
    return _beta_1y_sentence(beta, bench) + lt


def _beta_1y_sentence(beta: float, bench: str) -> str:
    if beta >= 0.15:
        return (f"Its 1-year beta of <b>{beta:.2f}</b> means it moved about {beta:.2f}x as much as {bench} on a typical day "
                f"({'amplifying' if beta > 1 else 'cushioning'} market swings).")
    return (f"Its 1-year beta of only <b>{beta:.2f}</b> means it barely moved with {bench}: its returns were driven by "
            "company and sector news rather than the overall market, which is why it could rise while the index lagged.")


def portfolio_narrative(ps, bs, bench, rel, port_r, stock_ret, w, contrib, div_ratio, sharpe_rank, lt_beta=np.nan):
    out_word = "outperformed" if rel > 0 else "underperformed"
    risk_word = "more" if ps["Annualized Volatility"] > bs["Annualized Volatility"] else "less"
    eff = ps["Sharpe Ratio"] > bs["Sharpe Ratio"]
    best, worst = contrib.idxmax(), contrib.idxmin()
    parts = [
        "<div class='nh'>Did the portfolio outperform the benchmark?</div>"
        f"Over the past year the portfolio returned <b>{pct(ps['Total Return'])}</b> versus <b>{pct(bs['Total Return'])}</b> "
        f"for {bench}, so it <b>{out_word}</b> the benchmark by <b>{pct(abs(rel), sign=False)}</b>. "
        f"The biggest contributor was <b>{best}</b> ({pct(contrib[best])} of portfolio return) and the weakest was "
        f"<b>{worst}</b> ({pct(contrib[worst])}).",
        "<div class='nh'>Was it more or less risky?</div>"
        f"Annualized volatility was <b>{pct(ps['Annualized Volatility'], sign=False)}</b> versus "
        f"<b>{pct(bs['Annualized Volatility'], sign=False)}</b> for {bench}, so the portfolio was <b>{risk_word} risky</b>. "
        + beta_sentence(ps["Beta"], bench, lt_beta) +
        f" Its worst peak-to-trough decline was <b>{pct(ps['Max Drawdown'])}</b> vs <b>{pct(bs['Max Drawdown'])}</b> for "
        f"{bench}. The diversification ratio of <b>{div_ratio:.2f}</b> shows that combining the five stocks cut risk to "
        f"{1 / div_ratio:.0%} of their weighted-average stand-alone volatility.",
        "<div class='nh'>Was it efficient? (Sharpe ratio)</div>"
        f"The portfolio's Sharpe ratio was <b>{ps['Sharpe Ratio']:.2f}</b> versus <b>{bs['Sharpe Ratio']:.2f}</b> for {bench}. "
        + (f"It earned <b>more excess return per unit of risk</b> than the market, so it was <b>more efficient</b>. "
           if eff else
           f"It earned <b>less excess return per unit of risk</b> than the market, so it was <b>less efficient</b>; "
           f"an investor could have done better on a risk-adjusted basis by simply holding {bench}. ")
        + f"Jensen's alpha of <b>{pct(ps['Alpha (Jensen)'])}</b> per year "
        + ("confirms value added beyond what its market exposure explains. " if ps["Alpha (Jensen)"] > 0
           else "shows it lagged what its market exposure alone would predict. ")
        + f"Among the 5,000-portfolio Monte Carlo cloud on the frontier screen, this mix ranks in the "
          f"<b>top {sharpe_rank:.0%}</b> by Sharpe ratio.",
        "<div class='nh'>Investment implications</div>",
    ]
    if rel > 0 and eff:
        parts.append("The portfolio beat the market on both an absolute and a risk-adjusted basis. ")
    elif rel > 0:
        parts.append("The portfolio beat the market in raw return but took on proportionally more risk to do it. ")
    elif eff:
        parts.append("The portfolio trailed the market in raw return, but delivered a better return per unit of risk. ")
    else:
        parts.append("The portfolio trailed the market on both absolute and risk-adjusted terms. ")
    top_w = contrib.abs().max() / max(contrib.abs().sum(), 1e-9)
    if top_w > 0.4:
        parts.append(f"Results are concentrated: {contrib.abs().idxmax()} drove {top_w:.0%} of the absolute "
                     "contribution, so the outcome depends heavily on one name. ")
    sector_alias = {"Consumer Defensive": "Consumer Staples", "Consumer Cyclical": "Consumer Disc.",
                    "Communication Services": "Communication", "Financial Services": "Financials",
                    "Healthcare": "Health Care", "Basic Materials": "Materials"}
    sectors = {sector_alias.get(x, x) for x in
               (load_info(t).get("sector") or KNOWN.get(t, ("", "Other"))[1] for t in stock_ret.columns)}
    if len(sectors) <= 2:
        parts.append(f"All holdings sit in {len(sectors)} sector(s) ({', '.join(sorted(sectors))}), so the portfolio "
                     f"is far less diversified across the economy than {bench}; a sector-wide sell-off would hit "
                     "every position at once. ")
    parts.append(f"With a correlation of {ps['Correlation']:.2f} to {bench} and tracking error of "
                 f"{pct(ps['Tracking Error'], sign=False)}, the portfolio "
                 + ("behaves quite differently from the index, which is the source of both its excess return and its risk."
                    if ps["Correlation"] < 0.7 else "largely moves with the index."))
    return '<div class="note">' + "".join(parts) + "</div>"


def page_portfolio():
    panel("PORT", "PORTFOLIO CONSTRUCTION", "FIVE STOCKS · WEIGHTS MUST TOTAL 100% · 1-YEAR LOOKBACK")
    c1, c2, c3 = st.columns([1.5, 1, 1.05])
    with c1:
        preset = st.selectbox("PRESET", list(PRESETS), index=0)
        tk, wt = PRESETS[preset]
        editor = st.data_editor(
            pd.DataFrame({"Ticker": tk, "Weight %": [float(x) for x in wt]}),
            key=f"ed_{preset}", hide_index=True, num_rows="fixed",
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", help="Any Yahoo Finance symbol", max_chars=10),
                "Weight %": st.column_config.NumberColumn("Weight %", min_value=0.0, max_value=100.0, step=0.5,
                                                          format="%.2f %%")})
    with c2:
        bopt = list(BENCHMARKS) + ["Custom…"]
        bsel = st.selectbox("BENCHMARK", bopt, format_func=lambda b: f"{b} · {BENCHMARKS[b]}" if b in BENCHMARKS else b)
        bench = (st.text_input("CUSTOM BENCHMARK", "SPY").strip().upper() if bsel == "Custom…" else bsel)
        rf = st.number_input("RISK-FREE RATE (ANNUAL %)", 0.0, 15.0, 4.0, 0.25, format="%.2f") / 100
        capital = st.number_input("STARTING CAPITAL ($)", 1000, 100_000_000, 10_000, 1000)
        normalize = st.toggle("Auto-normalize weights to 100%", value=False)

    tickers = [str(t).strip().upper() for t in editor["Ticker"].fillna("")]
    weights = editor["Weight %"].fillna(0).astype(float).values
    errors = []
    if any(t == "" for t in tickers):
        errors.append("Every row needs a ticker.")
    if len(set(tickers)) != len(tickers):
        errors.append("Tickers must be unique.")
    if bench in tickers:
        errors.append("Benchmark should not also be a holding.")
    total_w = weights.sum()
    if total_w <= 0:
        errors.append("Weights must be positive.")
    elif abs(total_w - 100) > 0.01 and not normalize:
        errors.append(f"Weights add up to {total_w:.2f}% — they must total 100%. Adjust them or turn on auto-normalize.")
    with c3:
        st.markdown(f"<div class='box'><div class='rule'><span class='k'>WEIGHT TOTAL</span><span class='v' "
                    f"style='color:{GREEN if abs(total_w - 100) <= 0.01 else RED}'>{total_w:.2f}%</span></div></div>",
                    unsafe_allow_html=True)
        if not errors:
            wn = weights / weights.sum()
            fig = go.Figure(go.Pie(labels=tickers, values=wn, hole=0.62, sort=False,
                                   marker=dict(colors=SERIES[:5], line=dict(color=BLACK, width=2)),
                                   textinfo="label+percent", textfont=dict(size=11)))
            fig.update_layout(showlegend=False, title="ALLOCATION", margin=dict(l=0, r=0, t=34, b=0),
                              annotations=[dict(text=f"vs<br><b>{bench}</b>", showarrow=False,
                                                font=dict(color=AMBER, size=14))])
            show(fig, 250)
    if errors:
        for e in errors:
            st.error(e)
        return None
    w = weights / weights.sum()

    with st.spinner("Downloading one year of prices …"):
        prices = load_closes(tuple(tickers + [bench]), "1y")
    bad = [t for t in tickers + [bench] if t not in prices or prices[t].dropna().empty]
    if bad:
        st.error(f"No Yahoo Finance data for: {', '.join(bad)}. Check the symbols.")
        return None
    full_len = len(prices[bench].dropna())
    starts = {t: prices[t].first_valid_index() for t in tickers + [bench]}
    prices = prices[tickers + [bench]].dropna()
    if len(prices) < 30:
        st.error(f"Only {len(prices)} days of overlapping history — too short to measure risk and return. "
                 f"Newest listing: {max(starts, key=starts.get)} (since {max(starts.values()):%b %d, %Y}).")
        return None
    if len(prices) < full_len - 5:
        late = max(starts, key=starts.get)
        st.warning(f"**{late}** only has prices since {starts[late]:%b %d, %Y}, so every metric below covers "
                   f"{len(prices)} trading days instead of a full year. Annualized figures from a short window "
                   "are much less reliable.")
    rets = an.daily_returns(prices)
    stock_ret = rets[tickers]
    port_r = an.portfolio_returns(stock_ret, w).rename("Portfolio")
    bench_r = rets[bench]

    ps = an.perf_stats(port_r, rf, bench_r)
    bs = an.perf_stats(bench_r, rf, bench_r)
    rel = ps["Total Return"] - bs["Total Return"]
    contrib = an.return_contributions(stock_ret, w)
    rcontrib = an.risk_contributions(stock_ret, w)
    div_ratio = an.diversification_ratio(stock_ret, w)
    cloud = an.random_portfolios(stock_ret, rf, n=5000)
    _, _, cur_sharpe_mc = an.point_stats(stock_ret, w, rf)
    sharpe_rank = max((cloud["Sharpe"] > cur_sharpe_mc).mean(), 0.0001)
    lt_betas = betas_5y_monthly(tuple(tickers), bench, tuple(float(x) for x in w))
    lt_beta = lt_betas.get("PORTFOLIO", np.nan)

    st.caption(f"DATA WINDOW  {prices.index[0]:%d %b %Y} → {prices.index[-1]:%d %b %Y}  ·  {len(prices)} SESSIONS  ·  "
               f"{len(rets)} DAILY RETURNS  ·  CONSTANT WEIGHTS (DAILY REBALANCED)")

    # ---- verdict + KPI tiles
    vcol = GREEN if rel > 0 else RED
    risk_word = "MORE" if ps["Annualized Volatility"] > bs["Annualized Volatility"] else "LESS"
    eff_word = "MORE" if ps["Sharpe Ratio"] > bs["Sharpe Ratio"] else "LESS"
    st.markdown(
        f'<div class="verdict" style="border-left-color:{vcol}">'
        f'<span style="color:{vcol}">{"▲ OUTPERFORMED" if rel > 0 else "▼ UNDERPERFORMED"} {bench} BY {pct(abs(rel), sign=False)}</span>'
        f' &nbsp;│&nbsp; <span style="color:{YELLOW}">{risk_word} RISKY THAN {bench}</span>'
        f' &nbsp;│&nbsp; <span style="color:{GREEN if eff_word == "MORE" else RED}">{eff_word} EFFICIENT (SHARPE '
        f'{ps["Sharpe Ratio"]:.2f} vs {bs["Sharpe Ratio"]:.2f})</span></div>', unsafe_allow_html=True)
    end_val = capital * (1 + ps["Total Return"])
    tiles([
        ("Portfolio Total Return", pct(ps["Total Return"]), f"incl. dividends · ann. {pct(ps['Annualized Return'])}", tone(ps["Total Return"])),
        (f"{bench} Total Return", pct(bs["Total Return"]), f"incl. dividends · ann. {pct(bs['Annualized Return'])}", tone(bs["Total Return"])),
        ("Relative Performance", pct(rel), "portfolio − benchmark", tone(rel)),
        ("Portfolio Volatility", pct(ps["Annualized Volatility"], sign=False), f"{bench}: {pct(bs['Annualized Volatility'], sign=False)}",
         GREEN if ps["Annualized Volatility"] < bs["Annualized Volatility"] else RED),
        ("Sharpe Ratio", f"{ps['Sharpe Ratio']:.2f}", f"{bench}: {bs['Sharpe Ratio']:.2f}",
         GREEN if ps["Sharpe Ratio"] > bs["Sharpe Ratio"] else RED),
        ("Beta (5Y Monthly)", num(lt_beta), f"1Y daily: {ps['Beta']:.2f}", CYAN),
        ("Max Drawdown", pct(ps["Max Drawdown"]), f"{bench}: {pct(bs['Max Drawdown'])}", RED),
        (f"${capital:,.0f} Became", money(end_val, 0), f"{bench}: {money(capital * (1 + bs['Total Return']), 0)}", tone(end_val - capital)),
    ])

    # ---- growth & attribution
    g1, g2 = st.columns([2, 1])
    with g1:
        growth = pd.concat([port_r, bench_r.rename(bench)], axis=1)
        growth = capital * (1 + growth).cumprod()
        start = pd.DataFrame({"Portfolio": [capital], bench: [capital]}, index=[prices.index[0]])
        growth = pd.concat([start, growth])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.04)
        fig.add_trace(go.Scatter(x=growth.index, y=growth["Portfolio"], name="Portfolio", line=dict(color=AMBER, width=2.4)), 1, 1)
        fig.add_trace(go.Scatter(x=growth.index, y=growth[bench], name=bench, line=dict(color=CYAN, width=1.8)), 1, 1)
        spread = growth["Portfolio"] / growth[bench] - 1
        fig.add_trace(go.Bar(x=spread.index, y=spread, name="Relative (excess)",
                             marker_color=[GREEN if v >= 0 else RED for v in spread], opacity=0.7), 2, 1)
        fig.update_yaxes(tickprefix="$", row=1, col=1, rangemode="normal")
        fig.update_yaxes(tickformat=".0%", row=2, col=1, title_text="vs bench")
        fig.update_layout(title=f"GROWTH OF ${capital:,.0f} — PORTFOLIO VS {bench}", height=470, bargap=0)
        show(fig)
    with g2:
        att = pd.DataFrame({"Return contribution": contrib, "Risk contribution": rcontrib})
        fig = make_subplots(rows=2, cols=1, subplot_titles=("RETURN CONTRIBUTION", "SHARE OF PORTFOLIO RISK"),
                            vertical_spacing=0.18)
        fig.add_trace(go.Bar(x=att.index, y=att["Return contribution"], marker_color=[tone(v) for v in att["Return contribution"]],
                             text=[pct(v, 1) for v in att["Return contribution"]], textposition="outside", name="Return"), 1, 1)
        fig.add_trace(go.Bar(x=att.index, y=att["Risk contribution"], marker_color=SERIES[:5],
                             text=[pct(v, 0, sign=False) for v in att["Risk contribution"]], textposition="outside",
                             name="Risk"), 2, 1)
        fig.update_yaxes(tickformat=".0%")
        fig.update_annotations(font=dict(color=AMBER, size=11))
        fig.update_layout(title="ATTRIBUTION", showlegend=False, height=470, hovermode="closest")
        show(fig)

    # ---- metrics table
    panel("RISK", "RETURN, RISK & RISK-ADJUSTED PERFORMANCE",
          f"RF = {rf:.2%} · SHARPE = (MEAN DAILY × 252 − RF) / σ · BETA 5Y = MONTHLY, 1Y = DAILY")
    rows = {}
    for t, wi in zip(tickers, w):
        s = an.perf_stats(stock_ret[t], rf, bench_r)
        rows[t] = {"Weight": wi, "Last Price": prices[t].iloc[-1], **s, "Beta 5Y": lt_betas.get(t, np.nan)}
    rows["PORTFOLIO"] = {"Weight": 1.0, "Last Price": np.nan, **ps, "Beta 5Y": lt_beta}
    rows[bench] = {"Weight": np.nan, "Last Price": prices[bench].iloc[-1], **bs, "Beta 5Y": 1.0}
    mt = pd.DataFrame(rows).T
    mt.index.name = "SECURITY"
    cols = ["Weight", "Last Price", "Total Return", "Annualized Return", "Annualized Volatility", "Sharpe Ratio",
            "Sortino Ratio", "Max Drawdown", "Beta 5Y", "Beta", "Alpha (Jensen)", "Correlation", "VaR 95% (1-day)"]
    show_t = mt[cols].rename(columns={"Annualized Return": "Ann. Return", "Annualized Volatility": "Ann. Vol",
                                       "Sharpe Ratio": "Sharpe", "Sortino Ratio": "Sortino", "Alpha (Jensen)": "Alpha", "Beta": "Beta 1Y",
                                       "VaR 95% (1-day)": "VaR 95%"})
    p0 = lambda x: pct(x, 2, sign=False) if not pd.isna(x) else "—"
    st.markdown(html_table(show_t, {
        "Weight": p0, "Last Price": lambda x: money(x) if not pd.isna(x) else "—",
        "Total Return": pct, "Ann. Return": pct, "Ann. Vol": p0, "Sharpe": num, "Sortino": num,
        "Max Drawdown": pct, "Beta 5Y": num, "Beta 1Y": num, "Alpha": pct, "Correlation": num, "VaR 95%": pct},
        colored={"Total Return", "Ann. Return", "Alpha", "Max Drawdown", "VaR 95%"},
        highlight={"PORTFOLIO", bench}), unsafe_allow_html=True)
    st.download_button("⬇ DOWNLOAD METRICS CSV", mt.to_csv().encode(), "portfolio_metrics.csv", "text/csv")

    # ---- risk charts
    r1, r2 = st.columns(2)
    with r1:
        dd = pd.concat([an.drawdown_series(port_r).rename("Portfolio"), an.drawdown_series(bench_r).rename(bench)], axis=1)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dd.index, y=dd["Portfolio"], name="Portfolio", fill="tozeroy",
                                 line=dict(color=AMBER, width=1.5), fillcolor="rgba(255,159,28,0.15)"))
        fig.add_trace(go.Scatter(x=dd.index, y=dd[bench], name=bench, line=dict(color=CYAN, width=1.3)))
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(title="DRAWDOWN FROM PEAK")
        show(fig, 330)
    with r2:
        rp, rb = an.rolling_metrics(port_r, rf), an.rolling_metrics(bench_r, rf)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=rp.index, y=rp.Volatility, name="Port σ (63D)", line=dict(color=AMBER)), secondary_y=False)
        fig.add_trace(go.Scatter(x=rb.index, y=rb.Volatility, name=f"{bench} σ (63D)", line=dict(color=CYAN)), secondary_y=False)
        fig.add_trace(go.Scatter(x=rp.index, y=rp.Sharpe, name="Port Sharpe (63D)", line=dict(color=GREEN, dash="dot")),
                      secondary_y=True)
        fig.update_yaxes(tickformat=".0%", secondary_y=False)
        fig.update_yaxes(title_text="Sharpe", secondary_y=True, showgrid=False)
        fig.update_layout(title="ROLLING 3-MONTH VOLATILITY & SHARPE")
        show(fig, 330)

    r3, r4 = st.columns(2)
    with r3:
        cum = (1 + rets[tickers + [bench]]).cumprod() - 1
        fig = go.Figure()
        for i, t in enumerate(tickers):
            fig.add_trace(go.Scatter(x=cum.index, y=cum[t], name=t, line=dict(color=SERIES[i], width=1.5)))
        fig.add_trace(go.Scatter(x=cum.index, y=cum[bench], name=bench, line=dict(color="#FFFFFF", width=2, dash="dash")))
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(title="CUMULATIVE RETURN BY HOLDING")
        show(fig, 360)
    with r4:
        corr = rets[tickers + [bench]].corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                                   colorscale=[[0, CYAN], [0.5, "#111111"], [1, ORANGE]],
                                   text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=11)))
        fig.update_layout(title="DAILY RETURN CORRELATION MATRIX", hovermode="closest")
        fig.update_yaxes(autorange="reversed")
        show(fig, 360)

    r5, r6 = st.columns(2)
    with r5:
        fig = go.Figure()
        for i, t in enumerate(tickers):
            s = mt.loc[t]
            fig.add_trace(go.Scatter(x=[s["Annualized Volatility"]], y=[s["Annualized Return"]], mode="markers+text",
                                     name=t, text=[t], textposition="top center",
                                     marker=dict(size=10 + 50 * w[i], color=SERIES[i], line=dict(color="#000", width=1))))
        for lbl, s, col, sym in [("PORTFOLIO", ps, AMBER, "star"), (bench, bs, WHITE, "diamond")]:
            fig.add_trace(go.Scatter(x=[s["Annualized Volatility"]], y=[s["Annualized Return"]], mode="markers+text",
                                     name=lbl, text=[lbl], textposition="bottom center",
                                     marker=dict(size=20, color=col, symbol=sym, line=dict(color="#000", width=1))))
        fig.update_xaxes(tickformat=".0%", title_text="Annualized volatility")
        fig.update_yaxes(tickformat=".0%", title_text="Annualized return")
        fig.update_layout(title="RISK / RETURN MAP (BUBBLE = WEIGHT)", showlegend=False, hovermode="closest")
        show(fig, 380)
    with r6:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=port_r, name="Portfolio", nbinsx=50, marker_color=AMBER, opacity=0.7))
        fig.add_trace(go.Histogram(x=bench_r, name=bench, nbinsx=50, marker_color=CYAN, opacity=0.5))
        fig.add_vline(x=ps["VaR 95% (1-day)"], line=dict(color=RED, dash="dot"),
                      annotation_text=f"PORT VaR95 {ps['VaR 95% (1-day)']:.2%}", annotation_font_color=RED)
        fig.update_xaxes(tickformat=".1%")
        fig.update_layout(title="DISTRIBUTION OF DAILY RETURNS", barmode="overlay", hovermode="closest")
        show(fig, 380)

    # ---- daily returns
    panel("DRET", "DAILY RETURNS · STOCKS, PORTFOLIO & BENCHMARK", "MOST RECENT 12 SESSIONS (FULL HISTORY IN CSV)")
    dr = pd.concat([stock_ret, port_r, bench_r], axis=1)
    dr["Relative"] = dr["Portfolio"] - dr[bench]
    recent = dr.tail(12).iloc[::-1].copy()
    recent.index = recent.index.strftime("%a %d %b %Y")
    recent.index.name = "DATE"
    st.markdown(html_table(recent, {c: (lambda x: pct(x, 2)) for c in recent.columns}, colored=set(recent.columns)),
                unsafe_allow_html=True)
    out = dr.copy()
    out.index = out.index.strftime("%Y-%m-%d")
    st.download_button("⬇ DOWNLOAD DAILY RETURNS CSV", out.to_csv().encode(), "daily_returns.csv", "text/csv")

    panel("ANR", "INTERPRETATION · PORTFOLIO VS MARKET", "AUTO-GENERATED FROM LIVE RESULTS")
    st.markdown(portfolio_narrative(ps, bs, bench, rel, port_r, stock_ret, w, contrib, div_ratio, sharpe_rank, lt_beta),
                unsafe_allow_html=True)

    return {"tickers": tickers, "w": w, "stock_ret": stock_ret, "rf": rf, "bench": bench, "bs": bs, "ps": ps,
            "cloud": cloud}


# ==========================================================================
# EFFICIENT FRONTIER (EF)
# ==========================================================================
def page_frontier(ctx):
    if ctx is None:
        st.warning("Fix the portfolio inputs on the Portfolio tab to build the frontier.")
        return
    sr, w, rf, tickers = ctx["stock_ret"], ctx["w"], ctx["rf"], ctx["tickers"]
    cloud = an.random_portfolios(sr, rf, n=12000)
    best = cloud.loc[cloud.Sharpe.idxmax()]
    minv = cloud.loc[cloud.Volatility.idxmin()]
    cur = an.point_stats(sr, w, rf)
    eq_w = np.full(len(tickers), 1 / len(tickers))
    show_eq = not np.allclose(w, eq_w, atol=1e-6)   # only when the user's weights differ from equal
    eq = an.point_stats(sr, eq_w, rf)

    panel("EF", "EFFICIENT FRONTIER · 12,000 RANDOM LONG-ONLY PORTFOLIOS",
          "SAME FIVE STOCKS · ANNUALIZED FROM 1 YEAR OF DAILY RETURNS")
    tiles([
        ("Your Portfolio Sharpe", f"{cur[2]:.2f}", f"ret {pct(cur[0])} · σ {pct(cur[1], sign=False)}", AMBER),
        ("Max-Sharpe Sharpe", f"{best.Sharpe:.2f}", f"ret {pct(best.Return)} · σ {pct(best.Volatility, sign=False)}", GREEN),
        ("Min-Variance σ", pct(minv.Volatility, sign=False), f"ret {pct(minv.Return)} · Sharpe {minv.Sharpe:.2f}", CYAN),
        ("Sharpe Gap to Optimal", f"{best.Sharpe - cur[2]:+.2f}", "room to improve the mix", YELLOW),
    ] + ([("Equal-Weight Sharpe", f"{eq[2]:.2f}", f"ret {pct(eq[0])} · σ {pct(eq[1], sign=False)}", MAGENTA)]
         if show_eq else []))
    c1, c2 = st.columns([2, 1])
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scattergl(x=cloud.Volatility, y=cloud.Return, mode="markers", name="Random portfolios",
                                   marker=dict(color=cloud.Sharpe, colorscale=[[0, "#3a0000"], [0.5, ORANGE], [1, "#FFF3B0"]],
                                               size=4, opacity=0.55, colorbar=dict(title="Sharpe", thickness=10)),
                                   hovertemplate="σ %{x:.1%}<br>ret %{y:.1%}<extra></extra>"))
        xs = np.linspace(0, cloud.Volatility.max() * 1.05, 50)
        # The cloud is WebGL (Scattergl), which browsers paint above normal SVG traces, so every
        # overlay below is also Scattergl: WebGL traces stack in order, keeping markers on top.
        fig.add_trace(go.Scattergl(x=xs, y=rf + best.Sharpe * xs, mode="lines", name="Capital market line",
                                 line=dict(color=GREEN, dash="dot", width=1)))
        for i, t in enumerate(tickers):
            vol_i = sr[t].std() * np.sqrt(252)
            ret_i = sr[t].mean() * 252
            fig.add_trace(go.Scattergl(x=[vol_i], y=[ret_i], mode="markers+text", text=[t], textposition="top center",
                                     marker=dict(color=SERIES[i], size=10, symbol="circle-open", line=dict(width=2)),
                                     name=t, showlegend=False))
        points = [("MAX SHARPE", best.Volatility, best.Return, GREEN, "star"),
                  ("MIN VARIANCE", minv.Volatility, minv.Return, CYAN, "diamond")]
        if show_eq:
            points.append(("EQUAL WEIGHT", eq[1], eq[0], MAGENTA, "square"))
        points.append(("YOUR PORTFOLIO", cur[1], cur[0], AMBER, "x"))
        for lbl, x, y, col, sym in points:
            # no text label (hard to read over the cloud); the legend names each marker
            fig.add_trace(go.Scattergl(x=[x], y=[y], mode="markers", name=lbl,
                                       marker=dict(color=col, size=17, symbol=sym, line=dict(color="#FFFFFF", width=1.5)),
                                       hovertemplate=f"<b>{lbl}</b><br>σ %{{x:.1%}}<br>ret %{{y:.1%}}<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", title_text="Annualized volatility", rangemode="tozero")
        fig.update_yaxes(tickformat=".0%", title_text="Annualized expected return (historical mean)")
        fig.update_layout(title="RISK / RETURN OPPORTUNITY SET", hovermode="closest", height=600,
                          legend=dict(orientation="h", yanchor="top", y=-0.17, x=0))
        show(fig)
    with c2:
        tbl = pd.DataFrame({"Yours": w, "Max Sharpe": best[tickers].values.astype(float),
                            "Min Var": minv[tickers].values.astype(float)}, index=tickers)
        if show_eq:
            tbl["Equal"] = eq_w
        tbl.index.name = "WEIGHTS"
        st.markdown(html_table(tbl, {c: (lambda x: pct(x, 1, sign=False)) for c in tbl.columns}), unsafe_allow_html=True)
        fig = go.Figure()
        for i, col in enumerate(tbl.columns):
            fig.add_trace(go.Bar(x=tbl.index, y=tbl[col], name=col, marker_color=[AMBER, GREEN, CYAN, MAGENTA][i]))
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(title="WEIGHT COMPARISON", barmode="group", height=320, hovermode="closest",
                          legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
        show(fig)
        st.markdown('<div class="note" style="font-size:12px">Each dot is a randomly weighted mix of the same five '
                    'stocks. The upper-left edge of the cloud is the <b>efficient frontier</b>: the highest return for '
                    'each level of risk. The green line from the risk-free rate touches the cloud at the '
                    '<b>maximum-Sharpe</b> portfolio. Historical means are noisy, so these weights describe the past '
                    'year, not a forecast.</div>', unsafe_allow_html=True)


# ==========================================================================
# MARKET MONITOR (MOV)
# ==========================================================================
def page_market(tape: pd.DataFrame):
    if tape.empty:
        st.warning("Market data unavailable right now. Press REFRESH.")
        return
    adv, dec = int((tape["Change %"] > 0).sum()), int((tape["Change %"] < 0).sum())
    top, bot = tape.loc[tape["Change %"].idxmax()], tape.loc[tape["Change %"].idxmin()]
    capw = (tape["Change %"] * tape["Market Cap"]).sum() / tape["Market Cap"].sum()
    panel("MOV", "TOP 100 US COMPANIES BY MARKET CAP · DAY MOVERS", "RANKED BY LIVE MARKET CAPITALIZATION")
    tiles([
        ("Advancers / Decliners", f"{adv} / {dec}", f"{adv / max(len(tape), 1):.0%} of top 100 up", GREEN if adv >= dec else RED),
        ("Cap-Weighted Change", pct(capw), "top-100 aggregate", tone(capw)),
        ("Equal-Weighted Change", pct(tape["Change %"].mean()), "simple average", tone(tape["Change %"].mean())),
        ("Top Gainer", top.Ticker, pct(top["Change %"]), GREEN),
        ("Top Loser", bot.Ticker, pct(bot["Change %"]), RED),
        ("Combined Market Cap", big_money(tape["Market Cap"].sum()), "100 companies", AMBER),
    ])
    t = tape.copy()
    t["Label"] = t.Ticker + "<br>" + t["Change %"].map(lambda x: f"{x:+.2%}")
    fig = go.Figure(go.Treemap(
        labels=list(t.Label) + sorted(t.Sector.unique()),
        parents=list(t.Sector) + [""] * t.Sector.nunique(),
        ids=list(t.Ticker) + sorted(t.Sector.unique()),
        values=list(t["Market Cap"]) + [t[t.Sector == s]["Market Cap"].sum() for s in sorted(t.Sector.unique())],
        branchvalues="total",
        marker=dict(colors=list(t["Change %"]) + [np.nan] * t.Sector.nunique(),
                    colorscale=[[0, "#B00020"], [0.5, "#161616"], [1, "#00A050"]], cmid=0, cmin=-0.03, cmax=0.03,
                    line=dict(color=BLACK, width=1.5)),
        customdata=list(zip(t.Name, t.Price, t["Market Cap"] / 1e9)) + [("", np.nan, np.nan)] * t.Sector.nunique(),
        hovertemplate="<b>%{id}</b> %{customdata[0]}<br>$%{customdata[1]:,.2f}<br>Mkt cap $%{customdata[2]:,.0f}B<extra></extra>",
        textfont=dict(family=FONT, size=13, color="#FFFFFF"), pathbar=dict(visible=False),
        tiling=dict(pad=1)))
    fig.update_layout(title="HEAT MAP (SIZE = MARKET CAP, COLOR = DAY CHANGE, ±3% SCALE)",
                      margin=dict(l=4, r=4, t=36, b=4), hovermode="closest")
    show(fig, 560)

    c1, c2, c3 = st.columns([1, 1, 1.2])
    view = t.set_index("Ticker")
    view.index.name = "TICKER"
    fm = {"Name": lambda x: html.escape(str(x))[:20], "Price": money, "Change %": pct}
    with c1:
        st.markdown("<div class='ph'><div><span class='t'>TOP 10 GAINERS</span></div></div>" +
                    html_table(view.nlargest(10, "Change %")[["Name", "Price", "Change %"]], fm, colored={"Change %"}),
                    unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='ph'><div><span class='t'>TOP 10 LOSERS</span></div></div>" +
                    html_table(view.nsmallest(10, "Change %")[["Name", "Price", "Change %"]], fm, colored={"Change %"}),
                    unsafe_allow_html=True)
    with c3:
        sec = t.groupby("Sector").apply(lambda g: (g["Change %"] * g["Market Cap"]).sum() / g["Market Cap"].sum(),
                                        include_groups=False).sort_values()
        fig = go.Figure(go.Bar(x=sec.values, y=sec.index, orientation="h", marker_color=[tone(v) for v in sec.values],
                               text=[pct(v) for v in sec.values], textposition="outside", cliponaxis=False))
        pad = max(abs(sec.values).max() * 1.45, 0.002)
        fig.update_xaxes(tickformat=".1%", range=[-pad, pad])
        fig.update_layout(title="SECTOR PERFORMANCE (CAP-WEIGHTED)", hovermode="closest", margin=dict(l=8, r=8, t=40, b=8))
        show(fig, 400)

    panel("MOST", "FULL TOP-100 MONITOR", "CLICK A COLUMN HEADER TO SORT")
    st.dataframe(tape[["Rank", "Ticker", "Name", "Sector", "Price", "Change", "Change %", "Market Cap"]],
                 hide_index=True, height=420, column_config={
                     "Price": st.column_config.NumberColumn(format="$%.2f"),
                     "Change": st.column_config.NumberColumn(format="%+.2f"),
                     "Change %": st.column_config.NumberColumn(format="percent"),
                     "Market Cap": st.column_config.NumberColumn(format="compact")})


# ==========================================================================
# HELP / METHODOLOGY
# ==========================================================================
def page_help():
    panel("HELP", "METHODOLOGY, FORMULAS & RUBRIC CROSSWALK", "FIN 330 · DATA ANALYTICS IN FINANCE")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Part 1 · Individual stock")
        st.markdown("**Data:** 6 months of daily prices from Yahoo Finance (`yfinance`). Indicators use the **actual "
                    "closing price** (adjusted for splits but not dividends), the same series charting sites use, so the "
                    "moving averages can be checked against any quote page.")
        st.latex(r"MA_{20,t}=\frac{1}{20}\sum_{i=0}^{19}P_{t-i}\qquad MA_{50,t}=\frac{1}{50}\sum_{i=0}^{49}P_{t-i}")
        st.markdown("**Trend:** Strong Uptrend if P > MA20 > MA50 · Strong Downtrend if P < MA20 < MA50 · otherwise Mixed.")
        st.latex(r"RS=\frac{\text{avg gain}_{14}}{\text{avg loss}_{14}}\qquad RSI=100-\frac{100}{1+RS}")
        st.markdown("**RSI:** Overbought > 70 · Oversold < 30 · otherwise Neutral. The official RSI uses the project's "
                    "simple 14-day averages. Most charting sites show **Wilder's** smoothed RSI instead (each new day "
                    "gets 1/14 weight), which can read several points differently; the app shows it beside the official "
                    "value for reference.")
        st.latex(r"\sigma_{20}^{ann}=\text{stdev}(r_{t-19..t})\times\sqrt{252}")
        st.markdown("**Volatility:** High > 40% · Medium > 25% · otherwise Low.")
        st.markdown("**Recommendation:** **Buy** = Strong Uptrend and RSI not Overbought · **Sell** = Strong Downtrend "
                    "and RSI not Oversold · **Hold** = otherwise (signals disagree or are stretched).")
    with c2:
        st.markdown("#### Part 2 · Portfolio")
        st.markdown("**Data:** 1 year of daily closes **adjusted for dividends and splits**, so every return is a "
                    "**total return** (price change plus dividends), the correct basis for comparing performance. "
                    "Price-only returns are slightly lower (for SPY, by roughly its dividend yield).")
        st.latex(r"r_{i,t}=\frac{P_{i,t}}{P_{i,t-1}}-1\qquad r_{p,t}=\sum_{i=1}^{5}w_i\,r_{i,t},\ \ \sum w_i=1")
        st.latex(r"R_{total}=\prod_t(1+r_t)-1\qquad \text{Relative}=R_p-R_b")
        st.latex(r"\sigma^{ann}=\text{stdev}(r_t)\sqrt{252}\qquad Sharpe=\frac{\bar r\cdot252-r_f}{\sigma^{ann}}")
        st.latex(r"\beta=\frac{Cov(r_p,r_b)}{Var(r_b)}\qquad \alpha=\bar r_p\cdot252-[r_f+\beta(\bar r_b\cdot252-r_f)]")
        st.markdown("**Two betas:** *Beta 5Y* uses 5 years of **monthly** returns, the convention behind the beta "
                    "published on Yahoo Finance and most quote sites. *Beta 1Y* uses the project's 1 year of **daily** "
                    "returns. The two can differ noticeably whenever a stock's relationship with the market shifts: if "
                    "a stock moved more independently of the market than usual over the past year, its 1-year beta "
                    "will be lower than its long-run value, and vice versa.")
        st.markdown("**Rebalancing:** the portfolio return is Σ wᵢ·rᵢ each day, i.e. weights are reset to their "
                    "targets daily (the course formula). Letting weights drift (buy-and-hold) gives a slightly "
                    "different total.")
        st.markdown("**Day change (ticker tape, market monitor, index strip):** last daily close vs the prior daily "
                    "close. For futures, bitcoin and the dollar index, which trade almost 24 hours, quote pages may "
                    "show the change since the evening session opened instead.")
        st.markdown("**Extras:** Sortino (downside σ), max drawdown, 1-day historical VaR 95%, tracking error, information "
                    "ratio, exact return attribution, risk contribution, diversification ratio, efficient frontier.")

    panel("RUB", "RUBRIC CROSSWALK — WHERE EACH REQUIREMENT LIVES")
    rub = pd.DataFrame([
        ["P1·1 Data collection (20)", "Stock Analysis → header & data expander", "6mo yfinance download, closing series, prep log, CSV"],
        ["P1·2 Moving averages & trend (30)", "Stock Analysis → tiles, chart, signal matrix", "20/50D MA plotted & classified with rule checks"],
        ["P1·3 RSI & momentum (25)", "Stock Analysis → RSI tile & lower panel", "14D RSI with 30/70 bands, classification"],
        ["P1·4 Volatility & recommendation (30)", "Stock Analysis → volatility tile & chart, recommendation box, analyst note", "20D ann. vol, risk class, justified Buy/Sell/Hold"],
        ["P1·5 Implementation & interpretation (20)", "Stock Analysis → analyst note", "Auto-written interpretation with triggers"],
        ["P2·1 Construction & data (25)", "Portfolio → construction panel", "5 editable tickers, weights = 100%, benchmark, 1Y data"],
        ["P2·2 Returns & performance (30)", "Portfolio → tiles, daily returns table, growth chart", "Daily & total returns for stocks/portfolio/bench, relative perf"],
        ["P2·3 Risk & risk-adjusted (30)", "Portfolio → risk table, rolling chart", "Annualized vol, Sharpe (+ Sortino, β, α, drawdown, VaR)"],
        ["P2·4 Benchmark comparison (25)", "Portfolio → verdict bar, interpretation", "Return vs risk vs benchmark with implications"],
        ["P2·5 Notebook & presentation (15)", "Colab notebook + this app", "Readable charts & tables, live demo"],
    ], columns=["Rubric criterion", "Where in the app", "What it shows"]).set_index("Rubric criterion")
    st.markdown(html_table(rub, {}), unsafe_allow_html=True)

    st.markdown('<div class="note" style="margin-top:10px"><b>Team:</b> Izzy Schutts · Trenton Cosley · Tommy Mercer '
                '&nbsp;|&nbsp; <b>Course:</b> FIN 330 Data Analytics in Finance &nbsp;|&nbsp; <b>Data:</b> Yahoo Finance via '
                'yfinance. <br><b>Disclaimer:</b> educational project; the Buy/Sell/Hold output is a '
                'rules-based classroom model, not investment advice.</div>', unsafe_allow_html=True)


# ==========================================================================
# APP
# ==========================================================================
def main():
    with st.spinner("Connecting to market data …"):
        try:
            tape = load_tape()
        except Exception:
            tape = pd.DataFrame(columns=["Rank", "Ticker", "Name", "Sector", "Price", "Change", "Change %", "Market Cap"])
        try:
            idx = load_indices()
        except Exception:
            idx = pd.DataFrame(columns=["Name", "Last", "Change %"])
    render_header(tape, idx)

    tabs = st.tabs(["📈  STOCK ANALYSIS", "💼  PORTFOLIO", "🎯  EFFICIENT FRONTIER",
                    "🌐  MARKET MONITOR", "📘  METHODOLOGY"])
    with tabs[0]:
        page_stock(tape)
    with tabs[1]:
        ctx = page_portfolio()
    with tabs[2]:
        page_frontier(ctx)
    with tabs[3]:
        page_market(tape)
    with tabs[4]:
        page_help()

    c1, c2 = st.columns([6, 1])
    with c2:
        if st.button("⟳ REFRESH DATA", width="stretch"):
            st.cache_data.clear()
            st.rerun()
    now = datetime.now(ZoneInfo("America/New_York"))
    with c1:
        st.markdown(f'<div class="status"><span>DATA: YAHOO FINANCE (yfinance) · '
                    f'PAGE BUILT {now:%d %b %Y %H:%M} ET</span><span>FIN 330 FINAL PROJECT · SCHUTTS · COSLEY · MERCER</span>'
                    f'</div>', unsafe_allow_html=True)


main()
