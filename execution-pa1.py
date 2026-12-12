from __future__ import annotations

import html
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ============================================================================
# 1. PAGE CONFIG & CONSTANTS
# ============================================================================
st.set_page_config(page_title="Market Analyzer Pro: Global Command", layout="wide")

OHLC_COLS = ["Open", "High", "Low", "Close"]
REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]

EXCHANGE_CONFIG: dict[str, dict[str, Any]] = {
    "NSE (India)": {
        "suffix": ".NS",
        "currency": "₹",
        "tz": "Asia/Kolkata",
        "close_hm": (15, 30),
    },
    "BSE (India)": {
        "suffix": ".BO",
        "currency": "₹",
        "tz": "Asia/Kolkata",
        "close_hm": (15, 30),
    },
    "US Markets": {
        "suffix": "",
        "currency": "$",
        "tz": "America/New_York",
        "close_hm": (16, 0),
    },
}

# Valid yfinance period strings respecting intraday history limits
PERIOD_MAP: dict[str, str] = {
    "1m": "5d",
    "5m": "5d",
    "15m": "1mo",
    "30m": "1mo",
    "1h": "3mo",
    "1d": "1y",
}

GLOBAL_SYMBOLS: dict[str, str] = {
    # India Mood
    "Nifty 50": "^NSEI",
    "India VIX": "^INDIAVIX",
    "USD-INR": "INR=X",
    "Sensex": "^BSESN",
    "Nifty Bank": "^NSEBANK",
    # Global & Commodities (native units, no FX conversion)
    "Brent Crude": "BZ=F",
    "NYMEX Crude": "CL=F",
    "Gold COMEX": "GC=F",
    "Silver COMEX": "SI=F",
    "Dollar Index": "DX-Y.NYB",
    # US Equity Indices
    "Dow Jones": "^DJI",
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
}

CYCLE_PROFILES: dict[str, dict[str, Any]] = {
    "Swing — 1H Chart (2–10 Days)": {
        "interval": "1h",
        "period": "3mo",
        "p_len": 6,
        "fast_len": 21,
        "trend_len": 100,
        "min_swing_pct": 2.8,
        "min_dip_pct": 1.6,
        "min_profit_pct": 1.6,
        "trail_mult": 1.6,
        "max_sl_pct": 4.8,
    },
    "Positional — Daily Chart (Weeks)": {
        "interval": "1d",
        "period": "1y",
        "p_len": 5,
        "fast_len": 20,
        "trend_len": 50,
        "min_swing_pct": 6.0,
        "min_dip_pct": 3.0,
        "min_profit_pct": 3.5,
        "trail_mult": 2.0,
        "max_sl_pct": 8.5,
    },
    "Fast — 15m Chart (1–3 Days)": {
        "interval": "15m",
        "period": "1mo",
        "p_len": 10,
        "fast_len": 34,
        "trend_len": 200,
        "min_swing_pct": 2.2,
        "min_dip_pct": 1.2,
        "min_profit_pct": 1.2,
        "trail_mult": 1.5,
        "max_sl_pct": 3.2,
    },
}

st.markdown(
    """
<style>
    .stMetric {
        background-color: #161b22;
        color: #e6edf3;
        border-radius: 10px;
        padding: 10px;
        border: 1px solid #30363d;
    }
    [data-testid="stMetricValue"] { font-size: 1.2rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.82rem !important; }
    .status-card {
        padding: 15px 18px;
        border-radius: 10px;
        margin: 12px 0 18px 0;
        border: 1px solid #30363d;
        background-color: #1c2128;
        color: #e6edf3;
    }
    .status-card h3 { margin: 0 0 6px 0; }
    .status-card p { margin: 4px 0; font-size: 15px; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# 2. FORMATTING & DATA NORMALISATION HELPERS
# ============================================================================
def fmt_price(value: float | None, currency: str, decimals: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{currency}{value:,.{decimals}f}"


def fmt_pnl(entry: float, exit_px: float, currency: str) -> str:
    pts = exit_px - entry
    pct = (pts / entry) * 100.0 if entry > 0.0 else 0.0
    sign = "+" if pts >= 0.0 else "-"
    return f"{sign}{currency}{abs(pts):,.2f} ({sign}{abs(pct):.1f}%)"


def resolve_ticker(search_query: str, exchange: str) -> tuple[str, str]:
    cfg = EXCHANGE_CONFIG[exchange]
    raw = search_query.upper().strip()
    currency = str(cfg["currency"])
    if not raw:
        return "", currency

    if raw.startswith("NSE:"):
        sym = raw[4:].strip()
        return (f"{sym}.NS" if sym and not sym.endswith(".NS") else sym), "₹"
    if raw.startswith("BSE:"):
        sym = raw[4:].strip()
        return (f"{sym}.BO" if sym and not sym.endswith(".BO") else sym), "₹"

    if raw.endswith((".NS", ".BO")):
        return raw, "₹"

    suffix = str(cfg["suffix"])
    if suffix and not raw.startswith("^") and "=" not in raw:
        return f"{raw}{suffix}", currency
    return raw, currency


def to_naive_datetime_ns(values: Any, tz_name: str | None = None, normalize_day: bool = False) -> pd.Series:
    dt_series = pd.to_datetime(pd.Series(values), errors="coerce")
    if dt_series.dtype == "object":
        dt_series = pd.to_datetime(pd.Series(values), errors="coerce", utc=True)
    if isinstance(dt_series.dtype, pd.DatetimeTZDtype):
        if tz_name is not None:
            dt_series = dt_series.dt.tz_convert(ZoneInfo(tz_name))
        dt_series = dt_series.dt.tz_localize(None)
    if normalize_day:
        dt_series = dt_series.dt.normalize()
    return dt_series.astype("datetime64[ns]")


def normalize_ohlcv(raw: pd.DataFrame | None, tz_name: str, is_daily: bool) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=REQUIRED_COLS)

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        ohlc_set = set(OHLC_COLS)
        chosen_level = 0
        for lvl in range(df.columns.nlevels):
            if ohlc_set.issubset(set(df.columns.get_level_values(lvl))):
                chosen_level = lvl
                break
        df.columns = df.columns.get_level_values(chosen_level)

    df = df.loc[:, ~df.columns.duplicated()].copy()
    if not set(OHLC_COLS).issubset(df.columns):
        return pd.DataFrame(columns=REQUIRED_COLS)

    if "Date" in df.columns:
        raw_dates: Any = df["Date"].to_list()
    elif "Datetime" in df.columns:
        raw_dates = df["Datetime"].to_list()
    else:
        raw_dates = df.index.to_list()

    df = df.reset_index(drop=True)
    df["Date"] = to_naive_datetime_ns(raw_dates, tz_name=tz_name, normalize_day=is_daily)

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    for col in OHLC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["Volume"] = (
        pd.to_numeric(df["Volume"], errors="coerce").astype("float64").fillna(0.0).clip(lower=0.0)
    )

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Date", *OHLC_COLS])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return df[REQUIRED_COLS].copy()


def extract_close_series(raw: pd.DataFrame | None, symbol: str, total_symbols: int) -> pd.Series:
    if raw is None or raw.empty:
        return pd.Series(dtype="float64")

    sub: pd.DataFrame | None = None
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if symbol in lvl0:
            candidate = raw[symbol]
            sub = candidate if isinstance(candidate, pd.DataFrame) else None
        elif symbol in lvl1:
            candidate = raw.xs(symbol, axis=1, level=1)
            sub = candidate if isinstance(candidate, pd.DataFrame) else None
    elif total_symbols == 1:
        sub = raw

    if sub is None or "Close" not in sub.columns:
        return pd.Series(dtype="float64")

    close_col = sub["Close"]
    if isinstance(close_col, pd.DataFrame):
        close_col = close_col.iloc[:, 0]

    values = pd.to_numeric(close_col, errors="coerce").astype("float64").to_numpy()
    dates = to_naive_datetime_ns(close_col.index.to_list(), tz_name=None, normalize_day=True)
    valid_mask = np.isfinite(values) & (values != 0.0) & dates.notna().to_numpy()
    if not np.any(valid_mask):
        return pd.Series(dtype="float64")

    series = pd.Series(values[valid_mask], index=pd.DatetimeIndex(dates.iloc[valid_mask]), dtype="float64")
    return series.groupby(level=0).last().sort_index()


def quote_from_series(series: pd.Series) -> dict[str, float | bool]:
    if len(series) >= 2:
        curr = float(series.iloc[-1])
        prev = float(series.iloc[-2])
        change = ((curr - prev) / abs(prev)) * 100.0 if prev != 0.0 else 0.0
        return {"price": curr, "change": change, "available": True, "single_point": False}
    if len(series) == 1:
        return {"price": float(series.iloc[-1]), "change": 0.0, "available": True, "single_point": True}
    return {"price": 0.0, "change": 0.0, "available": False, "single_point": False}


def apply_duty_adjustment(df: pd.DataFrame, duty_mult: float) -> pd.DataFrame:
    out = df.copy()
    if not out.empty and duty_mult != 1.0:
        out[OHLC_COLS] = out[OHLC_COLS] * duty_mult
    return out


def format_news_markdown(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    raw_content = item.get("content")
    source = raw_content if isinstance(raw_content, dict) else item

    title = source.get("title")
    if not isinstance(title, str) or not title.strip():
        return None

    link: str | None = None
    for key in ("clickThroughUrl", "clickthroughUrl", "canonicalUrl"):
        url_obj = source.get(key)
        if isinstance(url_obj, dict) and isinstance(url_obj.get("url"), str) and url_obj["url"].strip():
            link = url_obj["url"].strip()
            break
    if not link and isinstance(source.get("link"), str) and source["link"].strip():
        link = source["link"].strip()

    clean_title = (
        title.strip()
        .replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    if link:
        parsed = urlparse(link)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            safe_url = link.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
            return f"- [{clean_title}]({safe_url})"
    return f"- {clean_title}"


# ============================================================================
# 3. CACHED MARKET DATA FETCHERS
# ============================================================================
@st.cache_data(ttl=60, show_spinner=False)
def fetch_global_series() -> dict[str, pd.Series]:
    symbols = list(GLOBAL_SYMBOLS.values())
    try:
        raw = yf.download(
            tickers=symbols,
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            ignore_tz=True,
            threads=True,
            progress=False,
            timeout=15,
        )
    except Exception:
        return {name: pd.Series(dtype="float64") for name in GLOBAL_SYMBOLS}

    return {
        name: extract_close_series(raw, sym, len(symbols))
        for name, sym in GLOBAL_SYMBOLS.items()
    }


@st.cache_data(ttl=15, show_spinner=False)
def load_ohlcv_series(ticker: str, period: str, interval: str, tz_name: str) -> pd.DataFrame:
    if not ticker:
        return pd.DataFrame(columns=REQUIRED_COLS)
    is_daily = interval == "1d"
    try:
        raw = yf.download(
            tickers=ticker,
            period=period,
            interval=interval,
            auto_adjust=True,
            ignore_tz=is_daily,
            progress=False,
            timeout=15,
        )
    except Exception:
        return pd.DataFrame(columns=REQUIRED_COLS)
    return normalize_ohlcv(raw, tz_name=tz_name, is_daily=is_daily)


def load_stock_and_daily(
    ticker: str,
    period: str,
    interval: str,
    tz_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_ohlcv_series(ticker, period, interval, tz_name)
    if interval == "1d":
        return df, df.copy()
    daily_df = load_ohlcv_series(ticker, "6mo", "1d", tz_name)
    return df, daily_df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_ticker_news(ticker: str, limit: int = 5) -> list[str]:
    if not ticker:
        return []
    try:
        raw_items = yf.Ticker(ticker).news or []
    except Exception:
        return []
    links: list[str] = []
    for item in raw_items:
        formatted = format_news_markdown(item)
        if formatted:
            links.append(formatted)
        if len(links) >= limit:
            break
    return links


# ============================================================================
# 4. TECHNICAL INDICATOR & STRATEGY ENGINES (PURE, SIDE-EFFECT FREE)
# ============================================================================
def compute_vwap(df: pd.DataFrame, interval: str) -> tuple[pd.Series, str]:
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    if interval != "1d":
        date_key = df["Date"].dt.date
        cum_vp = (typical * df["Volume"]).groupby(date_key).cumsum()
        cum_vol = df["Volume"].groupby(date_key).cumsum().replace(0.0, np.nan)
        return cum_vp / cum_vol, "VWAP"

    if (df["Volume"] > 0.0).any():
        roll_vp = (typical * df["Volume"]).rolling(window=20, min_periods=1).sum()
        roll_vol = df["Volume"].rolling(window=20, min_periods=1).sum().replace(0.0, np.nan)
        return roll_vp / roll_vol, "20D VWAP"
    return df["Close"].rolling(window=20, min_periods=1).mean(), "20D SMA"


def compute_rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype="float64")
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_gain > 0.0) & (avg_loss == 0.0)
    normal = avg_loss > 0.0
    rsi.loc[both_zero] = 50.0
    rsi.loc[only_gain] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def enrich_intraday_frame(df: pd.DataFrame, interval: str) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    vwap_series, vwap_label = compute_vwap(out, interval)
    out["VWAP"] = vwap_series
    out["EMA9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["EMA21"] = out["Close"].ewm(span=21, adjust=False).mean()
    out["RSI"] = compute_rsi_wilder(out["Close"], period=14)
    out["Vol_Avg"] = out["Volume"].rolling(window=10, min_periods=1).mean()
    return out, vwap_label


def compute_daily_pivots(
    daily_df: pd.DataFrame,
    exchange: str,
) -> tuple[dict[str, float] | None, str]:
    if daily_df.empty:
        return None, ""

    cfg = EXCHANGE_CONFIG[exchange]
    now_local = datetime.now(ZoneInfo(str(cfg["tz"])))
    close_hm: tuple[int, int] = cfg["close_hm"]
    last_date = daily_df["Date"].iloc[-1].date()

    if last_date == now_local.date() and (now_local.hour, now_local.minute) < close_hm:
        if len(daily_df) < 2:
            return None, ""
        row = daily_df.iloc[-2]
        note = f"Session pivots from prior completed close ({row['Date'].strftime('%Y-%m-%d')})"
    else:
        row = daily_df.iloc[-1]
        prefix = "Next-session pivots" if last_date == now_local.date() else "Latest completed-session pivots"
        note = f"{prefix} ({row['Date'].strftime('%Y-%m-%d')})"

    high = float(row["High"])
    low = float(row["Low"])
    close = float(row["Close"])
    if high < low:
        return None, ""

    span = high - low
    pivot = (high + low + close) / 3.0
    r1 = (2.0 * pivot) - low
    s1 = (2.0 * pivot) - high
    r2 = pivot + span
    s2 = pivot - span
    r3 = r1 + span
    s3 = s1 - span
    r4 = r2 + span
    s4 = s2 - span
    r5 = r3 + span
    s5 = s3 - span

    return {
        "R5": r5,
        "R4": r4,
        "R3": r3,
        "R2": r2,
        "R1": r1,
        "Pivot": pivot,
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "S4": s4,
        "S5": s5,
    }, note


def find_next_target(
    price: float,
    levels: list[tuple[str, float]],
    bullish: bool,
) -> tuple[str, float] | None:
    for name, value in levels:
        if (bullish and value > price) or (not bullish and value < price):
            return name, value
    return None


def determine_strike_step(price: float) -> int:
    if price >= 1000.0:
        return 50
    if price >= 500.0:
        return 20
    if price >= 200.0:
        return 10
    if price >= 50.0:
        return 5
    return 1


def get_completed_daily_trend(daily_df: pd.DataFrame, exchange: str) -> str:
    if daily_df.empty:
        return "unavailable"
    cfg = EXCHANGE_CONFIG[exchange]
    now_local = datetime.now(ZoneInfo(str(cfg["tz"])))
    close_hm: tuple[int, int] = cfg["close_hm"]
    d_df = daily_df.sort_values("Date").copy()
    if d_df["Date"].iloc[-1].date() == now_local.date() and (now_local.hour, now_local.minute) < close_hm:
        d_df = d_df.iloc[:-1]
    if len(d_df) < 5:
        return "sideways" if not d_df.empty else "unavailable"

    ema50 = d_df["Close"].ewm(span=50, min_periods=50, adjust=False).mean()
    ema20 = d_df["Close"].ewm(span=20, min_periods=1, adjust=False).mean()
    ref = ema50.combine_first(ema20)
    last_close = float(d_df["Close"].iloc[-1])
    last_ref = float(ref.iloc[-1])
    prev_ref = float(ref.iloc[-4])
    if last_close >= last_ref and last_ref >= prev_ref:
        return "up"
    if last_close < last_ref and last_ref < prev_ref:
        return "down"
    return "sideways"


def align_prior_daily_trend(work: pd.DataFrame, daily_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(work)
    empty = np.full(n, np.nan, dtype="float64")
    if n == 0 or daily_df.empty:
        return empty, empty.copy()

    d_df = daily_df[["Date", "Close"]].copy()
    d_df["d_day"] = d_df["Date"].dt.normalize().astype("datetime64[ns]")
    d_df = d_df.sort_values("Date").drop_duplicates(subset=["d_day"], keep="last").reset_index(drop=True)
    ema50 = d_df["Close"].ewm(span=50, min_periods=50, adjust=False).mean()
    ema20 = d_df["Close"].ewm(span=20, min_periods=1, adjust=False).mean()
    d_df["d_close"] = d_df["Close"]
    d_df["d_ema"] = ema50.combine_first(ema20)

    left = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "bar_day": work["Date"].dt.normalize().astype("datetime64[ns]"),
        }
    )
    merged = pd.merge_asof(
        left,
        d_df[["d_day", "d_close", "d_ema"]],
        left_on="bar_day",
        right_on="d_day",
        direction="backward",
        allow_exact_matches=False,
    ).sort_values("row_id")
    return (
        merged["d_close"].to_numpy(dtype="float64"),
        merged["d_ema"].to_numpy(dtype="float64"),
    )


def run_swing_cycle(
    df: pd.DataFrame,
    daily_df: pd.DataFrame,
    profile_cfg: dict[str, Any],
    shallow_dip: float,
    deep_dip: float,
    only_up: bool,
    allow_early: bool,
    currency: str,
) -> dict[str, Any]:
    work = df.copy()
    n = len(work)
    p_len = int(profile_cfg["p_len"])
    fast_len = int(profile_cfg["fast_len"])
    trend_len = int(profile_cfg["trend_len"])
    min_swing_pct = float(profile_cfg["min_swing_pct"])
    min_dip_pct = float(profile_cfg["min_dip_pct"])
    min_profit_pct = float(profile_cfg["min_profit_pct"])
    trail_mult = float(profile_cfg["trail_mult"])
    max_sl_pct = float(profile_cfg["max_sl_pct"])

    eff_shallow = min(shallow_dip, deep_dip - 5.0)
    eff_deep = max(deep_dip, shallow_dip + 5.0)

    work["FastEMA"] = work["Close"].ewm(span=fast_len, adjust=False).mean()
    work["TrendEMA"] = work["Close"].ewm(span=trend_len, adjust=False).mean()
    work["ATR"] = compute_atr_wilder(work, period=14)
    work["RSI"] = compute_rsi_wilder(work["Close"], period=14)
    work["VolAvg"] = work["Volume"].rolling(window=20, min_periods=1).mean()

    d_closes, d_emas = align_prior_daily_trend(work, daily_df)

    opens = work["Open"].to_numpy(dtype="float64")
    highs = work["High"].to_numpy(dtype="float64")
    lows = work["Low"].to_numpy(dtype="float64")
    closes = work["Close"].to_numpy(dtype="float64")
    vols = work["Volume"].to_numpy(dtype="float64")
    atrs = work["ATR"].to_numpy(dtype="float64")
    fast_emas = work["FastEMA"].to_numpy(dtype="float64")
    trend_emas = work["TrendEMA"].to_numpy(dtype="float64")
    rsis = work["RSI"].to_numpy(dtype="float64")
    vol_avgs = work["VolAvg"].to_numpy(dtype="float64")
    dates = work["Date"].to_list()

    # Non-repainting confirmed pivots (available strictly p_len bars after the pivot candle)
    ph = np.full(n, np.nan, dtype="float64")
    pl = np.full(n, np.nan, dtype="float64")
    for i in range(2 * p_len, n):
        center = i - p_len
        if np.all(highs[center] > highs[center - p_len : center]) and np.all(
            highs[center] >= highs[center + 1 : i + 1]
        ):
            ph[i] = highs[center]
        if np.all(lows[center] < lows[center - p_len : center]) and np.all(
            lows[center] <= lows[center + 1 : i + 1]
        ):
            pl[i] = lows[center]

    prev_step_low: float | None = None
    step_low: float | None = None
    step_low_bar: int | None = None
    anchor_low: float | None = None
    anchor_low_bar: int | None = None
    cycle_high: float | None = None
    cycle_high_bar: int | None = None
    staircase_broken = False

    hold_state = 0  # 0 = Cash, 1 = Full position, 2 = 50% runner
    buy_px: float | None = None
    stop_px: float | None = None
    peak_ref: float | None = None
    next_ext: float | None = None
    highest_since_buy: float | None = None
    last_exit_px: float | None = None
    last_exit_bar: int | None = None
    last_bar_signal = ""

    stop_risk = np.full(n, np.nan, dtype="float64")
    stop_lock = np.full(n, np.nan, dtype="float64")
    book_line = np.full(n, np.nan, dtype="float64")
    ext_line = np.full(n, np.nan, dtype="float64")
    markers: list[dict[str, Any]] = []

    warmup = p_len * 2 + 25
    for i in range(n):
        c_open = float(opens[i])
        c_high = float(highs[i])
        c_low = float(lows[i])
        c_close = float(closes[i])
        atr_i = float(atrs[i])
        fast_i = float(fast_emas[i])
        trend_i = float(trend_emas[i])
        rsi_i = float(rsis[i])
        rsi_prev = float(rsis[i - 1]) if i > 0 else np.nan
        atr_ok = np.isfinite(atr_i) and atr_i > 0.0

        if np.isfinite(pl[i]):
            pl_bar = i - p_len
            if step_low is not None:
                prev_step_low = step_low
            step_low = float(pl[i])
            step_low_bar = pl_bar
            if anchor_low is None:
                anchor_low = step_low
                anchor_low_bar = pl_bar
                cycle_high = c_high
                cycle_high_bar = i

        if np.isfinite(ph[i]):
            ph_bar = i - p_len
            is_stale = cycle_high_bar is not None and (i - cycle_high_bar) > 120
            if (
                (staircase_broken or is_stale)
                and step_low is not None
                and step_low_bar is not None
                and ph_bar > step_low_bar
                and float(ph[i]) > step_low
            ):
                anchor_low = step_low
                anchor_low_bar = step_low_bar
                cycle_high = float(ph[i])
                cycle_high_bar = ph_bar
                staircase_broken = False

        if anchor_low is not None:
            if cycle_high is None or c_high > cycle_high:
                cycle_high = c_high
                cycle_high_bar = i
                base_bar = anchor_low_bar if anchor_low_bar is not None else -1
                if (
                    step_low is not None
                    and step_low_bar is not None
                    and step_low_bar > base_bar
                    and step_low < cycle_high
                    and cycle_high > 0.0
                ):
                    new_wave_pct = ((cycle_high - step_low) / cycle_high) * 100.0
                    if new_wave_pct >= min_swing_pct * 0.7:
                        anchor_low = step_low
                        anchor_low_bar = step_low_bar
                staircase_broken = False
            elif atr_ok and c_close < anchor_low - atr_i * 0.5:
                staircase_broken = True

        wave_valid = (
            anchor_low is not None
            and cycle_high is not None
            and atr_ok
            and cycle_high > anchor_low
            and cycle_high > 0.0
        )
        data_ready = (
            i > warmup
            and wave_valid
            and np.isfinite(trend_i)
            and np.isfinite(rsi_i)
            and np.isfinite(rsi_prev)
            and c_close > 0.0
        )

        if data_ready and anchor_low is not None and cycle_high is not None:
            wave_range = cycle_high - anchor_low
            wave_pct = (wave_range / cycle_high) * 100.0
            dip_top = cycle_high - wave_range * (eff_shallow / 100.0)
            dip_bot = cycle_high - wave_range * (eff_deep / 100.0)
            proj_new_hi = cycle_high + wave_range * 0.382
            c_range = c_high - c_low
            close_pos = (c_close - c_low) / c_range if c_range > 0.0 else 0.5

            if (
                hold_state == 1
                and buy_px is not None
                and stop_px is not None
                and peak_ref is not None
                and next_ext is not None
                and highest_since_buy is not None
            ):
                highest_since_buy = max(highest_since_buy, c_high)
                gain_pct = ((c_close - buy_px) / buy_px) * 100.0 if buy_px > 0.0 else 0.0
                if c_high >= (peak_ref - atr_i * 0.40) and gain_pct >= min_profit_pct:
                    hold_state = 2
                    be_plus = buy_px * 1.003
                    tr_now = highest_since_buy - atr_i * trail_mult
                    stop_px = max(stop_px, be_plus, tr_now)
                    if i == n - 1:
                        last_bar_signal = "BOOK_HALF"
                    markers.append(
                        {
                            "bar_idx": i,
                            "date": dates[i],
                            "price": c_high + atr_i * 0.35,
                            "text": "BOOK 50%",
                            "symbol": "triangle-down",
                            "color": "#FF9100",
                            "textpos": "top center",
                            "hover": (
                                f"<b>BOOK 50% PROFIT</b><br>"
                                f"Near peak ceiling: {fmt_price(peak_ref, currency)}<br>"
                                f"Entry: {fmt_price(buy_px, currency)} → Close: {fmt_price(c_close, currency)}<br>"
                                f"Gain: {fmt_pnl(buy_px, c_close, currency)}<br>"
                                f"Raised trail floor: {fmt_price(stop_px, currency)}"
                            ),
                        }
                    )
                elif c_close < stop_px:
                    last_exit_px = c_close
                    last_exit_bar = i
                    if i == n - 1:
                        last_bar_signal = "EXIT_SL"
                    markers.append(
                        {
                            "bar_idx": i,
                            "date": dates[i],
                            "price": c_high + atr_i * 0.35,
                            "text": "EXIT SL",
                            "symbol": "x",
                            "color": "#B71C1C",
                            "textpos": "top center",
                            "hover": (
                                f"<b>SAFETY EXIT (SL)</b><br>"
                                f"Closed below stop floor: {fmt_price(stop_px, currency)}<br>"
                                f"Entry: {fmt_price(buy_px, currency)} → Exit: {fmt_price(c_close, currency)}<br>"
                                f"Result: {fmt_pnl(buy_px, c_close, currency)}"
                            ),
                        }
                    )
                    hold_state = 0
                    buy_px = stop_px = peak_ref = next_ext = highest_since_buy = None

            elif (
                hold_state == 2
                and buy_px is not None
                and stop_px is not None
                and peak_ref is not None
                and next_ext is not None
                and highest_since_buy is not None
            ):
                highest_since_buy = max(highest_since_buy, c_high)
                tr_atr = highest_since_buy - atr_i * trail_mult
                tr_ema = fast_i - atr_i * 0.45
                stop_px = max(stop_px, tr_atr, tr_ema)

                hit_ext_stall = c_high >= next_ext and (c_close < c_open or rsi_i >= 72.0)
                hit_peak_stall = (
                    (peak_ref - atr_i * 0.35) <= highest_since_buy <= (peak_ref + atr_i * 0.45)
                    and c_close < c_open
                    and close_pos <= 0.38
                    and rsi_i < rsi_prev
                    and c_close > buy_px * 1.010
                )
                hit_trail = c_close < stop_px

                if hit_ext_stall or hit_peak_stall or hit_trail:
                    reason = (
                        f"Reached new-high target ({fmt_price(next_ext, currency)}) with stretched momentum."
                        if hit_ext_stall
                        else (
                            f"Stalled near prior peak ({fmt_price(peak_ref, currency)}) on weak close."
                            if hit_peak_stall
                            else f"Closed below trailing profit floor ({fmt_price(stop_px, currency)})."
                        )
                    )
                    in_profit = c_close > buy_px * 1.005
                    last_exit_px = c_close
                    last_exit_bar = i
                    if i == n - 1:
                        last_bar_signal = "SELL_HIGH"
                    markers.append(
                        {
                            "bar_idx": i,
                            "date": dates[i],
                            "price": c_high + atr_i * 0.35,
                            "text": "SELL HIGH" if in_profit else "EXIT BE",
                            "symbol": "triangle-down",
                            "color": "#D50000" if in_profit else "#FFD54F",
                            "textpos": "top center",
                            "hover": (
                                f"<b>SELL REMAINING 50%</b><br>"
                                f"{reason}<br>"
                                f"Entry: {fmt_price(buy_px, currency)} → Exit: {fmt_price(c_close, currency)}<br>"
                                f"Runner result: {fmt_pnl(buy_px, c_close, currency)}"
                            ),
                        }
                    )
                    hold_state = 0
                    buy_px = stop_px = peak_ref = next_ext = highest_since_buy = None

            cooldown_ok = last_exit_bar is None or (i - last_exit_bar) >= 3
            dip_from_peak = ((cycle_high - c_close) / cycle_high) * 100.0
            room_to_peak = ((cycle_high - c_close) / c_close) * 100.0
            daily_up_or_flat = (
                not np.isfinite(d_closes[i])
                or not np.isfinite(d_emas[i])
                or float(d_closes[i]) >= float(d_emas[i]) * 0.985
            )
            trend_ok = (not only_up) or (c_close >= trend_i * 0.985 and daily_up_or_flat)
            in_green_box = c_low <= (dip_top + atr_i * 0.25) and c_close >= min(dip_bot, anchor_low)
            early_ema_hit = allow_early and fast_i > trend_i and c_low <= (fast_i + atr_i * 0.20) and c_close > fast_i
            bounce_green = (
                c_close > c_open
                and close_pos >= 0.55
                and c_range >= atr_i * 0.40
                and rsi_i > rsi_prev
                and rsi_i < 64.0
            )

            if (
                hold_state == 0
                and cooldown_ok
                and not staircase_broken
                and wave_pct >= min_swing_pct
                and dip_from_peak >= min_dip_pct
                and room_to_peak >= min_profit_pct
                and trend_ok
                and c_close > anchor_low
                and (in_green_box or early_ema_hit)
                and bounce_green
            ):
                recent_low5 = float(np.min(lows[max(0, i - 4) : i + 1]))
                raw_stop = min(recent_low5 - atr_i * 0.45, c_close - atr_i * 1.2)
                max_stop = c_close * (1.0 - max_sl_pct / 100.0)
                final_sl = max(raw_stop, max_stop)
                risk_pct = ((c_close - final_sl) / c_close) * 100.0

                hold_state = 1
                buy_px = c_close
                stop_px = final_sl
                peak_ref = cycle_high
                next_ext = proj_new_hi
                highest_since_buy = c_high
                if i == n - 1:
                    last_bar_signal = "BUY_DIP"

                where_txt = (
                    f"Inside Buy Dip Zone ({fmt_price(dip_bot, currency)} – {fmt_price(dip_top, currency)})"
                    if in_green_box
                    else "Early bounce off rising blue guide line"
                )
                vol_txt = (
                    f"{vols[i] / vol_avgs[i]:.1f}x avg volume"
                    if np.isfinite(vol_avgs[i]) and vol_avgs[i] > 0.0
                    else "strong green close"
                )
                reentry_txt = (
                    f"<br>vs last exit ({fmt_price(last_exit_px, currency)}): {fmt_pnl(last_exit_px, c_close, currency)}"
                    if last_exit_px is not None
                    else ""
                )
                markers.append(
                    {
                        "bar_idx": i,
                        "date": dates[i],
                        "price": c_low - atr_i * 0.35,
                        "text": "BUY DIP",
                        "symbol": "triangle-up",
                        "color": "#00C853",
                        "textpos": "bottom center",
                        "hover": (
                            f"<b>BUY DIP CONFIRMED</b><br>"
                            f"{where_txt}<br>"
                            f"Dip: {dip_from_peak:.1f}% off {fmt_price(cycle_high, currency)} ({vol_txt}){reentry_txt}<br>"
                            f"Entry: {fmt_price(buy_px, currency)} | Stop: {fmt_price(stop_px, currency)} (-{risk_pct:.1f}%)<br>"
                            f"Book 50% near: {fmt_price(peak_ref - atr_i * 0.25, currency)} (+{room_to_peak:.1f}%)<br>"
                            f"Runner target: {fmt_price(next_ext, currency)}"
                        ),
                    }
                )

        if hold_state != 0 and stop_px is not None and buy_px is not None:
            if hold_state == 2 and stop_px >= buy_px:
                stop_lock[i] = stop_px
            else:
                stop_risk[i] = stop_px
            if hold_state == 1 and peak_ref is not None:
                book_line[i] = peak_ref
            elif hold_state == 2 and next_ext is not None:
                ext_line[i] = next_ext

    work["StopRisk"] = stop_risk
    work["StopLock"] = stop_lock
    work["BookLine"] = book_line
    work["ExtLine"] = ext_line

    last_atr = float(atrs[-1]) if n > 0 else np.nan
    final_wave_valid = (
        n > 0
        and anchor_low is not None
        and cycle_high is not None
        and np.isfinite(last_atr)
        and last_atr > 0.0
        and cycle_high > anchor_low
    )

    state: dict[str, Any] = {
        "work": work,
        "markers": markers,
        "wave_valid": final_wave_valid,
        "eff_shallow": eff_shallow,
        "eff_deep": eff_deep,
        "clamped_dips": (eff_shallow != shallow_dip) or (eff_deep != deep_dip),
        "anchor_low": anchor_low,
        "anchor_low_bar": anchor_low_bar,
        "cycle_high": cycle_high,
        "staircase_broken": staircase_broken,
        "making_hl": step_low is not None and prev_step_low is not None and step_low > prev_step_low,
        "hold_state": hold_state,
        "buy_px": buy_px,
        "stop_px": stop_px,
        "next_ext": next_ext,
        "last_exit_px": last_exit_px,
        "last_bar_signal": last_bar_signal,
        "min_profit_pct": min_profit_pct,
        "last_atr": last_atr,
    }
    if final_wave_valid and anchor_low is not None and cycle_high is not None:
        w_range = cycle_high - anchor_low
        dip_top = cycle_high - w_range * (eff_shallow / 100.0)
        dip_bot = cycle_high - w_range * (eff_deep / 100.0)
        sell_bot = max(cycle_high - last_atr * 0.40, dip_top)
        sell_top = max(cycle_high + last_atr * 0.15, sell_bot)
        state.update(
            {
                "dip_top": dip_top,
                "dip_mid": cycle_high - w_range * 0.50,
                "dip_bot": dip_bot,
                "sell_bot": sell_bot,
                "sell_top": sell_top,
            }
        )
    return state


# ============================================================================
# 5. UI RENDERERS
# ============================================================================
def render_metric(
    col: Any,
    label: str,
    quote: dict[str, float | bool],
    prefix: str = "",
    decimals: int = 2,
    delta_color: str = "normal",
) -> None:
    if not quote["available"]:
        col.metric(label, "N/A", "Unavailable", delta_color="off")
        return
    val_str = f"{prefix}{float(quote['price']):,.{decimals}f}"
    if quote["single_point"]:
        col.metric(label, val_str, "1 session only", delta_color="off")
        return
    col.metric(label, val_str, f"{float(quote['change']):+.2f}%", delta_color=delta_color)


def has_valid_delta(quote: dict[str, float | bool]) -> bool:
    return bool(quote["available"]) and not bool(quote["single_point"])


def render_mood_banner(quotes: dict[str, dict[str, float | bool]]) -> None:
    vix = quotes["India VIX"]
    if not vix["available"]:
        st.info("Market mood unavailable (India VIX feed could not be fetched).")
        return

    vix_val = float(vix["price"])
    flags: list[str] = []
    if has_valid_delta(quotes["Nifty 50"]) and float(quotes["Nifty 50"]["change"]) <= -1.0:
        flags.append("Nifty weak")
    if has_valid_delta(quotes["Dollar Index"]) and float(quotes["Dollar Index"]["change"]) >= 0.7:
        flags.append("DXY surging")
    if any(
        has_valid_delta(quotes[k]) and abs(float(quotes[k]["change"])) >= thresh
        for k, thresh in (
            ("Brent Crude", 3.0),
            ("NYMEX Crude", 3.0),
            ("Gold COMEX", 2.0),
            ("Silver COMEX", 2.0),
        )
    ):
        flags.append("sharp commodity move (expect choppy MCX open)")

    suffix = f" — {', '.join(flags)}." if flags else "."
    if vix_val >= 20.0:
        st.error(f"**Market Mood: STORMY** (India VIX {vix_val:.2f} ≥ 20){suffix}")
    elif vix_val >= 15.0:
        st.warning(f"**Market Mood: BUMPY** (India VIX {vix_val:.2f}, range 15–20){suffix}")
    else:
        st.success(f"**Market Mood: CALM** (India VIX {vix_val:.2f} < 15){suffix}")


def render_global_pulse_tab() -> None:
    series_map = fetch_global_series()
    quotes = {name: quote_from_series(s) for name, s in series_map.items()}

    render_mood_banner(quotes)

    st.subheader("🇮🇳 India Mood")
    r1 = st.columns(5)
    render_metric(r1[0], "Nifty 50 (^NSEI)", quotes["Nifty 50"], decimals=0)
    render_metric(r1[1], "India VIX (^INDIAVIX)", quotes["India VIX"], decimals=2, delta_color="inverse")
    render_metric(r1[2], "USD-INR (INR=X)", quotes["USD-INR"], prefix="₹", decimals=2, delta_color="inverse")
    render_metric(r1[3], "Sensex (^BSESN)", quotes["Sensex"], decimals=0)
    render_metric(r1[4], "Nifty Bank (^NSEBANK)", quotes["Nifty Bank"], decimals=0)

    st.subheader("🌍 Global & Commodities (Native USD)")
    r2 = st.columns(5)
    render_metric(r2[0], "Brent Crude (BZ=F)", quotes["Brent Crude"], prefix="$", decimals=2, delta_color="inverse")
    render_metric(r2[1], "NYMEX Crude (CL=F)", quotes["NYMEX Crude"], prefix="$", decimals=2, delta_color="inverse")
    render_metric(r2[2], "Gold COMEX (GC=F)", quotes["Gold COMEX"], prefix="$", decimals=1)
    render_metric(r2[3], "Silver COMEX (SI=F)", quotes["Silver COMEX"], prefix="$", decimals=2)
    render_metric(r2[4], "Dollar Index (DXY)", quotes["Dollar Index"], decimals=2, delta_color="inverse")
    st.caption(
        "All commodities are displayed in raw native USD without USD-to-INR conversion or duty adjustments. "
        "Yahoo Finance does not serve TradingView tickers (`NIFTY1!`, `GOLD1!.NS`, `SILVER1!.NS`)."
    )

    st.subheader("🇺🇸 US Equity Indices")
    r3 = st.columns(3)
    render_metric(r3[0], "Dow Jones (^DJI)", quotes["Dow Jones"], decimals=0)
    render_metric(r3[1], "S&P 500 (^GSPC)", quotes["S&P 500"], decimals=0)
    render_metric(r3[2], "Nasdaq (^IXIC)", quotes["Nasdaq"], decimals=0)


def build_candlestick_chart(
    df: pd.DataFrame,
    vwap_label: str,
    height: int = 550,
    r1: float | None = None,
    s1: float | None = None,
) -> go.Figure:
    chart_df = df.tail(150)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=chart_df["Date"],
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name="Price",
        )
    )
    if chart_df["VWAP"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df["VWAP"],
                line={"color": "#AB47BC", "width": 2},
                name=vwap_label,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=chart_df["Date"],
            y=chart_df["EMA9"],
            line={"color": "#00E5FF", "width": 1.3},
            name="9 EMA",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["Date"],
            y=chart_df["EMA21"],
            line={"color": "#FF9100", "width": 1.3},
            name="21 EMA",
        )
    )
    if r1 is not None and np.isfinite(r1):
        fig.add_hline(y=r1, line_dash="dot", line_color="rgba(255, 82, 82, 0.7)", annotation_text="R1")
    if s1 is not None and np.isfinite(s1):
        fig.add_hline(y=s1, line_dash="dot", line_color="rgba(0, 230, 118, 0.7)", annotation_text="S1")

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=height,
        template="plotly_dark",
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def render_decisive_analyzer_tab(
    ticker: str,
    df: pd.DataFrame,
    vwap_label: str,
    pivots: dict[str, float] | None,
    pivot_note: str,
    currency: str,
    interval: str,
) -> None:
    if len(df) < 2:
        st.error("Not enough candle data for Volume Spread Analysis. Try a wider timeframe or check the ticker.")
        return

    cur = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    ema9 = float(df["EMA9"].iloc[-1])
    ema21 = float(df["EMA21"].iloc[-1])
    cur_vwap = float(df["VWAP"].iloc[-1]) if pd.notna(df["VWAP"].iloc[-1]) else None
    rsi_val = float(df["RSI"].iloc[-1]) if pd.notna(df["RSI"].iloc[-1]) else None
    last_vol = float(df["Volume"].iloc[-1])
    avg_vol = float(df["Vol_Avg"].iloc[-1])
    has_vol = np.isfinite(avg_vol) and avg_vol > 0.0
    vol_ratio = (last_vol / avg_vol) if has_vol else None
    price_change = cur - prev_close

    if not has_vol:
        v_title, v_action, v_color = "VOLUME N/A", "No volume feed available", "#9E9E9E"
        v_meaning = "Yahoo Finance returned zero volume for this symbol (common on spot indices)."
    elif price_change > 0.0 and last_vol >= avg_vol:
        v_title, v_action, v_color = "ACCUMULATION", "Price UP + Above-Average Volume", "#00E676"
        v_meaning = "Buyers stepped in with strong participation. Higher-conviction upward bar."
    elif price_change > 0.0:
        v_title, v_action, v_color = "WEAK RALLY (Bull Trap Risk)", "Price UP + Low Volume", "#FFD54F"
        v_meaning = "Price rose on lighter participation. Wait for stronger volume before chasing."
    elif price_change < 0.0 and last_vol >= avg_vol:
        v_title, v_action, v_color = "DISTRIBUTION", "Price DOWN + Above-Average Volume", "#FF5252"
        v_meaning = "Heavy selling pressure on the latest candle. Caution against early dip buying."
    elif price_change < 0.0:
        v_title, v_action, v_color = "WEAK SELL-OFF (Shake-out)", "Price DOWN + Low Volume", "#FF9100"
        v_meaning = "Pullback on lighter volume; could be routine cooling off if support holds."
    else:
        v_title, v_action, v_color = "NEUTRAL", "Unchanged Close", "#B0BEC5"
        v_meaning = "No directional change on the latest candle."

    ema_bull = ema9 > ema21
    if rsi_val is None:
        confluence = "Insufficient candles to calculate RSI (14) yet."
    elif ema_bull and v_title == "ACCUMULATION" and rsi_val < 65.0:
        confluence = "**Bullish Confluence:** Fast EMA, volume expansion, and non-overbought RSI are aligned upward."
    elif (not ema_bull) and v_title == "DISTRIBUTION" and rsi_val > 35.0:
        confluence = "**Bearish Pressure:** Fast EMA is below 21 EMA alongside heavy-volume selling."
    elif rsi_val > 70.0 and v_title.startswith("WEAK RALLY"):
        confluence = "**Exhaustion Warning:** RSI is overbought (> 70) while volume is fading."
    elif ema_bull and v_title.startswith("WEAK SELL-OFF"):
        confluence = "**Constructive Pullback:** Primary fast trend remains UP during a low-volume dip; watch support."
    else:
        confluence = "**Mixed Signals:** Trend, momentum, and volume are not fully aligned. Patience is safer."

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Price", fmt_price(cur, currency))
    m2.metric(vwap_label, fmt_price(cur_vwap, currency))
    m3.metric("9 EMA", fmt_price(ema9, currency))
    m4.metric("21 EMA", fmt_price(ema21, currency))
    m5.metric("RSI (14)", f"{rsi_val:.2f}" if rsi_val is not None else "N/A")
    m6.metric("Vol Ratio", f"{vol_ratio:.2f}x" if vol_ratio is not None else "N/A")

    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {v_color};">'
        f'<h3 style="color: {v_color};">🔍 Phase: {html.escape(v_title)}</h3>'
        f"<p><b>Technicals:</b> {html.escape(v_action)}</p>"
        f"<p><b>Meaning:</b> {html.escape(v_meaning)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.info(f"🧠 **Confluence Read:** {confluence}")
    st.divider()

    left, right = st.columns([1.6, 1.0])
    with left:
        st.subheader("📖 Reference Plan")
        if cur_vwap is None:
            bias_bull = ema_bull
            basis_label = "9/21 EMA (VWAP unavailable)"
        else:
            bias_bull = cur > cur_vwap
            basis_label = vwap_label

        if pivots is None:
            st.warning("Need at least one completed daily session to compute pivot targets.")
        elif bias_bull:
            res_ladder = [(k, pivots[k]) for k in ("R1", "R2", "R3", "R4", "R5")]
            nxt = find_next_target(cur, res_ladder, bullish=True)
            tgt_text = f"**{nxt[0]} ({fmt_price(nxt[1], currency)})**" if nxt else "**Above R5 (trail stop)**"
            st.success(f"**Bias: UP** (price above {basis_label}). Look for pullbacks near **9 EMA ({fmt_price(ema9, currency)})**.")
            st.write(f"1. **Key Support / Stop Reference:** **{fmt_price(pivots['S1'], currency)}** (S1).")
            st.write(f"2. **Next Resistance Target:** {tgt_text}.")
        else:
            sup_ladder = [(k, pivots[k]) for k in ("S1", "S2", "S3", "S4", "S5")]
            nxt = find_next_target(cur, sup_ladder, bullish=False)
            tgt_text = f"**{nxt[0]} ({fmt_price(nxt[1], currency)})**" if nxt else "**Below S5 (trail stop)**"
            st.error(f"**Bias: DOWN** (price at/below {basis_label}). Watch bounces near **9 EMA ({fmt_price(ema9, currency)})**.")
            st.write(f"1. **Key Resistance / Stop Reference:** **{fmt_price(pivots['R1'], currency)}** (R1).")
            st.write(f"2. **Next Support Target:** {tgt_text}.")

        st.divider()
        st.subheader("🎲 Options Strike Reference")
        step = determine_strike_step(cur)
        atm = int(step * round(cur / step))
        if cur >= 2.0 and atm > 0:
            if bias_bull:
                st.info(f"**Bull Call Spread ref (illustrative):** Buy {atm} CE / Sell {atm + step} CE")
            elif atm > step:
                st.info(f"**Bear Put Spread ref (illustrative):** Buy {atm} PE / Sell {atm - step} PE")
            else:
                st.info(f"**ATM Put ref (illustrative):** {atm} PE")
            st.caption("Verify whether the ticker trades in F&O and confirm exact exchange strike intervals on your broker.")
        else:
            st.caption("Options strike reference unavailable for this price level.")

        st.divider()
        st.subheader("📰 Latest News")
        news_lines = fetch_ticker_news(ticker, limit=5)
        if news_lines:
            st.markdown("\n".join(news_lines))
        else:
            st.caption("No recent Yahoo Finance news items available for this ticker.")

    with right:
        st.subheader("🎯 Floor Pivot Levels")
        if pivots is not None:
            st.caption(pivot_note)
            for key in ("R5", "R4", "R3", "R2", "R1", "Pivot", "S1", "S2", "S3", "S4", "S5"):
                clr = "#FF5252" if key.startswith("R") else ("#00E676" if key.startswith("S") else "#E6EDF3")
                st.markdown(
                    f"<p style='color:{clr}; font-size:17px; margin:4px 0;'>"
                    f"<b>{key}:</b> {html.escape(fmt_price(pivots[key], currency))}</p>",
                    unsafe_allow_html=True,
                )

    st.divider()
    st.subheader(f"Chart Verification ({interval})")
    fig = build_candlestick_chart(df, vwap_label=vwap_label, height=550)
    st.plotly_chart(fig, width="stretch", key="decisive_analyzer_chart")


def render_dynamic_trend_tab(
    df: pd.DataFrame,
    vwap_label: str,
    pivots: dict[str, float] | None,
    pivot_note: str,
    currency: str,
    interval: str,
) -> None:
    if df.empty:
        st.error("Data fetch failed. Check the ticker symbol and selected exchange.")
        return

    cur_price = float(df["Close"].iloc[-1])
    cur_vwap = float(df["VWAP"].iloc[-1]) if pd.notna(df["VWAP"].iloc[-1]) else None
    ema_9 = float(df["EMA9"].iloc[-1])
    ema_21 = float(df["EMA21"].iloc[-1])

    if cur_vwap is None:
        if ema_9 > ema_21:
            trend, trend_color = "BULLISH (EMA ONLY) 🟢", "#00E676"
            logic = f"Volume/VWAP is unavailable; fast 9 EMA is above 21 EMA on the {interval} chart."
            entry_zone = f"Watch pullbacks toward 9 EMA ({fmt_price(ema_9, currency)})."
        elif ema_9 < ema_21:
            trend, trend_color = "BEARISH (EMA ONLY) 🔴", "#FF5252"
            logic = f"Volume/VWAP is unavailable; fast 9 EMA is below 21 EMA on the {interval} chart."
            entry_zone = f"Watch rejections near 9 EMA ({fmt_price(ema_9, currency)})."
        else:
            trend, trend_color = "SIDEWAYS (CHOPPY) 🟡", "#FFD54F"
            logic = "9 EMA and 21 EMA are flat/equal. Wait for directional separation."
            entry_zone = "No Trade Zone"
    elif ema_9 > ema_21 and cur_price > cur_vwap:
        trend, trend_color = "BULLISH UPTREND 🟢", "#00E676"
        logic = f"Price is above {vwap_label}, and 9 EMA is above 21 EMA. Buyers control the {interval} timeframe."
        entry_zone = f"Watch pullbacks toward 9 EMA ({fmt_price(ema_9, currency)}) or {vwap_label} ({fmt_price(cur_vwap, currency)})."
    elif ema_9 < ema_21 and cur_price < cur_vwap:
        trend, trend_color = "BEARISH DOWNTREND 🔴", "#FF5252"
        logic = f"Price is below {vwap_label}, and 9 EMA is below 21 EMA. Sellers dominate the {interval} timeframe."
        entry_zone = f"Watch rallies toward 9 EMA ({fmt_price(ema_9, currency)}) or {vwap_label} ({fmt_price(cur_vwap, currency)})."
    else:
        trend, trend_color = "SIDEWAYS (CHOPPY) 🟡", "#FFD54F"
        logic = f"9 EMA, 21 EMA, and {vwap_label} are giving mixed signals. Wait for alignment before entering."
        entry_zone = "No Trade Zone"

    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {trend_color};">'
        f'<h3 style="color: {trend_color};">Market State ({html.escape(interval)}): {html.escape(trend)}</h3>'
        f"<p><b>Price Action Logic:</b> {html.escape(logic)}</p>"
        f"<p><b>Optimal Focus Zone:</b> {html.escape(entry_zone)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", fmt_price(cur_price, currency))
    c2.metric("9 EMA (Fast Trend)", fmt_price(ema_9, currency))
    c3.metric("21 EMA (Slow Trend)", fmt_price(ema_21, currency))
    c4.metric(f"{vwap_label} (Fair Value)", fmt_price(cur_vwap, currency))

    st.divider()
    st.subheader("🎯 Institutional Support & Resistance Targets")
    if pivots is None:
        st.warning("Need at least one completed daily session to calculate Daily Floor Pivots.")
        r1_val, s1_val = None, None
    else:
        st.caption(f"{pivot_note}. Levels remain static regardless of intraday timeframe.")
        col_r, col_c, col_s = st.columns(3)
        with col_r:
            st.markdown("<h4 style='color: #FF5252;'>5 Resistance Targets</h4>", unsafe_allow_html=True)
            st.write(f"**R5:** {fmt_price(pivots['R5'], currency)} *(Extreme Breakout)*")
            st.write(f"**R4:** {fmt_price(pivots['R4'], currency)}")
            st.write(f"**R3:** {fmt_price(pivots['R3'], currency)}")
            st.write(f"**R2:** {fmt_price(pivots['R2'], currency)}")
            st.write(f"**R1:** {fmt_price(pivots['R1'], currency)} *(First Target)*")
        with col_c:
            st.markdown("<h4>Central Level</h4>", unsafe_allow_html=True)
            st.write(f"**Central Pivot (P):** {fmt_price(pivots['Pivot'], currency)}")
        with col_s:
            st.markdown("<h4 style='color: #00E676;'>5 Support Targets</h4>", unsafe_allow_html=True)
            st.write(f"**S1:** {fmt_price(pivots['S1'], currency)} *(First Pullback)*")
            st.write(f"**S2:** {fmt_price(pivots['S2'], currency)}")
            st.write(f"**S3:** {fmt_price(pivots['S3'], currency)}")
            st.write(f"**S4:** {fmt_price(pivots['S4'], currency)}")
            st.write(f"**S5:** {fmt_price(pivots['S5'], currency)} *(Extreme Washout)*")
        r1_val, s1_val = pivots["R1"], pivots["S1"]

    st.divider()
    st.subheader(f"Dynamic Trend Chart ({interval})")
    fig = build_candlestick_chart(df, vwap_label=vwap_label, height=600, r1=r1_val, s1=s1_val)
    st.plotly_chart(fig, width="stretch", key="dynamic_trend_chart")


def render_swing_cycle_tab(
    ticker: str,
    exchange: str,
    tz_name: str,
    currency: str,
    duty_mult: float,
    duty_pct: float,
    sidebar_interval: str,
    sidebar_raw_df: pd.DataFrame,
    daily_df: pd.DataFrame,
) -> None:
    st.caption(
        "Long-only staircase model (Buy Dip → Book 50% near peak → Trail runner → Wait for next higher low). "
        "Default swing % thresholds are calibrated for MCX (~3% typical daily range)."
    )
    if duty_mult != 1.0:
        st.warning(f"Sidebar custom premium (+{duty_pct:.1f}%) is active on chart prices — disable it when entering raw broker prices.")

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.2, 1.0])
    speed = ctrl1.selectbox(
        "Holding Horizon",
        list(CYCLE_PROFILES.keys()),
        index=0,
        key="cycle_speed",
    )
    my_status = ctrl2.selectbox(
        "Your Current Position (Optional)",
        ["Auto (Follow Chart)", "Yes — Holding", "No — Waiting in Cash"],
        index=0,
        key="cycle_status",
    )
    my_price = ctrl3.number_input(
        f"Buy / Last Sell Price ({currency}, 0 = Auto)",
        min_value=0.0,
        value=0.0,
        step=0.5,
        key="cycle_ref_price",
    )

    with st.expander("Adjust Dip Zone & Filter Rules", expanded=False):
        o1, o2, o3, o4 = st.columns(4)
        shallow_dip = o1.number_input("Buy Zone Top (%)", min_value=15.0, max_value=50.0, value=35.0, step=1.0, key="cycle_shallow")
        deep_dip = o2.number_input("Buy Zone Bottom (%)", min_value=45.0, max_value=80.0, value=62.0, step=1.0, key="cycle_deep")
        only_up = o3.checkbox("Only Buy in Uptrend", value=True, key="cycle_only_up")
        allow_early = o4.checkbox("Allow Early Blue-Line Bounce", value=True, key="cycle_allow_early")

    profile_cfg = CYCLE_PROFILES[speed]
    c_interval = str(profile_cfg["interval"])
    c_period = str(profile_cfg["period"])

    if c_interval == sidebar_interval and c_period == PERIOD_MAP[sidebar_interval]:
        cycle_raw = sidebar_raw_df
    else:
        cycle_raw = load_ohlcv_series(ticker, c_period, c_interval, tz_name)

    cycle_df = apply_duty_adjustment(cycle_raw, duty_mult)
    if cycle_df.empty:
        st.error(f"Could not fetch {c_interval} candles for {ticker}.")
        return

    res = run_swing_cycle(
        df=cycle_df,
        daily_df=daily_df,
        profile_cfg=profile_cfg,
        shallow_dip=shallow_dip,
        deep_dip=deep_dip,
        only_up=only_up,
        allow_early=allow_early,
        currency=currency,
    )
    if res["clamped_dips"]:
        st.caption(f"Adjusted dip band to {res['eff_shallow']:.0f}%–{res['eff_deep']:.0f}% to maintain a 5% minimum width.")

    work: pd.DataFrame = res["work"]
    if not res["wave_valid"]:
        st.info(f"Not enough confirmed swing candles yet on `{c_interval}` to plot a staircase cycle.")
        return

    cur = float(work["Close"].iloc[-1])
    anchor_low = float(res["anchor_low"])
    cycle_high = float(res["cycle_high"])
    dip_top = float(res["dip_top"])
    dip_mid = float(res["dip_mid"])
    dip_bot = float(res["dip_bot"])
    sell_bot = float(res["sell_bot"])
    sell_top = float(res["sell_top"])
    last_atr = float(res["last_atr"])
    hold_state = int(res["hold_state"])
    broken = bool(res["staircase_broken"])

    manual_hold = my_status == "Yes — Holding"
    manual_cash = my_status == "No — Waiting in Cash"
    user_holds = manual_hold or (not manual_cash and hold_state != 0)
    ref_entry: float | None = my_price if (manual_hold and my_price > 0.0) else res["buy_px"]
    ref_exit: float | None = my_price if (manual_cash and my_price > 0.0) else res["last_exit_px"]
    active_floor = res["stop_px"] if (not manual_hold and res["stop_px"] is not None) else anchor_low

    if user_holds:
        cur_pct = ((cur - ref_entry) / ref_entry) * 100.0 if (ref_entry is not None and ref_entry > 0.0) else 0.0
        if res["last_bar_signal"] == "BOOK_HALF":
            act, clr = "BOOK 50% PROFIT", "#FF9100"
            hint = f"Price reached ceiling zone. Raise trail stop on remaining 50% to {fmt_price(active_floor, currency)}."
        elif broken or cur < anchor_low:
            act, clr = "CAUTION — FLOOR BROKEN", "#D50000"
            hint = f"Closed under step floor ({fmt_price(anchor_low, currency)}). Review exit to protect capital."
        elif cur >= sell_bot and (ref_entry is None or cur_pct >= float(res["min_profit_pct"])):
            act, clr = "SELL / BOOK 50% ZONE", "#FF9100"
            hint = f"Near recent high ({fmt_price(cycle_high, currency)}). Consider booking half and trailing the rest."
        elif not manual_hold and hold_state == 2:
            act, clr = "HOLD 50% — RIDE HIGH", "#00BFA5"
            hint = f"Trail remaining 50% with floor {fmt_price(active_floor, currency)} toward {fmt_price(res['next_ext'], currency)}."
        elif ref_entry is not None and cur >= ref_entry:
            act, clr = "HOLD — IN PROFIT", "#00E676"
            hint = f"Above entry. Next profit-booking zone is {fmt_price(sell_bot, currency)} – {fmt_price(cycle_high, currency)}."
        else:
            act, clr = "HOLD — WATCH FLOOR", "#90A4AE"
            hint = f"Still above safety floor ({fmt_price(active_floor, currency)})."
    else:
        if res["last_bar_signal"] == "BUY_DIP":
            act, clr = "BUY DIP — CONFIRMED", "#00E676"
            hint = f"Fresh bounce confirmed on last bar. Safety stop: {fmt_price(res['stop_px'], currency)}."
        elif res["last_bar_signal"] == "SELL_HIGH":
            act, clr = "JUST EXITED — WAIT", "#D50000"
            hint = "Cycle completed on the latest candle. Wait patiently for the next green dip."
        elif res["last_bar_signal"] == "EXIT_SL":
            act, clr = "STOP-LOSS HIT — WAIT", "#B71C1C"
            hint = "Latest candle closed under the stop floor. Wait for a fresh higher low before re-entering."
        elif broken:
            act, clr = "WAIT — FLOOR BROKEN", "#AB47BC"
            hint = f"Staircase broke below {fmt_price(anchor_low, currency)}. Wait for a fresh stable floor."
        elif anchor_low <= cur <= dip_top:
            act, clr = "PREPARE TO BUY", "#00C853"
            hint = "Inside green Buy Dip Zone. Wait for a strong green bounce candle to close upward."
        elif dip_top < cur <= dip_top + last_atr * 0.7:
            act, clr = "GETTING CLOSE TO BUY", "#00BFA5"
            hint = f"Approaching Buy Dip Zone top ({fmt_price(dip_top, currency)})."
        elif cur >= sell_bot:
            act, clr = "DON'T CHASE — AT TOP", "#FF9100"
            hint = f"Near recent peak ({fmt_price(cycle_high, currency)}). Wait for a dip near {fmt_price(dip_top, currency)}."
        else:
            act, clr = "WAIT FOR DIP", "#78909C"
            hint = f"Mid-range. Wait for a pullback into {fmt_price(dip_bot, currency)} – {fmt_price(dip_top, currency)}."

    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {clr};">'
        f'<h3 style="color: {clr};">ACTION: {html.escape(act)}</h3>'
        f"<p>{html.escape(hint)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    daily_dir = get_completed_daily_trend(daily_df, exchange)
    daily_label = {"up": "Going UP ↑", "down": "Going DOWN ↓", "sideways": "Sideways →"}.get(daily_dir, "N/A")
    stair_label = "Broken ↓" if broken else ("Higher Lows ↑" if res["making_hl"] else "Active Wave →")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Price", fmt_price(cur, currency))
    m2.metric("Staircase / Daily", stair_label, daily_label, delta_color="off")
    m3.metric("Buy Dip Zone", f"{fmt_price(dip_bot, currency, 0)}–{fmt_price(dip_top, currency, 0)}")
    if not manual_hold and hold_state == 2:
        m4.metric("New-High Target", fmt_price(res["next_ext"], currency))
    else:
        m4.metric("Sell / Book Zone", f"{fmt_price(sell_bot, currency, 0)}–{fmt_price(cycle_high, currency, 0)}")

    if user_holds and ref_entry is not None:
        m5.metric("Safety Floor", fmt_price(active_floor, currency), fmt_pnl(ref_entry, cur, currency))
    elif (not user_holds) and ref_exit is not None and ref_exit > 0.0:
        m5.metric("vs Last Sell", fmt_price(ref_exit, currency), fmt_pnl(ref_exit, cur, currency), delta_color="inverse")
    else:
        m5.metric("Step Floor (Base)", fmt_price(anchor_low, currency))

    start_idx = max(0, len(work) - 160)
    chart_df = work.iloc[start_idx:]
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=chart_df["Date"],
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name="Price",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df["Date"],
            y=chart_df["FastEMA"],
            line={"color": "#29B6F6", "width": 1.3},
            name=f"{profile_cfg['fast_len']} EMA (Guide)",
        )
    )
    main_clr = "#00C853" if cur >= float(work["TrendEMA"].iloc[-1]) else "#FF5252"
    fig.add_trace(
        go.Scatter(
            x=chart_df["Date"],
            y=chart_df["TrendEMA"],
            line={"color": main_clr, "width": 2},
            name=f"{profile_cfg['trend_len']} EMA (Trend)",
        )
    )

    if chart_df["StopRisk"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df["StopRisk"],
                line={"color": "#FF5252", "width": 2, "dash": "dash"},
                name="Safety Stop",
            )
        )
    if chart_df["StopLock"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df["StopLock"],
                line={"color": "#00E676", "width": 2},
                name="Profit-Lock Trail",
            )
        )
    if chart_df["BookLine"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df["BookLine"],
                line={"color": "#FF9100", "width": 1.2, "dash": "dot"},
                name="Book 50% Level",
            )
        )
    if chart_df["ExtLine"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=chart_df["Date"],
                y=chart_df["ExtLine"],
                line={"color": "#00E5FF", "width": 1.5, "dash": "dot"},
                name="Runner Target",
            )
        )

    anchor_bar = res["anchor_low_bar"]
    left_idx = max(start_idx, int(anchor_bar) if anchor_bar is not None else start_idx)
    if left_idx >= len(work) - 1:
        left_idx = max(start_idx, len(work) - 10)
    x0 = work["Date"].iloc[left_idx]
    x1 = work["Date"].iloc[-1]

    fig.add_shape(
        type="rect",
        x0=x0,
        x1=x1,
        y0=dip_bot,
        y1=dip_top,
        fillcolor="rgba(0, 200, 83, 0.18)",
        line={"color": "rgba(0, 200, 83, 0.7)", "width": 1},
    )
    fig.add_shape(
        type="line",
        x0=x0,
        x1=x1,
        y0=dip_mid,
        y1=dip_mid,
        line={"color": "rgba(105, 240, 174, 0.55)", "width": 1, "dash": "dot"},
    )
    fig.add_shape(
        type="rect",
        x0=x0,
        x1=x1,
        y0=sell_bot,
        y1=sell_top,
        fillcolor="rgba(255, 82, 82, 0.18)",
        line={"color": "rgba(255, 82, 82, 0.7)", "width": 1},
    )
    fig.add_shape(
        type="line",
        x0=x0,
        x1=x1,
        y0=anchor_low,
        y1=anchor_low,
        line={"color": "rgba(144, 164, 174, 0.7)", "width": 1, "dash": "dash"},
    )
    fig.add_annotation(
        x=x1,
        y=dip_top,
        text="BUY DIP ZONE",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font={"color": "#B9F6CA", "size": 11},
    )
    fig.add_annotation(
        x=x1,
        y=sell_top,
        text="SELL / BOOK ZONE",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
        font={"color": "#FFCDD2", "size": 11},
    )

    visible_markers = [m for m in res["markers"] if m["bar_idx"] >= start_idx]
    for label_key in ("BUY DIP", "BOOK 50%", "SELL HIGH", "EXIT BE", "EXIT SL"):
        group = [m for m in visible_markers if m["text"] == label_key]
        if not group:
            continue
        fig.add_trace(
            go.Scatter(
                x=[m["date"] for m in group],
                y=[m["price"] for m in group],
                mode="markers+text",
                text=[m["text"] for m in group],
                textposition=group[0]["textpos"],
                textfont={"size": 10, "color": group[0]["color"]},
                marker={"symbol": group[0]["symbol"], "size": 11, "color": group[0]["color"]},
                customdata=[m["hover"] for m in group],
                hovertemplate="%{customdata}<extra></extra>",
                name=label_key,
            )
        )

    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=580,
        template="plotly_dark",
        margin={"l": 0, "r": 0, "t": 35, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    st.plotly_chart(fig, width="stretch", key="swing_cycle_chart")


# ============================================================================
# 6. MAIN APP & NATIVE AUTO-REFRESH FRAGMENT
# ============================================================================
def main() -> None:
    st.title("⚡ Market Analyzer Pro: Global Command Center")

    st.sidebar.header("🕹️ Control Center")
    auto_refresh = st.sidebar.checkbox("Enable Auto-Refresh", value=False, key="sb_auto_refresh")
    refresh_interval = 60
    if auto_refresh:
        refresh_interval = int(
            st.sidebar.selectbox(
                "Refresh Interval (sec)",
                [15, 30, 60, 300],
                index=2,
                key="sb_refresh_interval",
                help="Minimum 15s to align with the market data cache TTL.",
            )
        )
    if st.sidebar.button("🔄 Refresh Now", width="stretch"):
        fetch_global_series.clear()
        load_ohlcv_series.clear()
        fetch_ticker_news.clear()
        st.rerun()

    st.sidebar.divider()
    exchange = str(st.sidebar.radio("Market Selection", list(EXCHANGE_CONFIG.keys()), key="sb_exchange"))
    search_query = str(
        st.sidebar.text_input(
            "🔍 Ticker Symbol",
            value="MCX",
            placeholder="e.g., MCX, BSE, RELIANCE",
            key="sb_ticker",
        )
    )
    interval = str(
        st.sidebar.selectbox(
            "⏱️ Timeframe (Analyzer & Trend Tabs)",
            list(PERIOD_MAP.keys()),
            index=2,
            key="sb_interval",
        )
    )
    apply_duty = st.sidebar.checkbox(
        "Apply Custom Premium / Duty % (Selected Ticker Only)",
        value=False,
        key="sb_apply_duty",
        help="Scales OHLC, indicators, and pivots in Tabs 2–4 only. Does not alter Global Market Pulse.",
    )
    duty_pct = 0.0
    if apply_duty:
        duty_pct = float(
            st.sidebar.number_input(
                "Duty / Premium %",
                min_value=0.0,
                max_value=100.0,
                value=6.0,
                step=0.1,
                key="sb_duty_pct",
            )
        )

    st.session_state["app_cfg"] = {
        "exchange": exchange,
        "search_query": search_query,
        "interval": interval,
        "duty_pct": duty_pct if apply_duty else 0.0,
        "duty_mult": 1.0 + (duty_pct / 100.0) if (apply_duty and duty_pct > 0.0) else 1.0,
    }

    run_every: timedelta | None = timedelta(seconds=refresh_interval) if auto_refresh else None

    @st.fragment(run_every=run_every)
    def render_dashboard() -> None:
        cfg = st.session_state["app_cfg"]
        sel_exchange = str(cfg["exchange"])
        sel_interval = str(cfg["interval"])
        sel_period = PERIOD_MAP[sel_interval]
        duty_pct_val = float(cfg["duty_pct"])
        duty_mult = float(cfg["duty_mult"])
        ticker, currency = resolve_ticker(str(cfg["search_query"]), sel_exchange)
        tz_name = "Asia/Kolkata" if ticker.endswith((".NS", ".BO")) else str(EXCHANGE_CONFIG[sel_exchange]["tz"])
        pivot_exchange = (
            "NSE (India)"
            if ticker.endswith(".NS")
            else ("BSE (India)" if ticker.endswith(".BO") else sel_exchange)
        )

        now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M:%S IST")
        st.caption(
            f"Last rendered: **{now_ist}** · Source: Yahoo Finance (may be delayed/indicative — verify live LTP on your broker before ordering)."
        )

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "🌍 Global Market Pulse",
                "📈 Decisive Stock Analyzer",
                "⚡ Dynamic Trend Engine",
                "🪜 Swing Cycle (Buy Low, Sell High)",
            ]
        )

        with tab1:
            render_global_pulse_tab()

        if not ticker:
            for tab in (tab2, tab3, tab4):
                with tab:
                    st.warning("Enter a ticker symbol in the sidebar to load analysis.")
            return

        with st.spinner(f"Loading {ticker} ({sel_interval})..."):
            raw_df, raw_daily = load_stock_and_daily(ticker, sel_period, sel_interval, tz_name)

        adj_df = apply_duty_adjustment(raw_df, duty_mult)
        adj_daily = apply_duty_adjustment(raw_daily, duty_mult)
        enriched_df, vwap_label = (
            enrich_intraday_frame(adj_df, sel_interval)
            if not adj_df.empty
            else (adj_df, "VWAP")
        )
        pivots, pivot_note = compute_daily_pivots(adj_daily, pivot_exchange)

        with tab2:
            render_decisive_analyzer_tab(ticker, enriched_df, vwap_label, pivots, pivot_note, currency, sel_interval)

        with tab3:
            render_dynamic_trend_tab(enriched_df, vwap_label, pivots, pivot_note, currency, sel_interval)

        with tab4:
            render_swing_cycle_tab(
                ticker=ticker,
                exchange=pivot_exchange,
                tz_name=tz_name,
                currency=currency,
                duty_mult=duty_mult,
                duty_pct=duty_pct_val,
                sidebar_interval=sel_interval,
                sidebar_raw_df=raw_df,
                daily_df=adj_daily,
            )

    render_dashboard()


if __name__ == "__main__":
    main()
