from __future__ import annotations

import contextlib
import html
import io
import math
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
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

IST_TZ = ZoneInfo("Asia/Kolkata")
OHLC_COLS = ["Open", "High", "Low", "Close"]
REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]
SETUP_OPTIONS = ["Higher-Low Pullback", "Support Bounce", "EMA Pullback", "Breakout", "Other"]
PLANNED_OUTCOMES = ["UNKNOWN", "TARGET", "STOP", "BREAKEVEN"]

EXCHANGE_CONFIG: dict[str, dict[str, Any]] = {
    "NSE (India)": {"suffix": ".NS", "currency": "₹", "tz": "Asia/Kolkata", "close_hm": (15, 30)},
    "BSE (India)": {"suffix": ".BO", "currency": "₹", "tz": "Asia/Kolkata", "close_hm": (15, 30)},
    "US Markets": {"suffix": "", "currency": "$", "tz": "America/New_York", "close_hm": (16, 0)},
}

PERIOD_MAP: dict[str, str] = {"1m": "5d", "5m": "5d", "15m": "1mo", "30m": "1mo", "1h": "3mo", "1d": "1y"}
EXPECTED_BAR_MINUTES: dict[str, int] = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "1d": 1440}

GLOBAL_SYMBOLS: dict[str, str] = {
    "Nifty 50": "^NSEI",
    "India VIX": "^INDIAVIX",
    "USD-INR": "INR=X",
    "Sensex": "^BSESN",
    "Nifty Bank": "^NSEBANK",
    "Brent Crude": "BZ=F",
    "NYMEX Crude": "CL=F",
    "Gold COMEX": "GC=F",
    "Silver COMEX": "SI=F",
    "Dollar Index": "DX-Y.NYB",
    "Dow Jones": "^DJI",
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
}

CYCLE_PROFILES: dict[str, dict[str, Any]] = {
    "Swing — 1H Chart (2–10 Days)": {
        "interval": "1h", "period": "3mo", "p_len": 6, "fast_len": 21, "trend_len": 100,
        "min_swing_pct": 2.8, "min_dip_pct": 1.6, "min_profit_pct": 1.6, "trail_mult": 1.6, "max_sl_pct": 4.8,
    },
    "Positional — Daily Chart (Weeks)": {
        "interval": "1d", "period": "1y", "p_len": 5, "fast_len": 20, "trend_len": 50,
        "min_swing_pct": 6.0, "min_dip_pct": 3.0, "min_profit_pct": 3.5, "trail_mult": 2.0, "max_sl_pct": 8.5,
    },
    "Fast — 15m Chart (1–3 Days)": {
        "interval": "15m", "period": "1mo", "p_len": 10, "fast_len": 34, "trend_len": 200,
        "min_swing_pct": 2.2, "min_dip_pct": 1.2, "min_profit_pct": 1.2, "trail_mult": 1.5, "max_sl_pct": 3.2,
    },
}

DEFAULT_WATCHLIST_TEXT = "\n".join([
    "MCX.NS, Capital Markets",
    "BSE.NS, Capital Markets",
    "HDFCAMC.NS, Capital Markets",
    "CDSL.NS, Capital Markets",
    "HDFCBANK.NS, Banking",
    "ICICIBANK.NS, Banking",
    "SBIN.NS, Banking",
    "AXISBANK.NS, Banking",
    "TCS.NS, IT",
    "INFY.NS, IT",
    "HCLTECH.NS, IT",
    "TECHM.NS, IT",
    "MARUTI.NS, Auto",
    "M&M.NS, Auto",
    "BAJAJ-AUTO.NS, Auto",
    "TATASTEEL.NS, Metals",
    "HINDALCO.NS, Metals",
    "JSWSTEEL.NS, Metals",
    "SUNPHARMA.NS, Pharma",
    "CIPLA.NS, Pharma",
    "DRREDDY.NS, Pharma",
    "RELIANCE.NS, Energy & Power",
    "NTPC.NS, Energy & Power",
    "TATAPOWER.NS, Energy & Power",
])

DEFAULT_MACRO_EVENTS: list[dict[str, Any]] = [
    {"date": date(2026, 12, 18), "event": "RBI MPC Minutes (Dec 2026)", "impact": "Medium"},
    {"date": date(2027, 1, 27), "event": "US Fed FOMC Rate Decision", "impact": "High"},
    {"date": date(2027, 2, 1), "event": "Union Budget 2027–28 (Tentative)", "impact": "High"},
    {"date": date(2027, 2, 5), "event": "RBI MPC Policy Decision", "impact": "High"},
    {"date": date(2027, 3, 17), "event": "US Fed FOMC Rate Decision", "impact": "High"},
]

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
    [data-testid="stMetricValue"] { font-size: 1.15rem !important; }
    [data-testid="stMetricLabel"] { font-size: 0.80rem !important; }
    .status-card {
        padding: 14px 18px;
        border-radius: 10px;
        margin: 12px 0 16px 0;
        border: 1px solid #30363d;
        background-color: #1c2128;
        color: #e6edf3;
    }
    .status-card h3 { margin: 0 0 6px 0; }
    .status-card p, .status-card li { margin: 4px 0; font-size: 14.5px; line-height: 1.45; }
    .status-card ul { margin: 6px 0 8px 18px; padding: 0; }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# 2. FORMATTING, TIMEZONE & NORMALISATION HELPERS
# ============================================================================
def round_half_up(value: float) -> int:
    return int(math.floor(max(0.0, value) + 0.5))


def fmt_price(value: float | None, currency: str = "₹", decimals: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{currency}{value:,.{decimals}f}"


def fmt_pnl(entry: float, exit_px: float, currency: str = "₹") -> str:
    pts = exit_px - entry
    pct = (pts / entry) * 100.0 if entry > 0.0 else 0.0
    sign = "+" if pts >= 0.0 else "-"
    return f"{sign}{currency}{abs(pts):,.2f} ({sign}{abs(pct):.1f}%)"


def short_symbol(ticker: str) -> str:
    return ticker[:-3] if ticker.endswith((".NS", ".BO")) else ticker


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
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").astype("float64").fillna(0.0).clip(lower=0.0)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Date", *OHLC_COLS])
    return df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)[REQUIRED_COLS].copy()


def slice_batch_symbol(raw: pd.DataFrame | None, symbol: str, total_symbols: int) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)
        if symbol in lvl0:
            sub = raw[symbol]
            return sub if isinstance(sub, pd.DataFrame) else None
        if symbol in lvl1:
            sub = raw.xs(symbol, axis=1, level=1)
            return sub if isinstance(sub, pd.DataFrame) else None
        return None
    return raw if total_symbols == 1 else None


def extract_close_series(raw: pd.DataFrame | None, symbol: str, total_symbols: int) -> pd.Series:
    sub = slice_batch_symbol(raw, symbol, total_symbols)
    if sub is None or "Close" not in sub.columns:
        return pd.Series(dtype="float64")
    close_col = sub["Close"].iloc[:, 0] if isinstance(sub["Close"], pd.DataFrame) else sub["Close"]
    values = pd.to_numeric(close_col, errors="coerce").astype("float64").to_numpy()
    dates = to_naive_datetime_ns(close_col.index.to_list(), tz_name=None, normalize_day=True)
    valid = np.isfinite(values) & (values != 0.0) & dates.notna().to_numpy()
    if not np.any(valid):
        return pd.Series(dtype="float64")
    series = pd.Series(values[valid], index=pd.DatetimeIndex(dates.iloc[valid]), dtype="float64")
    return series.groupby(level=0).last().sort_index()


def quote_from_series(series: pd.Series) -> dict[str, float | bool]:
    if len(series) >= 2:
        curr, prev = float(series.iloc[-1]), float(series.iloc[-2])
        change = ((curr - prev) / abs(prev)) * 100.0 if prev != 0.0 else 0.0
        return {"price": curr, "change": change, "available": True, "single_point": False}
    if len(series) == 1:
        return {"price": float(series.iloc[-1]), "change": 0.0, "available": True, "single_point": True}
    return {"price": 0.0, "change": 0.0, "available": False, "single_point": False}


def has_valid_delta(quote: dict[str, float | bool]) -> bool:
    return bool(quote["available"]) and not bool(quote["single_point"])


def apply_duty_adjustment(df: pd.DataFrame, duty_mult: float) -> pd.DataFrame:
    out = df.copy()
    if not out.empty and duty_mult != 1.0:
        out[OHLC_COLS] = out[OHLC_COLS] * duty_mult
    return out


def format_x_labels(dates: pd.Series, interval: str) -> list[str]:
    if dates.empty:
        return []
    if interval == "1d":
        return dates.dt.strftime("%d %b '%y").tolist()
    fmt = "%d %b '%y %H:%M" if dates.dt.year.nunique() > 1 else "%d %b %H:%M"
    return dates.dt.strftime(fmt).tolist()


def inspect_timeframe(df: pd.DataFrame, interval: str, period: str) -> tuple[str, bool]:
    if df.empty:
        return f"No candles loaded for {interval} ({period}).", True
    last_ts = df["Date"].iloc[-1].strftime("%d %b %Y" if interval == "1d" else "%d %b %Y, %H:%M")
    diffs = df["Date"].diff().dt.total_seconds().dropna() / 60.0
    pos = diffs[diffs > 0.0]
    detected_lbl = interval
    mismatch = False
    if not pos.empty:
        mode_min = float(pos.round().mode().iloc[0])
        if mode_min < 60.0:
            detected_lbl = f"{int(mode_min)}m"
        elif mode_min == 60.0:
            detected_lbl = "1h"
        elif mode_min < 1440.0:
            detected_lbl = f"{mode_min / 60.0:.1f}h"
        else:
            detected_lbl = f"{int(round(mode_min / 1440.0))}d"
        exp = EXPECTED_BAR_MINUTES.get(interval)
        if exp is not None and len(pos) >= 5 and int(round(mode_min)) != exp:
            mismatch = True
    summary = (
        f"⏱️ Active Timeframe: **{interval}** (detected step: **{detected_lbl}** · "
        f"period: `{period}` · **{len(df)}** candles · latest bar: **{last_ts}**)"
    )
    return summary, mismatch


def count_trading_days(start_d: date, end_d: date) -> int:
    return int(np.busday_count(start_d.isoformat(), end_d.isoformat()))


def parse_watchlist(text: str, max_items: int = 50) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",", 1)]
        sym, _ = resolve_ticker(parts[0], "NSE (India)")
        sector = parts[1] if len(parts) > 1 and parts[1] else "Other"
        if sym and sym not in seen:
            seen.add(sym)
            items.append((sym, sector))
        if len(items) >= max_items:
            break
    return items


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
    clean_title = title.strip().replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
    if link:
        parsed = urlparse(link)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            safe_url = link.replace("(", "%28").replace(")", "%29").replace(" ", "%20")
            return f"- [{clean_title}]({safe_url})"
    return f"- {clean_title}"


# ============================================================================
# 3. SQLITE PERSISTENCE (TRUTH JOURNAL & SETTINGS)
# ============================================================================
def get_db_path() -> Path:
    preferred = Path(__file__).resolve().parent / "trading_cockpit.db"
    fallback = Path("/tmp/trading_cockpit.db")
    for candidate in (preferred, fallback):
        try:
            with contextlib.closing(sqlite3.connect(candidate, timeout=10.0)) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticker TEXT NOT NULL,
                        sector TEXT NOT NULL,
                        setup TEXT NOT NULL,
                        entry_date TEXT NOT NULL,
                        qty INTEGER NOT NULL,
                        entry_price REAL NOT NULL,
                        planned_sl REAL NOT NULL,
                        planned_target REAL NOT NULL,
                        entry_vix REAL,
                        status TEXT NOT NULL DEFAULT 'OPEN',
                        exit_date TEXT,
                        exit_price REAL,
                        charges REAL DEFAULT 0.0,
                        net_pnl REAL DEFAULT 0.0,
                        planned_outcome TEXT DEFAULT 'UNKNOWN',
                        followed_rules INTEGER DEFAULT 1,
                        notes TEXT DEFAULT ''
                    )
                    """
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS cockpit_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                conn.commit()
            return candidate
        except sqlite3.Error:
            continue
    return fallback


def db_get_setting(db_path: Path, key: str, default: str) -> str:
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            row = conn.execute("SELECT value FROM cockpit_settings WHERE key = ?", (key,)).fetchone()
            return str(row[0]) if row else default
    except sqlite3.Error:
        return default


def db_set_setting(db_path: Path, key: str, value: str) -> None:
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            conn.execute(
                "INSERT INTO cockpit_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            conn.commit()
    except sqlite3.Error:
        pass


def db_load_trades(db_path: Path) -> pd.DataFrame:
    cols = [
        "id", "ticker", "sector", "setup", "entry_date", "qty", "entry_price",
        "planned_sl", "planned_target", "entry_vix", "status", "exit_date",
        "exit_price", "charges", "net_pnl", "planned_outcome", "followed_rules", "notes",
    ]
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            return pd.read_sql_query("SELECT * FROM trades ORDER BY id DESC", conn)
    except (sqlite3.Error, ValueError):
        return pd.DataFrame(columns=cols)


def db_insert_trade(db_path: Path, payload: dict[str, Any]) -> bool:
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            conn.execute(
                """
                INSERT INTO trades (
                    ticker, sector, setup, entry_date, qty, entry_price,
                    planned_sl, planned_target, entry_vix, status, exit_date,
                    exit_price, charges, net_pnl, planned_outcome, followed_rules, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["ticker"], payload["sector"], payload["setup"], payload["entry_date"],
                    int(payload["qty"]), float(payload["entry_price"]), float(payload["planned_sl"]),
                    float(payload["planned_target"]), payload["entry_vix"], payload["status"],
                    payload["exit_date"], payload["exit_price"], float(payload["charges"]),
                    float(payload["net_pnl"]), payload["planned_outcome"], int(payload["followed_rules"]),
                    payload["notes"],
                ),
            )
            conn.commit()
        return True
    except sqlite3.Error:
        return False


def db_close_trade(
    db_path: Path,
    trade_id: int,
    exit_date: str,
    exit_price: float,
    charges: float,
    net_pnl: float,
    planned_outcome: str,
    followed_rules: int,
    notes: str,
) -> bool:
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            conn.execute(
                """
                UPDATE trades
                SET status = 'CLOSED', exit_date = ?, exit_price = ?, charges = ?,
                    net_pnl = ?, planned_outcome = ?, followed_rules = ?, notes = ?
                WHERE id = ?
                """,
                (exit_date, exit_price, charges, net_pnl, planned_outcome, followed_rules, notes, trade_id),
            )
            conn.commit()
        return True
    except sqlite3.Error:
        return False


def db_delete_trade(db_path: Path, trade_id: int) -> bool:
    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            conn.execute("DELETE FROM trades WHERE id = ?", (trade_id,))
            conn.commit()
        return True
    except sqlite3.Error:
        return False


def import_trades_csv(db_path: Path, raw_bytes: bytes, replace_existing: bool) -> tuple[int, str | None]:
    required = {"ticker", "sector", "setup", "entry_date", "qty", "entry_price", "planned_sl", "planned_target", "status"}
    try:
        imp = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return 0, f"Could not parse CSV: {exc}"
    if not required.issubset(set(imp.columns)):
        missing = sorted(required - set(imp.columns))
        return 0, f"Missing required columns: {', '.join(missing)}"

    rows: list[dict[str, Any]] = []
    for _, r in imp.iterrows():
        ticker = str(r.get("ticker", "")).strip().upper()
        status = str(r.get("status", "OPEN")).strip().upper()
        if not ticker or status not in {"OPEN", "CLOSED"}:
            continue
        qty_val = pd.to_numeric(r.get("qty"), errors="coerce")
        entry_val = pd.to_numeric(r.get("entry_price"), errors="coerce")
        sl_val = pd.to_numeric(r.get("planned_sl"), errors="coerce")
        tgt_val = pd.to_numeric(r.get("planned_target"), errors="coerce")
        if not all(np.isfinite(x) and x > 0 for x in (qty_val, entry_val, sl_val, tgt_val)):
            continue
        vix_val = pd.to_numeric(r.get("entry_vix"), errors="coerce")
        exit_val = pd.to_numeric(r.get("exit_price"), errors="coerce")
        chg_val = pd.to_numeric(r.get("charges"), errors="coerce")
        pnl_val = pd.to_numeric(r.get("net_pnl"), errors="coerce")
        if status == "CLOSED" and not (np.isfinite(exit_val) and exit_val > 0):
            continue
        outcome = str(r.get("planned_outcome", "UNKNOWN")).strip().upper()
        if outcome not in PLANNED_OUTCOMES:
            outcome = "UNKNOWN"
        fr_raw = pd.to_numeric(r.get("followed_rules"), errors="coerce")
        followed = 0 if (np.isfinite(fr_raw) and int(fr_raw) == 0) else 1
        rows.append(
            {
                "ticker": ticker,
                "sector": str(r.get("sector", "Other")).strip() or "Other",
                "setup": str(r.get("setup", "Other")).strip() or "Other",
                "entry_date": str(r.get("entry_date", date.today().isoformat())).strip(),
                "qty": int(qty_val),
                "entry_price": float(entry_val),
                "planned_sl": float(sl_val),
                "planned_target": float(tgt_val),
                "entry_vix": float(vix_val) if np.isfinite(vix_val) else None,
                "status": status,
                "exit_date": str(r.get("exit_date", "")).strip() if status == "CLOSED" and pd.notna(r.get("exit_date")) else None,
                "exit_price": float(exit_val) if status == "CLOSED" else None,
                "charges": float(chg_val) if np.isfinite(chg_val) else 0.0,
                "net_pnl": float(pnl_val) if np.isfinite(pnl_val) else 0.0,
                "planned_outcome": outcome,
                "followed_rules": followed,
                "notes": "" if pd.isna(r.get("notes")) else str(r.get("notes")).strip(),
            }
        )
    if not rows:
        return 0, "No valid trade rows found in the uploaded CSV."

    try:
        with contextlib.closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            if replace_existing:
                conn.execute("DELETE FROM trades")
            for p in rows:
                conn.execute(
                    """
                    INSERT INTO trades (
                        ticker, sector, setup, entry_date, qty, entry_price,
                        planned_sl, planned_target, entry_vix, status, exit_date,
                        exit_price, charges, net_pnl, planned_outcome, followed_rules, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["ticker"], p["sector"], p["setup"], p["entry_date"], p["qty"],
                        p["entry_price"], p["planned_sl"], p["planned_target"], p["entry_vix"],
                        p["status"], p["exit_date"], p["exit_price"], p["charges"], p["net_pnl"],
                        p["planned_outcome"], p["followed_rules"], p["notes"],
                    ),
                )
            conn.commit()
        return len(rows), None
    except sqlite3.Error as exc:
        return 0, f"Database error during import: {exc}"


# ============================================================================
# 4. CACHED MARKET DATA & EVENT FETCHERS
# ============================================================================
@st.cache_data(ttl=60, show_spinner=False)
def fetch_global_series() -> dict[str, pd.Series]:
    symbols = list(GLOBAL_SYMBOLS.values())
    try:
        raw = yf.download(
            tickers=symbols, period="1mo", interval="1d", group_by="ticker",
            auto_adjust=True, ignore_tz=True, threads=True, progress=False, timeout=15,
        )
    except Exception:
        return {name: pd.Series(dtype="float64") for name in GLOBAL_SYMBOLS}
    return {name: extract_close_series(raw, sym, len(symbols)) for name, sym in GLOBAL_SYMBOLS.items()}


@st.cache_data(ttl=15, show_spinner=False)
def load_ohlcv_series(ticker: str, period: str, interval: str, tz_name: str) -> pd.DataFrame:
    if not ticker:
        return pd.DataFrame(columns=REQUIRED_COLS)
    is_daily = interval == "1d"
    try:
        raw = yf.download(
            tickers=ticker, period=period, interval=interval,
            auto_adjust=True, ignore_tz=is_daily, progress=False, timeout=15,
        )
    except Exception:
        return pd.DataFrame(columns=REQUIRED_COLS)
    return normalize_ohlcv(raw, tz_name=tz_name, is_daily=is_daily)


def load_stock_and_daily(ticker: str, period: str, interval: str, tz_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_ohlcv_series(ticker, period, interval, tz_name)
    if interval == "1d":
        return df, df.copy()
    return df, load_ohlcv_series(ticker, "6mo", "1d", tz_name)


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


@st.cache_data(ttl=300, show_spinner=False)
def fetch_watchlist_daily(symbols: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    unique_syms = list(dict.fromkeys([*symbols, "^NSEI"]))
    if not unique_syms:
        return {}
    try:
        raw = yf.download(
            tickers=unique_syms, period="1y", interval="1d", group_by="ticker",
            auto_adjust=True, ignore_tz=True, threads=True, progress=False, timeout=20,
        )
    except Exception:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for sym in unique_syms:
        sub = slice_batch_symbol(raw, sym, len(unique_syms))
        norm = normalize_ohlcv(sub, tz_name="Asia/Kolkata", is_daily=True)
        if not norm.empty:
            out[sym] = norm
    return out


def _coerce_dates(val: Any) -> list[date]:
    items = list(val) if isinstance(val, (list, tuple, pd.Series, pd.Index, np.ndarray)) else [val]
    found: list[date] = []
    for item in items:
        if item is None or (isinstance(item, float) and np.isnan(item)):
            continue
        ts = pd.to_datetime(item, errors="coerce")
        if pd.notna(ts):
            found.append(ts.date())
    return found


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_symbol_events(ticker: str, today_iso: str) -> list[tuple[date, str]]:
    today_d = date.fromisoformat(today_iso)
    events: list[tuple[date, str]] = []
    try:
        cal = yf.Ticker(ticker).calendar
    except Exception:
        return events
    if isinstance(cal, dict):
        for key, label in (("Earnings Date", "Earnings"), ("Ex-Dividend Date", "Ex-Dividend")):
            if key in cal:
                for d in _coerce_dates(cal[key]):
                    if d >= today_d:
                        events.append((d, label))
                        break
    elif isinstance(cal, pd.DataFrame) and not cal.empty:
        for key, label in (("Earnings Date", "Earnings"), ("Ex-Dividend Date", "Ex-Dividend")):
            if key in cal.index:
                for d in _coerce_dates(cal.loc[key].to_list()):
                    if d >= today_d:
                        events.append((d, label))
                        break
    return sorted(events, key=lambda x: x[0])


# ============================================================================
# 5. TECHNICAL INDICATORS, MOOD SUMMARY & SWING CYCLE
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
    avg_gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rsi = pd.Series(np.nan, index=close.index, dtype="float64")
    rsi.loc[(avg_gain == 0.0) & (avg_loss == 0.0)] = 50.0
    rsi.loc[(avg_gain > 0.0) & (avg_loss == 0.0)] = 100.0
    normal = avg_loss > 0.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def enrich_intraday_frame(df: pd.DataFrame, interval: str) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    out["VWAP"], vwap_label = compute_vwap(out, interval)
    out["EMA9"] = out["Close"].ewm(span=9, adjust=False).mean()
    out["EMA21"] = out["Close"].ewm(span=21, adjust=False).mean()
    out["RSI"] = compute_rsi_wilder(out["Close"], period=14)
    out["Vol_Avg"] = out["Volume"].rolling(window=10, min_periods=1).mean()
    return out, vwap_label


def build_global_mood_summary(quotes: dict[str, dict[str, float | bool]]) -> dict[str, Any]:
    if not any(bool(q["available"]) for q in quotes.values()):
        return {
            "headline": "Mood Unavailable",
            "color": "#9E9E9E",
            "bullets": ["Could not fetch global quotes right now. Try clicking Refresh Now in the sidebar."],
            "takeaway": "Verify global and Indian cues directly on your broker terminal before placing orders.",
        }

    score = 0
    bullets: list[str] = []
    vix_val: float | None = float(quotes["India VIX"]["price"]) if quotes["India VIX"]["available"] else None
    stormy_vix = False

    if vix_val is not None:
        if vix_val >= 20.0:
            score -= 2
            stormy_vix = True
            bullets.append(f"Fear meter (India VIX {vix_val:.2f}) is high — expect big, jumpy swings.")
        elif vix_val >= 15.0:
            bullets.append(f"Fear meter (India VIX {vix_val:.2f}) is mildly bumpy — keep position sizes tighter.")
        else:
            score += 1
            bullets.append(f"Fear meter (India VIX {vix_val:.2f}) is calm — normal daily movement.")

    nifty_q, bank_q = quotes["Nifty 50"], quotes["Nifty Bank"]
    if has_valid_delta(nifty_q):
        nc = float(nifty_q["change"])
        if nc >= 0.5:
            score += 1
            bullets.append(f"India's main trend is firm (Nifty 50 {nc:+.2f}%).")
        elif nc <= -0.5:
            score -= 1
            bullets.append(f"India's main trend is under pressure (Nifty 50 {nc:+.2f}%).")
        else:
            bullets.append(f"Nifty 50 is mostly flat ({nc:+.2f}%), showing no strong rush either way.")
        if has_valid_delta(bank_q) and abs(float(bank_q["change"]) - nc) >= 0.8:
            bc = float(bank_q["change"])
            side = "leading upward" if bc > nc else "lagging behind"
            bullets.append(f"Bank Nifty ({bc:+.2f}%) is noticeably {side} Nifty 50.")

    brent_q, wti_q = quotes["Brent Crude"], quotes["NYMEX Crude"]
    if has_valid_delta(brent_q):
        oc = float(brent_q["change"])
        if oc <= -2.5:
            score += 1
            bullets.append(f"Brent Crude dropped sharply ({oc:+.2f}%), which is a positive for India as an oil importer.")
        elif oc >= 2.5:
            score -= 1
            bullets.append(f"Brent Crude spiked ({oc:+.2f}%), which usually adds pressure on Indian stocks and inflation.")
        else:
            bullets.append(f"Crude oil is steady (Brent {oc:+.2f}%), so no energy shock right now.")

    gold_q, silver_q = quotes["Gold COMEX"], quotes["Silver COMEX"]
    wild_comm = (
        (has_valid_delta(brent_q) and abs(float(brent_q["change"])) >= 3.0)
        or (has_valid_delta(wti_q) and abs(float(wti_q["change"])) >= 3.0)
        or (has_valid_delta(gold_q) and abs(float(gold_q["change"])) >= 2.0)
        or (has_valid_delta(silver_q) and abs(float(silver_q["change"])) >= 2.5)
    )
    if has_valid_delta(gold_q) and float(gold_q["change"]) >= 1.5:
        bullets.append(f"Gold COMEX climbed ({float(gold_q['change']):+.2f}% in USD), showing some global safety-seeking.")
    elif has_valid_delta(gold_q) and float(gold_q["change"]) <= -1.5:
        bullets.append(f"Gold COMEX cooled off ({float(gold_q['change']):+.2f}% in USD), suggesting calmer global nerves.")
    if wild_comm:
        bullets.append("Sharp global commodity move — expect livelier trading and choppy opening candles in MCX.")

    dxy_q, fx_q = quotes["Dollar Index"], quotes["USD-INR"]
    dxy_c = float(dxy_q["change"]) if has_valid_delta(dxy_q) else 0.0
    fx_c = float(fx_q["change"]) if has_valid_delta(fx_q) else 0.0
    if dxy_c >= 0.5 or fx_c >= 0.4:
        score -= 1
        bullets.append(f"Dollar strengthened (DXY {dxy_c:+.2f}%, USD-INR {fx_c:+.2f}%), a mild headwind for foreign inflows.")
    elif dxy_c <= -0.5 or fx_c <= -0.4:
        score += 1
        bullets.append(f"Dollar/USD-INR softened (DXY {dxy_c:+.2f}%, USD-INR {fx_c:+.2f}%), giving emerging markets breathing room.")
    elif dxy_q["available"] or fx_q["available"]:
        bullets.append("Currency cues (Dollar Index and USD-INR) are relatively calm.")

    us_changes = [float(quotes[k]["change"]) for k in ("Dow Jones", "S&P 500", "Nasdaq") if has_valid_delta(quotes[k])]
    if us_changes:
        us_avg = float(np.mean(us_changes))
        if us_avg >= 0.6:
            score += 1
            bullets.append(f"US markets gave a supportive handover (average {us_avg:+.2f}%).")
        elif us_avg <= -0.6:
            score -= 1
            bullets.append(f"US markets closed weak (average {us_avg:+.2f}%), which can dampen morning sentiment.")
        else:
            bullets.append(f"US markets finished flat-to-mixed (average {us_avg:+.2f}%).")
        if has_valid_delta(quotes["Nasdaq"]) and has_valid_delta(quotes["Dow Jones"]):
            gap = float(quotes["Nasdaq"]["change"]) - float(quotes["Dow Jones"]["change"])
            if gap <= -1.0:
                bullets.append("US weakness was concentrated in tech (Nasdaq lagged Dow) — stay selective with Indian IT stocks.")

    if stormy_vix or score <= -2:
        return {
            "headline": "Cautious / Stormy",
            "color": "#FF5252",
            "bullets": bullets,
            "takeaway": "Skip rushing into fresh buys today. Protect open stop-losses, keep cash handy, and let volatility settle.",
        }
    if score >= 2:
        return {
            "headline": "Calm to Positive",
            "color": "#00E676",
            "bullets": bullets,
            "takeaway": "Backdrop looks supportive. Let global cues stay in the background and focus on stocks dipping near clean support — still avoid chasing morning gaps.",
        }
    if score == 1:
        return {
            "headline": "Mildly Positive / Steady",
            "color": "#69F0AE",
            "bullets": bullets,
            "takeaway": "No major storm clouds. Normal-size entries near support make sense, especially after the first 15 minutes settle (9:30 AM IST).",
        }
    return {
        "headline": "Mixed / Neutral — Be Selective",
        "color": "#FFD54F",
        "bullets": bullets,
        "takeaway": "Signals are pulling in opposite directions. Stick to only your cleanest support setups with slightly smaller quantity, or sit tight in cash.",
    }


def compute_daily_pivots(daily_df: pd.DataFrame, exchange: str) -> tuple[dict[str, float] | None, str]:
    if daily_df.empty:
        return None, ""
    cfg = EXCHANGE_CONFIG[exchange]
    now_local = datetime.now(ZoneInfo(str(cfg["tz"])))
    last_date = daily_df["Date"].iloc[-1].date()
    if last_date == now_local.date() and (now_local.hour, now_local.minute) < cfg["close_hm"]:
        if len(daily_df) < 2:
            return None, ""
        row = daily_df.iloc[-2]
        note = f"Prior completed close ({row['Date'].strftime('%Y-%m-%d')})"
    else:
        row = daily_df.iloc[-1]
        prefix = "Next-session pivots" if last_date == now_local.date() else "Latest completed session"
        note = f"{prefix} ({row['Date'].strftime('%Y-%m-%d')})"
    high, low, close = float(row["High"]), float(row["Low"]), float(row["Close"])
    if high < low:
        return None, ""
    span = high - low
    p = (high + low + close) / 3.0
    r1, s1 = (2.0 * p) - low, (2.0 * p) - high
    r2, s2 = p + span, p - span
    r3, s3 = r1 + span, s1 - span
    return {
        "R5": r3 + span, "R4": r2 + span, "R3": r3, "R2": r2, "R1": r1,
        "Pivot": p,
        "S1": s1, "S2": s2, "S3": s3, "S4": s2 - span, "S5": s3 - span,
    }, note


def find_next_target(price: float, levels: list[tuple[str, float]], bullish: bool) -> tuple[str, float] | None:
    for name, value in levels:
        if (bullish and value > price) or (not bullish and value < price):
            return name, value
    return None


def determine_strike_step(price: float) -> int:
    for cutoff, step in ((1000.0, 50), (500.0, 20), (200.0, 10), (50.0, 5)):
        if price >= cutoff:
            return step
    return 1


def get_completed_daily_trend(daily_df: pd.DataFrame, exchange: str) -> str:
    if daily_df.empty:
        return "unavailable"
    cfg = EXCHANGE_CONFIG[exchange]
    now_local = datetime.now(ZoneInfo(str(cfg["tz"])))
    d_df = daily_df.sort_values("Date").copy()
    if d_df["Date"].iloc[-1].date() == now_local.date() and (now_local.hour, now_local.minute) < cfg["close_hm"]:
        d_df = d_df.iloc[:-1]
    if len(d_df) < 5:
        return "sideways" if not d_df.empty else "unavailable"
    ema50 = d_df["Close"].ewm(span=50, min_periods=50, adjust=False).mean()
    ref = ema50.combine_first(d_df["Close"].ewm(span=20, min_periods=1, adjust=False).mean())
    c, r, r_prev = float(d_df["Close"].iloc[-1]), float(ref.iloc[-1]), float(ref.iloc[-4])
    return "up" if (c >= r and r >= r_prev) else ("down" if (c < r and r < r_prev) else "sideways")


def align_prior_daily_trend(work: pd.DataFrame, daily_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(work)
    if n == 0 or daily_df.empty:
        return np.full(n, np.nan), np.full(n, np.nan)
    d_df = daily_df[["Date", "Close"]].copy()
    d_df["d_day"] = d_df["Date"].dt.normalize().astype("datetime64[ns]")
    d_df = d_df.sort_values("Date").drop_duplicates(subset=["d_day"], keep="last").reset_index(drop=True)
    ema50 = d_df["Close"].ewm(span=50, min_periods=50, adjust=False).mean()
    d_df["d_ema"] = ema50.combine_first(d_df["Close"].ewm(span=20, min_periods=1, adjust=False).mean())
    left = pd.DataFrame({"row_id": np.arange(n), "bar_day": work["Date"].dt.normalize().astype("datetime64[ns]")})
    merged = pd.merge_asof(
        left, d_df[["d_day", "Close", "d_ema"]], left_on="bar_day", right_on="d_day",
        direction="backward", allow_exact_matches=False,
    ).sort_values("row_id")
    return merged["Close"].to_numpy(dtype="float64"), merged["d_ema"].to_numpy(dtype="float64")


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
    min_swing_pct = float(profile_cfg["min_swing_pct"])
    min_dip_pct = float(profile_cfg["min_dip_pct"])
    min_profit_pct = float(profile_cfg["min_profit_pct"])
    trail_mult = float(profile_cfg["trail_mult"])
    max_sl_pct = float(profile_cfg["max_sl_pct"])
    eff_shallow = min(shallow_dip, deep_dip - 5.0)
    eff_deep = max(deep_dip, shallow_dip + 5.0)

    work["FastEMA"] = work["Close"].ewm(span=int(profile_cfg["fast_len"]), adjust=False).mean()
    work["TrendEMA"] = work["Close"].ewm(span=int(profile_cfg["trend_len"]), adjust=False).mean()
    work["ATR"] = compute_atr_wilder(work, 14)
    work["RSI"] = compute_rsi_wilder(work["Close"], 14)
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

    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(2 * p_len, n):
        c = i - p_len
        if np.all(highs[c] > highs[c - p_len : c]) and np.all(highs[c] >= highs[c + 1 : i + 1]):
            ph[i] = highs[c]
        if np.all(lows[c] < lows[c - p_len : c]) and np.all(lows[c] <= lows[c + 1 : i + 1]):
            pl[i] = lows[c]

    prev_step_low = step_low = anchor_low = cycle_high = None
    step_low_bar = anchor_low_bar = cycle_high_bar = None
    staircase_broken = False
    hold_state = 0
    buy_px = stop_px = peak_ref = next_ext = highest_since = last_exit_px = None
    last_exit_bar: int | None = None
    last_bar_signal = ""

    stop_risk, stop_lock = np.full(n, np.nan), np.full(n, np.nan)
    book_line, ext_line = np.full(n, np.nan), np.full(n, np.nan)
    markers: list[dict[str, Any]] = []
    warmup = p_len * 2 + 25

    for i in range(n):
        c_o, c_h, c_l, c_c = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])
        atr_i, fast_i, trend_i, rsi_i = float(atrs[i]), float(fast_emas[i]), float(trend_emas[i]), float(rsis[i])
        rsi_prev = float(rsis[i - 1]) if i > 0 else np.nan
        atr_ok = np.isfinite(atr_i) and atr_i > 0.0

        if np.isfinite(pl[i]):
            pl_bar = i - p_len
            if step_low is not None:
                prev_step_low = step_low
            step_low, step_low_bar = float(pl[i]), pl_bar
            if anchor_low is None:
                anchor_low, anchor_low_bar, cycle_high, cycle_high_bar = step_low, pl_bar, c_h, i

        if np.isfinite(ph[i]):
            ph_bar = i - p_len
            is_stale = cycle_high_bar is not None and (i - cycle_high_bar) > 120
            if (staircase_broken or is_stale) and step_low is not None and step_low_bar is not None and ph_bar > step_low_bar and float(ph[i]) > step_low:
                anchor_low, anchor_low_bar, cycle_high, cycle_high_bar, staircase_broken = step_low, step_low_bar, float(ph[i]), ph_bar, False

        if anchor_low is not None:
            if cycle_high is None or c_h > cycle_high:
                cycle_high, cycle_high_bar = c_h, i
                if step_low is not None and step_low_bar is not None and step_low_bar > (anchor_low_bar or -1) and step_low < cycle_high and cycle_high > 0.0:
                    if ((cycle_high - step_low) / cycle_high) * 100.0 >= min_swing_pct * 0.7:
                        anchor_low, anchor_low_bar = step_low, step_low_bar
                staircase_broken = False
            elif atr_ok and c_c < anchor_low - atr_i * 0.5:
                staircase_broken = True

        wave_ok = anchor_low is not None and cycle_high is not None and atr_ok and cycle_high > anchor_low > 0.0
        if i > warmup and wave_ok and np.isfinite(trend_i) and np.isfinite(rsi_i) and np.isfinite(rsi_prev) and c_c > 0.0:
            assert anchor_low is not None and cycle_high is not None
            w_rng = cycle_high - anchor_low
            w_pct = (w_rng / cycle_high) * 100.0
            dip_top = cycle_high - w_rng * (eff_shallow / 100.0)
            dip_bot = cycle_high - w_rng * (eff_deep / 100.0)
            proj_hi = cycle_high + w_rng * 0.382
            c_rng = c_h - c_l
            c_pos = (c_c - c_l) / c_rng if c_rng > 0.0 else 0.5

            if hold_state == 1 and buy_px and stop_px and peak_ref and next_ext and highest_since:
                highest_since = max(highest_since, c_h)
                gain_pct = ((c_c - buy_px) / buy_px) * 100.0
                if c_h >= (peak_ref - atr_i * 0.40) and gain_pct >= min_profit_pct:
                    hold_state = 2
                    stop_px = max(stop_px, buy_px * 1.003, highest_since - atr_i * trail_mult)
                    last_bar_signal = "BOOK_HALF" if i == n - 1 else last_bar_signal
                    markers.append({
                        "bar_idx": i, "price": c_h + atr_i * 0.35, "text": "BOOK 50%", "symbol": "triangle-down",
                        "color": "#FF9100", "textpos": "top center",
                        "hover": f"<b>BOOK 50%</b><br>Entry: {fmt_price(buy_px, currency)} → {fmt_price(c_c, currency)}<br>{fmt_pnl(buy_px, c_c, currency)}<br>Trail floor: {fmt_price(stop_px, currency)}",
                    })
                elif c_c < stop_px:
                    last_exit_px, last_exit_bar = c_c, i
                    last_bar_signal = "EXIT_SL" if i == n - 1 else last_bar_signal
                    markers.append({
                        "bar_idx": i, "price": c_h + atr_i * 0.35, "text": "EXIT SL", "symbol": "x",
                        "color": "#B71C1C", "textpos": "top center",
                        "hover": f"<b>SAFETY EXIT (SL)</b><br>Entry: {fmt_price(buy_px, currency)} → {fmt_price(c_c, currency)}<br>{fmt_pnl(buy_px, c_c, currency)}",
                    })
                    hold_state, buy_px, stop_px, peak_ref, next_ext, highest_since = 0, None, None, None, None, None

            elif hold_state == 2 and buy_px and stop_px and peak_ref and next_ext and highest_since:
                highest_since = max(highest_since, c_h)
                stop_px = max(stop_px, highest_since - atr_i * trail_mult, fast_i - atr_i * 0.45)
                hit_ext = c_h >= next_ext and (c_c < c_o or rsi_i >= 72.0)
                hit_stall = (peak_ref - atr_i * 0.35) <= highest_since <= (peak_ref + atr_i * 0.45) and c_c < c_o and c_pos <= 0.38 and rsi_i < rsi_prev and c_c > buy_px * 1.01
                if hit_ext or hit_stall or c_c < stop_px:
                    in_prof = c_c > buy_px * 1.005
                    last_exit_px, last_exit_bar = c_c, i
                    last_bar_signal = "SELL_HIGH" if i == n - 1 else last_bar_signal
                    markers.append({
                        "bar_idx": i, "price": c_h + atr_i * 0.35,
                        "text": "SELL HIGH" if in_prof else "EXIT BE", "symbol": "triangle-down",
                        "color": "#D50000" if in_prof else "#FFD54F", "textpos": "top center",
                        "hover": f"<b>SELL REMAINING 50%</b><br>Entry: {fmt_price(buy_px, currency)} → {fmt_price(c_c, currency)}<br>{fmt_pnl(buy_px, c_c, currency)}",
                    })
                    hold_state, buy_px, stop_px, peak_ref, next_ext, highest_since = 0, None, None, None, None, None

            cooldown_ok = last_exit_bar is None or (i - last_exit_bar) >= 3
            dip_pct = ((cycle_high - c_c) / cycle_high) * 100.0
            room_pct = ((cycle_high - c_c) / c_c) * 100.0
            d_ok = (not np.isfinite(d_closes[i])) or (not np.isfinite(d_emas[i])) or float(d_closes[i]) >= float(d_emas[i]) * 0.985
            trend_ok = (not only_up) or (c_c >= trend_i * 0.985 and d_ok)
            in_box = c_l <= (dip_top + atr_i * 0.25) and c_c >= min(dip_bot, anchor_low)
            early_ok = allow_early and fast_i > trend_i and c_l <= (fast_i + atr_i * 0.20) and c_c > fast_i
            bounce = c_c > c_o and c_pos >= 0.55 and c_rng >= atr_i * 0.40 and rsi_i > rsi_prev and rsi_i < 64.0
            if hold_state == 0 and cooldown_ok and not staircase_broken and w_pct >= min_swing_pct and dip_pct >= min_dip_pct and room_pct >= min_profit_pct and trend_ok and c_c > anchor_low and (in_box or early_ok) and bounce:
                rec_low = float(np.min(lows[max(0, i - 4) : i + 1]))
                final_sl = max(min(rec_low - atr_i * 0.45, c_c - atr_i * 1.2), c_c * (1.0 - max_sl_pct / 100.0))
                hold_state, buy_px, stop_px, peak_ref, next_ext, highest_since = 1, c_c, final_sl, cycle_high, proj_hi, c_h
                last_bar_signal = "BUY_DIP" if i == n - 1 else last_bar_signal
                vol_note = f"{vols[i] / vol_avgs[i]:.1f}x avg vol" if np.isfinite(vol_avgs[i]) and vol_avgs[i] > 0 else "strong close"
                markers.append({
                    "bar_idx": i, "price": c_l - atr_i * 0.35, "text": "BUY DIP", "symbol": "triangle-up",
                    "color": "#00C853", "textpos": "bottom center",
                    "hover": f"<b>BUY DIP</b><br>Dip {dip_pct:.1f}% off {fmt_price(cycle_high, currency)} ({vol_note})<br>Entry: {fmt_price(buy_px, currency)} | Stop: {fmt_price(stop_px, currency)}<br>Book 50% near: {fmt_price(peak_ref - atr_i * 0.25, currency)} | Target: {fmt_price(next_ext, currency)}",
                })

        if hold_state != 0 and stop_px is not None and buy_px is not None:
            if hold_state == 2 and stop_px >= buy_px:
                stop_lock[i] = stop_px
            else:
                stop_risk[i] = stop_px
            if hold_state == 1 and peak_ref is not None:
                book_line[i] = peak_ref
            elif hold_state == 2 and next_ext is not None:
                ext_line[i] = next_ext

    work["StopRisk"], work["StopLock"], work["BookLine"], work["ExtLine"] = stop_risk, stop_lock, book_line, ext_line
    last_atr = float(atrs[-1]) if n > 0 else np.nan
    valid = n > 0 and anchor_low is not None and cycle_high is not None and np.isfinite(last_atr) and last_atr > 0.0 and cycle_high > anchor_low
    state: dict[str, Any] = {
        "work": work, "markers": markers, "wave_valid": valid, "eff_shallow": eff_shallow, "eff_deep": eff_deep,
        "clamped_dips": (eff_shallow != shallow_dip) or (eff_deep != deep_dip),
        "anchor_low": anchor_low, "anchor_low_bar": anchor_low_bar, "cycle_high": cycle_high,
        "staircase_broken": staircase_broken,
        "making_hl": step_low is not None and prev_step_low is not None and step_low > prev_step_low,
        "hold_state": hold_state, "buy_px": buy_px, "stop_px": stop_px, "next_ext": next_ext,
        "last_exit_px": last_exit_px, "last_bar_signal": last_bar_signal, "min_profit_pct": min_profit_pct,
        "last_atr": last_atr,
    }
    if valid and anchor_low is not None and cycle_high is not None:
        w_rng = cycle_high - anchor_low
        d_top = cycle_high - w_rng * (eff_shallow / 100.0)
        s_bot = max(cycle_high - last_atr * 0.40, d_top)
        state.update({
            "dip_top": d_top, "dip_mid": cycle_high - w_rng * 0.50,
            "dip_bot": cycle_high - w_rng * (eff_deep / 100.0),
            "sell_bot": s_bot, "sell_top": max(cycle_high + last_atr * 0.15, s_bot),
        })
    return state


# ============================================================================
# 6. RISK COCKPIT ENGINE (THROTTLE, SCANNER, DELIVERY COSTS, DIGEST)
# ============================================================================
def calculate_delivery_charges(
    qty: int,
    entry: float,
    exit_px: float,
    brokerage_per_order: float = 0.0,
    dp_charge: float = 15.34,
    is_bse: bool = False,
) -> dict[str, float]:
    if qty <= 0 or entry <= 0.0 or exit_px <= 0.0:
        return {"brokerage": 0.0, "stt": 0.0, "exch_txn": 0.0, "sebi": 0.0, "gst": 0.0, "stamp": 0.0, "dp": 0.0, "total": 0.0}
    buy_val = qty * entry
    sell_val = qty * exit_px
    turnover = buy_val + sell_val
    brokerage = 2.0 * max(0.0, brokerage_per_order)
    stt = float(round_half_up(buy_val * 0.001) + round_half_up(sell_val * 0.001))
    exch_txn = turnover * (0.0000375 if is_bse else 0.0000307)
    sebi = turnover * 0.000001
    gst = 0.18 * (brokerage + exch_txn + sebi)
    stamp = buy_val * 0.00015
    dp = max(0.0, dp_charge)
    total = brokerage + stt + exch_txn + sebi + gst + stamp + dp
    return {"brokerage": brokerage, "stt": stt, "exch_txn": exch_txn, "sebi": sebi, "gst": gst, "stamp": stamp, "dp": dp, "total": total}


def compute_relative_strength(stock_df: pd.DataFrame, nifty_df: pd.DataFrame | None) -> float | None:
    if nifty_df is None or stock_df.empty or nifty_df.empty:
        return None
    s = stock_df.set_index("Date")["Close"]
    n = nifty_df.set_index("Date")["Close"]
    common = s.index.intersection(n.index).sort_values()
    if len(common) < 21:
        return None
    lb = min(63, len(common) - 1)
    s0, s1 = float(s.loc[common[-lb - 1]]), float(s.loc[common[-1]])
    n0, n1 = float(n.loc[common[-lb - 1]]), float(n.loc[common[-1]])
    if s0 <= 0.0 or n0 <= 0.0:
        return None
    return ((s1 / s0) - (n1 / n0)) * 100.0


def scan_watchlist_stock(
    ticker: str,
    sector: str,
    df: pd.DataFrame,
    nifty_df: pd.DataFrame | None,
    hide_low_rr: bool,
) -> dict[str, Any] | None:
    if len(df) < 40:
        return None
    work = df.sort_values("Date").reset_index(drop=True)
    min_p50 = 50 if len(work) >= 55 else 40
    ema20 = work["Close"].ewm(span=20, min_periods=15, adjust=False).mean()
    ema50 = work["Close"].ewm(span=50, min_periods=min_p50, adjust=False).mean()
    atr = compute_atr_wilder(work, 14)

    close = float(work["Close"].iloc[-1])
    e20 = float(ema20.iloc[-1])
    e50 = float(ema50.iloc[-1])
    atr14 = float(atr.iloc[-1])
    if not all(np.isfinite(x) and x > 0.0 for x in (close, e20, e50, atr14)):
        return None

    weekly = (
        work.set_index("Date")
        .resample("W-FRI")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    if len(weekly) >= 10:
        wk_ema20 = float(weekly["Close"].ewm(span=20, min_periods=10, adjust=False).mean().iloc[-1])
        weekly_up = float(weekly["Close"].iloc[-1]) >= wk_ema20
    else:
        weekly_up = close >= e50

    ceiling = float(work["High"].tail(40).max())
    recent_low_20 = float(work["Low"].tail(20).min())
    candidates = [v for v in (e20, e50, recent_low_20) if v <= close * 1.015]
    floor_lvl = max(candidates) if candidates else recent_low_20
    stop_loss = max(0.05, min(floor_lvl, close) - 0.5 * atr14)
    risk = max(close - stop_loss, 0.05)
    dist_floor_pct = ((close - floor_lvl) / close) * 100.0
    dist_ceil_pct = ((ceiling - close) / close) * 100.0
    rr_ratio = max(0.0, (ceiling - close) / risk) if ceiling > close else 0.0

    v5 = float(work["Volume"].tail(5).mean())
    v20 = float(work["Volume"].tail(20).mean())
    if v20 <= 0.0:
        vol_read = "N/A"
    elif v5 / v20 < 0.90:
        vol_read = "Quiet dip"
    elif v5 / v20 > 1.20:
        vol_read = "Heavy vol"
    else:
        vol_read = "Normal"

    rs_pct = compute_relative_strength(work, nifty_df)
    low_rr_filtered = False

    if close < e50 * 0.985 or (e20 < e50 and not weekly_up):
        bucket = "Broken / Downtrend"
        note_reason = "Below main 50-day trend — skip falling stocks."
    elif weekly_up and close >= e50 * 0.985 and e20 >= e50 and -1.5 <= dist_floor_pct <= 2.0 and dist_ceil_pct >= 2.0:
        if hide_low_rr and rr_ratio < 1.5:
            bucket = "Extended / At Ceiling"
            low_rr_filtered = True
            note_reason = f"Near floor, but reward-to-risk is tight ({rr_ratio:.1f}:1 < 1.5:1)."
        else:
            bucket = "In Buy Zone"
            note_reason = "Resting near rising support inside an active uptrend."
    elif weekly_up and close >= e50 * 0.985 and 2.0 < dist_floor_pct <= 4.5 and dist_ceil_pct >= 1.5:
        bucket = "Approaching"
        note_reason = f"Uptrend intact, {dist_floor_pct:.1f}% above support — wait for dip."
    else:
        bucket = "Extended / At Ceiling"
        note_reason = (
            "Right under the recent ceiling — avoid chasing fresh."
            if dist_ceil_pct < 2.0
            else f"Stretched {dist_floor_pct:.1f}% above support — wait for pullback."
        )

    return {
        "ticker": ticker,
        "stock": short_symbol(ticker),
        "sector": sector,
        "bucket": bucket,
        "low_rr_filtered": low_rr_filtered,
        "close": close,
        "ema20": e20,
        "ema50": e50,
        "above_20": close >= e20,
        "above_50": close >= e50,
        "weekly_up": weekly_up,
        "floor": floor_lvl,
        "buy_low": floor_lvl * 0.992,
        "buy_high": floor_lvl * 1.012,
        "stop_loss": stop_loss,
        "ceiling": ceiling,
        "dist_floor_pct": dist_floor_pct,
        "dist_ceil_pct": dist_ceil_pct,
        "rr": rr_ratio,
        "vol_read": vol_read,
        "rs_pct": rs_pct,
        "reason": note_reason,
        "last_date": work["Date"].iloc[-1].strftime("%d %b %Y"),
    }


def compute_market_throttle(
    nifty_df: pd.DataFrame | None,
    scanned: list[dict[str, Any]],
    global_quotes: dict[str, dict[str, float | bool]],
    monthly_dd_pct: float,
) -> dict[str, Any]:
    vix_val = float(global_quotes["India VIX"]["price"]) if global_quotes["India VIX"]["available"] else None
    nifty_above_50 = True
    nifty_50_rising = True
    nifty_note = "Nifty 50 N/A"
    if nifty_df is not None and len(nifty_df) >= 55:
        e50 = nifty_df["Close"].ewm(span=50, min_periods=50, adjust=False).mean()
        nc, ne, ne_prev = float(nifty_df["Close"].iloc[-1]), float(e50.iloc[-1]), float(e50.iloc[-6])
        nifty_above_50 = nc >= ne
        nifty_50_rising = ne >= ne_prev
        nifty_note = f"Nifty {nc:,.0f} ({'above' if nifty_above_50 else 'below'} {'rising' if nifty_50_rising else 'falling'} 50 EMA)"

    pct_20 = (sum(1 for r in scanned if r["above_20"]) / len(scanned) * 100.0) if scanned else 50.0
    pct_50 = (sum(1 for r in scanned if r["above_50"]) / len(scanned) * 100.0) if scanned else 50.0

    shocks: list[str] = []
    for label, thresh in (("Brent Crude", 3.0), ("NYMEX Crude", 3.0), ("Gold COMEX", 2.0), ("Silver COMEX", 2.5), ("Dollar Index", 0.7), ("USD-INR", 0.5)):
        q = global_quotes[label]
        if has_valid_delta(q) and abs(float(q["change"])) >= thresh:
            shocks.append(f"{label} {float(q['change']):+.1f}%")

    if (vix_val is not None and vix_val >= 20.0) or ((not nifty_above_50) and (not nifty_50_rising)) or pct_50 < 35.0:
        tier, color, base_risk = "RED — Defensive / Mostly Cash", "#FF5252", 0.25
    elif (vix_val is not None and vix_val >= 15.0) or (not nifty_above_50) or pct_50 < 55.0:
        tier, color, base_risk = "AMBER — Selective Half Size", "#FFD54F", 0.50
    else:
        tier, color, base_risk = "GREEN — Normal Size", "#00E676", 1.00

    breaker_on = monthly_dd_pct <= -3.0
    eff_risk = round(base_risk * 0.5, 2) if breaker_on else base_risk
    return {
        "tier": tier, "color": color, "base_risk": base_risk, "eff_risk": eff_risk,
        "breaker_on": breaker_on, "monthly_dd_pct": monthly_dd_pct,
        "vix": vix_val, "nifty_note": nifty_note, "pct_20": pct_20, "pct_50": pct_50,
        "shocks": shocks,
    }


def vix_regime_label(vix_val: Any) -> str:
    if vix_val is None or not np.isfinite(float(vix_val)):
        return "Not recorded"
    v = float(vix_val)
    if v < 15.0:
        return "Calm (< 15)"
    if v < 20.0:
        return "Bumpy (15–20)"
    return "Stormy (≥ 20)"


def compute_rule_break_stats(
    closed_df: pd.DataFrame,
    brokerage: float,
    dp_charge: float,
) -> tuple[int, float, int]:
    if closed_df.empty:
        return 0, 0.0, 0
    broken = closed_df[closed_df["followed_rules"] == 0]
    total_broken = len(broken)
    compared = 0
    leak_sum = 0.0
    for _, row in broken.iterrows():
        outcome = str(row.get("planned_outcome", "UNKNOWN")).upper()
        if outcome not in {"TARGET", "STOP", "BREAKEVEN"}:
            continue
        entry = float(row["entry_price"])
        sim_exit = float(row["planned_target"]) if outcome == "TARGET" else (float(row["planned_sl"]) if outcome == "STOP" else entry)
        qty = int(row["qty"])
        is_bse = str(row["ticker"]).endswith(".BO")
        chg = calculate_delivery_charges(qty, entry, sim_exit, brokerage, dp_charge, is_bse)["total"]
        sim_net = (sim_exit - entry) * qty - chg
        leak_sum += float(row["net_pnl"]) - sim_net
        compared += 1
    return total_broken, leak_sum, compared


def build_daily_digest(
    candidates: list[dict[str, Any]],
    event_map: dict[str, str],
    throttle: dict[str, Any],
    macro_warnings: list[str],
    now_ist_str: str,
) -> tuple[pd.DataFrame, str]:
    size_phrase = (
        "quarter/tiny size (or skip)"
        if throttle["eff_risk"] <= 0.25
        else ("half size" if throttle["eff_risk"] <= 0.50 else "normal size")
    )
    rows: list[dict[str, str]] = []
    for r in candidates:
        ev = event_map.get(r["ticker"], "Clear")
        rs_txt = f" ({r['rs_pct']:+.1f}% vs Nifty)" if r["rs_pct"] is not None else ""
        vol_txt = f" on {r['vol_read'].lower()}" if r["vol_read"] != "N/A" else ""
        if ev != "Clear":
            action_note = f"Uptrending{rs_txt}, but {ev} is close. Skip fresh entry or wait until after the event."
        elif r["bucket"] == "In Buy Zone":
            action_note = (
                f"Uptrending{rs_txt}, near support{vol_txt}. If live broker price holds above "
                f"₹{r['floor']:,.1f} after 9:35 AM, plan a {size_phrase} entry with stop at ₹{r['stop_loss']:,.1f}."
            )
        else:
            action_note = (
                f"Uptrending{rs_txt}, {r['dist_floor_pct']:.1f}% above support. "
                f"Set an alert near ₹{r['buy_high']:,.1f} and wait — do not chase now."
            )
        rows.append({
            "Stock": r["stock"],
            "Sector": r["sector"],
            "Status": "🟢 In Buy Zone" if r["bucket"] == "In Buy Zone" else "🟡 Approaching",
            "Last Price": f"₹{r['close']:,.2f}",
            "Buy Zone": f"₹{r['buy_low']:,.1f} – ₹{r['buy_high']:,.1f}",
            "Safety Stop": f"₹{r['stop_loss']:,.2f}",
            "Ceiling Target": f"₹{r['ceiling']:,.2f}",
            "Reward : Risk": f"{r['rr']:.1f} : 1",
            "Event Check": ev,
            "Simple Action Note": action_note,
        })

    if not rows:
        rows.append({
            "Stock": "—", "Sector": "—", "Status": "⏸️ Stand Down",
            "Last Price": "—", "Buy Zone": "—", "Safety Stop": "—",
            "Ceiling Target": "—", "Reward : Risk": "—",
            "Event Check": " | ".join(macro_warnings) if macro_warnings else "Clear",
            "Simple Action Note": "No clean setups passed your filter today. Stay in cash, protect existing stops, and re-check after tomorrow's close.",
        })

    digest_df = pd.DataFrame(rows)
    header_lines = [
        f"DAILY SWING DIGEST — {now_ist_str}",
        f"Throttle: {throttle['tier']} | Suggested Risk/Trade: {throttle['eff_risk']:.2f}%",
        f"Macro Events (next 5 trading days): {', '.join(macro_warnings) if macro_warnings else 'None'}",
        "-" * 72,
    ]
    for row in rows:
        if row["Stock"] == "—":
            header_lines.append(row["Simple Action Note"])
        else:
            header_lines.append(
                f"{row['Status']} {row['Stock']} ({row['Sector']}) @ {row['Last Price']} | "
                f"Buy: {row['Buy Zone']} | SL: {row['Safety Stop']} | Tgt: {row['Ceiling Target']} "
                f"({row['Reward : Risk']}) | Event: {row['Event Check']}\n  -> {row['Simple Action Note']}"
            )
    return digest_df, "\n".join(header_lines)


# ============================================================================
# 7. UI RENDERERS
# ============================================================================
def render_metric(col: Any, label: str, quote: dict[str, float | bool], prefix: str = "", decimals: int = 2, delta_color: str = "normal") -> None:
    if not quote["available"]:
        col.metric(label, "N/A", "Unavailable", delta_color="off")
        return
    val_str = f"{prefix}{float(quote['price']):,.{decimals}f}"
    if quote["single_point"]:
        col.metric(label, val_str, "1 session only", delta_color="off")
        return
    col.metric(label, val_str, f"{float(quote['change']):+.2f}%", delta_color=delta_color)


def render_global_pulse_tab(quotes: dict[str, dict[str, float | bool]]) -> None:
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
    st.caption("All commodities are shown in raw native USD with zero USD-to-INR conversion or duty adjustments.")

    st.subheader("🇺🇸 US Equity Indices")
    r3 = st.columns(3)
    render_metric(r3[0], "Dow Jones (^DJI)", quotes["Dow Jones"], decimals=0)
    render_metric(r3[1], "S&P 500 (^GSPC)", quotes["S&P 500"], decimals=0)
    render_metric(r3[2], "Nasdaq (^IXIC)", quotes["Nasdaq"], decimals=0)

    st.divider()
    mood = build_global_mood_summary(quotes)
    bullet_html = "".join(f"<li>{html.escape(b)}</li>" for b in mood["bullets"])
    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {mood["color"]};">'
        f'<h3 style="color: {mood["color"]};">🗣️ Overall Market Mood: {html.escape(mood["headline"])}</h3>'
        f"<ul>{bullet_html}</ul>"
        f"<p><b>Simple takeaway:</b> {html.escape(mood['takeaway'])}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.caption("Auto-generated summary from delayed Yahoo Finance macro data — use as a weather check, not a buy/sell trigger.")


def build_candlestick_chart(
    df: pd.DataFrame,
    ticker: str,
    interval: str,
    vwap_label: str,
    height: int = 540,
    r1: float | None = None,
    s1: float | None = None,
) -> go.Figure:
    chart_df = df.tail(140).copy()
    x_labels = format_x_labels(chart_df["Date"], interval)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=x_labels, open=chart_df["Open"], high=chart_df["High"],
            low=chart_df["Low"], close=chart_df["Close"], name="Price",
        )
    )
    if chart_df["VWAP"].notna().any():
        fig.add_trace(go.Scatter(x=x_labels, y=chart_df["VWAP"], line={"color": "#AB47BC", "width": 2}, name=vwap_label))
    fig.add_trace(go.Scatter(x=x_labels, y=chart_df["EMA9"], line={"color": "#00E5FF", "width": 1.3}, name="9 EMA"))
    fig.add_trace(go.Scatter(x=x_labels, y=chart_df["EMA21"], line={"color": "#FF9100", "width": 1.3}, name="21 EMA"))
    if r1 is not None and np.isfinite(r1):
        fig.add_hline(y=r1, line_dash="dot", line_color="rgba(255, 82, 82, 0.75)", annotation_text="R1")
    if s1 is not None and np.isfinite(s1):
        fig.add_hline(y=s1, line_dash="dot", line_color="rgba(0, 230, 118, 0.75)", annotation_text="S1")
    fig.update_layout(
        title={"text": f"{ticker} — {interval} candles (gaps hidden)", "font": {"size": 14}},
        xaxis={"type": "category", "nticks": 8, "rangeslider": {"visible": False}},
        height=height, template="plotly_dark", margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def render_timeframe_badge(df: pd.DataFrame, interval: str, period: str) -> None:
    summary, mismatch = inspect_timeframe(df, interval, period)
    st.caption(
        f"{summary} · Indicators & candles update with this timeframe; latest price and Daily Floor Pivots stay anchored to the daily session."
    )
    if mismatch:
        st.warning(f"Yahoo Finance returned a different bar spacing than requested (`{interval}`). Check the detected step above.")


def render_decisive_analyzer_tab(
    ticker: str,
    df: pd.DataFrame,
    vwap_label: str,
    pivots: dict[str, float] | None,
    pivot_note: str,
    currency: str,
    interval: str,
    period: str,
) -> None:
    if len(df) < 2:
        st.error(f"Not enough `{interval}` candle data for {ticker}. Try a wider timeframe or verify the symbol.")
        return
    render_timeframe_badge(df, interval, period)

    cur, prev_close = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
    ema9, ema21 = float(df["EMA9"].iloc[-1]), float(df["EMA21"].iloc[-1])
    cur_vwap = float(df["VWAP"].iloc[-1]) if pd.notna(df["VWAP"].iloc[-1]) else None
    rsi_val = float(df["RSI"].iloc[-1]) if pd.notna(df["RSI"].iloc[-1]) else None
    last_vol, avg_vol = float(df["Volume"].iloc[-1]), float(df["Vol_Avg"].iloc[-1])
    has_vol = np.isfinite(avg_vol) and avg_vol > 0.0
    vol_ratio = (last_vol / avg_vol) if has_vol else None
    chg = cur - prev_close

    if not has_vol:
        v_title, v_action, v_color, v_meaning = "VOLUME N/A", "No volume feed", "#9E9E9E", "Zero volume returned (typical on spot indices)."
    elif chg > 0 and last_vol >= avg_vol:
        v_title, v_action, v_color, v_meaning = "ACCUMULATION", "Price UP + Heavy Volume", "#00E676", "Strong buying participation on the latest candle."
    elif chg > 0:
        v_title, v_action, v_color, v_meaning = "WEAK RALLY (Bull Trap Risk)", "Price UP + Low Volume", "#FFD54F", "Price climbed on light volume; avoid chasing blindly."
    elif chg < 0 and last_vol >= avg_vol:
        v_title, v_action, v_color, v_meaning = "DISTRIBUTION", "Price DOWN + Heavy Volume", "#FF5252", "Heavy selling pressure; avoid catching early dips."
    elif chg < 0:
        v_title, v_action, v_color, v_meaning = "WEAK SELL-OFF (Shake-out)", "Price DOWN + Low Volume", "#FF9100", "Pullback on lighter volume; watch if support holds."
    else:
        v_title, v_action, v_color, v_meaning = "NEUTRAL", "Unchanged Close", "#B0BEC5", "Flat close with no directional shift."

    ema_bull = ema9 > ema21
    if rsi_val is None:
        confluence = "Insufficient candles for RSI (14)."
    elif ema_bull and v_title == "ACCUMULATION" and rsi_val < 65.0:
        confluence = "**Bullish Confluence:** Fast EMA, volume expansion, and RSI align upward."
    elif (not ema_bull) and v_title == "DISTRIBUTION" and rsi_val > 35.0:
        confluence = "**Bearish Pressure:** Fast EMA is below 21 EMA with heavy-volume selling."
    elif rsi_val > 70.0 and v_title.startswith("WEAK RALLY"):
        confluence = "**Exhaustion Warning:** RSI > 70 while volume is fading."
    elif ema_bull and v_title.startswith("WEAK SELL-OFF"):
        confluence = "**Constructive Pullback:** Fast trend remains UP on a low-volume dip; watch support."
    else:
        confluence = "**Mixed Signals:** Trend, momentum, and volume are not fully aligned."

    cols = st.columns(6)
    cols[0].metric("Price", fmt_price(cur, currency))
    cols[1].metric(vwap_label, fmt_price(cur_vwap, currency))
    cols[2].metric(f"9 EMA ({interval})", fmt_price(ema9, currency))
    cols[3].metric(f"21 EMA ({interval})", fmt_price(ema21, currency))
    cols[4].metric(f"RSI 14 ({interval})", f"{rsi_val:.2f}" if rsi_val is not None else "N/A")
    cols[5].metric(f"Vol Ratio ({interval})", f"{vol_ratio:.2f}x" if vol_ratio is not None else "N/A")

    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {v_color};">'
        f'<h3 style="color: {v_color};">🔍 Phase ({html.escape(interval)}): {html.escape(v_title)}</h3>'
        f"<p><b>Technicals:</b> {html.escape(v_action)} — {html.escape(v_meaning)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.info(f"🧠 **Confluence Read:** {confluence}")
    st.divider()

    left, right = st.columns([1.6, 1.0])
    with left:
        st.subheader(f"📖 Reference Plan ({interval})")
        bias_bull = ema_bull if cur_vwap is None else (cur > cur_vwap)
        basis_lbl = "9/21 EMA" if cur_vwap is None else vwap_label
        if pivots is None:
            st.warning("Need at least one completed daily session for pivot levels.")
        elif bias_bull:
            nxt = find_next_target(cur, [(k, pivots[k]) for k in ("R1", "R2", "R3", "R4", "R5")], True)
            st.success(f"**Bias: UP** (above {basis_lbl}). Watch pullbacks near **9 EMA ({fmt_price(ema9, currency)})**.")
            st.write(f"1. **Support / Stop Ref:** **{fmt_price(pivots['S1'], currency)}** (S1)")
            st.write(f"2. **Next Resistance:** **{nxt[0]} ({fmt_price(nxt[1], currency)})**" if nxt else "2. **Next Resistance:** Above R5 (trail stop)")
        else:
            nxt = find_next_target(cur, [(k, pivots[k]) for k in ("S1", "S2", "S3", "S4", "S5")], False)
            st.error(f"**Bias: DOWN** (at/below {basis_lbl}). Watch rejections near **9 EMA ({fmt_price(ema9, currency)})**.")
            st.write(f"1. **Resistance / Stop Ref:** **{fmt_price(pivots['R1'], currency)}** (R1)")
            st.write(f"2. **Next Support:** **{nxt[0]} ({fmt_price(nxt[1], currency)})**" if nxt else "2. **Next Support:** Below S5 (trail stop)")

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
            st.caption("Confirm F&O eligibility and exchange strike intervals on your broker.")

        st.divider()
        st.subheader("📰 Latest News")
        news_lines = fetch_ticker_news(ticker, limit=5)
        st.markdown("\n".join(news_lines)) if news_lines else st.caption("No recent Yahoo Finance news available.")

    with right:
        st.subheader("🎯 Daily Floor Pivots")
        if pivots is not None:
            st.caption(pivot_note)
            for key in ("R5", "R4", "R3", "R2", "R1", "Pivot", "S1", "S2", "S3", "S4", "S5"):
                clr = "#FF5252" if key.startswith("R") else ("#00E676" if key.startswith("S") else "#E6EDF3")
                st.markdown(f"<p style='color:{clr}; font-size:16px; margin:3px 0;'><b>{key}:</b> {html.escape(fmt_price(pivots[key], currency))}</p>", unsafe_allow_html=True)

    st.divider()
    fig = build_candlestick_chart(df, ticker, interval, vwap_label, height=540)
    st.plotly_chart(fig, width="stretch", key=f"decisive_chart_{ticker}_{interval}")


def render_dynamic_trend_tab(
    ticker: str,
    df: pd.DataFrame,
    vwap_label: str,
    pivots: dict[str, float] | None,
    pivot_note: str,
    currency: str,
    interval: str,
    period: str,
) -> None:
    if df.empty:
        st.error(f"Could not fetch `{interval}` data for {ticker}.")
        return
    render_timeframe_badge(df, interval, period)

    cur = float(df["Close"].iloc[-1])
    cur_vwap = float(df["VWAP"].iloc[-1]) if pd.notna(df["VWAP"].iloc[-1]) else None
    e9, e21 = float(df["EMA9"].iloc[-1]), float(df["EMA21"].iloc[-1])

    if cur_vwap is None:
        if e9 > e21:
            trend, clr, logic, zone = "BULLISH (EMA ONLY) 🟢", "#00E676", f"9 EMA > 21 EMA on {interval} (VWAP N/A).", f"Pullbacks near 9 EMA ({fmt_price(e9, currency)})"
        elif e9 < e21:
            trend, clr, logic, zone = "BEARISH (EMA ONLY) 🔴", "#FF5252", f"9 EMA < 21 EMA on {interval} (VWAP N/A).", f"Rejections near 9 EMA ({fmt_price(e9, currency)})"
        else:
            trend, clr, logic, zone = "SIDEWAYS (CHOPPY) 🟡", "#FFD54F", "9 EMA and 21 EMA are flat.", "No Trade Zone"
    elif e9 > e21 and cur > cur_vwap:
        trend, clr = "BULLISH UPTREND 🟢", "#00E676"
        logic = f"Price is above {vwap_label} and 9 EMA is above 21 EMA on {interval}."
        zone = f"Pullbacks toward 9 EMA ({fmt_price(e9, currency)}) or {vwap_label} ({fmt_price(cur_vwap, currency)})."
    elif e9 < e21 and cur < cur_vwap:
        trend, clr = "BEARISH DOWNTREND 🔴", "#FF5252"
        logic = f"Price is below {vwap_label} and 9 EMA is below 21 EMA on {interval}."
        zone = f"Rallies toward 9 EMA ({fmt_price(e9, currency)}) or {vwap_label} ({fmt_price(cur_vwap, currency)})."
    else:
        trend, clr = "SIDEWAYS (CHOPPY) 🟡", "#FFD54F"
        logic = f"9 EMA, 21 EMA, and {vwap_label} disagree on {interval}. Wait for alignment."
        zone = "No Trade Zone"

    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {clr};">'
        f'<h3 style="color: {clr};">Market State ({html.escape(interval)}): {html.escape(trend)}</h3>'
        f"<p><b>Logic:</b> {html.escape(logic)}</p>"
        f"<p><b>Focus Zone:</b> {html.escape(zone)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Price", fmt_price(cur, currency))
    c2.metric(f"9 EMA ({interval})", fmt_price(e9, currency))
    c3.metric(f"21 EMA ({interval})", fmt_price(e21, currency))
    c4.metric(f"{vwap_label} ({interval})", fmt_price(cur_vwap, currency))

    st.divider()
    r1_val, s1_val = (pivots["R1"], pivots["S1"]) if pivots else (None, None)
    if pivots:
        st.subheader("🎯 Static Daily Floor Pivots")
        st.caption(pivot_note)
        cr, cc, cs = st.columns(3)
        with cr:
            st.markdown("<h4 style='color:#FF5252;'>Resistance</h4>", unsafe_allow_html=True)
            for k in ("R5", "R4", "R3", "R2", "R1"):
                st.write(f"**{k}:** {fmt_price(pivots[k], currency)}")
        with cc:
            st.markdown("<h4>Central Pivot</h4>", unsafe_allow_html=True)
            st.write(f"**P:** {fmt_price(pivots['Pivot'], currency)}")
        with cs:
            st.markdown("<h4 style='color:#00E676;'>Support</h4>", unsafe_allow_html=True)
            for k in ("S1", "S2", "S3", "S4", "S5"):
                st.write(f"**{k}:** {fmt_price(pivots[k], currency)}")

    st.divider()
    fig = build_candlestick_chart(df, ticker, interval, vwap_label, height=580, r1=r1_val, s1=s1_val)
    st.plotly_chart(fig, width="stretch", key=f"dynamic_trend_chart_{ticker}_{interval}")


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
        "Long-only staircase model (Buy Dip → Book 50% near peak → Trail runner → Repeat). "
        "Uses its own Holding Horizon selector below (independent of the sidebar timeframe)."
    )
    if duty_mult != 1.0:
        st.warning(f"Sidebar custom premium (+{duty_pct:.1f}%) is active — disable it when typing raw broker prices.")

    c1, c2, c3 = st.columns([1.4, 1.2, 1.0])
    speed = c1.selectbox("Holding Horizon", list(CYCLE_PROFILES.keys()), index=0, key="cycle_speed")
    my_status = c2.selectbox("Your Position (Optional)", ["Auto (Follow Chart)", "Yes — Holding", "No — Waiting in Cash"], key="cycle_status")
    my_price = c3.number_input(f"Buy / Last Sell ({currency}, 0=Auto)", min_value=0.0, value=0.0, step=0.5, key="cycle_ref_price")

    with st.expander("Adjust Dip Zone & Filter Rules"):
        o1, o2, o3, o4 = st.columns(4)
        shallow_dip = o1.number_input("Buy Zone Top (%)", 15.0, 50.0, 35.0, 1.0, key="cycle_shallow")
        deep_dip = o2.number_input("Buy Zone Bottom (%)", 45.0, 80.0, 62.0, 1.0, key="cycle_deep")
        only_up = o3.checkbox("Only Buy in Uptrend", value=True, key="cycle_only_up")
        allow_early = o4.checkbox("Allow Early Blue-Line Bounce", value=True, key="cycle_allow_early")

    pcfg = CYCLE_PROFILES[speed]
    c_int, c_per = str(pcfg["interval"]), str(pcfg["period"])
    cycle_raw = sidebar_raw_df if (c_int == sidebar_interval and c_per == PERIOD_MAP[sidebar_interval]) else load_ohlcv_series(ticker, c_per, c_int, tz_name)
    cycle_df = apply_duty_adjustment(cycle_raw, duty_mult)
    if cycle_df.empty:
        st.error(f"Could not fetch {c_int} candles for {ticker}.")
        return

    res = run_swing_cycle(cycle_df, daily_df, pcfg, shallow_dip, deep_dip, only_up, allow_early, currency)
    if not res["wave_valid"]:
        st.info(f"Not enough confirmed swing candles yet on `{c_int}` to build a staircase.")
        return

    work: pd.DataFrame = res["work"]
    cur, a_low, c_hi = float(work["Close"].iloc[-1]), float(res["anchor_low"]), float(res["cycle_high"])
    d_top, d_mid, d_bot = float(res["dip_top"]), float(res["dip_mid"]), float(res["dip_bot"])
    s_bot, s_top, hold_state, broken = float(res["sell_bot"]), float(res["sell_top"]), int(res["hold_state"]), bool(res["staircase_broken"])

    m_hold, m_cash = my_status == "Yes — Holding", my_status == "No — Waiting in Cash"
    holds = m_hold or (not m_cash and hold_state != 0)
    ref_ent = my_price if (m_hold and my_price > 0.0) else res["buy_px"]
    ref_ext = my_price if (m_cash and my_price > 0.0) else res["last_exit_px"]
    floor_ref = res["stop_px"] if (not m_hold and res["stop_px"] is not None) else a_low

    if holds:
        cpct = ((cur - ref_ent) / ref_ent) * 100.0 if (ref_ent and ref_ent > 0) else 0.0
        if res["last_bar_signal"] == "BOOK_HALF":
            act, clr, hint = "BOOK 50% PROFIT", "#FF9100", f"Near peak. Raise trail stop on rest to {fmt_price(floor_ref, currency)}."
        elif broken or cur < a_low:
            act, clr, hint = "CAUTION — FLOOR BROKEN", "#D50000", f"Closed under base floor ({fmt_price(a_low, currency)})."
        elif cur >= s_bot and (ref_ent is None or cpct >= float(res["min_profit_pct"])):
            act, clr, hint = "SELL / BOOK 50% ZONE", "#FF9100", f"Near recent high ({fmt_price(c_hi, currency)}). Book half and trail the rest."
        elif not m_hold and hold_state == 2:
            act, clr, hint = "HOLD 50% — RIDE HIGH", "#00BFA5", f"Trail floor {fmt_price(floor_ref, currency)} toward {fmt_price(res['next_ext'], currency)}."
        elif ref_ent is not None and cur >= ref_ent:
            act, clr, hint = "HOLD — IN PROFIT", "#00E676", f"Target book zone: {fmt_price(s_bot, currency)} – {fmt_price(c_hi, currency)}."
        else:
            act, clr, hint = "HOLD — WATCH FLOOR", "#90A4AE", f"Above safety floor ({fmt_price(floor_ref, currency)})."
    else:
        sig = res["last_bar_signal"]
        if sig == "BUY_DIP":
            act, clr, hint = "BUY DIP — CONFIRMED", "#00E676", f"Fresh bounce confirmed. Stop: {fmt_price(res['stop_px'], currency)}."
        elif sig == "SELL_HIGH":
            act, clr, hint = "JUST EXITED — WAIT", "#D50000", "Cycle completed on latest candle. Wait for next dip."
        elif sig == "EXIT_SL":
            act, clr, hint = "STOP-LOSS HIT — WAIT", "#B71C1C", "Wait for a fresh higher low before re-entering."
        elif broken:
            act, clr, hint = "WAIT — FLOOR BROKEN", "#AB47BC", f"Broke below {fmt_price(a_low, currency)}. Wait for a new floor."
        elif a_low <= cur <= d_top:
            act, clr, hint = "PREPARE TO BUY", "#00C853", "Inside green Buy Dip Zone. Wait for 1 strong green bounce candle."
        elif d_top < cur <= d_top + float(res["last_atr"]) * 0.7:
            act, clr, hint = "GETTING CLOSE TO BUY", "#00BFA5", f"Approaching green box top ({fmt_price(d_top, currency)})."
        elif cur >= s_bot:
            act, clr, hint = "DON'T CHASE — AT TOP", "#FF9100", f"Near peak ({fmt_price(c_hi, currency)}). Wait for pullback."
        else:
            act, clr, hint = "WAIT FOR DIP", "#78909C", f"Mid-range. Wait for {fmt_price(d_bot, currency)} – {fmt_price(d_top, currency)}."

    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {clr};"><h3 style="color:{clr};">ACTION: {html.escape(act)}</h3><p>{html.escape(hint)}</p></div>',
        unsafe_allow_html=True,
    )
    d_lbl = {"up": "Daily UP ↑", "down": "Daily DOWN ↓", "sideways": "Daily Flat →"}.get(get_completed_daily_trend(daily_df, exchange), "N/A")
    s_lbl = "Broken ↓" if broken else ("Higher Lows ↑" if res["making_hl"] else "Active Wave →")
    m = st.columns(5)
    m[0].metric("Price", fmt_price(cur, currency))
    m[1].metric("Staircase", s_lbl, d_lbl, delta_color="off")
    m[2].metric("Buy Dip Zone", f"{fmt_price(d_bot, currency, 0)}–{fmt_price(d_top, currency, 0)}")
    m[3].metric("New-High Target" if (not m_hold and hold_state == 2) else "Sell / Book Zone", fmt_price(res["next_ext"], currency) if (not m_hold and hold_state == 2) else f"{fmt_price(s_bot, currency, 0)}–{fmt_price(c_hi, currency, 0)}")
    if holds and ref_ent is not None:
        m[4].metric("Safety Floor", fmt_price(floor_ref, currency), fmt_pnl(ref_ent, cur, currency))
    elif (not holds) and ref_ext is not None and ref_ext > 0:
        m[4].metric("vs Last Sell", fmt_price(ref_ext, currency), fmt_pnl(ref_ext, cur, currency), delta_color="inverse")
    else:
        m[4].metric("Step Floor", fmt_price(a_low, currency))

    start_idx = max(0, len(work) - 150)
    cdf = work.iloc[start_idx:].copy()
    x_lbl = format_x_labels(cdf["Date"], c_int)
    fig = go.Figure([go.Candlestick(x=x_lbl, open=cdf["Open"], high=cdf["High"], low=cdf["Low"], close=cdf["Close"], name="Price")])
    fig.add_trace(go.Scatter(x=x_lbl, y=cdf["FastEMA"], line={"color": "#29B6F6", "width": 1.3}, name=f"{pcfg['fast_len']} EMA"))
    fig.add_trace(go.Scatter(x=x_lbl, y=cdf["TrendEMA"], line={"color": "#00C853" if cur >= float(work["TrendEMA"].iloc[-1]) else "#FF5252", "width": 2}, name=f"{pcfg['trend_len']} EMA"))
    for col_n, clr_n, dash_n, lbl_n in (("StopRisk", "#FF5252", "dash", "Stop"), ("StopLock", "#00E676", "solid", "Profit Trail"), ("BookLine", "#FF9100", "dot", "Book 50%"), ("ExtLine", "#00E5FF", "dot", "Runner Tgt")):
        if cdf[col_n].notna().any():
            fig.add_trace(go.Scatter(x=x_lbl, y=cdf[col_n], line={"color": clr_n, "width": 1.6, "dash": dash_n}, name=lbl_n))

    rel_left = min(len(x_lbl) - 1, max(0, (int(res["anchor_low_bar"]) if res["anchor_low_bar"] is not None else start_idx) - start_idx))
    x0, x1 = x_lbl[rel_left], x_lbl[-1]
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=d_bot, y1=d_top, fillcolor="rgba(0,200,83,0.18)", line={"color": "rgba(0,200,83,0.7)", "width": 1})
    fig.add_shape(type="line", x0=x0, x1=x1, y0=d_mid, y1=d_mid, line={"color": "rgba(105,240,174,0.55)", "width": 1, "dash": "dot"})
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=s_bot, y1=s_top, fillcolor="rgba(255,82,82,0.18)", line={"color": "rgba(255,82,82,0.7)", "width": 1})
    fig.add_shape(type="line", x0=x0, x1=x1, y0=a_low, y1=a_low, line={"color": "rgba(144,164,174,0.7)", "width": 1, "dash": "dash"})
    fig.add_annotation(x=x1, y=d_top, text="BUY DIP ZONE", showarrow=False, xanchor="right", yanchor="bottom", font={"color": "#B9F6CA", "size": 11})
    fig.add_annotation(x=x1, y=s_top, text="SELL / BOOK ZONE", showarrow=False, xanchor="right", yanchor="bottom", font={"color": "#FFCDD2", "size": 11})

    vis_m = [mk for mk in res["markers"] if mk["bar_idx"] >= start_idx]
    for key_t in ("BUY DIP", "BOOK 50%", "SELL HIGH", "EXIT BE", "EXIT SL"):
        grp = [mk for mk in vis_m if mk["text"] == key_t]
        if grp:
            fig.add_trace(go.Scatter(
                x=[x_lbl[mk["bar_idx"] - start_idx] for mk in grp], y=[mk["price"] for mk in grp],
                mode="markers+text", text=[mk["text"] for mk in grp], textposition=grp[0]["textpos"],
                textfont={"size": 10, "color": grp[0]["color"]},
                marker={"symbol": grp[0]["symbol"], "size": 11, "color": grp[0]["color"]},
                customdata=[mk["hover"] for mk in grp], hovertemplate="%{customdata}<extra></extra>", name=key_t,
            ))
    fig.update_layout(
        title={"text": f"{ticker} — {c_int} Swing Cycle", "font": {"size": 14}},
        xaxis={"type": "category", "nticks": 8, "rangeslider": {"visible": False}},
        height=560, template="plotly_dark", margin={"l": 0, "r": 0, "t": 40, "b": 0},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    st.plotly_chart(fig, width="stretch", key=f"swing_cycle_chart_{ticker}_{c_int}")


def render_risk_cockpit_tab(
    db_path: Path,
    global_quotes: dict[str, dict[str, float | bool]],
    now_ist: datetime,
) -> None:
    st.caption(
        "End-of-day decision filter and risk cockpit (Indian cash-equity delivery). "
        "No blinking monthly profit target — uses regime throttling, sector filtering, cost checks, and a trade journal."
    )
    today_ist = now_ist.date()

    if "cockpit_watchlist" not in st.session_state:
        st.session_state["cockpit_watchlist"] = db_get_setting(db_path, "watchlist", DEFAULT_WATCHLIST_TEXT)
    if "cockpit_capital" not in st.session_state:
        st.session_state["cockpit_capital"] = float(db_get_setting(db_path, "capital", "500000"))
    if "cockpit_max_heat" not in st.session_state:
        st.session_state["cockpit_max_heat"] = float(db_get_setting(db_path, "max_heat", "4.0"))
    if "cockpit_brokerage" not in st.session_state:
        st.session_state["cockpit_brokerage"] = float(db_get_setting(db_path, "brokerage", "0.0"))
    if "cockpit_dp" not in st.session_state:
        st.session_state["cockpit_dp"] = float(db_get_setting(db_path, "dp_charge", "15.34"))
    if "macro_events_df" not in st.session_state:
        st.session_state["macro_events_df"] = pd.DataFrame(DEFAULT_MACRO_EVENTS)

    watchlist = parse_watchlist(str(st.session_state["cockpit_watchlist"]))
    with st.spinner("Scanning multi-sector watchlist (daily closes)..."):
        data_map = fetch_watchlist_daily(tuple(sym for sym, _ in watchlist))

    trades_df = db_load_trades(db_path)
    open_df = trades_df[trades_df["status"] == "OPEN"].copy() if not trades_df.empty else trades_df.copy()
    closed_df = trades_df[trades_df["status"] == "CLOSED"].copy() if not trades_df.empty else trades_df.copy()

    capital = float(st.session_state["cockpit_capital"])
    ym_prefix = today_ist.strftime("%Y-%m")
    month_pnl = 0.0
    if not closed_df.empty:
        month_mask = closed_df["exit_date"].fillna("").astype(str).str.startswith(ym_prefix)
        month_pnl = float(closed_df.loc[month_mask, "net_pnl"].sum())
    monthly_dd_pct = (month_pnl / capital) * 100.0 if capital > 0.0 else 0.0

    # --- Controls for watchlist & RR filter ---
    hide_low_rr = st.checkbox("Hide Buy Zone stocks with Reward:Risk below 1.5 : 1", value=True, key="ck_hide_rr")
    nifty_df = data_map.get("^NSEI")
    scanned: list[dict[str, Any]] = []
    skipped: list[str] = []
    for sym, sec in watchlist:
        df_s = data_map.get(sym)
        row = scan_watchlist_stock(sym, sec, df_s, nifty_df, hide_low_rr) if df_s is not None else None
        if row is not None:
            scanned.append(row)
        else:
            skipped.append(short_symbol(sym))

    # --- MODULE 1: MARKET THROTTLE BAR ---
    throttle = compute_market_throttle(nifty_df, scanned, global_quotes, monthly_dd_pct)
    shock_txt = f" | ⚡ Shock flags: {', '.join(throttle['shocks'])}" if throttle["shocks"] else " | No macro shock flags"
    breaker_txt = (
        f"<p style='color:#FF8A80;'><b>🛑 Drawdown Circuit Breaker Active:</b> "
        f"This month's closed P&L is {fmt_price(month_pnl)} ({monthly_dd_pct:.2f}% ≤ -3.0%). "
        f"Suggested risk halved from {throttle['base_risk']:.2f}% to <b>{throttle['eff_risk']:.2f}%</b> per trade.</p>"
        if throttle["breaker_on"] else ""
    )
    vix_str = f"{throttle['vix']:.2f}" if throttle["vix"] is not None else "N/A"
    st.markdown(
        f'<div class="status-card" style="border-left: 8px solid {throttle["color"]};">'
        f'<h3 style="color:{throttle["color"]};">🚦 Market Throttle: {html.escape(throttle["tier"])} '
        f'→ Suggested Risk: {throttle["eff_risk"]:.2f}% / trade</h3>'
        f"<p>{html.escape(throttle['nifty_note'])} · India VIX: <b>{vix_str}</b> · "
        f"Watchlist Breadth ({len(scanned)} stocks): <b>{throttle['pct_20']:.0f}%</b> above 20 EMA, "
        f"<b>{throttle['pct_50']:.0f}%</b> above 50 EMA{html.escape(shock_txt)}</p>"
        f"{breaker_txt}</div>",
        unsafe_allow_html=True,
    )

    # --- MODULE 3 DATA PREP: MACRO & SHORTLIST EVENT SHIELD ---
    with st.expander("📅 Event & Gap Shield (Edit Macro Calendar & Watchlist)", expanded=False):
        ec1, ec2 = st.columns([1.15, 1.0])
        with ec1:
            st.markdown("**Upcoming Macro Events** *(flags alerts within 5 trading days)*")
            edited_ev = st.data_editor(
                st.session_state["macro_events_df"],
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key="macro_events_editor",
                column_config={
                    "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                    "event": st.column_config.TextColumn("Event"),
                    "impact": st.column_config.SelectboxColumn("Impact", options=["High", "Medium"]),
                },
            )
            st.session_state["macro_events_df"] = edited_ev
            check_stock_events = st.checkbox("Fetch Yahoo earnings / ex-dividend dates for shortlisted stocks (cached 6h)", value=True, key="ck_fetch_ev")
        with ec2:
            st.markdown("**Watchlist** *(format: `SYMBOL, Sector`, max 50)*")
            wl_draft = st.text_area("Edit Tickers", value=str(st.session_state["cockpit_watchlist"]), height=170, key="wl_editor_box")
            bc1, bc2 = st.columns(2)
            if bc1.button("Save Watchlist", width="stretch", key="btn_save_wl"):
                st.session_state["cockpit_watchlist"] = wl_draft
                db_set_setting(db_path, "watchlist", wl_draft)
                st.rerun()
            if bc2.button("Reset Default 24", width="stretch", key="btn_reset_wl"):
                st.session_state["cockpit_watchlist"] = DEFAULT_WATCHLIST_TEXT
                db_set_setting(db_path, "watchlist", DEFAULT_WATCHLIST_TEXT)
                st.rerun()

    macro_warnings: list[str] = []
    ev_df = st.session_state["macro_events_df"]
    if isinstance(ev_df, pd.DataFrame) and not ev_df.empty:
        for _, er in ev_df.iterrows():
            d_ts = pd.to_datetime(er.get("date"), errors="coerce")
            ev_name = str(er.get("event", "")).strip()
            if pd.isna(d_ts) or not ev_name:
                continue
            d_val = d_ts.date()
            if d_val >= today_ist:
                tdays = count_trading_days(today_ist, d_val)
                if tdays <= 5:
                    when = "next session" if tdays == 0 else (f"in {tdays}d")
                    macro_warnings.append(f"{ev_name} ({d_val.strftime('%d %b')}, {when})")
    if macro_warnings:
        st.warning(f"⚠️ **Upcoming Macro Event Risk (≤ 5 trading days):** {' · '.join(macro_warnings)} — consider half size.")

    buy_rows = sorted([r for r in scanned if r["bucket"] == "In Buy Zone"], key=lambda x: (x["rs_pct"] if x["rs_pct"] is not None else -999.0), reverse=True)
    app_rows = sorted([r for r in scanned if r["bucket"] == "Approaching"], key=lambda x: x["dist_floor_pct"])
    ext_rows = sorted([r for r in scanned if r["bucket"] == "Extended / At Ceiling"], key=lambda x: x["dist_floor_pct"])
    brk_rows = sorted([r for r in scanned if r["bucket"] == "Broken / Downtrend"], key=lambda x: x["dist_floor_pct"], reverse=True)

    shortlist = [*buy_rows, *app_rows]
    event_map: dict[str, str] = {}
    if check_stock_events:
        for r in shortlist[:12]:
            evs = fetch_symbol_events(r["ticker"], today_ist.isoformat())
            near = [(d, lbl, count_trading_days(today_ist, d)) for d, lbl in evs if count_trading_days(today_ist, d) <= 5]
            if near:
                d0, l0, td0 = near[0]
                event_map[r["ticker"]] = f"⚠️ {l0} {d0.strftime('%d %b')} ({'next' if td0 == 0 else f'{td0}d'})"
            else:
                event_map[r["ticker"]] = "Clear"

    # --- MODULE 2: MULTI-SECTOR WATCHLIST FUNNEL ---
    st.subheader("🔎 Multi-Sector Watchlist Funnel")
    low_rr_count = sum(1 for r in scanned if r["low_rr_filtered"])
    if low_rr_count:
        st.caption(f"{low_rr_count} stock(s) near support were moved to Extended because Reward:Risk is below 1.5 : 1.")
    if skipped:
        st.caption(f"Skipped (unavailable or < 40 daily bars): {', '.join(skipped)}")

    def _funnel_table(items: list[dict[str, Any]], show_ev: bool) -> None:
        if not items:
            st.info("No stocks in this bucket right now.")
            return
        tbl = []
        for r in items:
            rec = {
                "Stock": r["stock"],
                "Sector": r["sector"],
                "Close": f"₹{r['close']:,.2f}",
                "RS vs Nifty (3M)": f"{r['rs_pct']:+.1f}%" if r["rs_pct"] is not None else "N/A",
                "Floor (Support)": f"₹{r['floor']:,.1f} ({r['dist_floor_pct']:+.1f}%)",
                "Ceiling": f"₹{r['ceiling']:,.1f} (+{r['dist_ceil_pct']:.1f}%)",
                "R : R": f"{r['rr']:.1f} : 1",
                "Volume": r["vol_read"],
            }
            if show_ev:
                rec["Event Check"] = event_map.get(r["ticker"], "Not checked")
            rec["Why"] = r["reason"]
            tbl.append(rec)
        st.dataframe(pd.DataFrame(tbl), width="stretch", hide_index=True)

    ft1, ft2, ft3, ft4 = st.tabs([
        f"🟢 In Buy Zone ({len(buy_rows)})",
        f"🟡 Approaching ({len(app_rows)})",
        f"🟠 Extended / At Ceiling ({len(ext_rows)})",
        f"🔴 Broken / Downtrend ({len(brk_rows)})",
    ])
    with ft1:
        _funnel_table(buy_rows, True)
    with ft2:
        _funnel_table(app_rows, True)
    with ft3:
        _funnel_table(ext_rows, False)
    with ft4:
        st.caption("Kept separate so you are not tempted by falling stocks.")
        _funnel_table(brk_rows, False)

    if scanned:
        with st.expander("📈 Quick Clean S&R Chart Preview (Daily)", expanded=False):
            prev_choice = st.selectbox("Pick stock to preview", [r["ticker"] for r in [*shortlist, *ext_rows, *brk_rows]], format_func=short_symbol, key="ck_prev_sym")
            pr = next(r for r in scanned if r["ticker"] == prev_choice)
            pdf = data_map[prev_choice].tail(120).copy()
            px = format_x_labels(pdf["Date"], "1d")
            pfig = go.Figure([go.Candlestick(x=px, open=pdf["Open"], high=pdf["High"], low=pdf["Low"], close=pdf["Close"], name=pr["stock"])])
            pfig.add_trace(go.Scatter(x=px, y=pdf["Close"].ewm(span=20, adjust=False).mean(), line={"color": "#29B6F6", "width": 1.3}, name="20 EMA"))
            pfig.add_trace(go.Scatter(x=px, y=pdf["Close"].ewm(span=50, adjust=False).mean(), line={"color": "#00C853" if pr["above_50"] else "#FF5252", "width": 2}, name="50 EMA"))
            pfig.add_hrect(y0=pr["buy_low"], y1=pr["buy_high"], fillcolor="rgba(0,200,83,0.18)", line_width=0, annotation_text="Buy Zone")
            pfig.add_hline(y=pr["ceiling"], line_color="#FF5252", line_dash="dot", annotation_text="Ceiling")
            pfig.add_hline(y=pr["stop_loss"], line_color="#FF8A80", line_dash="dash", annotation_text="Stop")
            pfig.update_layout(xaxis={"type": "category", "nticks": 8, "rangeslider": {"visible": False}}, height=400, template="plotly_dark", margin={"l": 0, "r": 0, "t": 25, "b": 0})
            st.plotly_chart(pfig, width="stretch", key=f"ck_preview_{prev_choice}")

    st.divider()

    # --- MODULE 4: PRE-TRADE RISK TICKET ---
    st.subheader("🎫 Pre-Trade Risk Ticket (Pilot's Checklist)")
    if "tk_ticker" not in st.session_state:
        seed = shortlist[0] if shortlist else (scanned[0] if scanned else None)
        st.session_state["tk_ticker"] = seed["ticker"] if seed else "MCX.NS"
        st.session_state["tk_sector"] = seed["sector"] if seed else "Capital Markets"
        st.session_state["tk_entry"] = round(float(seed["close"]), 2) if seed else 4100.0
        st.session_state["tk_sl"] = round(float(seed["stop_loss"]), 2) if seed else 3980.0
        st.session_state["tk_target"] = round(max(float(seed["ceiling"]), float(seed["close"]) * 1.03), 2) if seed else 4300.0

    with st.expander("Account & Brokerage Defaults", expanded=False):
        sc1, sc2, sc3, sc4 = st.columns(4)
        new_cap = sc1.number_input("Account Capital (₹)", min_value=10000.0, value=capital, step=25000.0, key="cfg_cap_in")
        new_heat = sc2.number_input("Max Portfolio Heat (%)", min_value=1.0, max_value=15.0, value=float(st.session_state["cockpit_max_heat"]), step=0.5, key="cfg_heat_in")
        new_brk = sc3.number_input("Brokerage / Order (₹)", min_value=0.0, max_value=200.0, value=float(st.session_state["cockpit_brokerage"]), step=5.0, key="cfg_brk_in")
        new_dp = sc4.number_input("DP Sell Charge incl. GST (₹)", min_value=0.0, max_value=100.0, value=float(st.session_state["cockpit_dp"]), step=0.5, key="cfg_dp_in")
        if st.button("Save Account Defaults", key="btn_save_acct"):
            for k_state, k_db, val in (
                ("cockpit_capital", "capital", new_cap), ("cockpit_max_heat", "max_heat", new_heat),
                ("cockpit_brokerage", "brokerage", new_brk), ("cockpit_dp", "dp_charge", new_dp),
            ):
                st.session_state[k_state] = float(val)
                db_set_setting(db_path, k_db, str(val))
            st.rerun()

    if scanned:
        lc1, lc2 = st.columns([2.2, 1.0])
        pick_list = [*shortlist, *ext_rows, *brk_rows]
        picked_sym = lc1.selectbox(
            "Load levels from scanned watchlist",
            [r["ticker"] for r in pick_list],
            format_func=lambda s: f"{short_symbol(s)} ({next(r['sector'] for r in pick_list if r['ticker'] == s)} — {next(r['bucket'] for r in pick_list if r['ticker'] == s)})",
            key="tk_loader_sel",
        )
        lc2.write("")
        if lc2.button("⬇️ Load into Ticket", width="stretch", key="btn_load_tk"):
            chosen = next(r for r in pick_list if r["ticker"] == picked_sym)
            ent_v = max(0.05, round(float(chosen["close"]), 2))
            sl_v = max(0.05, round(min(float(chosen["stop_loss"]), ent_v * 0.99), 2))
            tgt_v = max(ent_v + 0.05, round(max(float(chosen["ceiling"]), ent_v + (ent_v - sl_v) * 1.5), 2))
            st.session_state["tk_ticker"] = chosen["ticker"]
            st.session_state["tk_sector"] = chosen["sector"]
            st.session_state["tk_entry"] = ent_v
            st.session_state["tk_sl"] = sl_v
            st.session_state["tk_target"] = tgt_v
            st.rerun()

    t1, t2, t3, t4, t5, t6 = st.columns([1.0, 1.1, 0.9, 0.9, 0.9, 0.8])
    tk_sym = t1.text_input("Ticker", key="tk_ticker").strip().upper()
    tk_sec = t2.text_input("Sector", key="tk_sector").strip() or "Other"
    tk_entry = float(t3.number_input("Entry (₹)", min_value=0.05, step=0.5, key="tk_entry"))
    tk_sl = float(t4.number_input("Stop-Loss (₹)", min_value=0.05, step=0.5, key="tk_sl"))
    tk_tgt = float(t5.number_input("Target (₹)", min_value=0.05, step=0.5, key="tk_target"))
    tk_risk_pct = float(t6.number_input("Risk %", min_value=0.1, max_value=5.0, value=float(throttle["eff_risk"]), step=0.1, key="tk_risk_pct"))

    brk_fee = float(st.session_state["cockpit_brokerage"])
    dp_fee = float(st.session_state["cockpit_dp"])
    max_heat_pct = float(st.session_state["cockpit_max_heat"])

    if tk_sl >= tk_entry:
        st.error("Stop-Loss must be lower than Entry price for a long delivery trade.")
    elif tk_tgt <= tk_entry:
        st.error("Target must be higher than Entry price.")
    else:
        risk_budget = capital * (tk_risk_pct / 100.0)
        risk_ps = tk_entry - tk_sl
        raw_qty = int(math.floor(risk_budget / risk_ps))
        max_cash_qty = int(math.floor(capital / tk_entry))
        qty = min(raw_qty, max_cash_qty)
        is_bse = tk_sym.endswith(".BO")
        cap_needed = qty * tk_entry
        chg_win = calculate_delivery_charges(qty, tk_entry, tk_tgt, brk_fee, dp_fee, is_bse)["total"]
        chg_loss = calculate_delivery_charges(qty, tk_entry, tk_sl, brk_fee, dp_fee, is_bse)["total"]
        gross_profit = qty * (tk_tgt - tk_entry)
        net_profit = gross_profit - chg_win
        net_loss = qty * risk_ps + chg_loss
        net_rr = (net_profit / net_loss) if net_loss > 0.0 else 0.0

        open_heat = float(((open_df["entry_price"] - open_df["planned_sl"]).clip(lower=0.0) * open_df["qty"]).sum()) if not open_df.empty else 0.0
        proj_heat_pct = ((open_heat + net_loss) / capital) * 100.0 if capital > 0.0 else 0.0

        km = st.columns(5)
        km[0].metric("Auto Quantity", f"{qty} shares", "Cash-capped" if raw_qty > max_cash_qty else f"Risk budget ₹{risk_budget:,.0f}", delta_color="off")
        km[1].metric("Capital Needed", f"₹{cap_needed:,.0f}", f"{(cap_needed / capital * 100.0):.0f}% of capital" if capital > 0 else "", delta_color="off")
        km[2].metric("Delivery Charges (Win)", f"₹{chg_win:,.0f}", f"Gross ₹{gross_profit:,.0f}", delta_color="off")
        km[3].metric("Net Profit / Net Risk", f"₹{net_profit:,.0f}", f"Risk ₹{net_loss:,.0f}", delta_color="off")
        km[4].metric("Post-Cost R : R", f"{net_rr:.2f} : 1", "Good ✓" if net_rr >= 1.5 else ("Tight ~" if net_rr >= 1.2 else "Skip ✗"), delta_color="off")

        if qty <= 0:
            st.warning("Calculated quantity is 0 — your stop-loss is wider than your rupee risk budget or share price exceeds capital.")
        if proj_heat_pct > max_heat_pct:
            st.error(f"🔥 **Portfolio Heat Cap Exceeded:** Projected open risk is **{proj_heat_pct:.2f}%** vs. your **{max_heat_pct:.1f}%** cap (Open: ₹{open_heat:,.0f} + New: ₹{net_loss:,.0f}).")
        else:
            st.caption(f"Portfolio Heat: Open ₹{open_heat:,.0f} → Projected **₹{open_heat + net_loss:,.0f} ({proj_heat_pct:.2f}% / {max_heat_pct:.1f}% cap)**.")

        if not open_df.empty:
            same_sec = open_df[open_df["sector"].str.lower() == tk_sec.lower()]["ticker"].tolist()
            if same_sec:
                st.warning(f"🔗 **Correlation Lock:** You already hold **{', '.join(short_symbol(s) for s in same_sec)}** in **{tk_sec}**. Avoid doubling sector risk.")

        if tk_sym in event_map and event_map[tk_sym] != "Clear":
            st.warning(f"📅 **Event Shield:** {short_symbol(tk_sym)} has **{event_map[tk_sym]}** — avoid full size.")
        if net_rr < 1.2 and qty > 0:
            st.warning("Post-cost Reward:Risk is below 1.2 : 1 after delivery STT/fees — safer to skip.")

        with st.form("log_open_trade_form", clear_on_submit=True):
            fc1, fc2, fc3 = st.columns([1.0, 1.2, 2.0])
            log_qty = int(fc1.number_input("Qty to Log", min_value=1, value=max(1, qty), step=1))
            log_setup = fc2.selectbox("Setup Type", SETUP_OPTIONS)
            log_notes = fc3.text_input("Entry Note (optional)", placeholder="e.g., Bounced off 20 EMA on quiet volume")
            if st.form_submit_button("➕ Log as Open Trade in Journal", width="stretch"):
                norm_sym, _ = resolve_ticker(tk_sym, "NSE (India)")
                ok = db_insert_trade(
                    db_path,
                    {
                        "ticker": norm_sym or tk_sym, "sector": tk_sec, "setup": log_setup,
                        "entry_date": today_ist.isoformat(), "qty": log_qty, "entry_price": tk_entry,
                        "planned_sl": tk_sl, "planned_target": tk_tgt, "entry_vix": throttle["vix"],
                        "status": "OPEN", "exit_date": None, "exit_price": None, "charges": 0.0,
                        "net_pnl": 0.0, "planned_outcome": "UNKNOWN", "followed_rules": 1, "notes": log_notes.strip(),
                    },
                )
                st.success("Trade logged.") if ok else st.error("Could not write trade to database.")
                if ok:
                    st.rerun()

    st.divider()

    # --- MODULE 5: THE TRUTH JOURNAL ---
    st.subheader("📒 The Truth Journal (Win-Rate Engine)")
    jt1, jt2, jt3 = st.tabs([f"Open Positions ({len(open_df)})", f"Closed Analytics ({len(closed_df)})", "Backup / Restore CSV"])

    with jt1:
        if open_df.empty:
            st.info("No open positions logged yet. Use the Pre-Trade Risk Ticket above to add one.")
        else:
            disp_o = open_df[["id", "entry_date", "ticker", "sector", "setup", "qty", "entry_price", "planned_sl", "planned_target", "entry_vix", "notes"]].copy()
            disp_o["risk_rs"] = ((disp_o["entry_price"] - disp_o["planned_sl"]).clip(lower=0.0) * disp_o["qty"]).round(0)
            st.dataframe(disp_o, width="stretch", hide_index=True)

            open_ids = open_df["id"].astype(int).tolist()
            with st.form("close_trade_form", clear_on_submit=True):
                cc1, cc2, cc3, cc4 = st.columns([1.2, 0.9, 1.1, 0.9])
                sel_id = int(cc1.selectbox("Trade to Close / Delete", open_ids, format_func=lambda tid: f"#{tid} {short_symbol(str(open_df.loc[open_df['id'] == tid, 'ticker'].iloc[0]))}"))
                ex_px = float(cc2.number_input("Actual Exit (₹)", min_value=0.05, value=100.0, step=0.5))
                p_out = cc3.selectbox("If Rules Held, Outcome", PLANNED_OUTCOMES, help="Optional — lets the journal calculate your rupee rule-break cost.")
                f_rules = cc4.checkbox("Followed Rules?", value=True)
                ex_note = st.text_input("Exit Note (optional)", placeholder="e.g., Hit ceiling / exited early out of fear")
                b_close, b_del = st.columns([2, 1])
                do_close = b_close.form_submit_button("✅ Close Trade (Auto-Deduct Delivery Charges)", width="stretch")
                do_del = b_del.form_submit_button("🗑️ Delete Entry", width="stretch")
                if do_close:
                    tr = open_df.loc[open_df["id"] == sel_id].iloc[0]
                    q_tr, ent_tr = int(tr["qty"]), float(tr["entry_price"])
                    chg = calculate_delivery_charges(q_tr, ent_tr, ex_px, brk_fee, dp_fee, str(tr["ticker"]).endswith(".BO"))["total"]
                    net = (ex_px - ent_tr) * q_tr - chg
                    merged_note = " | ".join(x for x in (str(tr["notes"] or "").strip(), ex_note.strip()) if x)
                    if db_close_trade(db_path, sel_id, today_ist.isoformat(), ex_px, chg, net, p_out, 1 if f_rules else 0, merged_note):
                        st.rerun()
                elif do_del:
                    if db_delete_trade(db_path, sel_id):
                        st.rerun()

    with jt2:
        if closed_df.empty:
            st.info("Log and close trades here to track real win rates by setup, VIX regime, and rule-break cost.")
        else:
            total_t = len(closed_df)
            wins = closed_df[closed_df["net_pnl"] > 0]
            losses = closed_df[closed_df["net_pnl"] <= 0]
            win_rate = (len(wins) / total_t) * 100.0
            tot_net = float(closed_df["net_pnl"].sum())
            avg_exp = tot_net / total_t
            n_brk, leak_rs, n_cmp = compute_rule_break_stats(closed_df, brk_fee, dp_fee)

            jm = st.columns(5)
            jm[0].metric("Closed Trades", str(total_t), f"{len(wins)}W / {len(losses)}L", delta_color="off")
            jm[1].metric("Win Rate", f"{win_rate:.1f}%")
            jm[2].metric("Total Net P&L", fmt_price(tot_net, decimals=0), f"This month: {monthly_dd_pct:+.1f}%", delta_color="off")
            jm[3].metric("Expectancy / Trade", fmt_price(avg_exp, decimals=0))
            jm[4].metric("Rule-Break Cost", fmt_price(leak_rs, decimals=0) if n_cmp > 0 else "N/A", f"{n_brk} broken ({n_cmp} scored)", delta_color="off")

            b1, b2 = st.columns(2)
            with b1:
                st.markdown("**Performance by Setup**")
                by_setup = closed_df.groupby("setup", as_index=False).agg(
                    Trades=("id", "count"),
                    Wins=("net_pnl", lambda s: int((s > 0).sum())),
                    Net_PnL=("net_pnl", "sum"),
                )
                by_setup["Win %"] = (by_setup["Wins"] / by_setup["Trades"] * 100.0).round(1)
                by_setup["Net_PnL"] = by_setup["Net_PnL"].round(0)
                st.dataframe(by_setup.rename(columns={"setup": "Setup", "Net_PnL": "Net P&L (₹)"}), width="stretch", hide_index=True)
            with b2:
                st.markdown("**Performance by India VIX Regime**")
                cdf_v = closed_df.copy()
                cdf_v["Regime"] = cdf_v["entry_vix"].apply(vix_regime_label)
                by_vix = cdf_v.groupby("Regime", as_index=False).agg(
                    Trades=("id", "count"),
                    Wins=("net_pnl", lambda s: int((s > 0).sum())),
                    Net_PnL=("net_pnl", "sum"),
                )
                by_vix["Win %"] = (by_vix["Wins"] / by_vix["Trades"] * 100.0).round(1)
                by_vix["Net_PnL"] = by_vix["Net_PnL"].round(0)
                st.dataframe(by_vix.rename(columns={"Net_PnL": "Net P&L (₹)"}), width="stretch", hide_index=True)

            with st.expander("View Full Closed Trade History"):
                st.dataframe(closed_df, width="stretch", hide_index=True)

    with jt3:
        st.caption(
            f"Local SQLite storage: `{db_path}`. On Streamlit Community Cloud, local files can reset when an app sleeps or redeploys — "
            "download a CSV backup after logging trades."
        )
        st.download_button(
            "⬇️ Download Journal CSV Backup",
            data=trades_df.to_csv(index=False).encode("utf-8"),
            file_name=f"trading_journal_{today_ist.isoformat()}.csv",
            mime="text/csv",
            width="stretch",
        )
        uploaded = st.file_uploader("Upload Journal CSV to Restore", type=["csv"], key="journal_csv_up")
        replace_mode = st.checkbox("Replace existing journal rows on import", value=False, key="journal_csv_replace")
        if uploaded is not None and st.button("⬆️ Import Uploaded CSV", width="stretch", key="btn_import_csv"):
            cnt, err = import_trades_csv(db_path, uploaded.getvalue(), replace_mode)
            if err:
                st.error(err)
            else:
                st.success(f"Imported {cnt} trade row(s).")
                st.rerun()

    st.divider()

    # --- DAILY DIGEST TABLE (INSTEAD OF TELEGRAM) ---
    st.subheader("📋 Daily Digest — Simple Action Table (Instead of Telegram)")
    now_str = now_ist.strftime("%d %b %Y, %H:%M IST")
    st.caption(f"Snapshot: **{now_str}** · Shows only actionable `In Buy Zone` and `Approaching` setups with plain-English instructions.")
    digest_df, digest_text = build_daily_digest(shortlist, event_map, throttle, macro_warnings, now_str)
    st.dataframe(digest_df, width="stretch", hide_index=True)
    with st.expander("Copy as Plain Text (for Notes / WhatsApp)"):
        st.code(digest_text, language="text")


# ============================================================================
# 8. MAIN APP & NATIVE AUTO-REFRESH FRAGMENT
# ============================================================================
def main() -> None:
    db_path = get_db_path()
    st.title("⚡ Market Analyzer Pro: Global Command Center")

    st.sidebar.header("🕹️ Control Center")
    auto_refresh = st.sidebar.checkbox("Enable Auto-Refresh", value=False, key="sb_auto_refresh")
    refresh_sec = 60
    if auto_refresh:
        refresh_sec = int(st.sidebar.selectbox("Refresh Interval (sec)", [15, 30, 60, 300], index=2, key="sb_refresh_interval"))
    if st.sidebar.button("🔄 Refresh Now", width="stretch"):
        fetch_global_series.clear()
        load_ohlcv_series.clear()
        fetch_ticker_news.clear()
        fetch_watchlist_daily.clear()
        fetch_symbol_events.clear()
        st.rerun()

    st.sidebar.divider()
    exchange = str(st.sidebar.radio("Market Selection", list(EXCHANGE_CONFIG.keys()), key="sb_exchange"))
    search_query = str(st.sidebar.text_input("🔍 Ticker Symbol", value="MCX", placeholder="e.g., MCX, BSE, RELIANCE", key="sb_ticker"))
    interval = str(st.sidebar.selectbox("⏱️ Timeframe (Analyzer & Trend Tabs)", list(PERIOD_MAP.keys()), index=2, key="sb_interval"))
    apply_duty = st.sidebar.checkbox(
        "Apply Custom Premium / Duty % (Tabs 2–4 Only)",
        value=False,
        key="sb_apply_duty",
        help="Scales OHLC, indicators, and pivots for the selected ticker in Tabs 2–4 only. Global Pulse and Risk Cockpit stay unadjusted.",
    )
    duty_pct = float(st.sidebar.number_input("Duty / Premium %", 0.0, 100.0, 6.0, 0.1, key="sb_duty_pct")) if apply_duty else 0.0

    st.session_state["app_cfg"] = {
        "exchange": exchange,
        "search_query": search_query,
        "interval": interval,
        "duty_pct": duty_pct,
        "duty_mult": 1.0 + (duty_pct / 100.0) if (apply_duty and duty_pct > 0.0) else 1.0,
    }

    run_every: timedelta | None = timedelta(seconds=refresh_sec) if auto_refresh else None

    @st.fragment(run_every=run_every)
    def render_dashboard() -> None:
        cfg = st.session_state["app_cfg"]
        sel_ex = str(cfg["exchange"])
        sel_int = str(cfg["interval"])
        sel_per = PERIOD_MAP[sel_int]
        duty_pct_v = float(cfg["duty_pct"])
        duty_mult = float(cfg["duty_mult"])
        ticker, currency = resolve_ticker(str(cfg["search_query"]), sel_ex)
        tz_name = "Asia/Kolkata" if ticker.endswith((".NS", ".BO")) else str(EXCHANGE_CONFIG[sel_ex]["tz"])
        pivot_ex = "NSE (India)" if ticker.endswith(".NS") else ("BSE (India)" if ticker.endswith(".BO") else sel_ex)
        now_ist = datetime.now(IST_TZ)

        st.caption(
            f"Last rendered: **{now_ist.strftime('%d %b %Y, %H:%M:%S IST')}** · "
            "Source: Yahoo Finance (may be delayed/indicative — verify live LTP on your broker before ordering)."
        )

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🌍 Global Market Pulse",
            "📈 Decisive Stock Analyzer",
            "⚡ Dynamic Trend Engine",
            "🪜 Swing Cycle (Buy Low, Sell High)",
            "🧭 Risk & Swing Cockpit",
        ])

        global_quotes = {name: quote_from_series(s) for name, s in fetch_global_series().items()}
        with tab1:
            render_global_pulse_tab(global_quotes)

        if not ticker:
            for tb in (tab2, tab3, tab4):
                with tb:
                    st.warning("Enter a ticker symbol in the sidebar to load analysis.")
        else:
            with st.spinner(f"Loading {ticker} ({sel_int})..."):
                raw_df, raw_daily = load_stock_and_daily(ticker, sel_per, sel_int, tz_name)
            adj_df = apply_duty_adjustment(raw_df, duty_mult)
            adj_daily = apply_duty_adjustment(raw_daily, duty_mult)
            enr_df, vwap_lbl = enrich_intraday_frame(adj_df, sel_int) if not adj_df.empty else (adj_df, "VWAP")
            pivots, pivot_note = compute_daily_pivots(adj_daily, pivot_ex)
            with tab2:
                render_decisive_analyzer_tab(ticker, enr_df, vwap_lbl, pivots, pivot_note, currency, sel_int, sel_per)
            with tab3:
                render_dynamic_trend_tab(ticker, enr_df, vwap_lbl, pivots, pivot_note, currency, sel_int, sel_per)
            with tab4:
                render_swing_cycle_tab(ticker, pivot_ex, tz_name, currency, duty_mult, duty_pct_v, sel_int, raw_df, adj_daily)

        with tab5:
            render_risk_cockpit_tab(db_path, global_quotes, now_ist)

    render_dashboard()


if __name__ == "__main__":
    main()
