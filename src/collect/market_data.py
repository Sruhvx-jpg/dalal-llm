"""Fetch daily OHLCV history and 5-day intraday bars via yfinance."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.config import (
    BASKET_TICKERS,
    INDEX_TICKERS,
    PRIMARY_TICKER,
    RAW_MARKET_DIR,
    safe_ticker_filename,
)

logger = logging.getLogger(__name__)


def _normalize_yf_df(df: pd.DataFrame, is_intraday: bool = False) -> pd.DataFrame:
    """Flatten MultiIndex columns, standardize OHLCV columns, and clean index."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [str(c[0]) for c in out.columns]

    # Rename any lowercase/variant column names cleanly
    col_map = {}
    for c in out.columns:
        cl = str(c).strip().lower()
        if cl == "open":
            col_map[c] = "Open"
        elif cl == "high":
            col_map[c] = "High"
        elif cl == "low":
            col_map[c] = "Low"
        elif cl == "close":
            col_map[c] = "Close"
        elif cl == "adj close":
            col_map[c] = "Adj_Close"
        elif cl == "volume":
            col_map[c] = "Volume"
    out = out.rename(columns=col_map)

    required = ["Open", "High", "Low", "Close"]
    if not all(c in out.columns for c in required):
        return pd.DataFrame()

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    keep = [c for c in ["Open", "High", "Low", "Close", "Adj_Close", "Volume"] if c in out.columns]
    out = out[keep].copy()

    # Standardize timestamp/date index
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    if not is_intraday:
        idx = idx.normalize()
    out.index = idx
    out.index.name = "Datetime" if is_intraday else "Date"

    # Drop invalid/duplicate rows and enforce numeric types
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)
    out = out[~out.index.duplicated(keep="last")].sort_index()

    # Enforce strict OHLC invariants on raw market data
    out["Low"] = out[["Low", "Open", "Close"]].min(axis=1)
    out["High"] = out[["High", "Open", "Close"]].max(axis=1)
    out = out[out["Close"] > 0]
    return out


def fetch_ticker_daily(ticker: str, retries: int = 3) -> pd.DataFrame:
    """Download full daily OHLCV history for a ticker with retry/backoff."""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker,
                period="max",
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            norm = _normalize_yf_df(df, is_intraday=False)
            if not norm.empty:
                return norm
        except Exception as exc:
            last_err = exc
            logger.warning("Daily fetch attempt %d failed for %s: %s", attempt, ticker, exc)
        time.sleep(1.2 * attempt)

    # Secondary fallback via Ticker.history
    try:
        t = yf.Ticker(ticker)
        df = t.history(period="max", interval="1d", auto_adjust=False)
        norm = _normalize_yf_df(df, is_intraday=False)
        if not norm.empty:
            return norm
    except Exception as exc:
        last_err = exc

    logger.error("Failed to fetch daily history for %s: %s", ticker, last_err)
    return pd.DataFrame()


def fetch_ticker_intraday(ticker: str, retries: int = 2) -> pd.DataFrame:
    """Download latest 5-day intraday (15m, fallback 5m) OHLCV bars."""
    for interval in ("15m", "5m"):
        for attempt in range(1, retries + 1):
            try:
                df = yf.download(
                    ticker,
                    period="5d",
                    interval=interval,
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                norm = _normalize_yf_df(df, is_intraday=True)
                if not norm.empty:
                    norm["Interval"] = interval
                    return norm
            except Exception as exc:
                logger.debug("Intraday %s fetch attempt %d failed for %s: %s", interval, attempt, ticker, exc)
            time.sleep(0.8 * attempt)
    return pd.DataFrame()


def daily_parquet_path(ticker: str) -> Path:
    return RAW_MARKET_DIR / f"{safe_ticker_filename(ticker)}_daily.parquet"


def intraday_parquet_path(ticker: str) -> Path:
    return RAW_MARKET_DIR / f"{safe_ticker_filename(ticker)}_intraday.parquet"


def load_daily_market_data(ticker: str) -> pd.DataFrame:
    path = daily_parquet_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def load_intraday_market_data(ticker: str) -> pd.DataFrame:
    path = intraday_parquet_path(ticker)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def collect_all_market_data(primary_ticker: str = PRIMARY_TICKER) -> Dict[str, Dict[str, int]]:
    """Fetch and persist daily + intraday market parquet files for basket + indices."""
    tickers: List[str] = []
    for t in [primary_ticker] + BASKET_TICKERS + INDEX_TICKERS:
        if t not in tickers:
            tickers.append(t)

    summary: Dict[str, Dict[str, int]] = {}
    for ticker in tickers:
        daily = fetch_ticker_daily(ticker)
        daily_rows = 0
        if not daily.empty:
            daily.to_parquet(daily_parquet_path(ticker))
            daily_rows = len(daily)
        elif daily_parquet_path(ticker).exists():
            daily_rows = len(load_daily_market_data(ticker))

        intraday_rows = 0
        # Fetch intraday for primary ticker and stocks (skip VIX intraday if unavailable)
        intraday = fetch_ticker_intraday(ticker)
        if not intraday.empty:
            intraday.to_parquet(intraday_parquet_path(ticker))
            intraday_rows = len(intraday)
        elif intraday_parquet_path(ticker).exists():
            intraday_rows = len(load_intraday_market_data(ticker))

        summary[ticker] = {"daily_rows": daily_rows, "intraday_rows": intraday_rows}
        logger.info("Collected %-12s | daily=%4d | intraday=%3d", ticker, daily_rows, intraday_rows)
        time.sleep(0.25)

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    collect_all_market_data()
