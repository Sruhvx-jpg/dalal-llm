"""Central configuration, constants, GPU memory guards, and OHLC math helpers."""

from __future__ import annotations

import gc
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# Project root & directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_MARKET_DIR = RAW_DIR / "market"
CURATED_DIR = DATA_DIR / "curated"
MODELS_DIR = ROOT_DIR / "models"
LGBM_DIR = MODELS_DIR / "lgbm"
OUTPUTS_DIR = ROOT_DIR / "outputs"
DB_PATH = DATA_DIR / "telemetry.db"

for _d in (DATA_DIR, RAW_DIR, RAW_MARKET_DIR, CURATED_DIR, MODELS_DIR, LGBM_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Tickers
PRIMARY_TICKER = "IRFC.NS"
IRFC_BSE_SCRIP = "543257"

BASKET_TICKERS: List[str] = [
    "IRFC.NS",
    "RVNL.NS",
    "IRCON.NS",
    "RAILTEL.NS",
    "RITES.NS",
    "TITAGARH.NS",
    "PFC.NS",
    "RECLTD.NS",
    "HUDCO.NS",
    "IREDA.NS",
    "NBCC.NS",
    "BHEL.NS",
]

INDEX_TICKERS: List[str] = [
    "^NSEI",
    "^CNXPSE",
    "^INDIAVIX",
]

# Modeling & hardware constants (Ryzen 7, 16GB RAM, RTX 3050 4GB VRAM)
DEFAULT_HORIZON = 5
LOOKBACK_WINDOW = 20
N_JOBS = 6
TORCH_BATCH_SIZE = 32
FINBERT_BATCH_SIZE = 32
RANDOM_SEED = 42

# Strict chronological split proportions on IRFC
TRAIN_RATIO = 0.72
VAL_RATIO = 0.14
# Remaining ~14% is strictly held-out out-of-sample test slice

# Feature groups (all strictly causal at day t)
TECH_FEATURES: List[str] = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "hl_range_pct",
    "vol_ratio_20",
    "vol_zscore_20",
    "dist_ema_9",
    "dist_ema_20",
    "dist_ema_50",
    "dist_ema_200",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "adx_14",
    "vwap_zscore_20",
    "atr_14_pct",
    "realized_vol_10",
    "realized_vol_20",
    "pos_52w",
]

MARKET_FEATURES: List[str] = [
    "nifty_ret_1d",
    "nifty_ret_5d",
    "cnxpse_ret_1d",
    "cnxpse_ret_5d",
    "india_vix",
    "india_vix_chg",
    "abnormal_ret_nifty",
    "sector_rel_strength",
    "basket_mean_ret_1d",
    "basket_rel_strength",
]

EVENT_FEATURES: List[str] = [
    "sentiment_score",
    "news_count",
    "max_abs_sentiment",
    "event_flag",
    "is_earnings",
    "is_capex_budget",
    "is_ofs_stake",
    "is_rbi_rates",
    "is_order_win",
]

CALENDAR_FEATURES: List[str] = [
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]

FEATURE_COLUMNS: List[str] = (
    TECH_FEATURES + MARKET_FEATURES + EVENT_FEATURES + CALENDAR_FEATURES
)

# Fixed NSE public holidays (month, day) for approximate next-trading-day calendar
NSE_FIXED_HOLIDAYS = {
    (1, 26),   # Republic Day
    (5, 1),    # Maharashtra Day
    (8, 15),   # Independence Day
    (10, 2),   # Gandhi Jayanti
    (12, 25),  # Christmas
}


def safe_ticker_filename(ticker: str) -> str:
    """Convert ticker symbol like '^NSEI' or 'IRFC.NS' into a safe filename token."""
    return ticker.replace("^", "IDX_").replace(".", "_").replace("/", "_").upper()


def cleanup_gpu() -> None:
    """Aggressively release GPU VRAM and Python heap references between stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()


def get_torch_device() -> str:
    """Return 'cuda' when GPU is available and usable, otherwise 'cpu'."""
    try:
        import torch

        if torch.cuda.is_available():
            # Lightweight sanity allocation to verify driver/runtime compatibility
            _ = torch.zeros(1, device="cuda")
            return "cuda"
    except Exception:
        pass
    return "cpu"


def next_nse_trading_days(last_date: date | datetime | pd.Timestamp | str, n: int) -> List[str]:
    """Return the next `n` NSE business dates (YYYY-MM-DD) strictly after `last_date`."""
    if isinstance(last_date, str):
        cur = pd.Timestamp(last_date).date()
    elif isinstance(last_date, pd.Timestamp):
        cur = last_date.date()
    elif isinstance(last_date, datetime):
        cur = last_date.date()
    else:
        cur = last_date

    days: List[str] = []
    while len(days) < n:
        cur = cur + timedelta(days=1)
        if cur.weekday() >= 5:
            continue
        if (cur.month, cur.day) in NSE_FIXED_HOLIDAYS:
            continue
        days.append(cur.isoformat())
    return days


def reconstruct_ohlc_step(
    base_close: float,
    d_open: float,
    d_high: float,
    d_low: float,
    d_close: float,
    d_q10: Optional[float] = None,
    d_q50: Optional[float] = None,
    d_q90: Optional[float] = None,
) -> Dict[str, float]:
    """Reconstruct valid future INR OHLC candlestick + quantiles from relative deltas.

    Enforces:
      - All prices > 0.01
      - Low <= min(Open, Close)
      - High >= max(Open, Close)
      - band_q10 <= band_q50 <= band_q90
    """
    # Clamp extreme runaway deltas to physically plausible daily/multi-day bounds [-0.45, +0.60]
    d_open = float(np.clip(d_open, -0.45, 0.60))
    d_high = float(np.clip(d_high, -0.45, 0.65))
    d_low = float(np.clip(d_low, -0.50, 0.60))
    d_close = float(np.clip(d_close, -0.45, 0.60))

    p_open = max(0.05, base_close * (1.0 + d_open))
    p_close = max(0.05, base_close * (1.0 + d_close))
    p_high = max(0.05, base_close * (1.0 + d_high))
    p_low = max(0.05, base_close * (1.0 + d_low))

    # Strict OHLC structural invariants
    p_low = min(p_low, p_open, p_close)
    p_high = max(p_high, p_open, p_close)

    if d_q10 is not None and d_q90 is not None:
        q10 = max(0.05, base_close * (1.0 + float(np.clip(d_q10, -0.50, 0.60))))
        q50 = (
            max(0.05, base_close * (1.0 + float(np.clip(d_q50, -0.45, 0.60))))
            if d_q50 is not None
            else p_close
        )
        q90 = max(0.05, base_close * (1.0 + float(np.clip(d_q90, -0.45, 0.70))))
        ordered = sorted([q10, q50, q90])
        q10, q50, q90 = ordered[0], ordered[1], ordered[2]
        # Ensure predicted close sits inside or right near the cone
        q10 = min(q10, p_close)
        q90 = max(q90, p_close)
    else:
        spread = max(abs(p_high - p_low) * 0.75, base_close * 0.015)
        q10 = max(0.05, p_close - spread)
        q50 = p_close
        q90 = p_close + spread

    return {
        "open": round(float(p_open), 2),
        "high": round(float(p_high), 2),
        "low": round(float(p_low), 2),
        "close": round(float(p_close), 2),
        "q10": round(float(q10), 2),
        "q50": round(float(q50), 2),
        "q90": round(float(q90), 2),
    }


def enforce_ohlc_invariants(candle: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure an already-priced OHLC dict satisfies Low <= min(O, C) and High >= max(O, C)."""
    o = max(0.05, float(candle["open"]))
    c = max(0.05, float(candle["close"]))
    l = min(max(0.05, float(candle["low"])), o, c)
    h = max(max(0.05, float(candle["high"])), o, c)
    q10 = float(candle.get("q10", min(l, c * 0.97)))
    q50 = float(candle.get("q50", c))
    q90 = float(candle.get("q90", max(h, c * 1.03)))
    q10, q50, q90 = sorted([max(0.05, q10), max(0.05, q50), max(0.05, q90)])
    q10 = min(q10, c)
    q90 = max(q90, c)

    out = dict(candle)
    out.update(
        {
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
            "q10": round(q10, 2),
            "q50": round(q50, 2),
            "q90": round(q90, 2),
        }
    )
    return out
