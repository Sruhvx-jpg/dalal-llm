"""Feature telemetry engine: merges price/technical, market/peer, and FinBERT covariates."""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.collect.market_data import load_daily_market_data
from src.config import (
    BASKET_TICKERS,
    CURATED_DIR,
    DEFAULT_HORIZON,
    EVENT_FEATURES,
    FEATURE_COLUMNS,
    PRIMARY_TICKER,
)
from src.curate.curate_news import NEWS_DAILY_PARQUET

logger = logging.getLogger(__name__)

BASKET_DATASET_PATH = CURATED_DIR / "basket_dataset.parquet"
IRFC_DATASET_PATH = CURATED_DIR / "irfc_dataset.parquet"
IRFC_LATEST_FEATURES_PATH = CURATED_DIR / "irfc_latest_features.parquet"


def target_columns(horizon: int = DEFAULT_HORIZON) -> List[str]:
    cols: List[str] = []
    for h in range(1, horizon + 1):
        cols.extend(
            [
                f"target_open_h{h}",
                f"target_high_h{h}",
                f"target_low_h{h}",
                f"target_close_h{h}",
            ]
        )
    return cols


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).clip(0.0, 100.0)


def _compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=close.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr
    minus_di = 100.0 * pd.Series(minus_dm, index=close.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx.fillna(20.0).clip(0.0, 100.0)


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal price & technical telemetry features for a single OHLCV DataFrame."""
    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    o = out["Open"].astype(float)
    h = out["High"].astype(float)
    l = out["Low"].astype(float)
    c = out["Close"].astype(float)
    v = out["Volume"].astype(float).clip(lower=0.0)

    # Returns & momentum
    out["ret_1d"] = c.pct_change(1)
    out["ret_3d"] = c.pct_change(3)
    out["ret_5d"] = c.pct_change(5)
    out["ret_10d"] = c.pct_change(10)
    out["ret_20d"] = c.pct_change(20)

    # Candle anatomy (strictly relative to Close/Open)
    denom = c.replace(0.0, np.nan)
    out["body_pct"] = (c - o) / denom
    out["upper_wick_pct"] = (h - np.maximum(o, c)) / denom
    out["lower_wick_pct"] = (np.minimum(o, c) - l) / denom
    out["hl_range_pct"] = (h - l) / denom

    # Volume telemetry
    vol_sma20 = v.rolling(20, min_periods=5).mean()
    vol_std20 = v.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    out["vol_ratio_20"] = (v / vol_sma20.replace(0.0, np.nan)).fillna(1.0).clip(0.0, 15.0)
    out["vol_zscore_20"] = ((v - vol_sma20) / vol_std20).fillna(0.0).clip(-5.0, 8.0)

    # EMAs & distances
    for span in (9, 20, 50, 200):
        ema = c.ewm(span=span, min_periods=min(span, 10), adjust=False).mean()
        out[f"ema_{span}"] = ema
        out[f"dist_ema_{span}"] = (c - ema) / ema.replace(0.0, np.nan)

    # RSI (14)
    out["rsi_14"] = _compute_rsi(c, 14)

    # MACD (12, 26, 9) normalized as % of price for cross-stock comparability
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_raw = (ema12 - ema26) / denom
    macd_sig = macd_raw.ewm(span=9, adjust=False).mean()
    out["macd"] = macd_raw
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_raw - macd_sig

    # ADX (14)
    out["adx_14"] = _compute_adx(h, l, c, 14)

    # Rolling 20-day VWAP & Z-score
    tp = (h + l + c) / 3.0
    tp_vol = (tp * v).rolling(20, min_periods=5).sum()
    sum_vol = v.rolling(20, min_periods=5).sum().replace(0.0, np.nan)
    vwap20 = (tp_vol / sum_vol).fillna(c.rolling(20, min_periods=1).mean())
    c_std20 = c.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    out["vwap_zscore_20"] = ((c - vwap20) / c_std20).fillna(0.0).clip(-6.0, 6.0)

    # 14-day ATR % & realized volatility
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()
    out["atr_14_pct"] = (atr14 / denom).fillna(0.02).clip(0.0, 0.40)

    out["realized_vol_10"] = out["ret_1d"].rolling(10, min_periods=5).std().fillna(0.02)
    out["realized_vol_20"] = out["ret_1d"].rolling(20, min_periods=5).std().fillna(0.02)

    # 52-week price position [0, 1]
    roll_hi = h.rolling(252, min_periods=20).max()
    roll_lo = l.rolling(252, min_periods=20).min()
    out["pos_52w"] = ((c - roll_lo) / (roll_hi - roll_lo).replace(0.0, np.nan)).fillna(0.5).clip(0.0, 1.0)

    # Calendar cyclical encodings
    idx = pd.to_datetime(out.index)
    out["dow_sin"] = np.sin(2.0 * np.pi * idx.dayofweek / 5.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * idx.dayofweek / 5.0)
    out["month_sin"] = np.sin(2.0 * np.pi * idx.month / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * idx.month / 12.0)

    return out


def _build_market_context(basket_tickers: List[str]) -> pd.DataFrame:
    """Build daily market indices & basket mean return table (strictly causal at date t)."""
    nifty = load_daily_market_data("^NSEI")
    pse = load_daily_market_data("^CNXPSE")
    vix = load_daily_market_data("^INDIAVIX")

    frames = []
    if not nifty.empty:
        nf = pd.DataFrame(index=nifty.index)
        nf["nifty_ret_1d"] = nifty["Close"].pct_change(1)
        nf["nifty_ret_5d"] = nifty["Close"].pct_change(5)
        frames.append(nf)
    if not pse.empty:
        pf = pd.DataFrame(index=pse.index)
        pf["cnxpse_ret_1d"] = pse["Close"].pct_change(1)
        pf["cnxpse_ret_5d"] = pse["Close"].pct_change(5)
        frames.append(pf)
    if not vix.empty:
        vf = pd.DataFrame(index=vix.index)
        vf["india_vix"] = vix["Close"]
        vf["india_vix_chg"] = vix["Close"].pct_change(1)
        frames.append(vf)

    # Basket equal-weighted daily return
    ret_series = []
    for t in basket_tickers:
        df = load_daily_market_data(t)
        if not df.empty:
            ret_series.append(df["Close"].pct_change(1).rename(t))
    if ret_series:
        basket_rets = pd.concat(ret_series, axis=1)
        bf = pd.DataFrame(index=basket_rets.index)
        bf["basket_mean_ret_1d"] = basket_rets.mean(axis=1)
        frames.append(bf)

    if not frames:
        return pd.DataFrame(
            columns=[
                "nifty_ret_1d",
                "nifty_ret_5d",
                "cnxpse_ret_1d",
                "cnxpse_ret_5d",
                "india_vix",
                "india_vix_chg",
                "basket_mean_ret_1d",
            ]
        )

    ctx = pd.concat(frames, axis=1).sort_index()
    for col in [
        "nifty_ret_1d",
        "nifty_ret_5d",
        "cnxpse_ret_1d",
        "cnxpse_ret_5d",
        "india_vix",
        "india_vix_chg",
        "basket_mean_ret_1d",
    ]:
        if col not in ctx.columns:
            ctx[col] = 15.0 if col == "india_vix" else 0.0
    ctx["india_vix"] = ctx["india_vix"].ffill().bfill().fillna(15.0)
    ctx = ctx.fillna(0.0)
    return ctx


def _load_daily_news() -> pd.DataFrame:
    if not NEWS_DAILY_PARQUET.exists():
        return pd.DataFrame(columns=["trading_date"] + EVENT_FEATURES)
    df = pd.read_parquet(NEWS_DAILY_PARQUET)
    if df.empty:
        return pd.DataFrame(columns=["trading_date"] + EVENT_FEATURES)
    df["Date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    df = df.set_index("Date")[EVENT_FEATURES]
    return df


def build_datasets(
    primary_ticker: str = PRIMARY_TICKER,
    horizon: int = DEFAULT_HORIZON,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build NaN-free basket training dataset, primary ticker dataset, and latest inference features."""
    tickers = [primary_ticker] + [t for t in BASKET_TICKERS if t != primary_ticker]
    market_ctx = _build_market_context(tickers)
    news_daily = _load_daily_news()
    t_cols = target_columns(horizon)

    basket_frames: List[pd.DataFrame] = []
    primary_latest_df = pd.DataFrame()

    for ticker in tickers:
        raw = load_daily_market_data(ticker)
        if raw.empty or len(raw) < 60:
            logger.warning("Skipping %s (insufficient rows: %d)", ticker, len(raw))
            continue

        feat = compute_technical_features(raw)
        feat = feat.join(market_ctx, how="left")

        # Fill missing market context strictly backward-free (ffill then neutral 0/15)
        feat["india_vix"] = feat["india_vix"].ffill().fillna(15.0)
        for col in [
            "nifty_ret_1d",
            "nifty_ret_5d",
            "cnxpse_ret_1d",
            "cnxpse_ret_5d",
            "india_vix_chg",
            "basket_mean_ret_1d",
        ]:
            feat[col] = feat[col].fillna(0.0)

        feat["abnormal_ret_nifty"] = feat["ret_1d"] - feat["nifty_ret_1d"]
        feat["sector_rel_strength"] = feat["ret_1d"] - feat["cnxpse_ret_1d"]
        feat["basket_rel_strength"] = feat["ret_1d"] - feat["basket_mean_ret_1d"]

        # Merge FinBERT event telemetry (fill quiet days with 0.0)
        if not news_daily.empty:
            feat = feat.join(news_daily, how="left")
        for col in EVENT_FEATURES:
            if col not in feat.columns:
                feat[col] = 0.0
            feat[col] = feat[col].fillna(0.0)

        feat["ticker"] = ticker
        feat["Date"] = feat.index

        # Drop initial warmup rows where core features are NaN (strictly causal)
        feat_clean = feat.dropna(subset=FEATURE_COLUMNS).copy()
        feat_clean = feat_clean.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLUMNS)

        if ticker == primary_ticker:
            primary_latest_df = feat_clean.reset_index(drop=True).copy()

        # Construct direct multi-step relative OHLC targets from Close_t
        base_c = feat_clean["Close"].astype(float)
        for h in range(1, horizon + 1):
            feat_clean[f"target_open_h{h}"] = (feat_clean["Open"].shift(-h) - base_c) / base_c
            feat_clean[f"target_high_h{h}"] = (feat_clean["High"].shift(-h) - base_c) / base_c
            feat_clean[f"target_low_h{h}"] = (feat_clean["Low"].shift(-h) - base_c) / base_c
            feat_clean[f"target_close_h{h}"] = (feat_clean["Close"].shift(-h) - base_c) / base_c

        # Drop trailing `horizon` rows that don't have future realized candles yet -> 100% NaN-free
        supervised = feat_clean.dropna(subset=t_cols).reset_index(drop=True)
        basket_frames.append(supervised)

    if not basket_frames:
        raise RuntimeError("No stock data available to build curated datasets.")

    basket_df = pd.concat(basket_frames, ignore_index=True)
    basket_df = basket_df.sort_values(["Date", "ticker"]).reset_index(drop=True)

    # Guarantee zero NaNs across all columns
    assert not basket_df[FEATURE_COLUMNS + t_cols].isna().any().any(), "NaNs found in basket dataset!"

    primary_df = basket_df[basket_df["ticker"] == primary_ticker].sort_values("Date").reset_index(drop=True)
    assert not primary_df[FEATURE_COLUMNS + t_cols].isna().any().any(), "NaNs found in primary dataset!"
    assert not primary_latest_df[FEATURE_COLUMNS].isna().any().any(), "NaNs found in latest features!"

    basket_df.to_parquet(BASKET_DATASET_PATH, index=False)
    primary_df.to_parquet(IRFC_DATASET_PATH, index=False)
    primary_latest_df.to_parquet(IRFC_LATEST_FEATURES_PATH, index=False)

    logger.info(
        "Built datasets | basket=%d rows (%d tickers) | %s=%d supervised rows | latest=%d rows (as of %s)",
        len(basket_df),
        basket_df["ticker"].nunique(),
        primary_ticker,
        len(primary_df),
        len(primary_latest_df),
        primary_latest_df["Date"].max().strftime("%Y-%m-%d") if not primary_latest_df.empty else "N/A",
    )
    return basket_df, primary_df, primary_latest_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_datasets()
