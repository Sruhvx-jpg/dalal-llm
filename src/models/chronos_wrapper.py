"""Chronos-3 Foundation Model wrapper with auto-fallback and strict 4GB VRAM cleanup."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_HORIZON,
    cleanup_gpu,
    get_torch_device,
    next_nse_trading_days,
    reconstruct_ohlc_step,
)

logger = logging.getLogger(__name__)

# Ordered model preference matching prompt specification & HuggingFace availability
CHRONOS_CANDIDATES: List[str] = [
    "amazon/chronos-3-small",
    "amazon/chronos-3-mini",
    "amazon/chronos-3",
    "amazon/chronos-2",
    "amazon/chronos-bolt-small",
    "amazon/chronos-t5-small",
]


def _load_chronos_pipeline(device: str) -> Tuple[Optional[Any], str, str]:
    """Attempt to load Chronos-3 / Chronos-2 / Chronos-Bolt pipeline cleanly."""
    import torch

    dtype = torch.float16 if device == "cuda" else torch.float32

    try:
        import chronos
        base_cls = getattr(chronos, "BaseChronosPipeline", None)
        c3_cls = getattr(chronos, "Chronos3Pipeline", None)
        c2_cls = getattr(chronos, "Chronos2Pipeline", None)
    except Exception as exc:
        logger.warning("chronos-forecasting import unavailable: %s", exc)
        return None, "fallback_drift", "none"

    for model_id in CHRONOS_CANDIDATES:
        candidates_cls = []
        if "chronos-3" in model_id and c3_cls is not None:
            candidates_cls.append(("Chronos3Pipeline", c3_cls))
        if "chronos-2" in model_id and c2_cls is not None:
            candidates_cls.append(("Chronos2Pipeline", c2_cls))
        if base_cls is not None:
            candidates_cls.append(("BaseChronosPipeline", base_cls))

        for cls_name, cls in candidates_cls:
            try:
                kwargs: Dict[str, Any] = {"device_map": device}
                if device == "cuda":
                    kwargs["dtype"] = dtype
                pipe = cls.from_pretrained(model_id, **kwargs)
                logger.info("Loaded Chronos model '%s' via %s on %s", model_id, type(pipe).__name__, device)
                return pipe, model_id, type(pipe).__name__
            except Exception as exc:
                logger.debug("Chronos load skip (%s / %s): %s", model_id, cls_name, exc)

    return None, "fallback_ema_vol", "fallback"


def _extract_quantiles_from_pipeline(
    pipe: Any,
    cls_name: str,
    context_df: pd.DataFrame,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Chronos forecast returning (q10, q50, q90) arrays of absolute INR close prices."""
    import torch

    closes = context_df["Close"].to_numpy(dtype=np.float32)
    tail = context_df.tail(256).copy()

    # Path 1: Chronos-2 / Chronos-3 DataFrame API with covariates (predict_df)
    if hasattr(pipe, "predict_df"):
        try:
            df_in = pd.DataFrame(
                {
                    "id": "target",
                    "timestamp": pd.to_datetime(tail["Date"]),
                    "target": tail["Close"].astype(float),
                }
            )
            # Attach causal past-only covariates when present
            cov_cols = [
                c
                for c in ("india_vix", "rsi_14", "sentiment_score", "nifty_ret_1d", "vol_ratio_20")
                if c in tail.columns
            ]
            for c in cov_cols:
                df_in[c] = tail[c].astype(float)

            # Use regular business-day timestamps so Chronos frequency inference never trips on Indian holidays
            df_in["timestamp"] = pd.bdate_range(end=pd.Timestamp(tail["Date"].iloc[-1]), periods=len(df_in))
            pred_df = pipe.predict_df(
                df_in,
                prediction_length=horizon,
                quantile_levels=[0.1, 0.5, 0.9],
                id_column="id",
                timestamp_column="timestamp",
                target="target",
                freq="B",
            )
            col10 = "0.1" if "0.1" in pred_df.columns else 0.1
            col50 = "0.5" if "0.5" in pred_df.columns else 0.5
            col90 = "0.9" if "0.9" in pred_df.columns else 0.9
            q10 = pred_df[col10].to_numpy(dtype=np.float64)[:horizon]
            q50 = pred_df[col50].to_numpy(dtype=np.float64)[:horizon]
            q90 = pred_df[col90].to_numpy(dtype=np.float64)[:horizon]
            return q10, q50, q90
        except Exception as exc:
            logger.debug("Chronos predict_df failed (%s); trying predict_quantiles.", exc)

    # Path 2: predict_quantiles tensor API (BaseChronosPipeline / ChronosBolt / Chronos2 / Chronos3)
    if hasattr(pipe, "predict_quantiles"):
        ctx_tensor = torch.tensor(closes[-256:], dtype=torch.float32)
        try:
            # Chronos2/3 expects 3D (batch, variates, length) or list of 1D/2D
            if cls_name in ("Chronos2Pipeline", "Chronos3Pipeline"):
                quantiles, _ = pipe.predict_quantiles(
                    ctx_tensor.unsqueeze(0).unsqueeze(0),
                    prediction_length=horizon,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
                arr = quantiles[0].detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr[0]
            else:
                quantiles, _ = pipe.predict_quantiles(
                    context=ctx_tensor,
                    prediction_length=horizon,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
                arr = quantiles[0].detach().cpu().numpy()
            return arr[:horizon, 0].astype(np.float64), arr[:horizon, 1].astype(np.float64), arr[:horizon, 2].astype(np.float64)
        except Exception as exc:
            logger.debug("Chronos predict_quantiles failed (%s); trying predict.", exc)

    # Path 3: sample-based predict API
    ctx_tensor = torch.tensor(closes[-256:], dtype=torch.float32)
    samples = pipe.predict(ctx_tensor, prediction_length=horizon)
    s_np = samples[0].detach().cpu().numpy()
    if s_np.ndim == 2:
        q10 = np.quantile(s_np, 0.10, axis=0)[:horizon]
        q50 = np.quantile(s_np, 0.50, axis=0)[:horizon]
        q90 = np.quantile(s_np, 0.90, axis=0)[:horizon]
        return q10.astype(np.float64), q50.astype(np.float64), q90.astype(np.float64)
    raise RuntimeError("Unexpected Chronos output shape.")


def _fallback_quantile_forecast(context_df: pd.DataFrame, horizon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic volatility-scaled drift fallback if HuggingFace download is blocked."""
    c = context_df["Close"].to_numpy(dtype=np.float64)
    rets = np.diff(np.log(np.maximum(c[-60:], 0.05)))
    drift = float(np.median(rets[-20:])) * 0.35 if len(rets) >= 5 else 0.0
    vol = float(np.std(rets[-20:])) if len(rets) >= 5 else 0.02
    base = float(c[-1])
    hs = np.arange(1, horizon + 1, dtype=np.float64)
    q50 = base * np.exp(drift * hs)
    q10 = base * np.exp(drift * hs - 1.2816 * vol * np.sqrt(hs))
    q90 = base * np.exp(drift * hs + 1.2816 * vol * np.sqrt(hs))
    return q10, q50, q90


def _quantiles_to_ohlc(
    context_df: pd.DataFrame,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    horizon: int,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Convert Chronos close quantile trajectories into coherent INR OHLC candles."""
    base_close = float(context_df["Close"].iloc[-1])
    as_of_date = pd.Timestamp(context_df["Date"].iloc[-1])
    target_dates = next_nse_trading_days(as_of_date, horizon)

    # Estimate typical intraday high/low wick half-range from recent 20-day ATR %
    atr_pct = (
        float(context_df["atr_14_pct"].iloc[-1])
        if "atr_14_pct" in context_df.columns
        else float(((context_df["High"] - context_df["Low"]) / context_df["Close"]).tail(14).mean())
    )
    atr_pct = float(np.clip(atr_pct, 0.008, 0.08))

    steps: List[Dict[str, Any]] = []
    raw_deltas = np.zeros((horizon, 7), dtype=np.float64)
    prev_close = base_close

    for h in range(horizon):
        c_hat = float(q50[h])
        o_hat = prev_close * 0.75 + c_hat * 0.25
        wick = max(c_hat * atr_pct * 0.45, abs(c_hat - o_hat) * 0.25)
        h_hat = max(o_hat, c_hat) + wick
        l_hat = max(0.05, min(o_hat, c_hat) - wick)

        d_open = (o_hat - base_close) / base_close
        d_high = (h_hat - base_close) / base_close
        d_low = (l_hat - base_close) / base_close
        d_close = (c_hat - base_close) / base_close
        d_q10 = (float(q10[h]) - base_close) / base_close
        d_q50 = (float(q50[h]) - base_close) / base_close
        d_q90 = (float(q90[h]) - base_close) / base_close

        raw_deltas[h] = [d_open, d_high, d_low, d_close, d_q10, d_q50, d_q90]
        candle = reconstruct_ohlc_step(base_close, d_open, d_high, d_low, d_close, d_q10, d_q50, d_q90)
        candle["horizon_step"] = h + 1
        candle["target_date"] = target_dates[h]
        steps.append(candle)
        prev_close = candle["close"]

    return steps, raw_deltas


def predict_chronos_single(
    history_df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
) -> Dict[str, Any]:
    """Run Chronos-3/2 inference for a single forecast origin, then immediately clear VRAM."""
    device = get_torch_device()
    pipe = None
    model_id = "fallback_ema_vol"
    try:
        pipe, model_id, cls_name = _load_chronos_pipeline(device)
        if pipe is not None:
            try:
                q10, q50, q90 = _extract_quantiles_from_pipeline(pipe, cls_name, history_df, horizon)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device == "cuda":
                    logger.warning("Chronos CUDA OOM -> reloading on CPU cleanly.")
                    del pipe
                    pipe = None
                    cleanup_gpu()
                    pipe, model_id, cls_name = _load_chronos_pipeline("cpu")
                    if pipe is not None:
                        q10, q50, q90 = _extract_quantiles_from_pipeline(pipe, cls_name, history_df, horizon)
                    else:
                        q10, q50, q90 = _fallback_quantile_forecast(history_df, horizon)
                else:
                    logger.warning("Chronos inference error (%s); using fallback.", exc)
                    q10, q50, q90 = _fallback_quantile_forecast(history_df, horizon)
        else:
            q10, q50, q90 = _fallback_quantile_forecast(history_df, horizon)
    finally:
        if pipe is not None:
            del pipe
        cleanup_gpu()

    steps, raw_deltas = _quantiles_to_ohlc(history_df, q10, q50, q90, horizon)
    return {"steps": steps, "raw_deltas": raw_deltas, "model_id": model_id}


def predict_chronos_batch_origins(
    full_df: pd.DataFrame,
    origin_indices: List[int],
    horizon: int = DEFAULT_HORIZON,
) -> Tuple[np.ndarray, str]:
    """Evaluate Chronos across multiple historical origins in a single model load, then clear VRAM."""
    device = get_torch_device()
    pipe = None
    model_id = "fallback_ema_vol"
    out = np.zeros((len(origin_indices), horizon, 7), dtype=np.float64)

    try:
        pipe, model_id, cls_name = _load_chronos_pipeline(device)
        for i, idx in enumerate(origin_indices):
            ctx = full_df.iloc[: idx + 1]
            if pipe is not None:
                try:
                    q10, q50, q90 = _extract_quantiles_from_pipeline(pipe, cls_name, ctx, horizon)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and device == "cuda":
                        logger.warning("Chronos batch CUDA OOM -> switching to CPU.")
                        del pipe
                        pipe = None
                        cleanup_gpu()
                        device = "cpu"
                        pipe, model_id, cls_name = _load_chronos_pipeline("cpu")
                        if pipe is not None:
                            q10, q50, q90 = _extract_quantiles_from_pipeline(pipe, cls_name, ctx, horizon)
                        else:
                            q10, q50, q90 = _fallback_quantile_forecast(ctx, horizon)
                    else:
                        q10, q50, q90 = _fallback_quantile_forecast(ctx, horizon)
                except Exception:
                    q10, q50, q90 = _fallback_quantile_forecast(ctx, horizon)
            else:
                q10, q50, q90 = _fallback_quantile_forecast(ctx, horizon)
            _, deltas = _quantiles_to_ohlc(ctx, q10, q50, q90, horizon)
            out[i] = deltas
    finally:
        if pipe is not None:
            del pipe
        cleanup_gpu()

    return out, model_id
