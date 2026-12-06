"""Inverse-error weighted Ensemble & sequential 4GB-VRAM-safe inference orchestrator."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_HORIZON,
    MODELS_DIR,
    OUTPUTS_DIR,
    PRIMARY_TICKER,
    cleanup_gpu,
    next_nse_trading_days,
    reconstruct_ohlc_step,
)
from src.curate.build_dataset import IRFC_DATASET_PATH, IRFC_LATEST_FEATURES_PATH
from src.models.chronos_wrapper import predict_chronos_batch_origins, predict_chronos_single
from src.models.online_corrector import apply_on_flight_correction, compute_online_correction
from src.train.splits import compute_chronological_split
from src.train.train_anomaly_guard import ANOMALY_GUARD_PATH
from src.train.train_lgbm import LGBM_ARTIFACT_PATH
from src.train.train_pattern_matcher import PATTERN_MODEL_PATH
from src.train.train_seq_model import predict_seq_batch, predict_seq_single
from src.storage.telemetry_db import TelemetryDB

logger = logging.getLogger(__name__)

ENSEMBLE_WEIGHTS_PATH = MODELS_DIR / "ensemble_weights.json"
LATEST_FORECAST_CSV = OUTPUTS_DIR / "latest_forecast.csv"
FORECAST_PNG = OUTPUTS_DIR / "forecast.png"
HISTORY_LATEST_JSON = IRFC_LATEST_FEATURES_PATH.parent / "history_latest.json"
HORIZON_FORECASTS_JSON = IRFC_LATEST_FEATURES_PATH.parent / "horizon_forecasts.json"

MODEL_NAMES = ["lightgbm", "seq_cnn_gru", "chronos3", "pattern_matcher"]


def export_horizon_forecasts(
    latest_df: pd.DataFrame,
    ens_steps: List[Dict[str, Any]],
    save_path: Path = HORIZON_FORECASTS_JSON,
) -> Path:
    """Generate multi-horizon forecasts for 1D, 1W, 1M, 3M, 6M, 1Y, 3Y, ALL using Ensemble + Chronos-3."""
    import torch
    from src.models.chronos_wrapper import _load_chronos_pipeline, _fallback_quantile_forecast

    df = latest_df.sort_values("Date").reset_index(drop=True)
    last_date = pd.Timestamp(df["Date"].iloc[-1])
    last_close = float(df["Close"].iloc[-1])
    atr_pct = float(np.clip(df["atr_14_pct"].iloc[-1], 0.008, 0.06)) if "atr_14_pct" in df.columns else 0.02
    closes = df["Close"].to_numpy(dtype=np.float32)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe, _, cls_name = _load_chronos_pipeline(device)

    def _run_series(vals: np.ndarray, pred_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if pipe is not None and hasattr(pipe, "predict_quantiles"):
            try:
                ctx = torch.tensor(vals[-512:], dtype=torch.float32)
                if cls_name in ("Chronos3Pipeline", "Chronos2Pipeline"):
                    qs, _ = pipe.predict_quantiles(
                        ctx.unsqueeze(0).unsqueeze(0),
                        prediction_length=pred_len,
                        quantile_levels=[0.1, 0.5, 0.9],
                    )
                    arr = qs[0].detach().cpu().numpy()
                    if arr.ndim == 3:
                        arr = arr[0]
                else:
                    qs, _ = pipe.predict_quantiles(
                        context=ctx,
                        prediction_length=pred_len,
                        quantile_levels=[0.1, 0.5, 0.9],
                    )
                    arr = qs[0].detach().cpu().numpy()
                return arr[:pred_len, 0], arr[:pred_len, 1], arr[:pred_len, 2]
            except Exception as exc:
                logger.debug("Multi-horizon Chronos fallback (%s): %s", pred_len, exc)
        tmp = pd.DataFrame({"Close": vals})
        return _fallback_quantile_forecast(tmp, pred_len)

    try:
        q10_252, q50_252, q90_252 = _run_series(closes, 252)
        w_series = df.set_index("Date")["Close"].resample("W-FRI").last().dropna().to_numpy(dtype=np.float32)
        q10_w, q50_w, q90_w = _run_series(w_series, 156)
    finally:
        if pipe is not None:
            del pipe
        cleanup_gpu()

    def _build(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray, dates: List[str], stitch: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []
        prev_c = last_close
        for i, d in enumerate(dates):
            if stitch is not None and i < len(stitch):
                s = dict(stitch[i])
                s["horizon_step"] = i + 1
                steps.append(s)
                prev_c = float(s["close"])
                continue
            c = max(0.05, float(q50[i]))
            lo_b = min(max(0.05, float(q10[i])), c)
            hi_b = max(float(q90[i]), c)
            o = prev_c * 0.75 + c * 0.25
            wick = max(c * atr_pct * 0.4, abs(c - o) * 0.25)
            h = max(o, c) + wick
            l = max(0.05, min(o, c) - wick)
            steps.append(
                {
                    "horizon_step": i + 1,
                    "target_date": d,
                    "open": round(o, 2),
                    "high": round(h, 2),
                    "low": round(l, 2),
                    "close": round(c, 2),
                    "q10": round(lo_b, 2),
                    "q50": round(c, 2),
                    "q90": round(hi_b, 2),
                }
            )
            prev_c = c
        return steps

    dates_252 = next_nse_trading_days(last_date, 252)
    steps_252 = _build(q10_252, q50_252, q90_252, dates_252, stitch=ens_steps)
    dates_w = [(last_date + pd.Timedelta(days=7 * (i + 1))).strftime("%Y-%m-%d") for i in range(156)]
    steps_3y = _build(q10_w, q50_w, q90_w, dates_w, stitch=None)

    payload = {
        "as_of_date": last_date.strftime("%Y-%m-%d"),
        "base_close": round(last_close, 2),
        "1D": steps_252[:1],
        "1W": steps_252[:5],
        "1M": steps_252[:22],
        "3M": steps_252[:63],
        "6M": steps_252[:126],
        "1Y": steps_252[:252],
        "3Y": steps_3y[:156],
        "ALL": steps_3y[:156],
    }
    save_path.write_text(json.dumps(payload), encoding="utf-8")
    return save_path


def export_history_json(
    latest_df: pd.DataFrame,
    guard: Any,
    max_bars: int = 2500,
    save_path: Path = HISTORY_LATEST_JSON,
    ticker: str = PRIMARY_TICKER,
) -> Path:
    """Export full daily OHLCV + EMA/RSI/MACD/ADX + intraday 15m bars + anomaly markers for Go/Gin."""
    from src.collect.market_data import load_intraday_market_data

    df = latest_df.sort_values("Date").tail(max_bars).reset_index(drop=True)
    ahist = guard.evaluate_history(df)
    anom_dates = {
        pd.Timestamp(d).strftime("%Y-%m-%d")
        for d in ahist.loc[ahist["is_anomaly_shock"], "Date"].tolist()
    }

    bars: List[Dict[str, Any]] = []
    markers: List[Dict[str, Any]] = []
    for _, r in df.iterrows():
        ds = pd.Timestamp(r["Date"]).strftime("%Y-%m-%d")
        bars.append(
            {
                "date": ds,
                "open": round(float(r["Open"]), 2),
                "high": round(float(r["High"]), 2),
                "low": round(float(r["Low"]), 2),
                "close": round(float(r["Close"]), 2),
                "volume": float(r["Volume"]),
                "ema_20": round(float(r["ema_20"]), 2) if "ema_20" in r else None,
                "ema_50": round(float(r["ema_50"]), 2) if "ema_50" in r else None,
                "ema_200": round(float(r["ema_200"]), 2) if "ema_200" in r else None,
                "rsi_14": round(float(r["rsi_14"]), 2) if "rsi_14" in r else None,
                "macd": round(float(r["macd"]), 4) if "macd" in r else None,
                "adx_14": round(float(r["adx_14"]), 2) if "adx_14" in r else None,
                "vol_ratio_20": round(float(r["vol_ratio_20"]), 2) if "vol_ratio_20" in r else None,
                "india_vix": round(float(r["india_vix"]), 2) if "india_vix" in r else None,
            }
        )
        if ds in anom_dates:
            markers.append({"date": ds, "price": round(float(r["High"]) * 1.015, 2)})

    intraday_bars: List[Dict[str, Any]] = []
    idf = load_intraday_market_data(ticker)
    if not idf.empty:
        for ts, r in idf.iterrows():
            intraday_bars.append(
                {
                    "date": pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M"),
                    "day": pd.Timestamp(ts).strftime("%Y-%m-%d"),
                    "open": round(float(r["Open"]), 2),
                    "high": round(float(r["High"]), 2),
                    "low": round(float(r["Low"]), 2),
                    "close": round(float(r["Close"]), 2),
                    "volume": float(r["Volume"]),
                }
            )

    save_path.write_text(
        json.dumps({"bars": bars, "intraday": intraday_bars, "anomaly_markers": markers}),
        encoding="utf-8",
    )
    return save_path


def fit_ensemble_weights(
    primary_ticker: str = PRIMARY_TICKER,
    horizon: int = DEFAULT_HORIZON,
) -> Dict[str, Any]:
    """Compute validation inverse-error weights strictly on val_start..val_end & calibrate kill-switch."""
    primary_df = pd.read_parquet(IRFC_DATASET_PATH).sort_values("Date").reset_index(drop=True)
    split = compute_chronological_split(primary_df, horizon=horizon)

    val_mask = (primary_df["Date"] >= split.val_start_date) & (primary_df["Date"] <= split.val_end_date)
    val_indices = primary_df.index[val_mask].tolist()
    val_df = primary_df.loc[val_indices].reset_index(drop=True)

    # Realized close deltas on validation slice: (N_val, horizon)
    actual_close_deltas = np.stack(
        [val_df[f"target_close_h{h}"].to_numpy(dtype=np.float64) for h in range(1, horizon + 1)],
        axis=1,
    )
    base_closes = val_df["Close"].to_numpy(dtype=np.float64)[:, None]

    # 1. LightGBM (CPU)
    lgbm_model = joblib.load(LGBM_ARTIFACT_PATH)
    lgbm_deltas = lgbm_model.predict_deltas_batch(val_df)  # (N_val, H, 7)

    # 2. Fuzzy Pattern Matcher (CPU, strictly causal cutoff per date)
    pm_model = joblib.load(PATTERN_MODEL_PATH)
    pm_deltas = np.zeros((len(val_indices), horizon, 7), dtype=np.float64)
    for i, orig_idx in enumerate(val_indices):
        hist = primary_df.iloc[: orig_idx + 1]
        res = pm_model.predict(hist, horizon=horizon, as_of_date=primary_df.loc[orig_idx, "Date"], primary_ticker=primary_ticker)
        pm_deltas[i] = res["raw_deltas"]

    # 3. PyTorch 1D-CNN+GRU (GPU FP16 -> cleanup VRAM)
    seq_all_deltas, seq_dates = predict_seq_batch(primary_df)
    seq_by_date = {d: seq_all_deltas[i] for i, d in enumerate(seq_dates)}
    seq_deltas = np.stack([seq_by_date[pd.Timestamp(d)] for d in val_df["Date"]], axis=0)
    cleanup_gpu()

    # 4. Chronos-3 Foundation Model (single load over evenly spaced validation origins -> cleanup VRAM)
    # Stride validation origins if very large so validation weighting finishes cleanly within seconds
    stride = max(1, len(val_indices) // 35)
    sub_pos = list(range(0, len(val_indices), stride))
    sub_orig_idx = [val_indices[p] for p in sub_pos]
    chronos_sub, chronos_model_id = predict_chronos_batch_origins(primary_df, sub_orig_idx, horizon=horizon)
    cleanup_gpu()

    # Compute INR Close MAE per model on validation slice
    def _inr_mae(pred_d: np.ndarray, true_d: np.ndarray, bases: np.ndarray) -> float:
        err_inr = np.abs((pred_d - true_d) * bases)
        return float(np.mean(err_inr))

    val_maes = {
        "lightgbm": _inr_mae(lgbm_deltas[:, :, 3], actual_close_deltas, base_closes),
        "seq_cnn_gru": _inr_mae(seq_deltas[:, :, 3], actual_close_deltas, base_closes),
        "chronos3": _inr_mae(
            chronos_sub[:, :, 3],
            actual_close_deltas[sub_pos],
            base_closes[sub_pos],
        ),
        "pattern_matcher": _inr_mae(pm_deltas[:, :, 3], actual_close_deltas, base_closes),
    }

    # Inverse-error weights (1 / MAE^1.5 with floor to keep ensemble diverse)
    inv_scores = {k: 1.0 / max(v, 0.25) ** 1.5 for k, v in val_maes.items()}
    total_inv = sum(inv_scores.values())
    weights = {k: round(v / total_inv, 4) for k, v in inv_scores.items()}
    # Normalize exact sum to 1.0
    diff = round(1.0 - sum(weights.values()), 4)
    weights["lightgbm"] = round(weights["lightgbm"] + diff, 4)

    # Calibrate Anomaly Guard rolling INR MAE kill-switch on validation ensemble h=1 errors
    w_non_c = weights["lightgbm"] + weights["seq_cnn_gru"] + weights["pattern_matcher"]
    ens_val_h1_delta = (
        lgbm_deltas[:, 0, 3] * weights["lightgbm"]
        + seq_deltas[:, 0, 3] * weights["seq_cnn_gru"]
        + pm_deltas[:, 0, 3] * weights["pattern_matcher"]
    ) / max(w_non_c, 1e-6)
    val_h1_abs_inr = np.abs((ens_val_h1_delta - actual_close_deltas[:, 0]) * base_closes[:, 0])

    if ANOMALY_GUARD_PATH.exists():
        guard = joblib.load(ANOMALY_GUARD_PATH)
        guard.calibrate_kill_switch(val_h1_abs_inr)
        joblib.dump(guard, ANOMALY_GUARD_PATH)
        logger.info("Calibrated kill-switch 90th-pct MAE threshold: ₹%.3f", guard.mae_threshold_inr)

    payload = {
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_ticker": primary_ticker,
        "chronos_model_id": chronos_model_id,
        "val_mae_inr": {k: round(v, 4) for k, v in val_maes.items()},
        "weights": weights,
    }
    ENSEMBLE_WEIGHTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved ensemble weights: %s (val MAEs ₹: %s)", weights, payload["val_mae_inr"])
    return payload


def load_ensemble_weights() -> Dict[str, float]:
    if ENSEMBLE_WEIGHTS_PATH.exists():
        try:
            data = json.loads(ENSEMBLE_WEIGHTS_PATH.read_text(encoding="utf-8"))
            w = data.get("weights", {})
            if all(k in w for k in MODEL_NAMES):
                s = sum(float(w[k]) for k in MODEL_NAMES)
                return {k: float(w[k]) / s for k in MODEL_NAMES}
        except Exception:
            pass
    return {"lightgbm": 0.35, "seq_cnn_gru": 0.30, "chronos3": 0.20, "pattern_matcher": 0.15}


def blend_deltas(
    deltas_by_model: Dict[str, np.ndarray],
    weights: Dict[str, float],
) -> np.ndarray:
    """Weighted blend of raw_deltas shape (horizon, 7) across available models."""
    active = [k for k in MODEL_NAMES if k in deltas_by_model]
    w_sum = sum(weights.get(k, 0.25) for k in active)
    first = deltas_by_model[active[0]]
    blended = np.zeros_like(first, dtype=np.float64)
    for k in active:
        blended += deltas_by_model[k] * (weights.get(k, 0.25) / w_sum)

    # Also capture cross-model epistemic dispersion in the 10th-90th quantile cone
    closes = np.stack([deltas_by_model[k][:, 3] for k in active], axis=0)
    model_spread = np.std(closes, axis=0)
    blended[:, 4] = np.minimum(blended[:, 4], blended[:, 3] - np.maximum(0.005, model_spread))
    blended[:, 6] = np.maximum(blended[:, 6], blended[:, 3] + np.maximum(0.005, model_spread))
    return blended


def generate_forecast_chart(
    history_df: pd.DataFrame,
    ensemble_steps: List[Dict[str, Any]],
    ticker: str,
    anomaly_status: Dict[str, Any],
    save_path: Path = FORECAST_PNG,
) -> Path:
    """Render dark-mode candlestick + forecast + 10-90% confidence cone PNG to outputs/forecast.png."""
    hist = history_df.tail(65).copy()
    hist["Date"] = pd.to_datetime(hist["Date"])

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7.5), gridspec_kw={"height_ratios": [3.4, 1.0]}, sharex=True
    )
    fig.patch.set_facecolor("#0b0f17")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f1520")
        ax.grid(color="#1f2937", linestyle="--", linewidth=0.6, alpha=0.7)

    # Plot historical candlesticks
    x_hist = np.arange(len(hist))
    for i, (_, row) in enumerate(hist.iterrows()):
        o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
        color = "#10b981" if c >= o else "#ef4444"
        ax1.plot([i, i], [l, h], color=color, linewidth=1.0)
        body_lo = min(o, c)
        body_hi = max(o, c)
        ax1.bar(i, max(body_hi - body_lo, 0.08), bottom=body_lo, width=0.62, color=color, edgecolor=color)

    # EMA overlays
    if "ema_20" in hist.columns:
        ax1.plot(x_hist, hist["ema_20"].values, color="#38bdf8", linewidth=1.2, label="EMA 20")
    if "ema_50" in hist.columns:
        ax1.plot(x_hist, hist["ema_50"].values, color="#f59e0b", linewidth=1.2, label="EMA 50")

    # Plot predicted future candlesticks + 10-90% confidence band
    n_h = len(hist)
    x_fut = np.arange(n_h, n_h + len(ensemble_steps))
    q10s = [s["q10"] for s in ensemble_steps]
    q90s = [s["q90"] for s in ensemble_steps]
    closes_f = [s["close"] for s in ensemble_steps]

    # Stitch cone smoothly from last historical close
    last_c = float(hist["Close"].iloc[-1])
    ax1.fill_between(
        np.concatenate([[n_h - 1], x_fut]),
        [last_c] + q10s,
        [last_c] + q90s,
        color="#38bdf8",
        alpha=0.18,
        label="10th–90th % Band",
    )
    ax1.plot(
        np.concatenate([[n_h - 1], x_fut]),
        [last_c] + closes_f,
        color="#38bdf8",
        linestyle="--",
        linewidth=1.6,
        label="Ensemble Close Path",
    )

    for j, s in enumerate(ensemble_steps):
        xi = n_h + j
        o, h, l, c = s["open"], s["high"], s["low"], s["close"]
        color = "#22d3ee" if c >= o else "#fb923c"
        ax1.plot([xi, xi], [l, h], color=color, linewidth=1.3)
        ax1.bar(
            xi,
            max(abs(c - o), 0.12),
            bottom=min(o, c),
            width=0.62,
            color=color,
            edgecolor="#ffffff",
            linewidth=0.7,
        )

    ax1.axvline(n_h - 0.5, color="#94a3b8", linestyle=":", linewidth=1.1)
    regime = anomaly_status.get("regime", "CALM")
    ks = anomaly_status.get("kill_switch_status", "NOMINAL")
    ax1.set_title(
        f"{ticker} Telemetry & Next-{len(ensemble_steps)}D INR Candlestick Forecast | Last: ₹{last_c:.2f} | Regime: {regime} | Guard: {ks}",
        fontsize=12,
        fontweight="bold",
        color="#f8fafc",
        pad=10,
    )
    ax1.set_ylabel("Price (₹)", color="#cbd5e1")
    ax1.legend(loc="upper left", frameon=True, facecolor="#0b0f17", edgecolor="#334155", fontsize=9)

    # Volume panel
    vols = hist["Volume"].to_numpy(dtype=float) / 1e6
    v_colors = ["#10b981" if float(r["Close"]) >= float(r["Open"]) else "#ef4444" for _, r in hist.iterrows()]
    ax2.bar(x_hist, vols, color=v_colors, alpha=0.75, width=0.65)
    ax2.set_ylabel("Vol (M)", color="#cbd5e1")

    all_labels = [d.strftime("%d %b") for d in hist["Date"]] + [
        pd.Timestamp(s["target_date"]).strftime("%d %b*") for s in ensemble_steps
    ]
    tick_pos = list(range(0, len(all_labels), max(1, len(all_labels) // 12)))
    if len(all_labels) - 1 not in tick_pos:
        tick_pos.append(len(all_labels) - 1)
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels([all_labels[i] for i in tick_pos], rotation=28, ha="right", fontsize=8.5, color="#cbd5e1")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


def run_live_prediction(
    ticker: str = PRIMARY_TICKER,
    horizon: int = DEFAULT_HORIZON,
    persist_db: bool = True,
) -> Dict[str, Any]:
    """Run full sequential inference strictly within 4 GB VRAM and persist outputs."""
    latest_df = pd.read_parquet(IRFC_LATEST_FEATURES_PATH).sort_values("Date").reset_index(drop=True)
    if latest_df.empty:
        raise RuntimeError("No curated latest features found. Run collect & curate first.")

    last_row = latest_df.iloc[-1]
    base_close = float(last_row["Close"])
    as_of_date = pd.Timestamp(last_row["Date"])
    as_of_str = as_of_date.strftime("%Y-%m-%d")
    target_dates = next_nse_trading_days(as_of_date, horizon)

    # Stage 1: Fuzzy Pattern Matcher (CPU)
    pm_model = joblib.load(PATTERN_MODEL_PATH)
    pm_out = pm_model.predict(latest_df, horizon=horizon, as_of_date=as_of_date, primary_ticker=ticker)

    # Stage 2: LightGBM (CPU)
    lgbm_model = joblib.load(LGBM_ARTIFACT_PATH)
    lgbm_out = lgbm_model.predict_single(latest_df, horizon=horizon)

    # Stage 3: PyTorch 1D-CNN+GRU (GPU FP16 -> immediate VRAM release)
    seq_out = predict_seq_single(latest_df, horizon=horizon)
    cleanup_gpu()

    # Stage 4: Chronos-3 Foundation Model (GPU FP16 -> immediate VRAM release)
    chronos_out = predict_chronos_single(latest_df, horizon=horizon)
    cleanup_gpu()

    # Stage 5: On-flight online reconciliation + adaptive weights + EWMA bias + conformal band scaling
    base_weights = load_ensemble_weights()
    db = TelemetryDB()
    correction_state = compute_online_correction(
        ticker=ticker,
        base_weights=base_weights,
        as_of_date=as_of_str,
        horizon=horizon,
        db=db,
    )
    weights = correction_state.get("adjusted_weights", base_weights)

    deltas_by_model = {
        "lightgbm": lgbm_out["raw_deltas"],
        "seq_cnn_gru": seq_out["raw_deltas"],
        "chronos3": chronos_out["raw_deltas"],
        "pattern_matcher": pm_out["raw_deltas"],
    }
    ens_deltas_raw = blend_deltas(deltas_by_model, weights)
    ens_deltas = apply_on_flight_correction(ens_deltas_raw, correction_state)

    ens_steps: List[Dict[str, Any]] = []
    for h in range(horizon):
        d = ens_deltas[h]
        candle = reconstruct_ohlc_step(base_close, d[0], d[1], d[2], d[3], d[4], d[5], d[6])
        candle["horizon_step"] = h + 1
        candle["target_date"] = target_dates[h]
        ens_steps.append(candle)

    forecasts_by_model = {
        "ensemble": ens_steps,
        "lightgbm": lgbm_out["steps"],
        "seq_cnn_gru": seq_out["steps"],
        "chronos3": chronos_out["steps"],
        "pattern_matcher": pm_out["steps"],
    }

    # Stage 6: Telemetry Anomaly & Regime Check-Engine Guard (uses live reconciled MAE when available)
    guard = joblib.load(ANOMALY_GUARD_PATH)
    live_mae = (
        float(correction_state["recent_mae_inr"])
        if correction_state.get("n_reconciled", 0) >= 3 and correction_state.get("recent_mae_inr", 0) > 0
        else None
    )
    anomaly_status = guard.evaluate_latest(latest_df, ticker=ticker, current_rolling_mae_inr=live_mae)
    export_history_json(latest_df, guard, ticker=ticker)
    export_horizon_forecasts(latest_df, ens_steps)

    # Save CSV
    rows_csv = []
    for s in ens_steps:
        rows_csv.append(
            {
                "ticker": ticker,
                "as_of_date": as_of_str,
                "base_close_inr": round(base_close, 2),
                "horizon_step": s["horizon_step"],
                "target_date": s["target_date"],
                "pred_open_inr": s["open"],
                "pred_high_inr": s["high"],
                "pred_low_inr": s["low"],
                "pred_close_inr": s["close"],
                "band_q10_inr": s["q10"],
                "band_q50_inr": s["q50"],
                "band_q90_inr": s["q90"],
                "expected_chg_pct": round((s["close"] / base_close - 1.0) * 100.0, 2),
            }
        )
    pd.DataFrame(rows_csv).to_csv(LATEST_FORECAST_CSV, index=False)

    # Save chart
    generate_forecast_chart(latest_df, ens_steps, ticker, anomaly_status, FORECAST_PNG)

    # Persist into SQLite
    run_id = uuid.uuid4().hex[:12]
    meta = {
        "weights": weights,
        "base_weights": base_weights,
        "online_correction": correction_state,
        "chronos_model_id": chronos_out.get("model_id"),
        "pattern_win_rate_1d_pct": pm_out.get("win_rate_1d_pct"),
        "pattern_win_rate_horizon_pct": pm_out.get("win_rate_horizon_pct"),
        "top_3candle_matches": pm_out.get("top_3candle_matches", []),
        "top_5candle_matches": pm_out.get("top_5candle_matches", []),
    }
    if persist_db:
        db.insert_anomaly_log(anomaly_status)
        db.insert_price_forecasts(
            run_id=run_id,
            ticker=ticker,
            as_of_date=as_of_str,
            base_close=base_close,
            forecasts_by_model=forecasts_by_model,
            metadata=meta,
        )

    return {
        "run_id": run_id,
        "ticker": ticker,
        "as_of_date": as_of_str,
        "base_close": round(base_close, 2),
        "horizon": horizon,
        "weights": weights,
        "online_correction": correction_state,
        "chronos_model_id": chronos_out.get("model_id"),
        "forecasts": forecasts_by_model,
        "anomaly": anomaly_status,
        "pattern_matches": {
            "win_rate_1d_pct": pm_out.get("win_rate_1d_pct"),
            "win_rate_horizon_pct": pm_out.get("win_rate_horizon_pct"),
            "top_3candle": pm_out.get("top_3candle_matches", []),
            "top_5candle": pm_out.get("top_5candle_matches", []),
        },
        "csv_path": str(LATEST_FORECAST_CSV),
        "chart_path": str(FORECAST_PNG),
    }
