"""Online on-flight forecast reconciliation, EWMA bias debiasing, adaptive re-weighting & conformal band scaling."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.collect.market_data import load_daily_market_data
from src.config import DEFAULT_HORIZON, MODELS_DIR, PRIMARY_TICKER
from src.storage.telemetry_db import TelemetryDB

logger = logging.getLogger(__name__)

ONLINE_STATE_PATH = MODELS_DIR / "online_corrector_state.json"
SUB_MODELS = ["lightgbm", "seq_cnn_gru", "chronos3", "pattern_matcher"]


def reconcile_stored_forecasts(
    ticker: str = PRIMARY_TICKER,
    db: TelemetryDB | None = None,
) -> int:
    """Match all matured stored price_forecasts in SQLite against realized NSE daily closes."""
    db = db or TelemetryDB()
    daily = load_daily_market_data(ticker)
    if daily.empty:
        return 0

    close_by_date: Dict[str, float] = {
        pd.Timestamp(dt).strftime("%Y-%m-%d"): float(row["Close"])
        for dt, row in daily.iterrows()
    }
    max_actual_date = max(close_by_date.keys())
    pending = db.get_unreconciled_forecasts(ticker=ticker, max_target_date=max_actual_date)
    if not pending:
        return 0

    reconciled_rows: List[Dict[str, Any]] = []
    for pf in pending:
        t_date = str(pf["target_date"])
        if t_date not in close_by_date:
            continue
        actual_c = close_by_date[t_date]
        pred_c = float(pf["pred_close"])
        base_c = float(pf["base_close"])
        err_inr = pred_c - actual_c
        abs_err = abs(err_inr)
        err_pct = (err_inr / max(actual_c, 0.05)) * 100.0
        in_band = float(pf["band_q10"]) <= actual_c <= float(pf["band_q90"])
        dir_hit = np.sign(pred_c - base_c) == np.sign(actual_c - base_c)

        reconciled_rows.append(
            {
                "forecast_id": int(pf["id"]),
                "ticker": ticker,
                "as_of_date": str(pf["as_of_date"]),
                "model_name": str(pf["model_name"]),
                "horizon_step": int(pf["horizon_step"]),
                "target_date": t_date,
                "base_close": base_c,
                "pred_close": round(pred_c, 2),
                "actual_close": round(actual_c, 2),
                "error_inr": round(err_inr, 3),
                "abs_error_inr": round(abs_err, 3),
                "error_pct": round(err_pct, 3),
                "in_band_10_90": bool(in_band),
                "direction_hit": bool(dir_hit),
            }
        )

    n = db.insert_reconciliations(reconciled_rows)
    if n > 0:
        logger.info("Reconciled %d matured forecasts against realized closes for %s.", n, ticker)
    return n


def _ewma(values: List[float], alpha: float = 0.25) -> float:
    """Compute exponentially weighted average where values[0] is oldest, values[-1] is newest."""
    if not values:
        return 0.0
    acc = float(values[0])
    for v in values[1:]:
        acc = alpha * float(v) + (1.0 - alpha) * acc
    return acc


def compute_online_correction(
    ticker: str,
    base_weights: Dict[str, float],
    as_of_date: str,
    horizon: int = DEFAULT_HORIZON,
    db: TelemetryDB | None = None,
) -> Dict[str, Any]:
    """Compute on-flight EWMA bias debiasing, adaptive model weights, and conformal band scaling."""
    db = db or TelemetryDB()
    n_new = reconcile_stored_forecasts(ticker=ticker, db=db)
    recs = db.get_recent_reconciliations(ticker=ticker, limit=250)

    # Reverse so chronological oldest -> newest for EWMA calculation
    recs_chrono = list(reversed(recs))
    ens_recs = [r for r in recs_chrono if r["model_name"] == "ensemble"]

    # 1. EWMA signed bias delta correction per horizon: bias_h = EWMA((actual - pred) / base)
    # Damped & capped at +/- 1.5% so single outlier days never destabilize forecasts
    bias_deltas: Dict[str, float] = {}
    for h in range(1, horizon + 1):
        h_recs = [r for r in ens_recs if int(r["horizon_step"]) == h][-20:]
        if len(h_recs) >= 2:
            signed_deltas = [
                (float(r["actual_close"]) - float(r["pred_close"])) / max(float(r["base_close"]), 0.05)
                for r in h_recs
            ]
            # Ramp correction strength smoothly from 0.25 -> 0.65 as more live samples mature
            damp = min(0.65, 0.20 + 0.04 * len(h_recs))
            raw_bias = _ewma(signed_deltas, alpha=0.28) * damp
            bias_deltas[str(h)] = round(float(np.clip(raw_bias, -0.015, 0.015)), 5)
        else:
            bias_deltas[str(h)] = 0.0

    # 2. Adaptive Online Model Re-weighting (blend 65% base validation weights + 35% recent online inverse-EWMA-MAE)
    adjusted_weights = dict(base_weights)
    online_maes: Dict[str, float] = {}
    for m in SUB_MODELS:
        m_recs = [r for r in recs_chrono if r["model_name"] == m][-30:]
        if len(m_recs) >= 3:
            online_maes[m] = round(_ewma([float(r["abs_error_inr"]) for r in m_recs], alpha=0.25), 3)

    if len(online_maes) == len(SUB_MODELS):
        inv = {m: 1.0 / max(online_maes[m], 0.25) ** 1.3 for m in SUB_MODELS}
        tot = sum(inv.values())
        live_w = {m: inv[m] / tot for m in SUB_MODELS}
        blend_alpha = min(0.45, 0.15 + 0.02 * len(ens_recs))
        merged = {
            m: (1.0 - blend_alpha) * float(base_weights.get(m, 0.25)) + blend_alpha * live_w[m]
            for m in SUB_MODELS
        }
        s = sum(merged.values())
        adjusted_weights = {m: round(merged[m] / s, 4) for m in SUB_MODELS}

    # 3. Online Conformal Band Scale (target 80% coverage for 10th-90th cone)
    recent_mae = 0.0
    recent_cov = 80.0
    band_scale = 1.0
    if len(ens_recs) >= 3:
        tail_ens = ens_recs[-30:]
        recent_mae = round(_ewma([float(r["abs_error_inr"]) for r in tail_ens], alpha=0.25), 3)
        recent_cov = round(float(np.mean([int(r["in_band_10_90"]) for r in tail_ens]) * 100.0), 1)
        # Smooth proportional conformal adjustment bounded within [0.80, 1.35]
        cov_gap = (80.0 - recent_cov) / 100.0  # positive if under-covering -> widen cone
        band_scale = round(float(np.clip(1.0 + cov_gap * 0.75, 0.80, 1.35)), 3)

    state: Dict[str, Any] = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ticker": ticker,
        "as_of_date": as_of_date,
        "newly_reconciled": n_new,
        "n_reconciled": len(ens_recs),
        "recent_mae_inr": recent_mae,
        "recent_band_cov_pct": recent_cov,
        "band_scale": band_scale,
        "bias_deltas": bias_deltas,
        "base_weights": base_weights,
        "adjusted_weights": adjusted_weights,
        "online_model_maes_inr": online_maes,
        "status": "ACTIVE_CORRECTING" if len(ens_recs) >= 2 else "MONITORING_LEDGER",
    }

    ONLINE_STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    db.insert_online_correction(state)
    return state


def apply_on_flight_correction(
    ens_deltas: np.ndarray,
    correction_state: Dict[str, Any],
) -> np.ndarray:
    """Apply EWMA horizon bias shift + online conformal band scaling to raw ensemble deltas (H, 7)."""
    out = ens_deltas.copy().astype(np.float64)
    bias_map = correction_state.get("bias_deltas", {})
    band_scale = float(correction_state.get("band_scale", 1.0))

    for h in range(out.shape[0]):
        b = float(bias_map.get(str(h + 1), 0.0))
        # Shift OHLC + median together by bounded EWMA bias residual
        out[h, 0] += b
        out[h, 1] += b
        out[h, 2] += b
        out[h, 3] += b
        out[h, 5] += b
        # Scale 10th-90th band width around corrected close
        lo_half = max(0.004, out[h, 3] - (out[h, 4] + b)) * band_scale
        hi_half = max(0.004, (out[h, 6] + b) - out[h, 3]) * band_scale
        out[h, 4] = out[h, 3] - lo_half
        out[h, 6] = out[h, 3] + hi_half

    return out
