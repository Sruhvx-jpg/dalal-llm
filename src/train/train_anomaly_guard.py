"""Telemetry 'Check-Engine' Unknown-Value Detectors: IsolationForest, 3-State HMM, MAE Kill-Switch."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_HORIZON, MODELS_DIR, N_JOBS, PRIMARY_TICKER, RANDOM_SEED
from src.curate.build_dataset import IRFC_DATASET_PATH
from src.train.splits import compute_chronological_split

logger = logging.getLogger(__name__)

ANOMALY_GUARD_PATH = MODELS_DIR / "anomaly_guard.pkl"

ISO_FEATURES = [
    "ret_1d",
    "vol_ratio_20",
    "hl_range_pct",
    "abnormal_ret_nifty",
    "sector_rel_strength",
    "india_vix_chg",
]

REGIME_FEATURES = [
    "realized_vol_10",
    "atr_14_pct",
    "adx_14",
    "india_vix",
    "ret_5d",
]


class TelemetryAnomalyGuard:
    """Three-layer check-engine guard: IsolationForest + 3-State HMM + Rolling MAE Kill-Switch."""

    def __init__(self) -> None:
        self.iso_scaler = StandardScaler()
        self.iso_model = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            n_jobs=N_JOBS,
            random_state=RANDOM_SEED,
        )
        self.regime_scaler = StandardScaler()
        self.regime_model: Any = None
        self.regime_backend: str = "hmm"
        self.state_to_label: Dict[int, str] = {0: "CALM", 1: "TRENDING", 2: "HIGH-VOL / PANIC"}
        self.mae_threshold_inr: float = 10.0
        self.rolling_mae_inr: float = 0.0

    def fit(self, primary_df: pd.DataFrame, horizon: int = DEFAULT_HORIZON) -> "TelemetryAnomalyGuard":
        split = compute_chronological_split(primary_df, horizon=horizon)
        train_df = primary_df[primary_df["Date"] <= split.train_end_date].copy()

        # 1. Isolation Forest fit strictly on training slice
        X_iso = self.iso_scaler.fit_transform(train_df[ISO_FEATURES].to_numpy(dtype=np.float64))
        self.iso_model.fit(X_iso)

        # 2. 3-State HMM (fallback GaussianMixture) fit strictly on training slice
        X_reg = self.regime_scaler.fit_transform(train_df[REGIME_FEATURES].to_numpy(dtype=np.float64))
        try:
            from hmmlearn.hmm import GaussianHMM

            hmm = GaussianHMM(
                n_components=3,
                covariance_type="diag",
                n_iter=200,
                random_state=RANDOM_SEED,
            )
            hmm.fit(X_reg)
            states = hmm.predict(X_reg)
            if len(np.unique(states)) < 2:
                raise RuntimeError("HMM collapsed into <2 states")
            self.regime_model = hmm
            self.regime_backend = "hmmlearn"
        except Exception as exc:
            logger.warning("HMM fit fallback to GaussianMixture: %s", exc)
            gmm = GaussianMixture(n_components=3, covariance_type="diag", random_state=RANDOM_SEED)
            gmm.fit(X_reg)
            states = gmm.predict(X_reg)
            self.regime_model = gmm
            self.regime_backend = "gmm"

        # Map latent states deterministically by realized volatility + ADX
        vol_by_state: Dict[int, float] = {}
        adx_by_state: Dict[int, float] = {}
        for s in range(3):
            mask = states == s
            if mask.any():
                vol_by_state[s] = float(train_df.loc[mask, "realized_vol_10"].mean())
                adx_by_state[s] = float(train_df.loc[mask, "adx_14"].mean())
            else:
                vol_by_state[s] = 0.02 * (s + 1)
                adx_by_state[s] = 20.0

        # Highest volatility state -> HIGH-VOL / PANIC
        panic_state = max(vol_by_state, key=vol_by_state.get)
        remaining = [s for s in range(3) if s != panic_state]
        # Between remaining two, higher ADX / trend strength -> TRENDING, lower -> CALM
        trend_state = max(remaining, key=lambda s: adx_by_state[s] + vol_by_state[s] * 500.0)
        calm_state = [s for s in remaining if s != trend_state][0]

        self.state_to_label = {
            calm_state: "CALM",
            trend_state: "TRENDING",
            panic_state: "HIGH-VOL / PANIC",
        }

        # Initial 90th-percentile INR price move baseline (refined after validation/backtest)
        h1_abs_inr = np.abs(train_df["target_close_h1"].to_numpy(dtype=np.float64) * train_df["Close"].to_numpy(dtype=np.float64))
        self.mae_threshold_inr = round(float(np.percentile(h1_abs_inr, 90)), 3)
        self.rolling_mae_inr = round(float(np.mean(h1_abs_inr[-20:])), 3)

        logger.info(
            "Trained TelemetryAnomalyGuard (%s) | states=%s | init_mae_thresh=₹%.2f",
            self.regime_backend,
            self.state_to_label,
            self.mae_threshold_inr,
        )
        return self

    def calibrate_kill_switch(self, val_abs_errors_inr: np.ndarray, recent_rolling_mae_inr: Optional[float] = None) -> None:
        """Store 90th-percentile rolling out-of-sample INR MAE threshold."""
        if len(val_abs_errors_inr) >= 10:
            s = pd.Series(val_abs_errors_inr, dtype=float)
            rolling = s.rolling(10, min_periods=5).mean().dropna().to_numpy()
            if len(rolling) > 0:
                self.mae_threshold_inr = round(float(np.percentile(rolling, 90)), 3)
                self.rolling_mae_inr = round(
                    float(recent_rolling_mae_inr if recent_rolling_mae_inr is not None else rolling[-1]),
                    3,
                )

    def evaluate_history(self, df: pd.DataFrame) -> pd.DataFrame:
        """Annotate every row of a ticker DataFrame with regime, anomaly score, and shock flags."""
        X_iso = self.iso_scaler.transform(df[ISO_FEATURES].to_numpy(dtype=np.float64))
        iso_scores = self.iso_model.decision_function(X_iso)  # lower = more anomalous
        iso_preds = self.iso_model.predict(X_iso)  # -1 = anomaly, 1 = normal

        X_reg = self.regime_scaler.transform(df[REGIME_FEATURES].to_numpy(dtype=np.float64))
        raw_states = self.regime_model.predict(X_reg)
        labels = [self.state_to_label.get(int(s), "CALM") for s in raw_states]

        event_flag = df["event_flag"].to_numpy(dtype=int) if "event_flag" in df.columns else np.zeros(len(df), dtype=int)
        is_shock = iso_preds == -1
        unexplained = is_shock & (event_flag == 0)

        out = pd.DataFrame(
            {
                "Date": df["Date"].values,
                "regime": labels,
                "regime_id": raw_states.astype(int),
                "anomaly_score": np.round(iso_scores, 4),
                "is_anomaly_shock": is_shock.astype(bool),
                "unexplained_shock": unexplained.astype(bool),
            }
        )
        return out

    def evaluate_latest(
        self,
        df: pd.DataFrame,
        ticker: str = PRIMARY_TICKER,
        current_rolling_mae_inr: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluate the live check-engine status for the most recent trading day."""
        hist = self.evaluate_history(df.tail(60))
        last = hist.iloc[-1]

        rolling_mae = (
            float(current_rolling_mae_inr)
            if current_rolling_mae_inr is not None
            else float(self.rolling_mae_inr)
        )
        kill_switch = bool(
            (rolling_mae > self.mae_threshold_inr)
            or (bool(last["unexplained_shock"]) and last["regime"] == "HIGH-VOL / PANIC")
        )
        status_badge = "HIGH_UNCERTAINTY" if kill_switch else "NOMINAL"

        return {
            "ticker": ticker,
            "as_of_date": pd.Timestamp(last["Date"]).strftime("%Y-%m-%d"),
            "regime": str(last["regime"]),
            "regime_id": int(last["regime_id"]),
            "anomaly_score": float(last["anomaly_score"]),
            "is_anomaly_shock": bool(last["is_anomaly_shock"]),
            "unexplained_shock": bool(last["unexplained_shock"]),
            "kill_switch_triggered": kill_switch,
            "kill_switch_status": status_badge,
            "rolling_mae_inr": round(rolling_mae, 3),
            "mae_threshold_inr": round(float(self.mae_threshold_inr), 3),
            "regime_backend": self.regime_backend,
            "recent_anomaly_dates": [
                pd.Timestamp(d).strftime("%Y-%m-%d")
                for d in hist.loc[hist["is_anomaly_shock"], "Date"].tolist()
            ],
        }


def train_and_save_anomaly_guard(
    horizon: int = DEFAULT_HORIZON,
    save_path: Path = ANOMALY_GUARD_PATH,
) -> TelemetryAnomalyGuard:
    primary_df = pd.read_parquet(IRFC_DATASET_PATH)
    guard = TelemetryAnomalyGuard().fit(primary_df, horizon=horizon)
    joblib.dump(guard, save_path)
    logger.info("Saved TelemetryAnomalyGuard to %s", save_path)
    return guard


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save_anomaly_guard()
