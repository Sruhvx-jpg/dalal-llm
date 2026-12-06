"""PyTorch 1D-CNN + 2-Layer GRU Direct Multi-Step Candlestick Model (FP16 / 4GB VRAM safe)."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    DEFAULT_HORIZON,
    FEATURE_COLUMNS,
    LOOKBACK_WINDOW,
    MODELS_DIR,
    PRIMARY_TICKER,
    RANDOM_SEED,
    TORCH_BATCH_SIZE,
    cleanup_gpu,
    get_torch_device,
    next_nse_trading_days,
    reconstruct_ohlc_step,
)
from src.curate.build_dataset import BASKET_DATASET_PATH, IRFC_DATASET_PATH
from src.train.splits import compute_chronological_split

logger = logging.getLogger(__name__)

SEQ_MODEL_PATH = MODELS_DIR / "seq_model.pt"
SEQ_SCALER_PATH = MODELS_DIR / "seq_scaler.pkl"


class CandleCNNGRU(nn.Module):
    """1D-CNN over 20-candle lookback -> 2-layer GRU (64 hidden, dropout 0.3) -> direct multi-step OHLC+quantiles."""

    def __init__(
        self,
        num_features: int,
        horizon: int = DEFAULT_HORIZON,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.horizon = horizon
        self.hidden_dim = hidden_dim

        self.conv = nn.Sequential(
            nn.Conv1d(num_features, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon * 7),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F)
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, L, H)
        gru_out, _ = self.gru(c)  # (B, L, H)
        last_h = gru_out[:, -1, :]
        mean_h = gru_out.mean(dim=1)
        feat = self.norm(torch.cat([last_h, mean_h], dim=-1))
        out = self.head(feat).view(-1, self.horizon, 7)
        return out


def _pinball_loss(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    diff = target - pred
    return torch.maximum(q * diff, (q - 1.0) * diff).mean()


def _candlestick_multitask_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combined Huber OHLC loss + quantile pinball loss + OHLC structural penalty.

    pred:   (B, H, 7) -> [open, high, low, close, q10, q50, q90]
    target: (B, H, 4) -> [open, high, low, close]
    """
    ohlc_pred = pred[:, :, :4]
    huber = nn.functional.smooth_l1_loss(ohlc_pred, target, beta=0.015)

    close_t = target[:, :, 3]
    q10_l = _pinball_loss(pred[:, :, 4], close_t, 0.10)
    q50_l = _pinball_loss(pred[:, :, 5], close_t, 0.50)
    q90_l = _pinball_loss(pred[:, :, 6], close_t, 0.90)

    # Soft structural consistency penalties
    oc_max = torch.maximum(pred[:, :, 0], pred[:, :, 3])
    oc_min = torch.minimum(pred[:, :, 0], pred[:, :, 3])
    high_pen = torch.relu(oc_max - pred[:, :, 1]).mean()
    low_pen = torch.relu(pred[:, :, 2] - oc_min).mean()
    q_cross_pen = (
        torch.relu(pred[:, :, 4] - pred[:, :, 5]).mean()
        + torch.relu(pred[:, :, 5] - pred[:, :, 6]).mean()
    )

    return huber + 0.6 * (q10_l + q50_l + q90_l) + 0.35 * (high_pen + low_pen + q_cross_pen)


def _build_sequences(
    df: pd.DataFrame,
    scaler: RobustScaler,
    feature_cols: List[str],
    lookback: int,
    horizon: int,
    min_date: Optional[pd.Timestamp] = None,
    max_date: Optional[pd.Timestamp] = None,
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    """Build strictly causal sliding windows per ticker without crossing ticker boundaries."""
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    dates_out: List[pd.Timestamp] = []

    for _, grp in df.groupby("ticker"):
        g = grp.sort_values("Date").reset_index(drop=True)
        if len(g) < lookback:
            continue
        feats_raw = g[feature_cols].to_numpy(dtype=np.float32)
        feats_scaled = np.clip(scaler.transform(feats_raw), -8.0, 8.0).astype(np.float32)

        t_mat = np.zeros((len(g), horizon, 4), dtype=np.float32)
        for h in range(1, horizon + 1):
            t_mat[:, h - 1, 0] = g[f"target_open_h{h}"].to_numpy(dtype=np.float32)
            t_mat[:, h - 1, 1] = g[f"target_high_h{h}"].to_numpy(dtype=np.float32)
            t_mat[:, h - 1, 2] = g[f"target_low_h{h}"].to_numpy(dtype=np.float32)
            t_mat[:, h - 1, 3] = g[f"target_close_h{h}"].to_numpy(dtype=np.float32)

        g_dates = pd.to_datetime(g["Date"]).tolist()
        for idx in range(lookback - 1, len(g)):
            d = g_dates[idx]
            if min_date is not None and d < min_date:
                continue
            if max_date is not None and d > max_date:
                continue
            xs.append(feats_scaled[idx - lookback + 1 : idx + 1])
            ys.append(t_mat[idx])
            dates_out.append(d)

    if not xs:
        return (
            np.zeros((0, lookback, len(feature_cols)), dtype=np.float32),
            np.zeros((0, horizon, 4), dtype=np.float32),
            [],
        )
    return np.stack(xs, axis=0), np.stack(ys, axis=0), dates_out


def _run_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_x: np.ndarray,
    val_y: np.ndarray,
    device: str,
    epochs: int,
    lr: float,
    patience: int,
    stage_name: str,
) -> Tuple[nn.Module, float, str]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device == "cuda"
    scaler_amp = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    vx_t = torch.from_numpy(val_x)
    vy_t = torch.from_numpy(val_y)

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            try:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.amp.autocast("cuda"):
                        pred = model(bx)
                        loss = _candlestick_multitask_loss(pred, by)
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler_amp.step(optimizer)
                    scaler_amp.update()
                else:
                    pred = model(bx)
                    loss = _candlestick_multitask_loss(pred, by)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device == "cuda":
                    logger.warning("Seq2Seq CUDA OOM during %s -> falling back to CPU.", stage_name)
                    device = "cpu"
                    use_amp = False
                    model.to("cpu")
                    cleanup_gpu()
                else:
                    raise

        scheduler.step()

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            vx_d = vx_t.to(device)
            vy_d = vy_t.to(device)
            if use_amp:
                with torch.amp.autocast("cuda"):
                    vp = model(vx_d)
                    vloss = float(_candlestick_multitask_loss(vp, vy_d).item())
            else:
                vp = model(vx_d)
                vloss = float(_candlestick_multitask_loss(vp, vy_d).item())

        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("%s early stopped at epoch %d (best_val=%.5f)", stage_name, epoch, best_val)
                break

    model.load_state_dict(best_state)
    return model, best_val, device


def train_and_save_seq_model(
    primary_ticker: str = PRIMARY_TICKER,
    horizon: int = DEFAULT_HORIZON,
    lookback: int = LOOKBACK_WINDOW,
) -> Dict[str, Any]:
    """Pretrain 1D-CNN+GRU on basket training dates, fine-tune on primary ticker, save & free VRAM."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    basket_df = pd.read_parquet(BASKET_DATASET_PATH)
    primary_df = pd.read_parquet(IRFC_DATASET_PATH)
    split = compute_chronological_split(primary_df, horizon=horizon)

    # Fit scaler STRICTLY on training dates only (zero leakage)
    train_rows = basket_df[basket_df["Date"] <= split.train_end_date]
    scaler = RobustScaler()
    scaler.fit(train_rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    joblib.dump(
        {"scaler": scaler, "feature_cols": FEATURE_COLUMNS, "lookback": lookback, "horizon": horizon},
        SEQ_SCALER_PATH,
    )

    X_basket_tr, y_basket_tr, _ = _build_sequences(
        basket_df, scaler, FEATURE_COLUMNS, lookback, horizon, max_date=split.train_end_date
    )
    X_prim_tr, y_prim_tr, _ = _build_sequences(
        primary_df, scaler, FEATURE_COLUMNS, lookback, horizon, max_date=split.train_end_date
    )
    X_prim_va, y_prim_va, _ = _build_sequences(
        primary_df,
        scaler,
        FEATURE_COLUMNS,
        lookback,
        horizon,
        min_date=split.val_start_date,
        max_date=split.val_end_date,
    )

    device = get_torch_device()
    logger.info(
        "Training CandleCNNGRU on %s | basket_tr=%d | %s_tr=%d | %s_va=%d",
        device,
        len(X_basket_tr),
        primary_ticker,
        len(X_prim_tr),
        primary_ticker,
        len(X_prim_va),
    )

    model = CandleCNNGRU(
        num_features=len(FEATURE_COLUMNS),
        horizon=horizon,
        hidden_dim=64,
        dropout=0.3,
    ).to(device)

    try:
        # Stage 1: Basket pretraining
        basket_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_basket_tr), torch.from_numpy(y_basket_tr)),
            batch_size=TORCH_BATCH_SIZE,
            shuffle=True,
        )
        model, pre_val, device = _run_epochs(
            model,
            basket_loader,
            X_prim_va,
            y_prim_va,
            device=device,
            epochs=28,
            lr=1.5e-3,
            patience=6,
            stage_name="BasketPretrain",
        )

        # Stage 2: Fine-tune specifically on primary ticker (IRFC.NS)
        prim_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_prim_tr), torch.from_numpy(y_prim_tr)),
            batch_size=TORCH_BATCH_SIZE,
            shuffle=True,
        )
        model, ft_val, device = _run_epochs(
            model,
            prim_loader,
            X_prim_va,
            y_prim_va,
            device=device,
            epochs=35,
            lr=4e-4,
            patience=8,
            stage_name=f"FineTune({primary_ticker})",
        )

        # Save CPU checkpoint so loading is device-agnostic
        ckpt = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "num_features": len(FEATURE_COLUMNS),
            "horizon": horizon,
            "lookback": lookback,
            "hidden_dim": 64,
            "dropout": 0.3,
            "pretrain_val_loss": pre_val,
            "finetune_val_loss": ft_val,
        }
        torch.save(ckpt, SEQ_MODEL_PATH)
        logger.info(
            "Saved CandleCNNGRU to %s (pre_val=%.5f -> ft_val=%.5f)",
            SEQ_MODEL_PATH,
            pre_val,
            ft_val,
        )
        return {"pretrain_val_loss": pre_val, "finetune_val_loss": ft_val, "device": device}
    finally:
        del model
        cleanup_gpu()


def predict_seq_batch(df_ticker: pd.DataFrame) -> Tuple[np.ndarray, List[pd.Timestamp]]:
    """Run batch inference for a single ticker DataFrame and immediately release GPU VRAM."""
    meta = joblib.load(SEQ_SCALER_PATH)
    scaler = meta["scaler"]
    feature_cols = meta["feature_cols"]
    lookback = int(meta["lookback"])
    horizon = int(meta["horizon"])

    ckpt = torch.load(SEQ_MODEL_PATH, map_location="cpu", weights_only=True)
    device = get_torch_device()
    model = CandleCNNGRU(
        num_features=int(ckpt["num_features"]),
        horizon=int(ckpt["horizon"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.to(device)

    g = df_ticker.sort_values("Date").reset_index(drop=True)
    feats = np.clip(scaler.transform(g[feature_cols].to_numpy(dtype=np.float32)), -8.0, 8.0).astype(
        np.float32
    )
    seqs = []
    dates = []
    for idx in range(lookback - 1, len(g)):
        seqs.append(feats[idx - lookback + 1 : idx + 1])
        dates.append(pd.Timestamp(g["Date"].iloc[idx]))

    if not seqs:
        del model
        cleanup_gpu()
        return np.zeros((0, horizon, 7), dtype=np.float64), []

    X_all = np.stack(seqs, axis=0)
    preds = []
    try:
        with torch.no_grad():
            for i in range(0, len(X_all), 64):
                bx = torch.from_numpy(X_all[i : i + 64]).to(device)
                if device == "cuda":
                    with torch.amp.autocast("cuda"):
                        out = model(bx)
                else:
                    out = model(bx)
                preds.append(out.float().cpu().numpy())
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and device == "cuda":
            model.to("cpu")
            cleanup_gpu()
            preds = []
            with torch.no_grad():
                for i in range(0, len(X_all), 64):
                    out = model(torch.from_numpy(X_all[i : i + 64]))
                    preds.append(out.float().numpy())
        else:
            raise
    finally:
        del model
        cleanup_gpu()

    return np.concatenate(preds, axis=0).astype(np.float64), dates


def predict_seq_single(
    history_df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
) -> Dict[str, Any]:
    """Predict next-N INR candlesticks from the latest 20-candle window and clear VRAM."""
    meta = joblib.load(SEQ_SCALER_PATH)
    lookback = int(meta["lookback"])
    trained_h = int(meta["horizon"])

    tail = history_df.sort_values("Date").tail(lookback).reset_index(drop=True)
    if len(tail) < lookback:
        raise ValueError(f"Need at least {lookback} candles for Seq2Seq inference, got {len(tail)}.")

    preds, _ = predict_seq_batch(tail)
    deltas_full = preds[-1]  # (trained_h, 7)

    base_close = float(tail["Close"].iloc[-1])
    as_of_date = pd.Timestamp(tail["Date"].iloc[-1])
    target_dates = next_nse_trading_days(as_of_date, horizon)

    steps: List[Dict[str, Any]] = []
    out_deltas = np.zeros((horizon, 7), dtype=np.float64)
    for h in range(horizon):
        if h < trained_h:
            d = deltas_full[h]
        else:
            step_drift = deltas_full[-1] - deltas_full[-2] if trained_h >= 2 else deltas_full[-1] * 0.2
            d = deltas_full[-1] + step_drift * (h - trained_h + 1)
        out_deltas[h] = d
        candle = reconstruct_ohlc_step(base_close, d[0], d[1], d[2], d[3], d[4], d[5], d[6])
        candle["horizon_step"] = h + 1
        candle["target_date"] = target_dates[h]
        steps.append(candle)

    return {"steps": steps, "raw_deltas": out_deltas}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_and_save_seq_model()
