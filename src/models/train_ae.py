# farm-bazlı Autoencoder eğitimi

#src/models/train_ae.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
import joblib


@dataclass
class TrainConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    epochs: int = 25
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5

    # threshold: train (candidate-normal) error dağılımı
    threshold_percentile: float = 99.0

    # label'sız normal seçimi için quantile filtresi
    q_low: float = 0.001
    q_high: float = 0.999
    row_keep_ratio: float = 0.98  # satırda feature'ların en az %98'i quantile aralığında olsun

    seed: int = 42
    device: str = "cpu"


class MLPAutoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 12),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(12, 24),
            nn.ReLU(),
            nn.Linear(24, 48),
            nn.ReLU(),
            nn.Linear(48, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _prep_X(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    X = (
        df[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    return X


def _time_split(df: pd.DataFrame, train_ratio: float, val_ratio: float):
    n = len(df)
    i1 = int(n * train_ratio)
    i2 = int(n * (train_ratio + val_ratio))
    train = df.iloc[:i1]
    val = df.iloc[i1:i2]
    test = df.iloc[i2:]
    return train, val, test


def _filter_sensor_faults(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label kullanmadan 'güvenilir veri' seçimi:
    Eğer sensor fault etiketleri varsa, arızalı satırları train’den çıkar.
    """
    for col in ["faulty_sensor", "sensor_fault"]:
        if col in df.columns:
            df = df[df[col].astype(str).fillna("none") == "none"]
    return df


def _quantile_row_filter(X: np.ndarray, q_low: float, q_high: float, row_keep_ratio: float) -> np.ndarray:
    """
    Label yokken 'muhtemelen normal' seçimi:
    Feature bazlı q_low–q_high aralığı dışına çok çıkan satırları eler.
    """
    lo = np.quantile(X, q_low, axis=0)
    hi = np.quantile(X, q_high, axis=0)

    within = (X >= lo) & (X <= hi)
    ratio = within.mean(axis=1)  # satır başına "aralık içinde kalan feature oranı"
    keep = ratio >= row_keep_ratio
    return keep


def train_one_farm(
    df_farm: pd.DataFrame,
    feature_cols: list[str],
    out_dir: Path,
    farm_id: str,
    cfg: TrainConfig,
) -> dict:
    _set_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_farm = df_farm.sort_values("ts_utc").reset_index(drop=True)
    train_df, val_df, test_df = _time_split(df_farm, cfg.train_ratio, cfg.val_ratio)

    # 1) sensör arızalı satırları train’den çıkar (varsa)
    train_df2 = _filter_sensor_faults(train_df.copy())

    # 2) quantile filtresiyle "muhtemelen normal" seç
    X_train_raw = _prep_X(train_df2, feature_cols)
    keep_mask = _quantile_row_filter(X_train_raw, cfg.q_low, cfg.q_high, cfg.row_keep_ratio)
    train_candidates = train_df2.iloc[keep_mask].copy()

    # val için de aynı şekilde (sadece loss izlemek için)
    val_df2 = _filter_sensor_faults(val_df.copy())
    X_val_raw = _prep_X(val_df2, feature_cols)
    keep_val = _quantile_row_filter(X_val_raw, cfg.q_low, cfg.q_high, cfg.row_keep_ratio)
    val_candidates = val_df2.iloc[keep_val].copy()

    if len(train_candidates) < 500:
        return {
            "farm_id": farm_id,
            "status": "skipped",
            "reason": f"Yetersiz train adayı: {len(train_candidates)}",
        }

    # Prepare arrays
    X_train = _prep_X(train_candidates, feature_cols)
    X_val = _prep_X(val_candidates, feature_cols) if len(val_candidates) > 0 else None

    # Scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32) if X_val is not None else None

    # Torch
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_s)),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = MLPAutoencoder(input_dim=len(feature_cols)).to(cfg.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for (xb,) in train_loader:
            xb = xb.to(cfg.device)
            opt.zero_grad()
            recon = model(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()
            losses.append(loss.item())

        train_loss = float(np.mean(losses)) if losses else float("nan")

        val_loss = None
        if X_val_s is not None and len(X_val_s) > 0:
            model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(X_val_s).to(cfg.device)
                recon = model(xb)
                val_loss = float(loss_fn(recon, xb).item())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[{farm_id}] epoch {epoch:02d}/{cfg.epochs} "
            f"train_loss={train_loss:.6f}" + (f" val_loss={val_loss:.6f}" if val_loss is not None else "")
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Threshold: train-candidate error percentile
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X_train_s).to(cfg.device)
        recon = model(xb).cpu().numpy()
    rec_err = np.mean((recon - X_train_s) ** 2, axis=1)
    thr = float(np.percentile(rec_err, cfg.threshold_percentile))

    # Save
    torch.save(model.state_dict(), out_dir / "ae.pt")
    joblib.dump(scaler, out_dir / "scaler.joblib")
    with open(out_dir / "threshold.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "farm_id": farm_id,
                "threshold_percentile": cfg.threshold_percentile,
                "threshold_mse": thr,
                "n_train_total": int(len(train_df)),
                "n_train_after_fault_filter": int(len(train_df2)),
                "n_train_candidates": int(len(train_candidates)),
                "q_low": cfg.q_low,
                "q_high": cfg.q_high,
                "row_keep_ratio": cfg.row_keep_ratio,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "farm_id": farm_id,
        "status": "trained",
        "n_total": int(len(df_farm)),
        "n_train": int(len(train_df)),
        "n_train_candidates": int(len(train_candidates)),
        "n_val": int(len(val_df)),
        "n_val_candidates": int(len(val_candidates)),
        "n_test": int(len(test_df)),
        "threshold_mse": thr,
    }
