 # tüm satırlar için anomaly_score üretir (batch inference)

# src/inference/score_anomaly.py

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import joblib

from src.models.train_ae import MLPAutoencoder  # mimari aynı kalsın diye buradan alıyoruz


def _prep_X(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    X = (
        df[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    return X


def load_farm_artifacts(farm_dir: Path, input_dim: int, device: str = "cpu"):
    model_path = farm_dir / "ae.pt"
    scaler_path = farm_dir / "scaler.joblib"
    thr_path = farm_dir / "threshold.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model yok: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler yok: {scaler_path}")
    if not thr_path.exists():
        raise FileNotFoundError(f"Threshold yok: {thr_path}")

    scaler = joblib.load(scaler_path)
    thr = json.load(open(thr_path, "r", encoding="utf-8"))["threshold_mse"]

    model = MLPAutoencoder(input_dim=input_dim).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    return model, scaler, float(thr)


@torch.no_grad()
def score_farm_df(
    df_farm: pd.DataFrame,
    feature_cols: list[str],
    farm_dir: Path,
    device: str = "cpu",
    batch_size: int = 4096,
) -> pd.DataFrame:
    """
    df_farm içindeki satırlar için anomaly_mse ve is_anomaly üretir.
    """
    model, scaler, thr = load_farm_artifacts(farm_dir, input_dim=len(feature_cols), device=device)

    X = _prep_X(df_farm, feature_cols)
    Xs = scaler.transform(X).astype(np.float32)

    mse_list = []
    for i in range(0, len(Xs), batch_size):
        xb = torch.from_numpy(Xs[i:i + batch_size]).to(device)
        recon = model(xb).cpu().numpy()
        mse = np.mean((recon - Xs[i:i + batch_size]) ** 2, axis=1)
        mse_list.append(mse)

    anomaly_mse = np.concatenate(mse_list, axis=0)

    out = df_farm.copy()
    out["anomaly_mse"] = anomaly_mse.astype("float32")
    out["threshold_mse"] = np.float32(thr)
    out["is_anomaly"] = (out["anomaly_mse"] > out["threshold_mse"]).astype("int8")
    return out
