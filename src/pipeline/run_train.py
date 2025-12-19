# 2) model eğitimi + threshold
#src/pipeline/run_train.py

from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

from src.config.settings import PROCESSED_DIR, PROJECT_ROOT
from src.models.train_ae import TrainConfig, train_one_farm


def main() -> None:
    features_path = PROCESSED_DIR / "features.parquet"
    cols_path = PROCESSED_DIR / "feature_columns.json"
    if not features_path.exists() or not cols_path.exists():
        raise FileNotFoundError("Önce Aşama 2: run_features çalışmalı (features.parquet + feature_columns.json).")

    df = pd.read_parquet(features_path)
    feature_cols = json.load(open(cols_path, "r", encoding="utf-8"))["feature_columns"]

    models_root = PROJECT_ROOT / "models" / "farm_models"
    models_root.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(device="cpu")  

    farms = sorted(df["farm_id"].unique().tolist())
    print("Farm sayısı:", len(farms))
    summary = []

    for farm_id in farms:
        df_farm = df[df["farm_id"] == farm_id].copy()
        out_dir = models_root / farm_id
        result = train_one_farm(df_farm, feature_cols, out_dir, farm_id, cfg)
        summary.append(result)
        print("=>", result)

    out_report = PROJECT_ROOT / "reports" / "train_summary.json"
    out_report.parent.mkdir(parents=True, exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n✅ TRAIN tamamlandı")
    print("train_summary ->", out_report)
    print("models_root  ->", models_root)


if __name__ == "__main__":
    main()
