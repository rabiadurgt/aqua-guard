# 3) scoring + events + sensor outputs

# src/pipeline/run_inference.py

from __future__ import annotations

import json
import pandas as pd

from src.config.settings import PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR
from src.data.io import write_parquet
from src.inference.score_anomaly import score_farm_df


def main() -> None:
    features_path = PROCESSED_DIR / "features.parquet"
    cols_path = PROCESSED_DIR / "feature_columns.json"

    if not features_path.exists() or not cols_path.exists():
        raise FileNotFoundError("Önce Aşama 2: features.parquet ve feature_columns.json üretilmiş olmalı.")

    df = pd.read_parquet(features_path)
    feature_cols = json.load(open(cols_path, "r", encoding="utf-8"))["feature_columns"]

    farms = sorted(df["farm_id"].unique().tolist())
    print("Farm sayısı:", len(farms))
    print("Feature sayısı:", len(feature_cols))

    scored_parts = []
    for farm_id in farms:
        farm_dir = MODELS_DIR / farm_id
        df_farm = df[df["farm_id"] == farm_id].copy()

        print(f"\nScoring farm={farm_id} rows={len(df_farm):,}")
        scored = score_farm_df(df_farm, feature_cols, farm_dir=farm_dir, device="cpu")
        scored_parts.append(scored)

        print(f"  anomalies={int(scored['is_anomaly'].sum()):,}  rate={(scored['is_anomaly'].mean()*100):.3f}%")

    out = pd.concat(scored_parts, axis=0).sort_values(["farm_id", "cage_id", "ts_utc"]).reset_index(drop=True)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "predictions.parquet"
    write_parquet(out, out_path)

    print("\n✅ INFERENCE (Aşama 4) tamamlandı")
    print("predictions ->", out_path)
    print("shape       ->", out.shape)


if __name__ == "__main__":
    main()

