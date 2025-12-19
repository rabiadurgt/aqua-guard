# src/pipeline/run_features.py
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from src.config.settings import PROCESSED_DIR
from src.data.io import write_parquet
from src.features.build_features import build_features


def main() -> None:
    master_path = PROCESSED_DIR / "master.parquet"
    if not master_path.exists():
        raise FileNotFoundError(f"Bulunamadı: {master_path}. Önce run_prepare çalıştırmalısın.")

    print(f"Loading: {master_path}")
    master = pd.read_parquet(master_path)

    print("Building features...")
    feat_df, feature_cols = build_features(master)

    out_path = PROCESSED_DIR / "features.parquet"
    write_parquet(feat_df, out_path)

    # feature kolon listesini kaydet (train sırasında buradan okuyacağız)
    meta_path = PROCESSED_DIR / "feature_columns.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"feature_columns": feature_cols}, f, ensure_ascii=False, indent=2)

    print("\n✅ FEATURES tamamlandı")
    print(f"features.parquet      -> {out_path}")
    print(f"feature_columns.json  -> {meta_path}")
    print(f"rows/cols             -> {feat_df.shape}")


if __name__ == "__main__":
    main()

