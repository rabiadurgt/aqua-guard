# src/pipeline/run_events.py


from __future__ import annotations

import pandas as pd

from src.config.settings import OUTPUTS_DIR
from src.data.io import write_parquet
from src.inference.event_builder import build_events


def main() -> None:
    pred_path = OUTPUTS_DIR / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError("Önce Aşama 4: predictions.parquet üretilmiş olmalı.")

    df = pd.read_parquet(pred_path)

    print("Loading predictions:", pred_path)
    print("shape:", df.shape)

    # Event parametreleri (başlangıç için en iyi denge)
    gap_tolerance_steps = 2   # 10 dk
    min_event_steps = 2       # 10 dk

    events = build_events(
        df,
        gap_tolerance_steps=gap_tolerance_steps,
        min_event_steps=min_event_steps,
    )

    out_path = OUTPUTS_DIR / "events.parquet"
    write_parquet(events, out_path)

    print("\n✅ EVENTS (Aşama 5) tamamlandı")
    print("events ->", out_path)
    print("n_events:", len(events))
    if len(events) > 0:
        print("\nTop 10 (max_ratio_to_threshold):")
        print(events.sort_values("max_ratio_to_threshold", ascending=False).head(10)[
            ["farm_id","cage_id","start_time","end_time","duration_minutes","risk_level","max_ratio_to_threshold","dominant_true_event","label_purity"]
        ])


if __name__ == "__main__":
    
    main()



