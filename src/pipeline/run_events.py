# src/pipeline/run_events.py
from __future__ import annotations

import hashlib
import pandas as pd

from src.config.settings import OUTPUTS_DIR
from src.data.io import write_parquet
from src.inference.event_builder import build_events


def make_event_id(row) -> str:
    s = f"{row.get('farm_id','')}|{row.get('cage_id','')}|{row.get('start_time','')}|{row.get('end_time','')}"
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    pred_path = OUTPUTS_DIR / "predictions.parquet"
    if not pred_path.exists():
        raise FileNotFoundError("Önce Aşama 4: predictions.parquet üretilmiş olmalı.")

    df = pd.read_parquet(pred_path)

    print("Loading predictions:", pred_path)
    print("shape:", df.shape)

    gap_tolerance_steps = 2   # 10 dk
    min_event_steps = 2       # 10 dk

    events = build_events(
        df,
        gap_tolerance_steps=gap_tolerance_steps,
        min_event_steps=min_event_steps,
    )

    # datetime garanti (hash + UI için iyi)
    for c in ["start_time", "end_time"]:
        if c in events.columns:
            events[c] = pd.to_datetime(events[c], errors="coerce")

    # event_id ekle/doldur
    if "event_id" not in events.columns:
        events["event_id"] = None

    mask = events["event_id"].isna() | (events["event_id"].astype(str).str.len() == 0)
    events.loc[mask, "event_id"] = events.loc[mask].apply(make_event_id, axis=1)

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
