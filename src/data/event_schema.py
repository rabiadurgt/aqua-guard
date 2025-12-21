# src/data/event_schema.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import pandas as pd


@dataclass(frozen=True)
class EventSchema:
    # Timeline ekranının minimum beklediği kolonlar
    required_cols: List[str] = field(
        default_factory=lambda: [
            "start_time",
            "end_time",
            "duration_minutes",
            "risk_level",
            "farm_id",
            "cage_id",
            "max_ratio_to_threshold",
        ]
    )

    # Varsa çok iyi olur (opsiyonel)
    optional_cols: List[str] = field(
        default_factory=lambda: [
            "region",
            "dominant_true_event",
            "label_purity",
            "event_id",
            "event_type",
        ]
    )


def validate_events_df(df: pd.DataFrame) -> None:
    schema = EventSchema()

    missing = [c for c in schema.required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            "events.parquet beklenen kolonları içermiyor.\n"
            f"Eksikler: {missing}\n"
            f"Mevcut kolonlar: {list(df.columns)}"
        )

    # Tip kontrolleri (minimum)
    for c in ["start_time", "end_time"]:
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            raise TypeError(f"{c} datetime değil. pd.to_datetime ile dönüştürülmeli.")

    if not pd.api.types.is_numeric_dtype(df["duration_minutes"]):
        raise TypeError("duration_minutes numeric değil.")

    if not pd.api.types.is_numeric_dtype(df["max_ratio_to_threshold"]):
        raise TypeError("max_ratio_to_threshold numeric değil.")
