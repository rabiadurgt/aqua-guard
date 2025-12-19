# zaman kontrolü, eksik değer, fiziksel sınırlar, kalite raporu
#src/data/validate.py

from __future__ import annotations

import pandas as pd


RANGES = {
    "temperature_c": (0.0, 40.0),
    "dissolved_oxygen_mgL": (0.0, 20.0),
    "ph": (6.0, 9.5),
    "salinity_psu": (0.0, 45.0),
    "turbidity_ntu": (0.0, 500.0),
    "current_speed_ms": (0.0, 5.0),
    "feeding_rate_kgph": (0.0, 10_000.0),
    "fish_density_kgm3": (0.0, 10_000.0),
}


def _gap_stats(group: pd.DataFrame) -> dict:
    # 5 dakikalık veri bekliyoruz
    diffs = group["ts_utc"].diff().dt.total_seconds()
    gaps = diffs[diffs > 5 * 60]
    return {
        "rows": int(len(group)),
        "gap_count_gt_5min": int(gaps.shape[0]),
        "max_gap_minutes": float((gaps.max() / 60.0) if not gaps.empty else 0.0),
    }


def validate_master(df: pd.DataFrame) -> dict:
    report: dict = {}
    report["rows"] = int(len(df))
    report["columns"] = list(df.columns)

    # timestamp kalitesi
    report["ts_utc_nulls"] = int(df["ts_utc"].isna().sum())

    # eksik oranları
    missing_pct = (df.isna().mean() * 100.0).sort_values(ascending=False)
    report["missing_percent_top15"] = {
        k: float(v) for k, v in missing_pct.head(15).items()
    }

    # range ihlalleri
    range_violations = {}
    for col, (lo, hi) in RANGES.items():
        if col in df.columns:
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            range_violations[col] = int(bad.sum())
    report["range_violations_count"] = range_violations

    # gap analizi (farm+cage bazında)  ===> gerçekleşen performans ile beklenen performans arasındaki farkları değerlendirme yöntemi
    if all(c in df.columns for c in ["farm_id", "cage_id", "ts_utc"]):
        grp = df.groupby(["farm_id", "cage_id"], sort=False)
        gap_summary = {}
        for (farm, cage), g in grp:
            gap_summary[f"{farm}::{cage}"] = _gap_stats(g)
        report["gap_summary"] = gap_summary

    return report
