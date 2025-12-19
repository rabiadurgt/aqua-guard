# clean + truth + sensor_faulty birleştirme

#src/data/merge_labels.py
from __future__ import annotations

import pandas as pd
from zoneinfo import ZoneInfo

from src.config.settings import KEY_COLS, DEFAULT_TZ


def _find_timestamp_col(df: pd.DataFrame) -> str:
    candidates = ["timestamp", "time", "datetime", "date_time"]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: ilk datetime benzeri kolon
    for c in df.columns:
        if "time" in c.lower() or "date" in c.lower():
            return c
    raise KeyError(f"Timestamp kolonu bulunamadı. Kolonlar: {list(df.columns)}")


def _to_ts_utc(df: pd.DataFrame, ts_col: str) -> pd.Series:
    tz = ZoneInfo(DEFAULT_TZ)
    ts = pd.to_datetime(df[ts_col], errors="coerce")

    # tz-naive ise lokalize et, tz-aware ise olduğu gibi al
    # pandas: naive => ts.dt.tz is None
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize(tz)

    return ts.dt.tz_convert("UTC")


def _standardize_keys(df: pd.DataFrame) -> pd.DataFrame:
    # beklenen key kolonları yoksa hata
    missing = [c for c in KEY_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"Key kolonları eksik: {missing}. Mevcut kolonlar: {list(df.columns)}")
    return df


def merge_clean_truth_fault(clean_df: pd.DataFrame, truth_df: pd.DataFrame, fault_df: pd.DataFrame) -> pd.DataFrame:
    # timestamp kolonlarını bul
    clean_ts = _find_timestamp_col(clean_df)
    truth_ts = _find_timestamp_col(truth_df)
    fault_ts = _find_timestamp_col(fault_df)

    clean_df = _standardize_keys(clean_df).copy()
    truth_df = _standardize_keys(truth_df).copy()
    fault_df = _standardize_keys(fault_df).copy()

    clean_df["ts_utc"] = _to_ts_utc(clean_df, clean_ts)
    truth_df["ts_utc"] = _to_ts_utc(truth_df, truth_ts)
    fault_df["ts_utc"] = _to_ts_utc(fault_df, fault_ts)

    # Çakışmayı önlemek için timestamp kolonlarını düşür
    for col in [clean_ts, truth_ts, fault_ts]:
        if col in clean_df.columns: clean_df.drop(columns=[col], inplace=True, errors="ignore")
        if col in truth_df.columns: truth_df.drop(columns=[col], inplace=True, errors="ignore")
        if col in fault_df.columns: fault_df.drop(columns=[col], inplace=True, errors="ignore")

    keys = KEY_COLS + ["ts_utc"]

    # truth merge (left join: clean baz)
    merged = clean_df.merge(truth_df, on=keys, how="left", suffixes=("", "_truth"))

    # fault merge
    merged = merged.merge(fault_df, on=keys, how="left", suffixes=("", "_fault"))

    # tekrar gösterim için lokal timestamp
    merged["timestamp"] = merged["ts_utc"].dt.tz_convert(ZoneInfo(DEFAULT_TZ))

    # truth alanları yoksa default doldur
    if "true_event" in merged.columns:
        merged["true_event"] = merged["true_event"].fillna("none")
    if "event_severity" in merged.columns:
        merged["event_severity"] = merged["event_severity"].fillna(0.0)

    # sıralama
    merged = merged.sort_values(KEY_COLS + ["ts_utc"]).reset_index(drop=True)
    return merged
