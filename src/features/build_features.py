# rolling/diff/zscore + etkileşim feature’ları üretir

#src/features/build_features.py

from __future__ import annotations

import numpy as np
import pandas as pd


BASE_SENSOR_COLS = [
    "temperature_c",
    "dissolved_oxygen_mgL",
    "ph",
    "salinity_psu",
    "turbidity_ntu",
    "current_speed_ms",
    "feeding_rate_kgph",
    "fish_density_kgm3",
]

# 5 dakikalık veri için:
# 1 saat = 12 adım, 6 saat = 72 adım
ROLL_WINDOWS = [12, 72]


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    hour = ts.dt.hour.fillna(0).astype(int)
    dow = ts.dt.dayofweek.fillna(0).astype(int)

    # sin/cos encoding
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return df


def _add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    # küçük epsilon bölme hatalarını önler
    eps = 1e-6

    if "dissolved_oxygen_mgL" in df.columns and "temperature_c" in df.columns:
        df["do_per_temp"] = df["dissolved_oxygen_mgL"] / (df["temperature_c"] + eps)

    if "turbidity_ntu" in df.columns and "current_speed_ms" in df.columns:
        df["turbidity_x_current"] = df["turbidity_ntu"] * df["current_speed_ms"]

    if "feeding_rate_kgph" in df.columns and "fish_density_kgm3" in df.columns:
        df["feed_per_density"] = df["feeding_rate_kgph"] / (df["fish_density_kgm3"] + eps)

    return df


def build_features(master: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    master.parquet -> features.parquet
    Çıktıda id/label kolonları korunur, yeni feature kolonları eklenir.
    """
    df = master.copy()

    # Sıralama (rolling/diff için şart)
    df = df.sort_values(["farm_id", "cage_id", "ts_utc"]).reset_index(drop=True)

    # Zaman + etkileşim feature’ları
    df = _add_time_features(df)
    df = _add_interactions(df)

    group_keys = ["farm_id", "cage_id"]

    # rolling + diff + zscore
    feature_cols: list[str] = []

    # sensor kolonları yoksa sessizce atla
    sensor_cols = [c for c in BASE_SENSOR_COLS if c in df.columns]

    for col in sensor_cols:
        # diff (değişim) — en güçlü feature’lardan
        diff_col = f"{col}__diff1"
        df[diff_col] = df.groupby(group_keys, sort=False)[col].diff()
        feature_cols.append(diff_col)

        for w in ROLL_WINDOWS:
            mean_col = f"{col}__rmean_{w}"
            std_col = f"{col}__rstd_{w}"
            z_col = f"{col}__rz_{w}"

            g = df.groupby(group_keys, sort=False)[col]

            df[mean_col] = g.transform(lambda s: s.rolling(w, min_periods=1).mean())
            df[std_col] = g.transform(lambda s: s.rolling(w, min_periods=1).std())

            # zscore
            df[z_col] = (df[col] - df[mean_col]) / (df[std_col] + 1e-6)

            feature_cols.extend([mean_col, std_col, z_col])

    # interaction + time kolonlarını da feature listesine ekle
    extra_cols = []
    for c in ["do_per_temp", "turbidity_x_current", "feed_per_density",
              "hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
        if c in df.columns:
            extra_cols.append(c)
    feature_cols.extend(extra_cols)

    # numerikleri float32 yap (hız/yer için)
    for c in feature_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")

    return df, feature_cols

