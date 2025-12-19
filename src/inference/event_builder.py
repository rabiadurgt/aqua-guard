# skor->event (start/end, süre, risk seviyesi) üretir

# src/inference/event_builder.py
from __future__ import annotations

import numpy as np
import pandas as pd


def build_events(
    df: pd.DataFrame,
    group_cols=("farm_id", "cage_id"),
    ts_col: str = "ts_utc",
    flag_col: str = "is_anomaly",
    score_col: str = "anomaly_mse",
    thr_col: str = "threshold_mse",
    true_event_col: str = "true_event",
    gap_tolerance_steps: int = 2,   # arada en fazla 2 tane normal (0) görürsek aynı event say
    min_event_steps: int = 2,       # en az 2 anomali noktası olsun (10 dk)
) -> pd.DataFrame:
    """
    Satır bazlı anomaly flag -> event tablosu.

    Event tanımı:
      - Aynı farm_id + cage_id içinde
      - is_anomaly=1 olan noktalarla başlar
      - Arada gap_tolerance_steps kadar 0 (normal) görmeye tolerans tanır
      - Segmentteki anomaly noktası sayısı >= min_event_steps ise event kabul edilir

    Çıktı DataFrame kolonları:
      event_id, farm_id, cage_id,
      start_time, end_time, duration_minutes,
      n_points, n_anom_points,
      anomaly_mse_mean, anomaly_mse_max,
      threshold_mse, max_ratio_to_threshold,
      risk_level, dominant_true_event, label_purity
    """

    # Zaman ve grup bazlı sıralama
    df = df.sort_values(list(group_cols) + [ts_col]).reset_index(drop=True)

    events: list[dict] = []
    event_id = 0

    for keys, g in df.groupby(list(group_cols), sort=False):
        g = g.reset_index(drop=True)

        start_i: int | None = None
        last_anom_i: int | None = None
        gap = 0

        flags = g[flag_col].to_numpy()

        for i, f in enumerate(flags):
            if f == 1:
                # anomaly gördük
                if start_i is None:
                    start_i = i
                last_anom_i = i
                gap = 0
            else:
                # normal nokta
                if start_i is not None:
                    gap += 1
                    if gap > gap_tolerance_steps:
                        # event bitti: son gerçek anomaliye kadar
                        end_i = last_anom_i
                        if end_i is not None:
                            seg = g.iloc[start_i : end_i + 1]
                            n_anom = int(seg[flag_col].sum())

                            # en az min_event_steps kadar anomaly noktası yoksa event sayma
                            if n_anom >= min_event_steps:
                                event_id += 1

                                n_points = len(seg)
                                mse_mean = float(seg[score_col].mean())
                                mse_max = float(seg[score_col].max())
                                thr = float(seg[thr_col].iloc[0]) if thr_col in seg.columns else float("nan")
                                ratio_max = float(mse_max / (thr + 1e-9)) if np.isfinite(thr) else float("nan")

                                start_ts = seg["timestamp"].iloc[0] if "timestamp" in seg.columns else seg[ts_col].iloc[0]
                                end_ts = seg["timestamp"].iloc[-1] if "timestamp" in seg.columns else seg[ts_col].iloc[-1]

                                # label sadece analiz için (train bağımsız)
                                dominant_label = "unknown"
                                label_purity = 0.0
                                if true_event_col in seg.columns:
                                    vc = seg[true_event_col].astype(str).value_counts()
                                    dominant_label = vc.index[0]
                                    label_purity = float(vc.iloc[0] / n_points)

                                # basit risk skoru: threshold’a göre ne kadar yüksek?
                                if ratio_max >= 3.0:
                                    risk = "high"
                                elif ratio_max >= 2.0:
                                    risk = "medium"
                                else:
                                    risk = "low"

                                farm_id, cage_id = keys
                                events.append(
                                    {
                                        "event_id": event_id,
                                        "farm_id": farm_id,
                                        "cage_id": cage_id,
                                        "start_time": start_ts,
                                        "end_time": end_ts,
                                        "duration_minutes": float(
                                            (seg[ts_col].iloc[-1] - seg[ts_col].iloc[0]).total_seconds() / 60.0
                                        ),
                                        "n_points": int(n_points),
                                        "n_anom_points": int(n_anom),
                                        "anomaly_mse_mean": mse_mean,
                                        "anomaly_mse_max": mse_max,
                                        "threshold_mse": thr,
                                        "max_ratio_to_threshold": ratio_max,
                                        "risk_level": risk,
                                        "dominant_true_event": dominant_label,
                                        "label_purity": label_purity,
                                    }
                                )

                        # event kapandı, sıfırla
                        start_i = None
                        last_anom_i = None
                        gap = 0

        # grup bitti, ama hala açık bir event varsa onu da kapat
        if start_i is not None and last_anom_i is not None:
            end_i = last_anom_i
            seg = g.iloc[start_i : end_i + 1]
            n_anom = int(seg[flag_col].sum())

            if n_anom >= min_event_steps:
                event_id += 1

                n_points = len(seg)
                mse_mean = float(seg[score_col].mean())
                mse_max = float(seg[score_col].max())
                thr = float(seg[thr_col].iloc[0]) if thr_col in seg.columns else float("nan")
                ratio_max = float(mse_max / (thr + 1e-9)) if np.isfinite(thr) else float("nan")

                start_ts = seg["timestamp"].iloc[0] if "timestamp" in seg.columns else seg[ts_col].iloc[0]
                end_ts = seg["timestamp"].iloc[-1] if "timestamp" in seg.columns else seg[ts_col].iloc[-1]

                dominant_label = "unknown"
                label_purity = 0.0
                if true_event_col in seg.columns:
                    vc = seg[true_event_col].astype(str).value_counts()
                    dominant_label = vc.index[0]
                    label_purity = float(vc.iloc[0] / n_points)

                if ratio_max >= 3.0:
                    risk = "high"
                elif ratio_max >= 2.0:
                    risk = "medium"
                else:
                    risk = "low"

                farm_id, cage_id = keys
                events.append(
                    {
                        "event_id": event_id,
                        "farm_id": farm_id,
                        "cage_id": cage_id,
                        "start_time": start_ts,
                        "end_time": end_ts,
                        "duration_minutes": float(
                            (seg[ts_col].iloc[-1] - seg[ts_col].iloc[0]).total_seconds() / 60.0
                        ),
                        "n_points": int(n_points),
                        "n_anom_points": int(n_anom),
                        "anomaly_mse_mean": mse_mean,
                        "anomaly_mse_max": mse_max,
                        "threshold_mse": thr,
                        "max_ratio_to_threshold": ratio_max,
                        "risk_level": risk,
                        "dominant_true_event": dominant_label,
                        "label_purity": label_purity,
                    }
                )

    events_df = pd.DataFrame(events)
    if not events_df.empty:
        events_df = events_df.sort_values(["farm_id", "cage_id", "start_time"]).reset_index(drop=True)
    return events_df
