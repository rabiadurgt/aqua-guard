# src/pipeline/run_eval_points.py
from __future__ import annotations

import pandas as pd

from src.config.settings import OUTPUTS_DIR
from src.eval.metrics import compute_binary_metrics


def main() -> None:
    pred_path = OUTPUTS_DIR / "predictions.parquet"
    df = pd.read_parquet(pred_path)

    print("Predictions loaded:", pred_path)
    print("shape:", df.shape)

    # -------------------------------
    # 1) Global point-level metrikler
    # -------------------------------
    # Gerçek event: true_event != "none"
    y_true = (df["true_event"].astype(str) != "none").astype(int)
    y_pred = df["is_anomaly"].astype(int)

    m = compute_binary_metrics(y_true, y_pred)

    print("\n=== GLOBAL POINT-LEVEL METRICS ===")
    print(f"TP={m.tp}  FP={m.fp}  FN={m.fn}  TN={m.tn}")
    print(f"Prevalence (gerçek event oranı)   = {m.prevalence*100:.3f}%")
    print(f"Predicted rate (alarm oranı)      = {m.predicted_rate*100:.3f}%")
    print(f"Precision (Pozitif Özgüllük)      = {m.precision*100:.2f}%")
    print(f"Recall (Duyarlılık / Yakalama)    = {m.recall*100:.2f}%")
    print(f"F1                                = {m.f1*100:.2f}%")

    # ---------------------------------
    # 2) Farm bazında point-level metrik
    # ---------------------------------
    print("\n=== FARM-BAZLI POINT-LEVEL METRICS ===")
    rows = []
    for farm_id, g in df.groupby("farm_id"):
        yt = (g["true_event"].astype(str) != "none").astype(int)
        yp = g["is_anomaly"].astype(int)
        mf = compute_binary_metrics(yt, yp)
        rows.append(
            {
                "farm_id": farm_id,
                "tp": mf.tp,
                "fp": mf.fp,
                "fn": mf.fn,
                "tn": mf.tn,
                "precision": mf.precision,
                "recall": mf.recall,
                "f1": mf.f1,
                "prevalence": mf.prevalence,
                "predicted_rate": mf.predicted_rate,
            }
        )
    farm_df = pd.DataFrame(rows)
    # Yüzde kolonlarını daha okunur yazalım
    cols_pct = ["precision", "recall", "f1", "prevalence", "predicted_rate"]
    print(
        farm_df.assign(
            **{c: (farm_df[c] * 100.0).round(2) for c in cols_pct}
        )[["farm_id", "tp", "fp", "fn", "tn"] + cols_pct]
    )

    # ---------------------------------------------
    # 3) Event türü bazında row-level yakalama oranı
    # ---------------------------------------------
    print("\n=== EVENT TÜRÜ BAZINDA (ROW-LEVEL) RECALL ===")
    df_events = df[df["true_event"].astype(str) != "none"].copy()

    if not df_events.empty:
        stats = (
            df_events
            .groupby("true_event")["is_anomaly"]
            .agg(
                n_rows="count",
                n_flagged="sum",
                recall=lambda s: (s.mean() * 100.0),
            )
            .reset_index()
            .sort_values("recall", ascending=False)
        )
        print(stats)
    else:
        print("Label'lı event satırı yok (true_event != none).")


if __name__ == "__main__":
    main()
