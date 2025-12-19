# src/pipeline/run_eval_events.py
from __future__ import annotations

import pandas as pd

from src.config.settings import OUTPUTS_DIR


def main() -> None:
    events_path = OUTPUTS_DIR / "events.parquet"
    ev = pd.read_parquet(events_path)

    print("Events loaded:", events_path)
    print("n_events:", len(ev))

    if ev.empty:
        print("Hiç event yok.")
        return

    # 1) Event seviyesinde "label'lı mı?" oranı
    ev["has_label"] = ev["dominant_true_event"].astype(str) != "none"

    n_labeled = int(ev["has_label"].sum())
    ratio_labeled = n_labeled / len(ev) * 100.0

    print("\n=== EVENT-LEVEL PRECISION-STYLE ÖZET ===")
    print(f"Toplam event           : {len(ev)}")
    print(f"Label'lı (true_event!=none) event sayısı : {n_labeled}")
    print(f"Model eventlerinin % kaçı 'gerçek olay bölgesine' düşüyor? ≈ {ratio_labeled:.2f}%")

    # 2) Event türü dağılımı (label'lı event'ler içinde)
    labeled = ev[ev["dominant_true_event"].astype(str) != "none"].copy()
    if not labeled.empty:
        print("\n=== LABEL'LI EVENT TÜRLERİ DAĞILIMI ===")
        print(
            labeled["dominant_true_event"]
            .value_counts()
            .rename_axis("true_event")
            .to_frame("n_events")
        )

    # 3) Risk seviyesine göre özet
    print("\n=== RISK LEVEL DAĞILIMI ===")
    print(
        ev["risk_level"]
        .value_counts()
        .rename_axis("risk_level")
        .to_frame("n_events")
    )

    # 4) Örnek birkaç event göster (en riskli 5)
    print("\n=== ÖRNEK: EN RİSKLİ 5 EVENT (max_ratio_to_threshold) ===")
    print(
        ev.sort_values("max_ratio_to_threshold", ascending=False)
        .head(5)[
            [
                "farm_id",
                "cage_id",
                "start_time",
                "end_time",
                "duration_minutes",
                "risk_level",
                "max_ratio_to_threshold",
                "dominant_true_event",
                "label_purity",
            ]
        ]
    )


if __name__ == "__main__":
    main()
