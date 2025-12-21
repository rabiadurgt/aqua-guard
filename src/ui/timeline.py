# src/ui/timeline.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# Eğer config modülü varsa ordan al, yoksa data/outputs'u kullan
try:
    from src.config.settings import OUTPUTS_DIR  # type: ignore
except ModuleNotFoundError:
    OUTPUTS_DIR = Path("data/outputs")

from src.data.event_schema import validate_events_df


# ---------------------------------------------------------
# Data Loader
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_events() -> pd.DataFrame:
    path = OUTPUTS_DIR / "events.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"events.parquet bulunamadı: {path}\n"
            "Önce pipeline Aşama 5 (run_events.py) çalıştırılmalı."
        )

    df = pd.read_parquet(path)

    # datetime dönüşümü
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")
    df = df.dropna(subset=["start_time", "end_time"])

    # validate (kolon var mı, tipler doğru mu)
    validate_events_df(df)

    # en yeni üstte
    df = df.sort_values("start_time", ascending=False).reset_index(drop=True)
    return df


def _safe_str(x) -> str:
    return "" if pd.isna(x) else str(x)


def _build_location(row: pd.Series) -> str:
    parts = []
    if "region" in row and pd.notna(row["region"]):
        parts.append(str(row["region"]))
    if "farm_id" in row and pd.notna(row["farm_id"]):
        parts.append(f"farm={row['farm_id']}")
    if "cage_id" in row and pd.notna(row["cage_id"]):
        parts.append(f"cage={row['cage_id']}")
    return " • ".join(parts) if parts else "—"


def _risk_badge(row: pd.Series) -> str:
    rl = _safe_str(row.get("risk_level"))
    score = row.get("max_ratio_to_threshold")
    if pd.notna(score):
        return f"{rl}  (ratio={float(score):.2f})"
    return rl or "—"


def render_timeline_page() -> None:
    st.title("Event Timeline")

    # ---------------------------------------------------------
    # Load
    # ---------------------------------------------------------
    try:
        events = load_events()
    except Exception as e:
        st.error(str(e))
        st.stop()

    if events.empty:
        st.info("Seçilen kriterlerde event bulunamadı.")
        st.stop()

    # Event id yoksa UI yine çalışsın (ama sen ekledin zaten)
    if "event_id" not in events.columns:
        events["event_id"] = events.index.astype(str)

    # ---------------------------------------------------------
    # Filters
    # ---------------------------------------------------------
    st.subheader("Filtreler")

    col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.2, 1.2])

    # Tarih filtresi
    min_dt = events["start_time"].min()
    max_dt = events["start_time"].max()
    with col1:
        date_range = st.date_input(
            "Tarih aralığı",
            value=(min_dt.date(), max_dt.date()),
            min_value=min_dt.date(),
            max_value=max_dt.date(),
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            d0, d1 = date_range
        else:
            d0, d1 = min_dt.date(), max_dt.date()

    # Region filtresi (opsiyonel)
    with col2:
        if "region" in events.columns:
            regions = sorted([r for r in events["region"].dropna().astype(str).unique().tolist()])
            region_sel = st.selectbox("Bölge", ["(Tümü)"] + regions)
        else:
            region_sel = "(Tümü)"

    # Farm filtresi
    with col3:
        farms = sorted([f for f in events["farm_id"].dropna().astype(str).unique().tolist()])
        farm_sel = st.selectbox("Farm", ["(Tümü)"] + farms)

    # Cage filtresi (farm seçimine göre dinamik)
    with col4:
        cages = events["cage_id"].dropna().astype(str)
        if farm_sel != "(Tümü)":
            cages = events.loc[events["farm_id"].astype(str) == farm_sel, "cage_id"].dropna().astype(str)
        cages = sorted(cages.unique().tolist())
        cage_sel = st.selectbox("Cage", ["(Tümü)"] + cages)

    col5, col6, col7 = st.columns([1.2, 1.2, 1.2])

    # Risk level filtresi
    with col5:
        risk_levels = sorted([r for r in events["risk_level"].dropna().astype(str).unique().tolist()])
        risk_sel = st.multiselect("Risk Level", risk_levels, default=risk_levels)

    # Ratio filtresi
    with col6:
        ratio_min = float(events["max_ratio_to_threshold"].min())
        ratio_max = float(events["max_ratio_to_threshold"].max())
        ratio_thr = st.slider(
            "Min ratio_to_threshold",
            min_value=ratio_min,
            max_value=ratio_max,
            value=min(1.0, ratio_max),
            step=(ratio_max - ratio_min) / 100 if ratio_max > ratio_min else 0.01,
        )

    # Sıralama
    with col7:
        sort_opt = st.selectbox(
            "Sıralama",
            ["En yeni", "En riskli (ratio)", "En uzun"],
        )

    # ---------------------------------------------------------
    # Apply filters
    # ---------------------------------------------------------
    df = events.copy()

    # Date range (start_time üzerinden)
    start_dt = pd.Timestamp(d0)
    end_dt = pd.Timestamp(d1) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    df = df[(df["start_time"] >= start_dt) & (df["start_time"] <= end_dt)]

    if region_sel != "(Tümü)" and "region" in df.columns:
        df = df[df["region"].astype(str) == region_sel]

    if farm_sel != "(Tümü)":
        df = df[df["farm_id"].astype(str) == farm_sel]

    if cage_sel != "(Tümü)":
        df = df[df["cage_id"].astype(str) == cage_sel]

    if risk_sel:
        df = df[df["risk_level"].astype(str).isin(risk_sel)]
    else:
        df = df.iloc[0:0]  # hiçbir risk seçilmezse boş

    df = df[df["max_ratio_to_threshold"] >= float(ratio_thr)]

    if df.empty:
        st.warning("Bu filtrelerle event bulunamadı.")
        st.stop()

    # Sıralama
    if sort_opt == "En yeni":
        df = df.sort_values("start_time", ascending=False)
    elif sort_opt == "En riskli (ratio)":
        df = df.sort_values("max_ratio_to_threshold", ascending=False)
    else:
        # En uzun
        if "duration_minutes" in df.columns:
            df = df.sort_values("duration_minutes", ascending=False)

    df = df.reset_index(drop=True)

    # ---------------------------------------------------------
    # Layout: list + detail
    # ---------------------------------------------------------
    left, right = st.columns([1.4, 1.0], gap="large")

    with left:
        st.subheader(f"Event Listesi ({len(df)})")

        # Event seçimi (UI basit kalsın diye selectbox)
        # Kart görünüm istersen sonra upgrade ederiz.
        options = []
        for _, r in df.head(300).iterrows():  # performans için 300 limit
            t0 = r["start_time"].strftime("%Y-%m-%d %H:%M")
            dur = int(r.get("duration_minutes", 0)) if pd.notna(r.get("duration_minutes")) else 0
            loc = _build_location(r)
            badge = _risk_badge(r)
            options.append((r["event_id"], f"{t0} • {dur} dk • {badge} • {loc}"))

        selected_event_id = st.selectbox(
            "Bir event seç",
            options=[o[0] for o in options],
            format_func=lambda x: dict(options).get(x, x),
        )

        # Listeyi tablo şeklinde de göstermek istersen:
        with st.expander("Tablo görünümü"):
            show_cols = [c for c in [
                "event_id","start_time","end_time","duration_minutes",
                "risk_level","max_ratio_to_threshold","farm_id","cage_id",
                "dominant_true_event","label_purity"
            ] if c in df.columns]
            st.dataframe(df[show_cols], use_container_width=True, height=320)

    with right:
        st.subheader("Event Detayı")

        sel = df[df["event_id"] == selected_event_id].head(1)
        if sel.empty:
            st.info("Seçilen event bulunamadı.")
            st.stop()

        r = sel.iloc[0]

        st.markdown(f"**Event ID:** `{r['event_id']}`")
        st.markdown(f"**Zaman:** {r['start_time']} → {r['end_time']}")
        st.markdown(f"**Süre:** {int(r.get('duration_minutes', 0))} dk")
        st.markdown(f"**Lokasyon:** {_build_location(r)}")
        st.markdown(f"**Risk:** {_risk_badge(r)}")

        if "dominant_true_event" in df.columns and pd.notna(r.get("dominant_true_event")):
            st.markdown(f"**Dominant True Event:** {_safe_str(r.get('dominant_true_event'))}")

        if "label_purity" in df.columns and pd.notna(r.get("label_purity")):
            st.markdown(f"**Label Purity:** {float(r.get('label_purity')):.2f}")

        st.divider()

        # Buraya daha sonra grafik ekleyeceğiz:
        st.caption("Grafikler: (bir sonraki adım) seçilen event penceresinde metrik trendleri + buffer")


if __name__ == "__main__":
    render_timeline_page()

