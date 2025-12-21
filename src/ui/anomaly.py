# src/ui/anomaly.py
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Eğer config modülü varsa ordan al, yoksa data/outputs'u kullan
try:
    from src.config.settings import OUTPUTS_DIR  # type: ignore
except ModuleNotFoundError:
    OUTPUTS_DIR = Path("data/outputs")


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    """Model çıktısını (predictions.parquet) yükler ve temel tip dönüşümlerini yapar."""
    path = OUTPUTS_DIR / "predictions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"predictions.parquet bulunamadı: {path}\n"
            "Önce Aşama 4: predictions.parquet üretilmiş olmalı."
        )

    df = pd.read_parquet(path)

    # timestamp / ts_utc kolonlarını datetime'a çevir ve timezone'dan arındır
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        df["timestamp"] = ts
        if {"farm_id", "cage_id", "timestamp"}.issubset(df.columns):
            df = df.sort_values(["farm_id", "cage_id", "timestamp"])
        else:
            df = df.sort_values(["timestamp"])
    elif "ts_utc" in df.columns:
        ts = pd.to_datetime(df["ts_utc"], errors="coerce")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        df["ts_utc"] = ts
        if {"farm_id", "cage_id", "ts_utc"}.issubset(df.columns):
            df = df.sort_values(["farm_id", "cage_id", "ts_utc"])
        else:
            df = df.sort_values(["ts_utc"])
    else:
        raise ValueError("Zaman kolonu bulunamadı: 'timestamp' veya 'ts_utc' bekleniyordu.")

    return df


def sidebar_filters(df: pd.DataFrame, ts_col: str):
    """Sol taraftaki filtre bileşenleri (farm, cage, tarih, hassasiyet)."""
    st.sidebar.title("Filtreler")

    # --- Çiftlik seçimi ---
    farms = sorted(df["farm_id"].dropna().unique().tolist()) if "farm_id" in df.columns else []
    farm_option = st.sidebar.selectbox(
        "Çiftlik (farm_id)",
        options=["Seçiniz"] + farms,
        index=0,
    )
    farm = None if farm_option == "Seçiniz" else farm_option

    # --- Kafes seçimi ---
    if "cage_id" in df.columns and farm is not None:
        cages_for_farm = sorted(df.loc[df["farm_id"] == farm, "cage_id"].dropna().unique().tolist())
        cage_option = st.sidebar.selectbox(
            "Kafes (cage_id)",
            options=["Seçiniz"] + cages_for_farm,
            index=0,
        )
    else:
        cage_option = st.sidebar.selectbox(
            "Kafes (cage_id)",
            options=["Seçiniz"],
            index=0,
        )

    cage = None
    if farm is not None and cage_option not in ("Seçiniz"):
        cage = cage_option

    # --- Tarih aralığı ---
    global_min = df[ts_col].min()
    global_max = df[ts_col].max()

    start_date, end_date = st.sidebar.date_input(
        "Tarih aralığı",
        value=(global_min.date(), global_max.date()),
        min_value=global_min.date(),
        max_value=global_max.date(),
    )
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date) + pd.Timedelta(days=1)  # dahil olsun

    # --- Hassasiyet slider'ı ---
    st.sidebar.markdown("---")
    sens = st.sidebar.slider(
        "Hassasiyet (eşik çarpanı)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.05,
        help=(
            "1.0 = modelin orijinal eşiği\n"
            "< 1.0 → daha hassas (daha çok alarm)\n"
            "> 1.0 → daha konservatif (daha az alarm)"
        ),
    )

    # --- Başlat butonu ---
    st.sidebar.markdown("")
    run_detection = st.sidebar.button(
        "🚀 Anomali Tespitini Başlat",
        use_container_width=True,
    )

    return farm, cage, start, end, sens, run_detection


def compute_ui_flags(df: pd.DataFrame, sens_factor: float) -> pd.DataFrame:
    """
    Kullanıcının seçtiği hassasiyete göre yeni is_anomaly_ui kolonu üretir.
    is_anomaly_ui = anomaly_mse > sens_factor * threshold_mse
    """
    df = df.copy()
    if "anomaly_mse" not in df.columns or "threshold_mse" not in df.columns:
        st.warning("anomaly_mse / threshold_mse kolonları bulunamadı.")
        df["is_anomaly_ui"] = df.get("is_anomaly", 0)
        return df

    thr = df["threshold_mse"] * sens_factor
    df["is_anomaly_ui"] = (df["anomaly_mse"] > thr).astype(int)
    return df


def render_anomaly_page() -> None:
    st.title("🌊 Anomali Tespiti – AquaGuard")
    st.markdown(
        "Bu ekran, sensör verileri üzerinden **autoencoder tabanlı anomali skorlarını** "
        "görselleştirir. Soldan filtreleri seçip analizi başlatabilirsin."
    )

    # 1) Veriyi yükle
    df_all = load_predictions()
    ts_col = "timestamp" if "timestamp" in df_all.columns else "ts_utc"

    # 1.5) Genel özet
    n_rows_all = len(df_all)
    n_farms = df_all["farm_id"].nunique() if "farm_id" in df_all.columns else 0
    n_cages = df_all["cage_id"].nunique() if "cage_id" in df_all.columns else 0
    t_min_all = df_all[ts_col].min()
    t_max_all = df_all[ts_col].max()
    total_anoms = int(df_all.get("is_anomaly", pd.Series(0, index=df_all.index)).sum())
    rate_anoms = 100.0 * total_anoms / n_rows_all if n_rows_all > 0 else 0.0

    g1, g2, g3, g4, g5 = st.columns(5)
    with g1:
        st.metric("Toplam Satır", f"{n_rows_all:,}")
    with g2:
        st.metric("Çiftlik Sayısı", n_farms)
    with g3:
        st.metric("Kafes Sayısı", n_cages)
    with g4:
        st.metric("Veri Başlangıcı", t_min_all.strftime("%Y-%m-%d"))
    with g5:
        st.metric("Veri Bitişi", t_max_all.strftime("%Y-%m-%d"))

    st.caption(
        f"Model çıktısına göre toplam anomali oranı (genel): **{rate_anoms:.2f}%** "
        f"({total_anoms} satır)."
    )
    st.markdown("---")

    # 2) Filtreler
    farm, cage, start, end, sens_factor, run_detection = sidebar_filters(df_all, ts_col)

    # 3) Seçim kontrolü
    if farm is None or cage is None:
        st.info(
            "Analize başlamak için soldan sırasıyla **Çiftlik** ve **Kafes** seç. "
            "Tarih aralığını ayarlayıp ardından **'🚀 Anomali Tespitini Başlat'** butonuna bas."
        )
        return

    # 4) Filtre uygula
    df_sel = df_all[
        (df_all["farm_id"] == farm)
        & (df_all["cage_id"] == cage)
        & (df_all[ts_col] >= start)
        & (df_all[ts_col] < end)
    ].copy()

    if df_sel.empty:
        st.warning("Bu filtreler için veri bulunamadı.")
        return

    # 5) UI anomaly flag
    df_sel = compute_ui_flags(df_sel, sens_factor)

    # 6) Buton bekle
    if not run_detection:
        st.info(
            f"Seçili filtreler: **{farm} / {cage}** "
            f"({start.date()} → {(end - pd.Timedelta(days=1)).date()}).  \n"
            "Analizi çalıştırmak için soldaki **'🚀 Anomali Tespitini Başlat'** butonuna bas."
        )
        return

    # 7) Özet metrikler
    n_rows = len(df_sel)
    n_anoms = int(df_sel["is_anomaly_ui"].sum())
    rate = 100.0 * n_anoms / n_rows if n_rows > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Çiftlik", farm)
    with col2:
        st.metric("Kafes", cage)
    with col3:
        st.metric("Toplam Satır (filtreli)", f"{n_rows:,}")
    with col4:
        st.metric("Anomali Oranı", f"{rate:.2f} %")

    st.markdown("---")

    # 8) Zaman serisi grafikleri
    sensor_cols = [
        "dissolved_oxygen_mgL",
        "temperature_c",
        "ph",
    ]
    available_sensors = [c for c in sensor_cols if c in df_sel.columns]

    import altair as alt

    if available_sensors:
        st.subheader("📈 Sensör Zaman Serileri")

        plot_cols = [ts_col] + available_sensors
        df_long = df_sel[plot_cols].melt(
            id_vars=[ts_col],
            var_name="sensor",
            value_name="value",
        )

        sensor_name_map = {
            "dissolved_oxygen_mgL": "Çözünmüş Oksijen (mg/L)",
            "temperature_c": "Sıcaklık (°C)",
            "ph": "pH",
        }
        df_long["sensor_label"] = df_long["sensor"].map(sensor_name_map).fillna(df_long["sensor"])

        # Altair renk skalası (sabit, okunaklı)
        color_scale = alt.Scale(
            domain=list(sensor_name_map.values()),
            range=["#1f77b4", "#ff7f0e", "#2ca02c"],
        )

        chart = (
            alt.Chart(df_long)
            .mark_line()
            .encode(
                x=alt.X(ts_col, title="Zaman"),
                y=alt.Y("value:Q", title="Değer"),
                color=alt.Color("sensor_label:N", title="Sensör", scale=color_scale),
                tooltip=[
                    alt.Tooltip(ts_col, title="Zaman"),
                    alt.Tooltip("sensor_label:N", title="Sensör"),
                    alt.Tooltip("value:Q", title="Değer", format=".3f"),
                ],
            )
            .interactive()
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("DO / sıcaklık / pH kolonları bulunamadı; sensör grafiği gösterilemiyor.")

    st.markdown("---")

    # 9) Anomali skoru + threshold grafiği
    st.subheader("⚠️ Anomali Skoru ve Eşik")

    if {"anomaly_mse", "threshold_mse"}.issubset(df_sel.columns):
        df_plot = df_sel.copy()
        df_plot["threshold_ui"] = df_plot["threshold_mse"] * sens_factor

        base = alt.Chart(df_plot).encode(x=alt.X(ts_col, title="Zaman"))

        mse_line = base.mark_line(color="#e377c2").encode(
            y=alt.Y("anomaly_mse:Q", title="MSE"),
            tooltip=[alt.Tooltip(ts_col, title="Zaman"), alt.Tooltip("anomaly_mse:Q", format=".4f")],
        )

        thr_line = base.mark_line(color="#555555").encode(
            y=alt.Y("threshold_ui:Q", title="Eşik (UI)"),
            tooltip=[alt.Tooltip(ts_col, title="Zaman"), alt.Tooltip("threshold_ui:Q", format=".4f")],
        )

        tooltip_cols = [ts_col, "anomaly_mse", "threshold_ui"]
        if "true_event" in df_plot.columns:
            tooltip_cols.append("true_event")

        points = (
            base.mark_point(color="red", size=40)
            .encode(
                y=alt.Y("anomaly_mse:Q"),
                tooltip=tooltip_cols,
            )
            .transform_filter("datum.is_anomaly_ui == 1")
        )

        chart_mse = alt.layer(mse_line, thr_line, points).resolve_scale(y="shared")
        st.altair_chart(chart_mse, use_container_width=True)
    else:
        st.warning("anomaly_mse / threshold_mse kolonları bulunamadı; skor grafiği çizilemiyor.")

    # 10) Anomali satırları tablosu
    st.markdown("---")
    st.subheader("🔴 Anomali Satırları (ilk 50)")

    cols_for_table = [ts_col]
    for c in ["anomaly_mse", "threshold_mse", "true_event", "risk_level"]:
        if c in df_sel.columns:
            cols_for_table.append(c)

    anoms = (
        df_sel[df_sel["is_anomaly_ui"] == 1][cols_for_table]
        .sort_values(ts_col)
        .head(50)
    )
    st.dataframe(anoms, use_container_width=True, hide_index=True)


def main() -> None:
    # Standalone çalıştırma için page_config burada
    st.set_page_config(
        page_title="Anomali Tespiti",
        page_icon="🌊",
        layout="wide",
    )
    render_anomaly_page()


if __name__ == "__main__":
    main()
