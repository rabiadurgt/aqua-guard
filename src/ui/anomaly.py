# src/ui/anomaly.py
from __future__ import annotations

from pathlib import Path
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


def _reset_cage_and_results() -> None:
    """Çiftlik değişince kafesi sıfırla + eski sonuçları gizle + status mesajını temizle."""
    st.session_state["anomaly_filter_cage"] = "Seçiniz"
    st.session_state.pop("anomaly_last_run_key", None)
    st.session_state.pop("anomaly_status_msg", None)


def top_filters_compact(df: pd.DataFrame, ts_col: str):
    """Başlığın hemen altına kompakt filtre + buton altına durum mesajı."""
    global_min = df[ts_col].min()
    global_max = df[ts_col].max()

    farms = sorted(df["farm_id"].dropna().unique().tolist()) if "farm_id" in df.columns else []

    st.markdown("### Filtreler")

    r1c1, r1c2 = st.columns(2, gap="large")

    with r1c1:
        farm_option = st.selectbox(
            "Çiftlik (farm_id)",
            options=["Seçiniz"] + farms,
            index=0,
            key="anomaly_filter_farm",
            on_change=_reset_cage_and_results,  #  farm değişince cage reset
        )
    farm = None if farm_option == "Seçiniz" else farm_option

    # cage seçenekleri farm'a bağlı
    if "cage_id" in df.columns and farm is not None:
        cages_for_farm = sorted(df.loc[df["farm_id"] == farm, "cage_id"].dropna().unique().tolist())
        cage_options = ["Seçiniz"] + cages_for_farm
        cage_disabled = False
    else:
        cage_options = ["Seçiniz"]
        cage_disabled = True

    with r1c2:
        cage_option = st.selectbox(
            "Kafes (cage_id)",
            options=cage_options,
            index=0,
            key="anomaly_filter_cage",
            disabled=cage_disabled,  #  farm seçilmeden seçilemesin
        )
    cage = None if (farm is None or cage_option == "Seçiniz") else cage_option

    st.markdown('<div class="ag-tight-divider"></div>', unsafe_allow_html=True)

    st.markdown("**Tarih Aralığı Seçiniz:**")
    r2c1, r2c2 = st.columns(2, gap="large")
    with r2c1:
        start_date = st.date_input(
            "Başlangıç Tarihi",
            value=global_min.date(),
            min_value=global_min.date(),
            max_value=global_max.date(),
            key="anomaly_filter_start_date",
        )
    with r2c2:
        end_date = st.date_input(
            "Bitiş Tarihi",
            value=global_max.date(),
            min_value=global_min.date(),
            max_value=global_max.date(),
            key="anomaly_filter_end_date",
        )

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date) + pd.Timedelta(days=1)  # dahil olsun

    st.markdown('<div class="ag-tight-divider"></div>', unsafe_allow_html=True)

    sens = st.slider(
        "Hassasiyet (eşik çarpanı)",
        min_value=0.5,
        max_value=2.0,
        value=float(st.session_state.get("anomaly_filter_sens", 1.0)),
        step=0.05,
        key="anomaly_filter_sens",
        help=(
            "1.0 = modelin orijinal eşiği\n"
            "< 1.0 → daha hassas (daha çok alarm)\n"
            "> 1.0 → daha konservatif (daha az alarm)"
        ),
    )

    # Validasyonlar
    date_ok = (end > start)
    can_run = (farm is not None) and (cage is not None) and date_ok

    if not date_ok:
        st.warning("Bitiş tarihi, başlangıç tarihinden küçük olamaz.")

    run_clicked = st.button(
        "🚀 Anomali Tespitini Başlat",
        use_container_width=True,
        disabled=not can_run,  #  filtreler seçilmeden basılamaz
    )

    #  BUTONUN HEMEN ALTINA DURUM MESAJI
    status_ph = st.empty()
    msg = st.session_state.get("anomaly_status_msg")
    if msg:
        status_ph.success(msg)

    return farm, cage, start, end, float(sens), run_clicked, can_run, status_ph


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
    #  Slider küçültme vs.
    st.markdown(
        """
        <style>
          .ag-tight-divider{
            height: 1px;
            background: rgba(14,17,23,0.10);
            margin: 10px 0 10px 0;
          }
          div[data-testid="stSlider"]{
            transform: scale(0.92);
            transform-origin: left top;
          }
          .block-container { padding-top: 0.8rem !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🌊 Anomali Tespiti – AquaGuard")
    st.markdown(
        "Bu ekran, sensör verileri üzerinden **autoencoder tabanlı anomali skorlarını** görselleştirir.  \n"
    
    )

    # 1) Veriyi yükle
    df_all = load_predictions()
    ts_col = "timestamp" if "timestamp" in df_all.columns else "ts_utc"

    # 2) Filtreler
    farm, cage, start, end, sens_factor, run_clicked, can_run, status_ph = top_filters_compact(df_all, ts_col)

    # 3) Sonuçların sadece "başlat" ile gelmesi
    current_key = (farm, cage, str(start.date()), str((end - pd.Timedelta(days=1)).date()), float(sens_factor))

    if run_clicked and can_run:
        st.session_state["anomaly_last_run_key"] = current_key
        # butona basınca önce mesajı temizle (sonra başarı yazacağız)
        st.session_state.pop("anomaly_status_msg", None)

    should_show_results = st.session_state.get("anomaly_last_run_key") == current_key

    # 4) Başlatılmadıysa sonuç gösterme
    if not should_show_results:
        st.info("Filtreleri seçip **'🚀 Anomali Tespitini Başlat'** butonuna basınca sonuçlar burada görünecek.")
        return

    # 5) Filtre uygula
    df_sel = df_all[
        (df_all["farm_id"] == farm)
        & (df_all["cage_id"] == cage)
        & (df_all[ts_col] >= start)
        & (df_all[ts_col] < end)
    ].copy()

    if df_sel.empty:
        st.warning("Bu filtreler için veri bulunamadı.")
        st.session_state["anomaly_status_msg"] = "Sonuç oluşturulamadı: Bu filtreler için veri bulunamadı."
        status_ph.warning(st.session_state["anomaly_status_msg"])
        return

    # 6) UI anomaly flag
    df_sel = compute_ui_flags(df_sel, sens_factor)

    #  BURADA “SONUÇLAR HAZIR” MESAJI
    st.session_state["anomaly_status_msg"] = "✅ Sonuçlar hazırlandı. Aşağıdan grafik ve tabloları inceleyebilirsin."
    status_ph.success(st.session_state["anomaly_status_msg"])

    # 7) Özet metrikler
    n_rows = len(df_sel)
    n_anoms = int(df_sel["is_anomaly_ui"].sum())
    rate = 100.0 * n_anoms / n_rows if n_rows > 0 else 0.0

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Çiftlik", str(farm))
    c2.metric("Kafes", str(cage))
    c3.metric("Toplam Satır (filtreli)", f"{n_rows:,}")
    c4.metric("Anomali Oranı", f"{rate:.2f} %")

    st.markdown("---")

    # 8) Zaman serisi grafikleri
    sensor_cols = ["dissolved_oxygen_mgL", "temperature_c", "ph"]
    available_sensors = [c for c in sensor_cols if c in df_sel.columns]

    import altair as alt

    if available_sensors:
        st.subheader("📈 Sensör Zaman Serileri")

        plot_cols = [ts_col] + available_sensors
        df_long = df_sel[plot_cols].melt(id_vars=[ts_col], var_name="sensor", value_name="value")

        sensor_name_map = {
            "dissolved_oxygen_mgL": "Çözünmüş Oksijen (mg/L)",
            "temperature_c": "Sıcaklık (°C)",
            "ph": "pH",
        }
        df_long["sensor_label"] = df_long["sensor"].map(sensor_name_map).fillna(df_long["sensor"])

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
            .encode(y=alt.Y("anomaly_mse:Q"), tooltip=tooltip_cols)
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

    anoms = df_sel[df_sel["is_anomaly_ui"] == 1][cols_for_table].sort_values(ts_col).head(50)
    st.dataframe(anoms, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Anomali Tespiti", page_icon="🌊", layout="wide")
    render_anomaly_page()


if __name__ == "__main__":
    main()
