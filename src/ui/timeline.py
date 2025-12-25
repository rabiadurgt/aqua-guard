# src/ui/timeline.py

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

# Config settings fallback
try:
    from src.config.settings import OUTPUTS_DIR  # type: ignore
except ModuleNotFoundError:
    OUTPUTS_DIR = Path("data/outputs")

from src.data.event_schema import validate_events_df


# ---------------------------------------------------------
# Styles & Helpers
# ---------------------------------------------------------
def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
          /* sayfa üst boşluk biraz kısalsın */
          .block-container { padding-top: 0.8rem !important; }

          /* widget dikey boşlukları kompakt */
          div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stWidget"]) {
            margin-bottom: 0.55rem;
          }

          /* label yazıları biraz küçük ve daha temiz */
          label, .st-emotion-cache-1y4p8pa label {
            font-size: 0.92rem !important;
            font-weight: 650 !important;
          }

          /* metrik kartları */
          div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.72);
            border: 1px solid rgba(14,17,23,0.10);
            border-radius: 14px;
            padding: 14px 14px;
          }

          /* filtre kartı */
          .ag-filter-card{
            padding: 14px 16px;
            border-radius: 16px;
            border: 1px solid rgba(14,17,23,0.12);
            background: rgba(255,255,255,0.72);
            backdrop-filter: blur(6px);
            margin-top: 10px;
          }
          .ag-filter-head{
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:12px;
            margin-bottom: 8px;
          }
          
          .ag-filter-sub{
            color: rgba(14,17,23,0.65);
            font-size: 0.90rem;
            margin: 0;
          }

          .ag-tight-divider{
            height: 1px;
            background: rgba(14,17,23,0.10);
            margin: 10px 0 10px 0;
          }

          /* slider biraz daha kompakt */
          div[data-testid="stSlider"]{
            transform: scale(0.94);
            transform-origin: left top;
          }

          /* select / multiselect input yüksekliği biraz kısalsın */
          div[data-testid="stSelectbox"] div[role="combobox"],
          div[data-testid="stMultiSelect"] div[role="combobox"]{
            min-height: 42px !important;
          }

          /* expander iç boşlukları */
          details summary {
            font-weight: 800;
          }

          /* event detail kart */
          .event-card {
            background: rgba(255,255,255,0.80);
            padding: 18px 18px;
            border-radius: 16px;
            border: 1px solid rgba(14,17,23,0.10);
            box-shadow: 0 2px 10px rgba(0,0,0,0.06);
            margin-bottom: 14px;
          }
          .badge {
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 800;
            color: white;
            display: inline-block;
          }
          .risk-high { background-color: #ff4b4b; }
          .risk-medium { background-color: #ffa500; }
          .risk-low { background-color: #28a745; }
          .risk-none { background-color: #6c757d; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _to_naive_utc(s: pd.Series) -> pd.Series:
    """Datetime serisini UTC'ye çevirip tz bilgisini kaldırır (tz-aware/naive fark etmez)."""
    ts = pd.to_datetime(s, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _get_risk_color_class(level: str) -> str:
    level = str(level).lower()
    if "high" in level:
        return "risk-high"
    if "med" in level:
        return "risk-medium"
    if "low" in level:
        return "risk-low"
    return "risk-none"


def _build_location(row: pd.Series) -> str:
    parts = []
    if "region" in row and pd.notna(row["region"]):
        parts.append(str(row["region"]))
    if "farm_id" in row and pd.notna(row["farm_id"]):
        parts.append(f"Farm: {row['farm_id']}")
    if "cage_id" in row and pd.notna(row["cage_id"]):
        parts.append(f"Cage: {row['cage_id']}")
    return " | ".join(parts) if parts else "Unknown Location"


def _reset_cage_and_results() -> None:
    """Farm değişince: cage reset + sonuç anahtarını/statusu temizle."""
    st.session_state["tl_cage"] = "Tümü"
    st.session_state.pop("timeline_last_run_key", None)
    st.session_state.pop("timeline_status_msg", None)


def _reset_region_and_results() -> None:
    """Region değişince: farm + cage reset + sonuç anahtarını/statusu temizle."""
    st.session_state["tl_farm"] = "Tümü"
    st.session_state["tl_cage"] = "Tümü"
    st.session_state.pop("timeline_last_run_key", None)
    st.session_state.pop("timeline_status_msg", None)


def _region_display_to_value(region_sel: str) -> str:
    """UI'daki bölge seçimini, df içindeki normalize değere çevir."""
    r = str(region_sel).strip().lower()
    if r == "akdeniz":
        return "AKDENIZ"
    if r == "ege":
        return "EGE"
    return ""  # Tümü


def _normalize_region_series(s: pd.Series) -> pd.Series:
    """DF region kolonunu normalize eder: boşlukları kırpar, upper'a çevirir."""
    return s.astype(str).str.strip().str.upper()


def _normalize_id_series(s: pd.Series) -> pd.Series:
    """farm_id / cage_id gibi id kolonlarını normalize eder."""
    return s.astype(str).str.strip().str.upper()


def _region_to_prefix(region_sel: str) -> str:
    """
    Bölge seçimine göre beklenen ID prefix'i:
    Akdeniz -> AKD
    Ege -> EGE
    """
    r = str(region_sel).strip().lower()
    if r == "akdeniz":
        return "AKD"
    if r == "ege":
        return "EGE"
    return ""


# ---------------------------------------------------------
# Data Loader
# ---------------------------------------------------------
@st.cache_data(show_spinner="Veriler yükleniyor...")
def load_events() -> pd.DataFrame:
    path = OUTPUTS_DIR / "events.parquet"
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(path)

    # TZ normalize
    if "start_time" in df.columns:
        df["start_time"] = _to_naive_utc(df["start_time"])
    if "end_time" in df.columns:
        df["end_time"] = _to_naive_utc(df["end_time"])

    df = df.dropna(subset=["start_time", "end_time"])

    if "max_ratio_to_threshold" in df.columns:
        df["max_ratio_to_threshold"] = pd.to_numeric(df["max_ratio_to_threshold"], errors="coerce")

    try:
        validate_events_df(df)
    except Exception:
        pass

    df = df.sort_values("start_time", ascending=False).reset_index(drop=True)

    if "event_id" not in df.columns:
        df["event_id"] = df.index.astype(str)

    return df


# ---------------------------------------------------------
# UI Filters (MAIN PAGE)
# ---------------------------------------------------------
def render_main_filters(events: pd.DataFrame):
    """Sidebar değil, sayfanın üstünde kompakt filtre paneli."""
    min_dt = events["start_time"].min()
    max_dt = events["start_time"].max()

    risk_levels = (
        sorted(events["risk_level"].dropna().astype(str).unique().tolist())
        if "risk_level" in events.columns
        else []
    )

    ratio_min = 0.0
    ratio_max = 0.0
    has_ratio = "max_ratio_to_threshold" in events.columns and events["max_ratio_to_threshold"].notna().any()
    if has_ratio:
        ratio_min = float(events["max_ratio_to_threshold"].min())
        ratio_max = float(events["max_ratio_to_threshold"].max())

    #st.markdown('<div class="ag-filter-card">', unsafe_allow_html=True)

    st.markdown("### Filtreler")



    # --- 1. satır: Bölge / Çiftlik / Kafes ---
    c1, c2, c3 = st.columns([1.05, 1.25, 1.25], gap="small")

    with c1:
        region_sel = st.selectbox(
            "Bölge",
            ["Tümü", "Akdeniz", "Ege"],
            key="tl_region_main",
            on_change=_reset_region_and_results,
        )

    region_all = (region_sel == "Tümü")
    region_prefix = _region_to_prefix(region_sel)  # AKD / EGE

    # Bölgeye göre data (UI listeleri için)
    events_region = events
    if not region_all:
        mask = pd.Series(False, index=events.index)

        if "region" in events.columns:
            want = _region_display_to_value(region_sel)
            mask |= (_normalize_region_series(events["region"]) == want)

        # farm/cage prefix'e göre filtre (EGE/AKD)
        if region_prefix and "farm_id" in events.columns:
            mask |= _normalize_id_series(events["farm_id"]).str.startswith(region_prefix)
        if region_prefix and "cage_id" in events.columns:
            mask |= _normalize_id_series(events["cage_id"]).str.startswith(region_prefix)

        events_region = events[mask]

    # Bölge=Tümü iken farm/cage seçilmesin
    if region_all:
        st.session_state["tl_farm"] = "Tümü"
        st.session_state["tl_cage"] = "Tümü"

    # farms
    farms = []
    if "farm_id" in events_region.columns:
        farms = sorted(events_region["farm_id"].dropna().astype(str).unique().tolist())
        if not region_all and region_prefix:
            farms = [f for f in farms if str(f).strip().upper().startswith(region_prefix)]

    with c2:
        farm_options = ["Tümü"] if region_all else (["Tümü"] + farms)
        cur_farm = st.session_state.get("tl_farm", "Tümü")
        if cur_farm not in farm_options:
            st.session_state["tl_farm"] = "Tümü"

        farm_sel = st.selectbox(
            "Çiftlik (farm_id)",
            farm_options,
            key="tl_farm",
            disabled=region_all,
            on_change=_reset_cage_and_results,
            help="Bölge seçimi 'Tümü' iken çiftlik seçimi yapılmaz." if region_all else None,
        )

    # cages
    cages = []
    if "cage_id" in events_region.columns:
        if (not region_all) and (farm_sel != "Tümü") and ("farm_id" in events_region.columns):
            tmp = events_region.loc[
                _normalize_id_series(events_region["farm_id"]) == str(farm_sel).strip().upper(), "cage_id"
            ]
            cages = sorted(tmp.dropna().astype(str).unique().tolist())
        else:
            cages = sorted(events_region["cage_id"].dropna().astype(str).unique().tolist())

        if not region_all and region_prefix:
            cages = [c for c in cages if str(c).strip().upper().startswith(region_prefix)]

    with c3:
        cage_disabled = region_all or (farm_sel == "Tümü")
        if cage_disabled:
            st.session_state["tl_cage"] = "Tümü"

        cage_options = ["Tümü"] if cage_disabled else (["Tümü"] + cages)
        cur_cage = st.session_state.get("tl_cage", "Tümü")
        if cur_cage not in cage_options:
            st.session_state["tl_cage"] = "Tümü"

        cage_sel = st.selectbox(
            "Kafes (cage_id)",
            cage_options,
            key="tl_cage",
            disabled=cage_disabled,
            help=("Bölge=Tümü iken kafes seçimi yapılmaz." if region_all else "Önce çiftlik seçiniz.") if cage_disabled else None,
        )

    st.markdown('<div class="ag-tight-divider"></div>', unsafe_allow_html=True)

    # --- 2. satır: Tarih / Risk / Sıralama ---
    d1, d2, r1, r2 = st.columns([1.05, 1.05, 1.30, 0.95], gap="small")

    with d1:
        start_date = st.date_input(
            "Başlangıç",
            value=min_dt.date(),
            min_value=min_dt.date(),
            max_value=max_dt.date(),
            key="tl_start",
        )
    with d2:
        end_date = st.date_input(
            "Bitiş",
            value=max_dt.date(),
            min_value=min_dt.date(),
            max_value=max_dt.date(),
            key="tl_end",
        )

    with r1:
        risk_sel = st.multiselect(
            "Risk Seviyeleri",
            risk_levels,
            default=[],
            key="tl_risk",
            placeholder="En az 1 seçim yap",
        )
        risk_ok = len(risk_sel) > 0
        if not risk_ok:
            st.caption("⚠️ Sonuçları görmek için en az 1 risk seviyesi seç.")

    with r2:
        sort_label_to_value = {
            "Seçiniz": None,
            "En Yeni": "En Yeni",
            "En Riskli": "En Riskli",
            "En Uzun Süreli": "En Uzun Süreli",
        }
        sort_label = st.selectbox(
            "Sıralama",
            list(sort_label_to_value.keys()),
            index=0,
            key="tl_sort",
        )
        sort_opt = sort_label_to_value.get(sort_label)

    # --- Gelişmiş: Ratio slider (dağınıklığı azaltır) ---
    ratio_thr = 0.0
    with st.expander("⚙️ Gelişmiş Filtreler", expanded=False):
        if has_ratio:
            step = max((ratio_max - ratio_min) / 200, 0.01) if ratio_max > ratio_min else 0.01
            ratio_thr = st.slider(
                "Min. Ratio Threshold",
                min_value=ratio_min,
                max_value=ratio_max,
                value=min(1.0, ratio_max),
                step=step,
                key="tl_ratio",
            )
            st.caption("Bu eşik, `max_ratio_to_threshold` değerine göre filtreleme yapar.")
        else:
            st.caption("`max_ratio_to_threshold` kolonuna ait veri yok.")

    # Validasyon
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    date_ok = end_ts >= start_ts
    if not date_ok:
        st.caption("⚠️ Bitiş tarihi, başlangıç tarihinden küçük olamaz.")

    can_apply = date_ok and risk_ok

   # --- Apply + durum mesajı (tam genişlik) ---
    apply_clicked = st.button(
        "🚀 Filtreleri Uygula",
        use_container_width=True,   # kart genişliği kadar
        disabled=not can_apply,
    )

    status_ph = st.empty()
    msg = st.session_state.get("timeline_status_msg")
    if msg:
        status_ph.success(msg)


    st.markdown("</div>", unsafe_allow_html=True)

    key = (
        region_sel,
        farm_sel,
        cage_sel,
        str(start_date),
        str(end_date),
        tuple(sorted([str(x) for x in risk_sel])) if risk_sel else tuple(),
        float(ratio_thr),
        str(sort_opt) if sort_opt is not None else "None",
    )

    return {
        "region": region_sel,
        "farm": farm_sel,
        "cage": cage_sel,
        "start": start_ts,
        "end": end_ts,
        "risks": [str(x) for x in risk_sel],
        "ratio": float(ratio_thr),
        "sort": sort_opt,
        "clicked": apply_clicked,
        "key": key,
        "status_ph": status_ph,
    }


# ---------------------------------------------------------
# Page
# ---------------------------------------------------------
def render_timeline_page() -> None:
    apply_custom_css()

    st.title("🗓️ Event Timeline Dashboard")
    st.markdown("Sistemdeki olayları (events) izleyin, filtreleyin ve detaylarını inceleyin.")

    events = load_events()
    if events.empty:
        st.warning("⚠️ Event verisi bulunamadı. Lütfen pipeline'ı çalıştırdığınızdan emin olun.")
        return

    filters = render_main_filters(events)

    if filters["clicked"]:
        st.session_state["timeline_last_run_key"] = filters["key"]
        st.session_state["timeline_status_msg"] = "✅ Sonuçlar hazırlandı. Aşağıdan event listesi ve detayları inceleyebilirsin."
        filters["status_ph"].success(st.session_state["timeline_status_msg"])

    should_show = st.session_state.get("timeline_last_run_key") == filters["key"]
    if not should_show:
        st.info("Filtreleri seçip **🚀 Filtreleri Uygula** butonuna basınca sonuçlar aşağıda listelenecek.")
        return

    # ---------------------------------------------------------
    # Filtering
    # ---------------------------------------------------------
    df = events.copy()
    df = df[(df["start_time"] >= filters["start"]) & (df["start_time"] <= filters["end"])]

    # Bölge seçildiyse: hem region kolonuna göre hem de ID prefix'e göre daralt
    if filters["region"] != "Tümü":
        want = _region_display_to_value(filters["region"])
        prefix = _region_to_prefix(filters["region"])

        if "region" in df.columns:
            df = df[_normalize_region_series(df["region"]) == want]

        # prefix enforce et
        if prefix:
            if "farm_id" in df.columns:
                df = df[_normalize_id_series(df["farm_id"]).str.startswith(prefix)]
            if "cage_id" in df.columns:
                df = df[_normalize_id_series(df["cage_id"]).str.startswith(prefix)]

    if filters["farm"] != "Tümü":
        df = df[_normalize_id_series(df["farm_id"]) == str(filters["farm"]).strip().upper()]

    if filters["cage"] != "Tümü" and filters["farm"] != "Tümü":
        df = df[_normalize_id_series(df["cage_id"]) == str(filters["cage"]).strip().upper()]

    # Risk zorunlu
    if filters["risks"]:
        df = df[df["risk_level"].astype(str).isin(filters["risks"])]
    else:
        df = df.iloc[0:0]

    if "max_ratio_to_threshold" in df.columns and df["max_ratio_to_threshold"].notna().any():
        df = df[df["max_ratio_to_threshold"] >= float(filters["ratio"])]

    if df.empty:
        st.warning("Bu filtrelerle event bulunamadı.")
        return

    # Sorting
    if filters["sort"] == "En Yeni":
        df = df.sort_values("start_time", ascending=False)
    elif filters["sort"] == "En Riskli":
        if "max_ratio_to_threshold" in df.columns:
            df = df.sort_values("max_ratio_to_threshold", ascending=False)
    elif filters["sort"] == "En Uzun Süreli":
        if "duration_minutes" in df.columns:
            df = df.sort_values("duration_minutes", ascending=False)

    df = df.reset_index(drop=True)

    # ---------------------------------------------------------
    # Top Metrics
    # ---------------------------------------------------------
    m1, m2, m3, m4 = st.columns(4, gap="large")
    with m1:
        st.metric("Toplam Event", len(df))
    with m2:
        avg_ratio = float(df["max_ratio_to_threshold"].mean()) if "max_ratio_to_threshold" in df.columns else 0.0
        st.metric("Ort. Ratio", f"{avg_ratio:.2f}")
    with m3:
        high_risks = int(df["risk_level"].astype(str).str.lower().str.contains("high", na=False).sum()) if "risk_level" in df.columns else 0
        st.metric("Yüksek Riskli", high_risks)
    with m4:
        total_dur = int(df["duration_minutes"].sum()) if "duration_minutes" in df.columns else 0
        st.metric("Toplam Süre (dk)", total_dur)

    st.divider()

    # ---------------------------------------------------------
    # Main content: List + Detail
    # ---------------------------------------------------------
    col_list, col_detail = st.columns([1.0, 1.0], gap="large")

    with col_list:
        st.subheader("📋 Olay Listesi")

        list_options = []
        for _, row in df.head(400).iterrows():
            time_str = row["start_time"].strftime("%H:%M")
            date_str = row["start_time"].strftime("%d %b")
            farm = row.get("farm_id", "-")
            cage = row.get("cage_id", "-")
            risk = row.get("risk_level", "N/A")
            label = f"{date_str} {time_str} | {risk} | Farm {farm} | Cage {cage}"
            list_options.append((row["event_id"], label))

        default_id = list_options[0][0] if list_options else None

        selected_event_id = st.selectbox(
            "İncelemek için bir olay seçin",
            options=[opt[0] for opt in list_options],
            index=0 if default_id is not None else None,
            format_func=lambda x: dict(list_options).get(x, str(x)),
            label_visibility="collapsed",
            key="tl_selected_event",
        )

        with st.expander("🗄️ Filtrelenmiş Veri Tablosu"):
            show_cols = [c for c in [
                "event_id", "start_time", "end_time", "duration_minutes",
                "risk_level", "max_ratio_to_threshold", "region", "farm_id", "cage_id",
                "dominant_true_event", "label_purity"
            ] if c in df.columns]
            st.dataframe(df[show_cols], use_container_width=True, height=420)

    with col_detail:
        st.subheader("🔍 Olay Detayları")

        selected_row = df[df["event_id"] == selected_event_id].head(1)
        if selected_row.empty:
            st.info("Detayları görmek için soldaki listeden bir olay seçin.")
            return

        r = selected_row.iloc[0]
        risk_class = _get_risk_color_class(r.get("risk_level", ""))

        st.markdown(
            f"""
            <div class="event-card">
              <div style="display:flex; justify-content:space-between; align-items:center; gap:12px;">
                <div style="font-size:1.15rem; font-weight:900;">Event #{r['event_id']}</div>
                <span class="badge {risk_class}">{r.get('risk_level', 'UNKNOWN')}</span>
              </div>
              <div style="height:1px; background: rgba(14,17,23,0.10); margin: 12px 0;"></div>

              <p style="margin:6px 0;"><b>📍 Lokasyon:</b> {_build_location(r)}</p>
              <p style="margin:6px 0;"><b>⏰ Başlangıç:</b> {r['start_time'].strftime('%Y-%m-%d %H:%M:%S')}</p>
              <p style="margin:6px 0;"><b>⏱️ Süre:</b> {int(r.get('duration_minutes', 0))} dakika</p>
              <p style="margin:6px 0;"><b>📊 Max Ratio:</b> {float(r.get('max_ratio_to_threshold', 0) or 0):.2f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        d1, d2 = st.columns(2, gap="large")
        if "dominant_true_event" in r and pd.notna(r.get("dominant_true_event")):
            d1.info(f"**Dominant Tür:**\n{r['dominant_true_event']}")
        if "label_purity" in r and pd.notna(r.get("label_purity")):
            d2.success(f"**Etiket Saflığı:**\n{float(r['label_purity']):.2%}")

        st.caption("💡 Sonraki adım: Seçilen event penceresinde metrik trend grafikleri + buffer.")


if __name__ == "__main__":
    render_timeline_page()
