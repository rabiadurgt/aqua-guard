# app.py
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from src.ui.anomaly import render_anomaly_page, load_predictions
from src.ui.timeline import render_timeline_page

ASSETS_DIR = Path("assets")

try:
    from src.config.settings import OUTPUTS_DIR  # type: ignore
except ModuleNotFoundError:
    OUTPUTS_DIR = Path("data/outputs")


# ---------------------------
# Styling
# ---------------------------
def apply_theme(dark_mode: bool) -> None:
    st.set_page_config(page_title="Aqua-Guard", layout="wide")

    if dark_mode:
        app_bg = "#151A22"
        sidebar_bg = "#11161E"
        text_main = "#F2F6FF"
        text_soft = "rgba(242,246,255,0.88)"
        border_soft = "rgba(255,255,255,0.12)"
        card_bg = "rgba(255,255,255,0.06)"
        card_border = "rgba(255,255,255,0.16)"
        button_bg = "rgba(255,255,255,0.08)"
        button_border = "rgba(255,255,255,0.18)"
        select_bg = "#FFFFFF"
        select_text = "#111111"
        brand_navy = "#0B2F6B"
        brand_glow = "rgba(78,163,255,0.22)"
        header_icon = "rgba(242,246,255,0.92)"
        divider_color = "rgba(255,255,255,0.18)"
        toggle_track = "rgba(255,255,255,0.20)"
    else:
        app_bg = "#F6F7FB"
        sidebar_bg = "#FFFFFF"
        text_main = "#0E1117"
        text_soft = "rgba(14,17,23,0.74)"
        border_soft = "rgba(14,17,23,0.12)"
        card_bg = "#FFFFFF"
        card_border = "rgba(14,17,23,0.16)"
        button_bg = "#0B2F6B"
        button_border = "rgba(11,47,107,0.28)"
        select_bg = "#FFFFFF"
        select_text = "#0E1117"
        brand_navy = "#0B2F6B"
        brand_glow = "rgba(11,47,107,0.10)"
        header_icon = "rgba(14,17,23,0.85)"
        divider_color = "rgba(14,17,23,0.18)"
        toggle_track = "rgba(14,17,23,0.12)"

    st.markdown(
        f"""
        <style>
          /* üst boşluğu azalt */
          .block-container {{ padding-top: 1.0rem !important; }}
          header[data-testid="stHeader"] {{ background: transparent !important; }}

          /* App background + default text */
          .stApp {{
            background: {app_bg};
            color: {text_main};
          }}

          /* Sidebar background */
          [data-testid="stSidebar"] {{
            background: {sidebar_bg};
            border-right: 1px solid {border_soft};
          }}

          /* Sidebar içeriğini flex yap -> en alta toggle sabitleme */
          [data-testid="stSidebarContent"] {{
            display: flex;
            flex-direction: column;
            height: 100%;
            padding-top: 0.25rem !important; /* ✅ logo en üste */
          }}
          .sidebar-spacer {{
            flex: 1 1 auto;
          }}

          /* Genel yazılar */
          .stCaption, .stMarkdown p, label {{
            color: {text_soft} !important;
          }}
          h1, h2, h3 {{
            color: {text_main};
          }}

          /* Sidebar selectbox */
          [data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background: {select_bg} !important;
            border-radius: 12px !important;
            border: 1px solid {border_soft} !important;
            min-height: 46px;
          }}
          [data-testid="stSidebar"] div[data-baseweb="select"] span {{
            color: {select_text} !important;
            font-weight: 650 !important;
          }}
          [data-testid="stSidebar"] div[data-baseweb="select"] svg {{
            color: {select_text} !important;
          }}

          /* Sidebar buton */
          .stButton > button {{
            width: 100%;
            border-radius: 14px;
            border: 1px solid {button_border};
            background: {button_bg};
            color: #FFFFFF;
            min-height: 44px;
          }}
          .stButton > button:hover {{
            filter: brightness(1.05);
          }}

          /* Divider (sidebar) */
          [data-testid="stSidebar"] hr {{
            margin: 14px 0;
            border-color: {border_soft};
          }}

          /* Cover-KPI arası divider (kalın) */
          .section-divider {{
            border: none;
            border-top: 2px solid {divider_color};
            margin: 22px 0 18px 0;
          }}

          /* KPI kartları: responsive */
          .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(160px, 1fr));
            gap: 18px;
            margin-top: 14px;
          }}
          @media (max-width: 1400px) {{
            .kpi-grid {{ grid-template-columns: repeat(3, minmax(160px, 1fr)); }}
          }}
          @media (max-width: 900px) {{
            .kpi-grid {{ grid-template-columns: repeat(2, minmax(160px, 1fr)); }}
          }}
          @media (max-width: 560px) {{
            .kpi-grid {{ grid-template-columns: 1fr; }}
          }}

          .kpi-card {{
            background: {card_bg};
            border: 2px solid {card_border}; /* ✅ biraz daha kalın */
            border-radius: 16px;
            padding: 16px 16px 14px 16px;
            min-height: 110px;
            display: flex;
            flex-direction: column;
            justify-content: center;
          }}
          .kpi-title {{
            font-size: 0.95rem;
            color: {text_soft};
            margin-bottom: 8px;
            font-weight: 650;
          }}
          .kpi-value {{
            font-size: 1.55rem;
            font-weight: 850;
            color: {text_main};
            letter-spacing: 0.3px;
            line-height: 1.15;
          }}

          /* Cover */
          .cover-wrap {{
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid {border_soft};
            box-shadow: 0 10px 30px rgba(0,0,0,0.18);
          }}

          /* Sidebar collapse icon */
          button[data-testid="stSidebarCollapseButton"] svg {{
            color: {header_icon} !important;
            fill: {header_icon} !important;
          }}

          /* Brand */
          :root {{
            --brand-navy: {brand_navy};
            --brand-glow: {brand_glow};
          }}
          .brand-title, .kilic-title {{
            color: var(--brand-navy) !important;
            font-weight: 900 !important;
            letter-spacing: 0.35px !important;
            text-shadow:
              0 1px 0 rgba(255,255,255,0.06),
              0 0 18px var(--brand-glow) !important;
            -webkit-text-stroke: 0.25px rgba(0,0,0,0.10);
          }}

          /* Toggle görünümü: track biraz belirgin olsun */
          div[data-testid="stSidebar"] [role="switch"] {{
            background: {toggle_track} !important;
            border-radius: 999px !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------
# Sidebar
# ---------------------------
def render_sidebar() -> str:
    logo = ASSETS_DIR / "logo.png"

    # ✅ Logo en üstte (cover hizasına yakın)
    st.sidebar.markdown(
        '<div style="text-align:center; margin-top: 0px; margin-bottom: 10px;">',
        unsafe_allow_html=True,
    )
    if logo.exists():
        st.sidebar.image(str(logo), use_container_width=True)
    else:
        st.sidebar.markdown("### KILIÇ")

    st.sidebar.markdown(
        '<div class="kilic-title" style="text-align:center; font-size: 1.10rem; margin-top: 8px; margin-bottom: 6px;">'
        'Kılıç Deniz Ürünleri A.Ş</div></div>',
        unsafe_allow_html=True,
    )

    st.sidebar.divider()

    st.sidebar.markdown(
        '<div style="font-weight:800; font-size: 1.02rem; margin-bottom: 8px;">'
        'Yapmak istediğiniz işlem:</div>',
        unsafe_allow_html=True,
    )

    options = ["Seçiniz", "Home", "Anomali Dashboard", "Event Timeline"]

    nav = st.sidebar.selectbox(
        "Modül Seçimi",
        options=options,
        index=options.index(st.session_state.get("nav", "Seçiniz")) if st.session_state.get("nav") in options else 0,
        label_visibility="collapsed",
        key="nav",
    )

    st.sidebar.markdown("")
    st.sidebar.button("⚙️ Modelleri Güncelle (Train)", use_container_width=True)
    st.sidebar.caption("Şimdilik pasif (yakında).")

    # ✅ Toggle en alta insin
    st.sidebar.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)

    st.sidebar.markdown(
        '<div style="font-weight:800; font-size: 0.98rem; margin: 6px 0 6px 0;">Tema</div>',
        unsafe_allow_html=True,
    )

    # ✅ Switch: Dark/Light
    st.sidebar.toggle(
        "Dark Mode",
        value=st.session_state.get("dark_mode", True),
        key="dark_mode",
        help="Açık: Dark mode, Kapalı: Light mode",
    )

    return nav


# ---------------------------
# Home content
# ---------------------------
def render_home() -> None:
    cover = ASSETS_DIR / "cover.jpg"

    left, right = st.columns([1.15, 0.85], gap="large", vertical_alignment="center")

    with left:
        st.markdown(
            '<div class="brand-title" style="font-size: 3.1rem; line-height: 1.05;">AQUA-GUARD</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Anomali Tespiti & Sensör Analizi")
        st.markdown(
            "<p style='max-width: 820px; margin-top: 10px;'>"
            "Bu ekran, sensör verileri üzerinden <b>autoencoder tabanlı anomali skorlarını</b> "
            "görselleştirir. Soldan filtreleri seçip analizi başlatabilirsin."
            "</p>",
            unsafe_allow_html=True,
        )

    with right:
        if cover.exists():
            st.markdown('<div class="cover-wrap">', unsafe_allow_html=True)
            st.image(str(cover), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("assets/cover.jpg eklenirse burada görsel görünecek.")

    # ✅ kalın divider
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    pred_path = OUTPUTS_DIR / "predictions.parquet"
    if not pred_path.exists():
        st.warning(
            f"`predictions.parquet` bulunamadı: {pred_path}\n\n"
            "Önce **Aşama 4** çalıştırılmalı (predictions.parquet üretilmeli)."
        )
        return

    df = load_predictions()
    if df.empty:
        st.warning("predictions.parquet okundu ama boş görünüyor.")
        return

    ts_col = "timestamp" if "timestamp" in df.columns else ("ts_utc" if "ts_utc" in df.columns else None)
    if ts_col is None:
        st.error("Zaman kolonu bulunamadı: 'timestamp' veya 'ts_utc' bekleniyordu.")
        return

    n_rows_all = len(df)
    n_farms = df["farm_id"].nunique() if "farm_id" in df.columns else 0
    n_cages = df["cage_id"].nunique() if "cage_id" in df.columns else 0
    t_min_all = pd.to_datetime(df[ts_col]).min()
    t_max_all = pd.to_datetime(df[ts_col]).max()

    total_anoms = int(df.get("is_anomaly", pd.Series(0, index=df.index)).fillna(0).sum())
    rate_anoms = 100.0 * total_anoms / n_rows_all if n_rows_all > 0 else 0.0

    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-title">Toplam Satır</div>
            <div class="kpi-value">{n_rows_all:,}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Çiftlik Sayısı</div>
            <div class="kpi-value">{n_farms}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Kafes Sayısı</div>
            <div class="kpi-value">{n_cages}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Veri Başlangıcı</div>
            <div class="kpi-value">{t_min_all:%Y-%m-%d}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-title">Veri Bitişi</div>
            <div class="kpi-value">{t_max_all:%Y-%m-%d}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.caption(
        f"Model çıktısına göre toplam anomali oranı (genel): **{rate_anoms:.2f}%** "
        f"(**{total_anoms}** satır)."
    )


# ---------------------------
# Main
# ---------------------------
def main() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True
    if "nav" not in st.session_state:
        st.session_state.nav = "Seçiniz"

    # 1) CSS önce (mevcut theme'e göre)
    apply_theme(st.session_state.dark_mode)

    # 2) Sidebar (toggle burada değişirse streamlit zaten rerun yapar)
    nav = render_sidebar()

    # 3) Page
    if nav in ("Seçiniz", "Home"):
        render_home()
    elif nav == "Anomali Dashboard":
        render_anomaly_page()
    else:
        render_timeline_page()


if __name__ == "__main__":
    main()
