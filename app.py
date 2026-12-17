import io
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN & GAYA CSS (LIGHT WEB PORTAL)
# ---------------------------------------------------------
st.set_page_config(
    page_title="The Fishcasters — Prediksi Produksi Perikanan Budidaya",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}

.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

.block-container {
    max-width: 1220px;
    padding-top: 1.1rem !important;
    padding-bottom: 1.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Brand Navbar */
.brand-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-top: 2px;
}
.brand-logo {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #0F766E, #14B8A6);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 0.95rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.brand-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0;
    line-height: 1.15;
}
.brand-sub {
    font-size: 0.72rem;
    color: #64748B;
    margin: 0;
}

/* Hero Banner Beranda — Paduan Clean Split, Dot-Glow & Editorial */
.hero-anchor {
    display: none;
}
div[data-testid="stElementContainer"]:has(.hero-anchor),
div[data-testid="element-container"]:has(.hero-anchor) {
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
    height: 0 !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.hero-anchor) {
    background-color: #FFFFFF !important;
    background-image:
        radial-gradient(circle at 92% 18%, rgba(20, 184, 166, 0.16), transparent 44%),
        radial-gradient(circle at 8% 92%, rgba(204, 251, 241, 0.55), transparent 40%),
        radial-gradient(rgba(15, 118, 110, 0.10) 1px, transparent 1px) !important;
    background-size: 100% 100%, 100% 100%, 22px 22px !important;
    border: 1px solid #CCFBF1 !important;
    border-radius: 18px !important;
    padding: 2rem 2.15rem !important;
    margin-top: 0.55rem !important;
    margin-bottom: 1.25rem !important;
    box-shadow: 0 12px 30px rgba(15, 118, 110, 0.08) !important;
}
.hero-badge {
    display: inline-block;
    background-color: #CCFBF1;
    border: 1px solid #99F6E4;
    color: #0F766E;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    margin-bottom: 0.95rem;
    letter-spacing: 0.25px;
}
.hero-title {
    font-size: 2.2rem !important;
    font-weight: 800 !important;
    line-height: 1.18 !important;
    color: #0F172A !important;
    margin: 0 0 0.85rem 0 !important;
    letter-spacing: -0.025em;
}
.hero-accent {
    color: #0F766E;
}
.hero-desc {
    font-size: 0.95rem !important;
    color: #475569 !important;
    line-height: 1.65 !important;
    max-width: 580px;
    margin: 0 0 1.25rem 0 !important;
}
.hero-preview {
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid #CCFBF1;
    border-radius: 16px;
    padding: 1.25rem 1.3rem;
    box-shadow: 0 14px 28px rgba(15, 118, 110, 0.10);
}
.preview-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.95rem;
}
.preview-label {
    font-size: 0.8rem;
    font-weight: 700;
    color: #0F172A;
}
.preview-pill {
    font-size: 0.69rem;
    font-weight: 700;
    color: #0F766E;
    background: #CCFBF1;
    border: 1px solid #99F6E4;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
}
.preview-bars {
    display: flex;
    align-items: flex-end;
    gap: 10px;
    height: 82px;
    padding: 0.4rem 0.2rem 0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 0.95rem;
}
.p-bar {
    flex: 1;
    border-radius: 6px 6px 0 0;
    background: linear-gradient(180deg, #14B8A6 0%, #0F766E 100%);
}
.preview-metrics {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.85rem;
}
.pm-item {
    text-align: center;
    flex: 1;
}
.pm-val {
    font-size: 1.05rem;
    font-weight: 800;
    color: #0F766E;
    line-height: 1.2;
}
.pm-lbl {
    font-size: 0.68rem;
    color: #64748B;
    margin-top: 0.1rem;
}
.preview-foot {
    border-top: 1px dashed #CBD5E1;
    padding-top: 0.65rem;
    text-align: center;
    font-size: 0.72rem;
    font-weight: 600;
    color: #475569;
}

/* Kartu Statistik & Konten */
.stat-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    height: 100%;
}
.stat-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin-bottom: 0.25rem;
}
.stat-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0F766E;
    line-height: 1.2;
}
.stat-note {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 0.2rem;
}

.kpi-highlight {
    background-color: #F0FDFA;
    border: 1px solid #99F6E4;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    height: 100%;
}
.kpi-highlight .stat-value {
    font-size: 1.65rem;
    color: #0F766E;
}

.step-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1.15rem 1.2rem;
    height: 100%;
}
.step-num {
    display: inline-block;
    background-color: #CCFBF1;
    color: #0F766E;
    font-weight: 800;
    font-size: 0.78rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}
.step-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.3rem 0;
}
.step-desc {
    font-size: 0.84rem;
    color: #475569;
    line-height: 1.5;
    margin: 0;
}

/* Header Sub-Halaman */
.page-header {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0F766E;
    border-radius: 10px;
    padding: 0.9rem 1.25rem;
    margin-top: 0.5rem;
    margin-bottom: 1rem;
}
.page-title {
    font-size: 1.32rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0;
}
.page-subtitle {
    font-size: 0.84rem;
    color: #64748B;
    margin: 0.15rem 0 0 0;
}

/* Container Border Putih Bersih */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.02);
}

/* Garis Pemisah Navbar & Footer */
.nav-divider {
    border: none;
    border-top: 1px solid #E2E8F0;
    margin: 0.65rem 0 0.85rem 0;
}
.web-footer {
    border-top: 1px solid #E2E8F0;
    margin-top: 2.2rem;
    padding-top: 1rem;
    text-align: center;
    font-size: 0.78rem;
    color: #64748B;
    line-height: 1.6;
}

/* Kunci Warna Tombol (Primary & Secondary) */
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background-color: #0F766E !important;
    border: 1px solid #0F766E !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
}
.stButton > button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background-color: #115E59 !important;
    border-color: #115E59 !important;
}

.stButton > button[kind="secondary"],
button[data-testid="stBaseButton-secondary"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    color: #0F172A !important;
    border-radius: 8px !important;
}
.stButton > button[kind="secondary"] p,
button[data-testid="stBaseButton-secondary"] p {
    color: #0F172A !important;
    font-weight: 600 !important;
}
.stButton > button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background-color: #F0FDFA !important;
    border-color: #0F766E !important;
}
.stButton > button[kind="secondary"]:hover p,
button[data-testid="stBaseButton-secondary"]:hover p {
    color: #0F766E !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. MEMUAT MODEL, DATA HISTORIS, & PETA GEOJSON
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model_regresi_linear.pkl")
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    le = joblib.load("label_encoder_kecamatan.pkl")
    return model, scaler_X, scaler_y, le


@st.cache_data
def load_data_and_map():
    try:
        df = pd.read_excel("data.xlsx")
        df.columns = df.columns.str.strip().str.lower()
    except Exception:
        df = pd.DataFrame()
    with open("garut_kecamatan.geojson", "r", encoding="utf-8") as f:
        geojson = json.load(f)
    return df, geojson


model, scaler_X, scaler_y, le = load_artifacts()
df_hist_raw, geojson_garut = load_data_and_map()

# Urutan kolom fitur persis sesuai model yang dilatih (tanpa tahun)
KOLOM_MODEL = [
    "jumlah_komoditas",
    "pelaku_budidaya",
    "luas_lahan",
    "jumlah_benih",
    "kode_kec",
]

# Kamus pencocokan aman (menjaga label asli seperti 'Cibiuk ' dengan spasi)
MAP_LE = {str(cls).strip().lower(): cls for cls in le.classes_}
DAFTAR_KEC_TAMPIL = sorted([str(cls).strip() for cls in le.classes_])


def encode_kecamatan(nama_tampil: str) -> int:
    nama_asli = MAP_LE[str(nama_tampil).strip().lower()]
    return int(le.transform([nama_asli])[0])


def jalankan_prediksi_array(X_df: pd.DataFrame) -> np.ndarray:
    X_ordered = X_df[KOLOM_MODEL].astype(float)
    X_scaled = scaler_X.transform(X_ordered)
    y_scaled = model.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
    return np.maximum(y_pred, 0)


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return buffer.getvalue()


@st.cache_data
def siapkan_data_master(_df_raw: pd.DataFrame):
    df_master = pd.DataFrame(
        {
            "kecamatan_asli": list(le.classes_),
            "kecamatan_peta": [str(c).strip() for c in le.classes_],
            "kode_kec": le.transform(list(le.classes_)),
        }
    )

    kolom_target = None
    df_hist_clean = pd.DataFrame()

    if not _df_raw.empty:
        df_work = _df_raw.copy()
        if "kecamatan" in df_work.columns:
            df_work["kecamatan_asli"] = (
                df_work["kecamatan"].astype(str).str.strip().str.lower().map(MAP_LE)
            )
            df_work = df_work.dropna(subset=["kecamatan_asli"]).copy()
            df_work["kecamatan_peta"] = df_work["kecamatan_asli"].astype(str).str.strip()
            df_work["kode_kec"] = le.transform(df_work["kecamatan_asli"])
        elif "kode_kec" in df_work.columns:
            df_work["kode_kec"] = pd.to_numeric(df_work["kode_kec"], errors="coerce")
            df_work = df_work[df_work["kode_kec"].isin(range(len(le.classes_)))].copy()
            df_work["kode_kec"] = df_work["kode_kec"].astype(int)
            df_work["kecamatan_asli"] = le.inverse_transform(df_work["kode_kec"])
            df_work["kecamatan_peta"] = df_work["kecamatan_asli"].astype(str).str.strip()

        if "tahun" in df_work.columns:
            df_work["tahun"] = pd.to_numeric(df_work["tahun"], errors="coerce")
            df_work = df_work.dropna(subset=["tahun"]).copy()
            df_work["tahun"] = df_work["tahun"].astype(int)
            df_work = df_work.sort_values("tahun")

        kolom_target = next(
            (c for c in ["hasil_produksi", "produksi", "hasil_produksi_kg"] if c in df_work.columns),
            None,
        )
        if kolom_target:
            df_work["produksi_aktual"] = pd.to_numeric(df_work[kolom_target], errors="coerce").fillna(0)

        for col_f in ["jumlah_komoditas", "pelaku_budidaya", "luas_lahan", "jumlah_benih"]:
            if col_f in df_work.columns:
                df_work[col_f] = pd.to_numeric(df_work[col_f], errors="coerce")

        df_hist_clean = df_work.copy()

        if not df_work.empty and "kecamatan_asli" in df_work.columns:
            df_last = df_work.groupby("kecamatan_asli", as_index=False).last()
            kolom_hapus = ["kode_kec", "kecamatan_peta", "kecamatan"]
            df_baseline = df_master.merge(
                df_last.drop(columns=kolom_hapus, errors="ignore"),
                on="kecamatan_asli",
                how="left",
            )
        else:
            df_baseline = df_master.copy()
    else:
        df_baseline = df_master.copy()

    default_fitur = {
        "jumlah_komoditas": 5,
        "pelaku_budidaya": 100,
        "luas_lahan": 10.0,
        "jumlah_benih": 10000,
    }
    for col_f, val_def in default_fitur.items():
        if col_f not in df_baseline.columns:
            df_baseline[col_f] = val_def
        else:
            median_val = pd.to_numeric(df_baseline[col_f], errors="coerce").median()
            df_baseline[col_f] = pd.to_numeric(df_baseline[col_f], errors="coerce").fillna(
                val_def if pd.isna(median_val) else median_val
            )

    df_baseline["prediksi_baseline"] = jalankan_prediksi_array(df_baseline)
    if "produksi_aktual" in df_baseline.columns:
        df_baseline["produksi_awal"] = pd.to_numeric(df_baseline["produksi_aktual"], errors="coerce").fillna(
            df_baseline["prediksi_baseline"]
        )
    else:
        df_baseline["produksi_awal"] = df_baseline["prediksi_baseline"]

    df_baseline["selisih_pct"] = np.where(
        df_baseline["produksi_awal"] > 0,
        ((df_baseline["prediksi_baseline"] - df_baseline["produksi_awal"]) / df_baseline["produksi_awal"]) * 100,
        0.0,
    )
    return df_hist_clean, df_baseline, kolom_target


df_hist_clean, df_baseline, kolom_target_hist = siapkan_data_master(df_hist_raw)
tahun_list = (
    sorted(df_hist_clean["tahun"].unique().tolist(), reverse=True)
    if not df_hist_clean.empty and "tahun" in df_hist_clean.columns
    else []
)
tahun_terakhir = max(tahun_list) if tahun_list else 2023


def buat_peta_garut(df_map, col_nilai, label_nilai, col_delta=None, height=480):
    hover_data = {"kecamatan_peta": False, col_nilai: ":,.0f"}
    labels = {col_nilai: label_nilai}
    if col_delta and col_delta in df_map.columns:
        hover_data[col_delta] = ":+.1f"
        labels[col_delta] = "Selisih vs 2023 (%)"

    fig = px.choropleth(
        df_map,
        geojson=geojson_garut,
        locations="kecamatan_peta",
        featureidkey="properties.NAME_3",
        color=col_nilai,
        hover_name="kecamatan_peta",
        hover_data=hover_data,
        labels=labels,
        color_continuous_scale=["#CCFBF1", "#5EEAD4", "#0D9488", "#115E59", "#042F2E"],
    )
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
    fig.update_traces(marker_line_width=0.8, marker_line_color="#FFFFFF")
    fig.update_layout(
        margin={"r": 0, "t": 5, "l": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A", size=11),
        height=height,
        coloraxis_colorbar=dict(
            title=dict(text=label_nilai, font=dict(size=10.5, color="#334155")),
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            len=0.72,
            thickness=10,
            tickfont=dict(size=9.5, color="#475569"),
        ),
    )
    return fig


# ---------------------------------------------------------
# 3. MANAJEMEN NAVIGASI & STATE SESI
# ---------------------------------------------------------
if "halaman_aktif" not in st.session_state:
    st.session_state["halaman_aktif"] = "Beranda"
if "riwayat_simulasi" not in st.session_state:
    st.session_state["riwayat_simulasi"] = []


def pindah_halaman(nama_halaman: str):
    st.session_state["halaman_aktif"] = nama_halaman


halaman = st.session_state["halaman_aktif"]

# ---------------------------------------------------------
# 4. NAVBAR ATAS WEBSITE
# ---------------------------------------------------------
nav_brand, nav_1, nav_2, nav_3, nav_4 = st.columns([2.1, 0.9, 1.0, 1.15, 0.9], gap="small")

with nav_brand:
    st.markdown(
        """
<div class="brand-wrap">
<div class="brand-logo">SB</div>
<div>
<p class="brand-title">The Fishcasters</p>
<p class="brand-sub">Sistem Prediksi Perikanan Budidaya</p>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

menu_nav = [
    (nav_1, "Beranda", "Beranda"),
    (nav_2, "Prediksi", "Prediksi"),
    (nav_3, "Peta & Data", "Peta & Data"),
    (nav_4, "Tentang", "Tentang"),
]
for col_btn, label_btn, key_page in menu_nav:
    with col_btn:
        st.button(
            label_btn,
            key=f"nav_{key_page}",
            type="primary" if halaman == key_page else "secondary",
            use_container_width=True,
            on_click=pindah_halaman,
            args=(key_page,),
        )

st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)


# ---------------------------------------------------------
# 5. HALAMAN 1 — BERANDA
# ---------------------------------------------------------
if halaman == "Beranda":
if halaman == "Beranda":
    with st.container(border=True):
        st.markdown('<span class="hero-anchor"></span>', unsafe_allow_html=True)
        h_left, h_right = st.columns([1.45, 0.95], gap="large", vertical_alignment="center")

        with h_left:
            st.markdown(
                """
<div class="hero-badge">Regresi Linear Berganda &bull; Dinas Perikanan dan Peternakan Kab. Garut</div>
<div class="hero-title">Prediksi Hasil Produksi <span class="hero-accent">Perikanan Budidaya</span> Berbasis Web</div>
<div class="hero-desc">Platform analitik terpadu untuk perencanaan dan pemetaan potensi produksi perikanan budidaya di 42 kecamatan Kabupaten Garut dengan validasi 5-Fold Cross Validation.</div>
""",
                unsafe_allow_html=True,
            )

            cta1, cta2, _ = st.columns([1.25, 1.15, 0.2], gap="small")
            with cta1:
                st.button(
                    "Mulai Simulasi Prediksi",
                    key="hero_cta_prediksi",
                    type="primary",
                    use_container_width=True,
                    on_click=pindah_halaman,
                    args=("Prediksi",),
                )
            with cta2:
                st.button(
                    "Jelajahi Peta & Data",
                    key="hero_cta_peta",
                    type="secondary",
                    use_container_width=True,
                    on_click=pindah_halaman,
                    args=("Peta & Data",),
                )

        with h_right:
            st.markdown(
                """
<div class="hero-preview">
<div class="preview-head">
<span class="preview-label">Ringkasan Model</span>
<span class="preview-pill">&#9679; Model Aktif</span>
</div>
<div class="preview-bars">
<div class="p-bar" style="height:36%; opacity:0.42;"></div>
<div class="p-bar" style="height:52%; opacity:0.56;"></div>
<div class="p-bar" style="height:44%; opacity:0.50;"></div>
<div class="p-bar" style="height:68%; opacity:0.72;"></div>
<div class="p-bar" style="height:82%; opacity:0.86;"></div>
<div class="p-bar" style="height:100%;"></div>
</div>
<div class="preview-metrics">
<div class="pm-item"><div class="pm-val">92.9%</div><div class="pm-lbl">Akurasi R&sup2;</div></div>
<div class="pm-item"><div class="pm-val">0.30%</div><div class="pm-lbl">MAPE</div></div>
<div class="pm-item"><div class="pm-val">42</div><div class="pm-lbl">Kecamatan</div></div>
</div>
<div class="preview-foot">168 Data Historis &bull; 2020&ndash;2023 &bull; 5-Fold CV</div>
</div>
""",
                unsafe_allow_html=True,
            )
    st.markdown("#### Ringkasan Sistem & Model")
    s1, s2, s3, s4 = st.columns(4, gap="medium")
    kartu_stat = [
        (s1, "Total Dataset", "168 Data", "42 kecamatan × 4 tahun"),
        (s2, "Cakupan Wilayah", "42 Kecamatan", "Seluruh Kab. Garut"),
        (s3, "Periode Historis", "2020–2023", "Acuan baseline akhir 2023"),
        (s4, "Akurasi Model (R²)", "92.9%", "MAPE 0.30% (5-Fold CV)"),
    ]
    for col_s, lbl_s, val_s, note_s in kartu_stat:
        with col_s:
            st.markdown(
                f"""
<div class="stat-card">
<div class="stat-label">{lbl_s}</div>
<div class="stat-value">{val_s}</div>
<div class="stat-note">{note_s}</div>
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown("#### Alur Penggunaan Website")
    w1, w2, w3 = st.columns(3, gap="medium")
    langkah_web = [
        (
            w1,
            "LANGKAH 1",
            "Pilih Mode Input",
            "Gunakan simulasi manual untuk satu kecamatan dengan auto-fill data tahun 2023, atau unduh template dan unggah file Excel (.xlsx) untuk perhitungan massal.",
        ),
        (
            w2,
            "LANGKAH 2",
            "Kalkulasi Otomatis",
            "Sistem melakukan label encoding wilayah, normalisasi fitur (scaler_X), inferensi Regresi Linear Berganda, dan denormalisasi hasil ke satuan kilogram (kg).",
        ),
        (
            w3,
            "LANGKAH 3",
            "Analisis & Unduh Hasil",
            "Amati perbandingan terhadap capaian tahun 2023, grafik sensitivitas luas lahan, peta Choropleth interaktif, serta unduh laporan hasil dalam format Excel.",
        ),
    ]
    for col_w, badge_w, title_w, desc_w in langkah_web:
        with col_w:
            st.markdown(
                f"""
<div class="step-card">
<div class="step-num">{badge_w}</div>
<p class="step-title">{title_w}</p>
<p class="step-desc">{desc_w}</p>
</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown("")
    f1, f2 = st.columns(2, gap="medium")
    with f1:
        with st.container(border=True):
            st.markdown("**Fitur Unggulan Simulasi**")
            st.write(
                "- **Simulasi Skenario (*What-If*):** Bandingkan estimasi baru langsung terhadap capaian aktual tahun 2023.\n"
                "- **Riwayat Sesi:** Simpan beberapa percobaan skenario untuk membandingkan opsi kebijakan.\n"
                "- **Template & Ekspor Excel:** Unduh format siap isi dan simpan hasil prediksi massal ke `.xlsx`."
            )
    with f2:
        with st.container(border=True):
            st.markdown("**Eksplorasi Geospasial & Historis**")
            st.write(
                "- **Peta Interaktif 42 Kecamatan:** Filter tampilan antara prediksi baseline dan data aktual 2020–2023.\n"
                "- **Perbandingan Wilayah:** Bandingkan tren beberapa kecamatan sentra produksi dalam satu grafik.\n"
                "- **Transparansi Evaluasi:** Rincian lengkap metrik `RMSE`, `MSE`, `MAE`, `MAPE`, dan `R²` di menu *Tentang*."
            )


# ---------------------------------------------------------
# 6. HALAMAN 2 — PREDIKSI PRODUKSI
# ---------------------------------------------------------
elif halaman == "Prediksi":
    st.markdown(
        """
<div class="page-header">
<p class="page-title">Prediksi Hasil Produksi Budidaya</p>
<p class="page-subtitle">Pilih simulasi satuan untuk satu kecamatan atau unggah berkas Excel (.xlsx) untuk prediksi massal.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    tab_manual, tab_excel = st.tabs(["Simulasi Manual (Satuan)", "Prediksi Massal (Upload Excel)"])

    # ---------- TAB 1: SIMULASI MANUAL ----------
    with tab_manual:
        col_form, col_hasil = st.columns([1.0, 1.35], gap="large")

        with col_form:
            with st.container(border=True):
                st.markdown("##### Parameter Input Simulasi")
                kec_pilih = st.selectbox("Nama Kecamatan", options=DAFTAR_KEC_TAMPIL, index=0)

                row_def = df_baseline[df_baseline["kecamatan_peta"] == kec_pilih]
                def_kom = int(round(float(row_def["jumlah_komoditas"].values[0]))) if not row_def.empty else 5
                def_pel = int(round(float(row_def["pelaku_budidaya"].values[0]))) if not row_def.empty else 100
                def_luas = float(row_def["luas_lahan"].values[0]) if not row_def.empty else 10.0
                def_ben = int(round(float(row_def["jumlah_benih"].values[0]))) if not row_def.empty else 10000

                st.caption(f"Nilai awal otomatis dimuat dari data dasar tahun {tahun_terakhir} Kec. {kec_pilih}.")

                c_in1, c_in2 = st.columns(2)
                with c_in1:
                    in_kom = st.number_input(
                        "Jumlah Komoditas",
                        min_value=0,
                        value=def_kom,
                        step=1,
                        key=f"kom_{kec_pilih}",
                    )
                    in_luas = st.number_input(
                        "Luas Lahan (Ha)",
                        min_value=0.0,
                        value=round(def_luas, 2),
                        step=0.1,
                        key=f"luas_{kec_pilih}",
                    )
                with c_in2:
                    in_pel = st.number_input(
                        "Jumlah Pelaku Budidaya",
                        min_value=0,
                        value=def_pel,
                        step=1,
                        key=f"pel_{kec_pilih}",
                    )
                    in_ben = st.number_input(
                        "Jumlah Benih",
                        min_value=0,
                        value=def_ben,
                        step=1000,
                        key=f"ben_{kec_pilih}",
                    )

                btn_simpan = st.button("Hitung & Simpan ke Riwayat", type="primary", use_container_width=True)

        kode_kec_aktif = encode_kecamatan(kec_pilih)
        X_new = pd.DataFrame(
            [[in_kom, in_pel, in_luas, in_ben, kode_kec_aktif]],
            columns=KOLOM_MODEL,
        )
        hasil_pred_float = float(jalankan_prediksi_array(X_new)[0])
        hasil_pred_kg = int(hasil_pred_float)
        prod_2023 = float(row_def["produksi_awal"].values[0]) if not row_def.empty else 0.0
        selisih_kg = hasil_pred_kg - prod_2023
        selisih_pct = (selisih_kg / prod_2023 * 100) if prod_2023 > 0 else 0.0
        tanda = "+" if selisih_pct >= 0 else ""

        if btn_simpan:
            nomor = len(st.session_state["riwayat_simulasi"]) + 1
            st.session_state["riwayat_simulasi"].append(
                {
                    "No": nomor,
                    "Kecamatan": kec_pilih,
                    "Komoditas": int(in_kom),
                    "Pelaku": int(in_pel),
                    "Luas Lahan (Ha)": round(float(in_luas), 2),
                    "Jumlah Benih": int(in_ben),
                    "Prediksi (kg)": hasil_pred_kg,
                    "Prediksi (Ton)": round(hasil_pred_kg / 1000, 2),
                    "Selisih vs 2023 (%)": round(selisih_pct, 1),
                }
            )
            st.toast(f"Skenario #{nomor} ({kec_pilih}) disimpan ke riwayat.", icon="✅")

        with col_hasil:
            k1, k2 = st.columns(2, gap="small")
            with k1:
                st.markdown(
                    f"""
<div class="kpi-highlight">
<div class="stat-label">Estimasi Produksi ({kec_pilih})</div>
<div class="stat-value">{hasil_pred_kg:,} kg</div>
<div class="stat-note">&asymp; {hasil_pred_kg / 1000:,.2f} Ton &bull; {tanda}{selisih_pct:.1f}% vs {tahun_terakhir}</div>
</div>
""",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
<div class="stat-card">
<div class="stat-label">Capaian Aktual {tahun_terakhir}</div>
<div class="stat-value" style="color:#0F172A;">{int(round(prod_2023)):,} kg</div>
<div class="stat-note">Selisih: {tanda}{int(round(selisih_kg)):,} kg</div>
</div>
""",
                    unsafe_allow_html=True,
                )

            st.markdown("")
            with st.container(border=True):
                st.markdown(f"**Grafik Sensitivitas Produksi vs Luas Lahan — {kec_pilih}**")
                luas_acuan = max(float(in_luas), 1.0)
                luas_range = np.linspace(max(0.5, luas_acuan * 0.5), luas_acuan * 1.5, 10)
                df_sim_luas = pd.DataFrame(
                    {
                        "jumlah_komoditas": [in_kom] * len(luas_range),
                        "pelaku_budidaya": [in_pel] * len(luas_range),
                        "luas_lahan": luas_range,
                        "jumlah_benih": [in_ben] * len(luas_range),
                        "kode_kec": [kode_kec_aktif] * len(luas_range),
                    }
                )
                hasil_tren = jalankan_prediksi_array(df_sim_luas)

                fig_line = go.Figure()
                fig_line.add_trace(
                    go.Scatter(
                        x=luas_range,
                        y=hasil_tren,
                        mode="lines+markers",
                        name="Simulasi Luas",
                        line=dict(color="#0F766E", width=2.8),
                        marker=dict(size=6, color="#0F766E"),
                        hovertemplate="Luas %{x:.1f} Ha: %{y:,.0f} kg<extra></extra>",
                    )
                )
                fig_line.add_trace(
                    go.Scatter(
                        x=[in_luas],
                        y=[hasil_pred_float],
                        mode="markers",
                        name="Input Aktif",
                        marker=dict(size=11, color="#D97706", line=dict(width=1.5, color="#FFFFFF")),
                        hovertemplate="Input Aktif (%{x:.1f} Ha): %{y:,.0f} kg<extra></extra>",
                    )
                )
                fig_line.update_layout(
                    margin=dict(l=10, r=15, t=10, b=10),
                    height=265,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#0F172A", size=11),
                    xaxis=dict(title="Luas Lahan (Ha)", gridcolor="#E2E8F0", zeroline=False),
                    yaxis=dict(title="Produksi (kg)", gridcolor="#E2E8F0", zeroline=False),
                    showlegend=False,
                )
                st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": False})

        st.markdown("")
        with st.container(border=True):
            rh1, rh2 = st.columns([3, 1])
            with rh1:
                st.markdown("**Riwayat Simulasi Sesi Ini**")
            with rh2:
                if st.session_state["riwayat_simulasi"]:
                    if st.button("Hapus Riwayat", type="secondary", use_container_width=True):
                        st.session_state["riwayat_simulasi"] = []
                        st.rerun()

            if st.session_state["riwayat_simulasi"]:
                df_riwayat = pd.DataFrame(st.session_state["riwayat_simulasi"])
                st.dataframe(df_riwayat, use_container_width=True, hide_index=True)
                st.download_button(
                    "Unduh Riwayat Simulasi (.xlsx)",
                    data=to_excel_bytes(df_riwayat, sheet_name="Riwayat_Simulasi"),
                    file_name="riwayat_simulasi_budidaya_garut.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            else:
                st.info("Belum ada skenario tersimpan. Atur nilai input lalu klik **Hitung & Simpan ke Riwayat** untuk membandingkan beberapa skenario.")

    # ---------- TAB 2: PREDIKSI MASSAL EXCEL ----------
    with tab_excel:
        with st.container(border=True):
            st.markdown("##### Langkah 1 — Siapkan & Unggah File Excel (.xlsx)")
            st.write(
                "File Excel wajib memiliki kolom **`jumlah_komoditas`**, **`pelaku_budidaya`**, **`luas_lahan`**, **`jumlah_benih`**, "
                "serta salah satu kolom wilayah (**`kecamatan`** atau **`kode_kec`**). Gunakan template di bawah agar format langsung sesuai."
            )

            sample_tpl = df_baseline[["kecamatan_peta", "jumlah_komoditas", "pelaku_budidaya", "luas_lahan", "jumlah_benih"]].head(3).copy()
            sample_tpl = sample_tpl.rename(columns={"kecamatan_peta": "kecamatan"})
            sample_tpl["jumlah_komoditas"] = sample_tpl["jumlah_komoditas"].round(0).astype(int)
            sample_tpl["pelaku_budidaya"] = sample_tpl["pelaku_budidaya"].round(0).astype(int)
            sample_tpl["luas_lahan"] = sample_tpl["luas_lahan"].round(2)
            sample_tpl["jumlah_benih"] = sample_tpl["jumlah_benih"].round(0).astype(int)

            col_dl, col_up = st.columns([1.0, 2.0], gap="medium")
            with col_dl:
                st.download_button(
                    "Unduh Template Excel (.xlsx)",
                    data=to_excel_bytes(sample_tpl, sheet_name="Template_Prediksi"),
                    file_name="template_prediksi_budidaya_garut.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
            with col_up:
                uploaded_file = st.file_uploader(
                    "Upload file Excel (.xlsx)",
                    type=["xlsx"],
                    label_visibility="collapsed",
                )

        if uploaded_file is not None:
            df_up = pd.read_excel(uploaded_file)
            df_up.columns = df_up.columns.str.strip().str.lower()

            kolom_num_wajib = ["jumlah_komoditas", "pelaku_budidaya", "luas_lahan", "jumlah_benih"]
            kolom_hilang = set(kolom_num_wajib) - set(df_up.columns)

            if kolom_hilang or ("kode_kec" not in df_up.columns and "kecamatan" not in df_up.columns):
                st.error(
                    f"Kolom wajib belum lengkap ({', '.join(sorted(kolom_hilang)) if kolom_hilang else 'kode_kec / kecamatan'}). "
                    "Silakan gunakan format dari tombol Unduh Template Excel."
                )
            else:
                valid = True
                if "kecamatan" in df_up.columns:
                    kec_mapped = df_up["kecamatan"].astype(str).str.strip().str.lower().map(MAP_LE)
                    if kec_mapped.isna().any():
                        tidak_dikenal = df_up.loc[kec_mapped.isna(), "kecamatan"].unique().tolist()
                        st.error(f"Nama kecamatan tidak dikenali: {tidak_dikenal}")
                        valid = False
                    else:
                        df_up["kecamatan_peta"] = kec_mapped.astype(str).str.strip()
                        if "kode_kec" not in df_up.columns:
                            df_up["kode_kec"] = le.transform(kec_mapped)
                else:
                    kode_num = pd.to_numeric(df_up["kode_kec"], errors="coerce")
                    if kode_num.isna().any() or not kode_num.isin(range(len(le.classes_))).all():
                        st.error("Kolom kode_kec harus berupa bilangan bulat 0 sampai 41.")
                        valid = False
                    else:
                        df_up["kode_kec"] = kode_num.astype(int)
                        df_up["kecamatan_peta"] = [str(c).strip() for c in le.inverse_transform(df_up["kode_kec"])]

                if valid:
                    for col_c in KOLOM_MODEL:
                        df_up[col_c] = pd.to_numeric(df_up[col_c], errors="coerce")
                        if df_up[col_c].isnull().any():
                            st.error(f"Kolom '{col_c}' memiliki nilai kosong atau bukan angka.")
                            valid = False
                            break

                if valid:
                    y_pred_up = jalankan_prediksi_array(df_up)
                    df_up["hasil_prediksi_kg"] = y_pred_up.astype(int)
                    df_up["hasil_prediksi_ton"] = (y_pred_up / 1000).round(2)

                    ref_2023 = df_baseline[["kecamatan_peta", "produksi_awal"]].rename(
                        columns={"produksi_awal": f"aktual_{tahun_terakhir}_kg"}
                    )
                    df_hasil = df_up.merge(ref_2023, on="kecamatan_peta", how="left")
                    kol_akt = f"aktual_{tahun_terakhir}_kg"
                    df_hasil["selisih_pct"] = np.where(
                        df_hasil[kol_akt] > 0,
                        ((df_hasil["hasil_prediksi_kg"] - df_hasil[kol_akt]) / df_hasil[kol_akt]) * 100,
                        0.0,
                    ).round(1)

                    total_kg = int(df_hasil["hasil_prediksi_kg"].sum())
                    rata_kg = int(df_hasil["hasil_prediksi_kg"].mean())
                    st.success(f"Prediksi massal berhasil dihitung untuk {len(df_hasil)} baris data.")

                    ex1, ex2, ex3 = st.columns(3, gap="medium")
                    with ex1:
                        st.markdown(
                            f'<div class="stat-card"><div class="stat-label">Jumlah Baris</div>'
                            f'<div class="stat-value">{len(df_hasil)}</div></div>',
                            unsafe_allow_html=True,
                        )
                    with ex2:
                        st.markdown(
                            f'<div class="kpi-highlight"><div class="stat-label">Total Estimasi Produksi</div>'
                            f'<div class="stat-value">{total_kg:,} kg</div>'
                            f'<div class="stat-note">&asymp; {total_kg / 1000:,.2f} Ton</div></div>',
                            unsafe_allow_html=True,
                        )
                    with ex3:
                        st.markdown(
                            f'<div class="stat-card"><div class="stat-label">Rata-rata per Baris</div>'
                            f'<div class="stat-value">{rata_kg:,} kg</div></div>',
                            unsafe_allow_html=True,
                        )

                    st.markdown("")
                    t_res1, t_res2 = st.columns([1.25, 1.0], gap="medium")
                    with t_res1:
                        with st.container(border=True):
                            st.markdown("**Tabel Hasil Prediksi Excel**")
                            kolom_tampil = [
                                c
                                for c in [
                                    "kecamatan_peta",
                                    "jumlah_komoditas",
                                    "pelaku_budidaya",
                                    "luas_lahan",
                                    "jumlah_benih",
                                    "hasil_prediksi_kg",
                                    "hasil_prediksi_ton",
                                    "selisih_pct",
                                ]
                                if c in df_hasil.columns
                            ]
                            df_export = df_hasil[kolom_tampil].rename(columns={"kecamatan_peta": "kecamatan"})
                            st.dataframe(df_export, use_container_width=True, hide_index=True, height=340)
                            st.download_button(
                                "Unduh Hasil Prediksi (.xlsx)",
                                data=to_excel_bytes(df_export, sheet_name="Hasil_Prediksi"),
                                file_name="hasil_prediksi_budidaya_garut.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                type="primary",
                                use_container_width=True,
                            )

                    with t_res2:
                        with st.container(border=True):
                            st.markdown("**Sebaran Peta dari File Upload**")
                            df_map_up = df_hasil.groupby("kecamatan_peta", as_index=False).agg(
                                hasil_prediksi_kg=("hasil_prediksi_kg", "mean"),
                                selisih_pct=("selisih_pct", "mean"),
                            )
                            st.plotly_chart(
                                buat_peta_garut(
                                    df_map_up,
                                    "hasil_prediksi_kg",
                                    "Prediksi (kg)",
                                    col_delta="selisih_pct",
                                    height=360,
                                ),
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )


# ---------------------------------------------------------
# 7. HALAMAN 3 — PETA & DATA HISTORIS
# ---------------------------------------------------------
elif halaman == "Peta & Data":
    st.markdown(
        """
<div class="page-header">
<p class="page-title">Peta Spasial & Eksplorasi Data Historis</p>
<p class="page-subtitle">Jelajahi distribusi produksi per kecamatan Kabupaten Garut, perbandingan wilayah, dan tabel data historis.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    opsi_mode = [f"Prediksi Baseline (Acuan {tahun_terakhir})"]
    if tahun_list and "produksi_aktual" in df_hist_clean.columns:
        opsi_mode.extend([f"Data Aktual Tahun {t}" for t in tahun_list])

    mode_pilih = st.selectbox("Pilih Tampilan Peta & Peringkat", options=opsi_mode, index=0)

    if mode_pilih.startswith("Prediksi Baseline"):
        df_view = df_baseline[["kecamatan_peta", "prediksi_baseline", "selisih_pct"]].rename(
            columns={"prediksi_baseline": "nilai_produksi"}
        )
        label_nilai = "Prediksi (kg)"
        col_delta_map = "selisih_pct"
        judul_peta = f"Peta Prediksi Baseline Produksi ({tahun_terakhir})"
    else:
        thn_sel = int(mode_pilih.split()[-1])
        df_thn = df_hist_clean[df_hist_clean["tahun"] == thn_sel]
        df_view = df_thn.groupby("kecamatan_peta", as_index=False)["produksi_aktual"].sum().rename(
            columns={"produksi_aktual": "nilai_produksi"}
        )
        label_nilai = f"Aktual {thn_sel} (kg)"
        col_delta_map = None
        judul_peta = f"Peta Realisasi Produksi Tahun {thn_sel}"

    p_col1, p_col2 = st.columns([1.45, 1.0], gap="medium")
    with p_col1:
        with st.container(border=True):
            st.markdown(f"**{judul_peta}**")
            st.plotly_chart(
                buat_peta_garut(df_view, "nilai_produksi", label_nilai, col_delta=col_delta_map, height=460),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with p_col2:
        with st.container(border=True):
            st.markdown("**Top 5 Kecamatan (Tertinggi)**")
            top5 = df_view.nlargest(5, "nilai_produksi").sort_values("nilai_produksi", ascending=True)
            fig_top = px.bar(top5, x="nilai_produksi", y="kecamatan_peta", orientation="h", color_discrete_sequence=["#0F766E"])
            fig_top.update_layout(
                margin=dict(l=0, r=10, t=5, b=5),
                height=195,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0F172A", size=10.5),
                xaxis=dict(title="", gridcolor="#E2E8F0"),
                yaxis=dict(title=""),
            )
            fig_top.update_traces(hovertemplate="%{y}: %{x:,.0f} kg<extra></extra>")
            st.plotly_chart(fig_top, use_container_width=True, config={"displayModeBar": False})

        st.markdown("")
        with st.container(border=True):
            st.markdown("**Bottom 5 Kecamatan (Terendah)**")
            bot5 = df_view.nsmallest(5, "nilai_produksi").sort_values("nilai_produksi", ascending=False)
            fig_bot = px.bar(bot5, x="nilai_produksi", y="kecamatan_peta", orientation="h", color_discrete_sequence=["#64748B"])
            fig_bot.update_layout(
                margin=dict(l=0, r=10, t=5, b=5),
                height=195,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#0F172A", size=10.5),
                xaxis=dict(title="", gridcolor="#E2E8F0"),
                yaxis=dict(title=""),
            )
            fig_bot.update_traces(hovertemplate="%{y}: %{x:,.0f} kg<extra></extra>")
            st.plotly_chart(fig_bot, use_container_width=True, config={"displayModeBar": False})

    # Tren Historis & Perbandingan Kecamatan
    if tahun_list and "produksi_aktual" in df_hist_clean.columns:
        st.markdown("")
        tr1, tr2 = st.columns([1.0, 1.2], gap="medium")
        with tr1:
            with st.container(border=True):
                st.markdown("**Tren Total Produksi Kab. Garut (2020–2023)**")
                df_kab = df_hist_clean.groupby("tahun", as_index=False)["produksi_aktual"].sum().sort_values("tahun")
                fig_kab = px.line(
                    df_kab,
                    x="tahun",
                    y="produksi_aktual",
                    markers=True,
                    color_discrete_sequence=["#0F766E"],
                )
                fig_kab.update_traces(line=dict(width=3), marker=dict(size=8), hovertemplate="Tahun %{x}: %{y:,.0f} kg<extra></extra>")
                fig_kab.update_layout(
                    margin=dict(l=10, r=15, t=10, b=10),
                    height=265,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#0F172A", size=10.5),
                    xaxis=dict(dtick=1, title="Tahun", gridcolor="#E2E8F0"),
                    yaxis=dict(title="Total Produksi (kg)", gridcolor="#E2E8F0"),
                )
                st.plotly_chart(fig_kab, use_container_width=True, config={"displayModeBar": False})

        with tr2:
            with st.container(border=True):
                st.markdown("**Perbandingan Tren Antar Kecamatan**")
                opsi_kec_hist = sorted(df_hist_clean["kecamatan_peta"].unique().tolist())
                default_banding = [k for k in ["Bayongbong", "Tarogong Kaler", "Samarang"] if k in opsi_kec_hist]
                if not default_banding:
                    default_banding = opsi_kec_hist[:2]
                kec_banding = st.multiselect(
                    "Pilih hingga 5 kecamatan:",
                    options=opsi_kec_hist,
                    default=default_banding,
                    max_selections=5,
                )
                if kec_banding:
                    df_cmp = (
                        df_hist_clean[df_hist_clean["kecamatan_peta"].isin(kec_banding)]
                        .groupby(["tahun", "kecamatan_peta"], as_index=False)["produksi_aktual"]
                        .sum()
                        .sort_values("tahun")
                    )
                    fig_cmp = px.line(
                        df_cmp,
                        x="tahun",
                        y="produksi_aktual",
                        color="kecamatan_peta",
                        markers=True,
                        labels={"kecamatan_peta": "Kecamatan", "produksi_aktual": "Produksi (kg)"},
                        color_discrete_sequence=["#0F766E", "#D97706", "#2563EB", "#DC2626", "#7C3AED"],
                    )
                    fig_cmp.update_layout(
                        margin=dict(l=10, r=10, t=5, b=10),
                        height=215,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#0F172A", size=10.5),
                        xaxis=dict(dtick=1, title="Tahun", gridcolor="#E2E8F0"),
                        yaxis=dict(title="Produksi (kg)", gridcolor="#E2E8F0"),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})
                else:
                    st.info("Pilih minimal satu kecamatan untuk menampilkan grafik perbandingan.")

    # Tabel Data Historis
    st.markdown("")
    with st.container(border=True):
        st.markdown("**Eksplorasi Tabel Data Historis**")
        fc1, fc2 = st.columns([1.4, 1.0])
        with fc1:
            cari_kec = st.text_input("Cari nama kecamatan", placeholder="Ketik contoh: Samarang")
        with fc2:
            filter_thn = st.multiselect("Filter tahun", options=sorted(tahun_list), default=sorted(tahun_list)) if tahun_list else []

        if not df_hist_clean.empty:
            df_tbl = df_hist_clean.copy()
            if filter_thn and "tahun" in df_tbl.columns:
                df_tbl = df_tbl[df_tbl["tahun"].isin(filter_thn)]
            if cari_kec.strip():
                df_tbl = df_tbl[df_tbl["kecamatan_peta"].str.contains(cari_kec.strip(), case=False, na=False)]

            kolom_tbl = [
                c
                for c in ["tahun", "kecamatan_peta", "jumlah_komoditas", "pelaku_budidaya", "luas_lahan", "jumlah_benih", "produksi_aktual"]
                if c in df_tbl.columns
            ]
            df_tbl_show = df_tbl[kolom_tbl].rename(
                columns={"kecamatan_peta": "kecamatan", "produksi_aktual": "hasil_produksi_kg"}
            )
            st.dataframe(df_tbl_show, use_container_width=True, hide_index=True, height=300)
            st.download_button(
                "Unduh Tabel Terfilter (.xlsx)",
                data=to_excel_bytes(df_tbl_show, sheet_name="Data_Historis"),
                file_name="data_historis_budidaya_garut.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


# ---------------------------------------------------------
# 8. HALAMAN 4 — TENTANG SISTEM & PANDUAN
# ---------------------------------------------------------
elif halaman == "Tentang":
    st.markdown(
        """
<div class="page-header">
<p class="page-title">Tentang Sistem & Dokumentasi Model</p>
<p class="page-subtitle">Informasi metodologi, performa evaluasi, variabel input, dan panduan penggunaan The Fishcasters.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5, gap="small")
    for col_m, lbl_m, val_m, note_m in [
        (m1, "RMSE", "0.0250", "Skala ternormalisasi"),
        (m2, "MSE", "0.0006", "Skala ternormalisasi"),
        (m3, "MAE", "0.0130", "Skala ternormalisasi"),
        (m4, "MAPE", "0.30%", "Galat persentase"),
        (m5, "R²", "0.929", "92.9% variansi dijelaskan"),
    ]:
        with col_m:
            st.markdown(
                f'<div class="stat-card" style="text-align:center;">'
                f'<div class="stat-label">{lbl_m}</div>'
                f'<div class="stat-value">{val_m}</div>'
                f'<div class="stat-note">{note_m}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("")
    t1, t2 = st.columns([1.25, 1.0], gap="medium")
    with t1:
        with st.container(border=True):
            st.markdown("**Variabel Input Model Regresi Linear Berganda**")
            df_var = pd.DataFrame(
                [
                    ("jumlah_komoditas", "Numerik", "Jumlah jenis komoditas ikan yang dibudidayakan"),
                    ("pelaku_budidaya", "Numerik", "Jumlah pelaku/pembudidaya aktif di kecamatan"),
                    ("luas_lahan", "Numerik (Ha)", "Total luas lahan/kolam budidaya aktif"),
                    ("jumlah_benih", "Numerik (ekor)", "Total jumlah benih yang ditebar"),
                    ("kode_kec", "Kategorikal (Label Encoded)", "Kode numerik 0–41 untuk 42 kecamatan Kab. Garut"),
                ],
                columns=["Nama Fitur", "Tipe Data", "Keterangan"],
            )
            st.dataframe(df_var, use_container_width=True, hide_index=True)

    with t2:
        with st.container(border=True):
            st.markdown("**Profil Penelitian**")
            st.write(
                "**Judul:** Prediksi Hasil Produksi Perikanan Budidaya Menggunakan Algoritma Regresi Linear Berganda\n\n"
                "**Studi Kasus:** Dinas Perikanan dan Peternakan Kabupaten Garut\n\n"
                "**Penyusun:** Olifvia — Program Studi Sistem dan Teknologi Informasi\n\n"
                "**Validasi Model:** 5-Fold Cross Validation (168 data, periode 2020–2023)\n\n"
                "**Teknologi:** Python, Streamlit, Scikit-Learn, Joblib, Pandas, Plotly, OpenPyXL"
            )

    st.markdown("#### Panduan & Pertanyaan Umum (FAQ)")
    with st.expander("1. Mengapa tahun tidak dimasukkan sebagai kolom input pada model?"):
        st.write(
            "Model memprediksi volume produksi berdasarkan kombinasi kapasitas dan kondisi budidaya "
            "(jumlah komoditas, pelaku, luas lahan, jumlah benih, dan wilayah kecamatan). "
            "Dengan demikian, simulasi dapat digunakan secara fleksibel untuk menguji berbagai skenario perencanaan di tahun mendatang."
        )
    with st.expander("2. Apa arti angka Selisih vs 2023 (%) pada peta dan kartu hasil?"):
        st.write(
            "Indikator tersebut membandingkan hasil prediksi model terhadap realisasi produksi aktual tahun akhir dataset historis (2023) "
            "dengan rumus ((Prediksi − Aktual 2023) / Aktual 2023) × 100%. Pada kondisi baseline 2023 tanpa perubahan input, "
            "nilai tersebut merepresentasikan deviasi (residual) garis regresi terhadap data aktual tahun 2023."
        )
    with st.expander("3. Bagaimana format file Excel yang benar untuk fitur Prediksi Massal?"):
        st.write(
            "Klik tombol **Unduh Template Excel (.xlsx)** pada tab *Prediksi Massal (Upload Excel)*. "
            "Pastikan seluruh kolom angka tidak kosong dan tidak mengandung teks/simbol satuan. "
            "Nama kecamatan akan dicocokkan secara otomatis (tidak sensitif huruf besar/kecil maupun spasi berlebih)."
        )
    with st.expander("4. Apakah hasil prediksi website sama dengan Google Colab?"):
        st.write(
            "Ya. Website menggunakan berkas artefak model yang sama persis (`model_regresi_linear.pkl`, `scaler_X.pkl`, "
            "`scaler_y.pkl`, dan `label_encoder_kecamatan.pkl`) dengan urutan fitur identik, sehingga menghasilkan nilai prediksi yang konsisten 100%."
        )


# ---------------------------------------------------------
# 9. FOOTER RESMI WEBSITE
# ---------------------------------------------------------
st.markdown(
    """
<div class="web-footer">
<strong>The Fishcasters</strong> &copy; 2026 &bull; Sistem Prediksi Hasil Produksi Perikanan Budidaya<br>
Program Studi Sistem dan Teknologi Informasi &bull; Studi Kasus: Dinas Perikanan dan Peternakan Kabupaten Garut
</div>
""",
    unsafe_allow_html=True,
)
