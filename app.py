import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN & GAYA TAMPILAN (SOFT NORDIC SLATE)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Produksi Budidaya - Kab. Garut",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        /* Mengurangi margin bawaan agar muat 1 layar penuh */
        .block-container {
            padding-top: 0.85rem !important;
            padding-bottom: 0.5rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            max-width: 100% !important;
        }
        #MainMenu, footer, header {visibility: hidden;}

        /* Kartu & Pembatas Halus */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #2F3E48;
            border: 1px solid #3E505B;
            border-radius: 10px;
            padding: 0.7rem 0.9rem;
        }

        /* Header Banner */
        .dashboard-header {
            background-color: #2F3E48;
            border: 1px solid #3E505B;
            border-radius: 10px;
            padding: 0.65rem 1.2rem;
            margin-bottom: 0.7rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .header-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #F1F5F9;
            letter-spacing: 0.4px;
            margin: 0;
        }
        .header-subtitle {
            font-size: 0.78rem;
            color: #94A3B8;
            margin: 0;
        }
        .status-badge {
            background-color: rgba(77, 182, 172, 0.15);
            border: 1px solid #4DB6AC;
            color: #80CBC4;
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            font-size: 0.78rem;
            font-weight: 600;
        }

        /* Judul Seksi & Metrik */
        .section-title {
            font-size: 0.85rem;
            font-weight: 700;
            color: #E2E8F0;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 0.4rem;
            border-bottom: 1px solid #3E505B;
            padding-bottom: 0.25rem;
        }
        .sub-label {
            font-size: 0.72rem;
            color: #94A3B8;
            margin-bottom: 0.1rem;
        }
        .sub-value {
            font-size: 0.9rem;
            font-weight: 600;
            color: #F1F5F9;
            margin-bottom: 0.3rem;
        }
        .metric-box {
            background-color: #243038;
            border: 1px solid #3E505B;
            border-radius: 8px;
            padding: 0.5rem 0.75rem;
            text-align: center;
        }
        .kpi-number {
            font-size: 1.38rem;
            font-weight: 700;
            color: #4DB6AC;
            line-height: 1.2;
        }
        .kpi-delta {
            font-size: 0.74rem;
            color: #80CBC4;
            margin-top: 0.15rem;
        }

        /* Tombol Utama */
        div.stButton > button[kind="primary"] {
            background-color: #4DB6AC !important;
            color: #152026 !important;
            font-weight: 700 !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.45rem 1rem !important;
            width: 100%;
            margin-top: 0.2rem;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #80CBC4 !important;
        }

        /* Memperkecil label input form agar ringkas */
        label[data-testid="stWidgetLabel"] p {
            font-size: 0.76rem !important;
            color: #CBD5E1 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 2. MEMUAT MODEL, ARTIFACT, DATA HISTORIS, & PETA GEOJSON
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
df_hist, geojson_garut = load_data_and_map()

# Urutan kolom fitur persis sesuai model yang dilatih
KOLOM_MODEL = [
    "jumlah_komoditas",
    "pelaku_budidaya",
    "luas_lahan",
    "jumlah_benih",
    "kode_kec",
]

# Kamus pencocokan aman (mengabaikan huruf besar/kecil & spasi berlebih)
MAP_LE = {str(cls).strip().lower(): cls for cls in le.classes_}


def jalankan_prediksi_array(X_df: pd.DataFrame) -> np.ndarray:
    X_ordered = X_df[KOLOM_MODEL].astype(float)
    X_scaled = scaler_X.transform(X_ordered)
    y_scaled = model.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
    return np.maximum(y_pred, 0)


# Menyiapkan data baseline seluruh kecamatan secara aman tanpa risiko label asing
df_master = pd.DataFrame({"kecamatan": list(le.classes_)})
df_master["kode_kec"] = le.transform(df_master["kecamatan"])

if not df_hist.empty:
    df_work = df_hist.copy()
    if "kecamatan" in df_work.columns:
        df_work["kecamatan"] = df_work["kecamatan"].astype(str).str.strip().str.lower().map(MAP_LE)
        df_work = df_work.dropna(subset=["kecamatan"])
    elif "kode_kec" in df_work.columns:
        df_work["kode_kec"] = pd.to_numeric(df_work["kode_kec"], errors="coerce")
        df_work = df_work[df_work["kode_kec"].isin(range(len(le.classes_)))]
        df_work["kecamatan"] = le.inverse_transform(df_work["kode_kec"].astype(int))

    if "tahun" in df_work.columns:
        df_work = df_work.sort_values("tahun")

    if not df_work.empty and "kecamatan" in df_work.columns:
        df_grouped = df_work.groupby("kecamatan", as_index=False).last()
        df_baseline = df_master.merge(df_grouped.drop(columns=["kode_kec"], errors="ignore"), on="kecamatan", how="left")
    else:
        df_baseline = df_master.copy()
else:
    df_baseline = df_master.copy()

# Isi nilai default jika ada kolom/kecamatan yang kosong di data historis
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

kolom_target_hist = next(
    (c for c in ["hasil_produksi", "produksi", "hasil_produksi_kg"] if c in df_baseline.columns),
    None,
)
if kolom_target_hist:
    df_baseline["produksi_awal"] = pd.to_numeric(df_baseline[kolom_target_hist], errors="coerce").fillna(0)
else:
    df_baseline["produksi_awal"] = jalankan_prediksi_array(df_baseline)


# ---------------------------------------------------------
# 3. HEADER DASHBOARD
# ---------------------------------------------------------
st.markdown(
    """
    <div class="dashboard-header">
        <div>
            <p class="header-title">DASHBOARD PREDIKSI HASIL PRODUKSI BUDIDAYA</p>
            <p class="header-subtitle">Kabupaten Garut &bull; Regresi Linear Berganda (5-Fold Cross Validation)</p>
        </div>
        <div class="status-badge">&#9679; Model Prediksi Aktif</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 4. TATA LETAK 3 KOLOM UTAMA (KIRI - TENGAH - KANAN)
# ---------------------------------------------------------
col_kiri, col_tengah, col_kanan = st.columns([1.08, 1.32, 1.15], gap="medium")
daftar_kecamatan = list(le.classes_)

# ==================== KOLOM KIRI ====================
with col_kiri:
    with st.container(border=True):
        st.markdown('<div class="section-title">Informasi & Evaluasi Model</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="sub-label">Algoritma</div><div class="sub-value">Regresi Linear Berganda</div>', unsafe_allow_html=True)
            st.markdown('<div class="sub-label">Dataset</div><div class="sub-value">168 Data</div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="sub-label">Periode Data</div><div class="sub-value">2020–2023</div>', unsafe_allow_html=True)
            st.markdown('<div class="sub-label">Validasi Model</div><div class="sub-value">5-Fold Cross Validation</div>', unsafe_allow_html=True)

        st.markdown('<div class="sub-label" style="margin-top:0.15rem;">Hasil Evaluasi Model</div>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        metrik_list = [
            (m1, "RMSE", "0.0250"),
            (m2, "MSE", "0.0006"),
            (m3, "MAE", "0.0130"),
            (m4, "MAPE", "0.30%"),
            (m5, "R²", "0.929"),
        ]
        for col_m, label_m, val_m in metrik_list:
            with col_m:
                st.markdown(
                    f'<div class="metric-box" style="padding:0.3rem 0.2rem;">'
                    f'<div class="sub-label" style="font-size:0.65rem;">{label_m}</div>'
                    f'<div style="font-size:0.8rem;font-weight:700;color:#F1F5F9;">{val_m}</div></div>',
                    unsafe_allow_html=True,
                )

    with st.container(border=True):
        st.markdown('<div class="section-title">📂 Prediksi dari File Excel</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload file Excel (.xlsx)",
            type=["xlsx"],
            label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown('<div class="section-title">✍️ Prediksi Manual</div>', unsafe_allow_html=True)
        kecamatan = st.selectbox("Nama Kecamatan", options=daftar_kecamatan, index=0)

        row_def = df_baseline[df_baseline["kecamatan"] == kecamatan]
        def_kom = int(row_def["jumlah_komoditas"].values[0]) if not row_def.empty else 5
        def_pel = int(row_def["pelaku_budidaya"].values[0]) if not row_def.empty else 100
        def_luas = float(row_def["luas_lahan"].values[0]) if not row_def.empty else 10.0
        def_ben = int(row_def["jumlah_benih"].values[0]) if not row_def.empty else 10000

        f_col1, f_col2 = st.columns(2)
        with f_col1:
            jumlah_komoditas = st.number_input("Jumlah Komoditas", min_value=0, value=def_kom, step=1)
            luas_lahan = st.number_input("Luas Lahan (Ha)", min_value=0.0, value=def_luas, step=0.1)
        with f_col2:
            pelaku_budidaya = st.number_input("Jumlah Pelaku Budidaya", min_value=0, value=def_pel, step=1)
            jumlah_benih = st.number_input("Jumlah Benih", min_value=0, value=def_ben, step=1000)

        submit = st.button("🔍 PREDIKSI PRODUKSI", type="primary")


# ---------------------------------------------------------
# 5. PROSES KALKULASI PREDIKSI (EXCEL & MANUAL)
# ---------------------------------------------------------
df_peta = df_baseline.copy()
df_peta["hasil_prediksi_kg"] = jalankan_prediksi_array(df_peta)

mode_excel = False
df_hasil_excel = None

if uploaded_file is not None:
    df_up = pd.read_excel(uploaded_file)
    df_up.columns = df_up.columns.str.strip().str.lower()

    kolom_numerik_wajib = ["jumlah_komoditas", "pelaku_budidaya", "luas_lahan", "jumlah_benih"]
    kolom_hilang = set(kolom_numerik_wajib) - set(df_up.columns)

    if kolom_hilang or ("kode_kec" not in df_up.columns and "kecamatan" not in df_up.columns):
        st.error(
            "❌ Kolom wajib tidak lengkap. Pastikan memuat: jumlah_komoditas, pelaku_budidaya, "
            "luas_lahan, jumlah_benih, dan kode_kec (atau kecamatan)."
        )
    else:
        valid_upload = True
        if "kode_kec" not in df_up.columns and "kecamatan" in df_up.columns:
            kec_mapped = df_up["kecamatan"].astype(str).str.strip().str.lower().map(MAP_LE)
            if kec_mapped.isna().any():
                tidak_dikenal = df_up.loc[kec_mapped.isna(), "kecamatan"].unique().tolist()
                st.error(f"❌ Nama kecamatan tidak dikenali: {tidak_dikenal}")
                valid_upload = False
            else:
                df_up["kecamatan"] = kec_mapped
                df_up["kode_kec"] = le.transform(df_up["kecamatan"])
        elif "kecamatan" not in df_up.columns and "kode_kec" in df_up.columns:
            df_up["kecamatan"] = le.inverse_transform(df_up["kode_kec"].astype(int))

        if valid_upload:
            for col_num in KOLOM_MODEL:
                if df_up[col_num].isnull().any() or not pd.api.types.is_numeric_dtype(df_up[col_num]):
                    st.error(f"❌ Kolom {col_num} harus berisi angka dan tidak boleh kosong.")
                    valid_upload = False
                    break

        if valid_upload:
            y_pred_up = jalankan_prediksi_array(df_up)
            df_up["hasil_prediksi_kg"] = y_pred_up.astype(int)
            df_hasil_excel = df_up
            mode_excel = True

            ringkas_up = df_up.groupby("kecamatan", as_index=False)["hasil_prediksi_kg"].mean()
            df_peta = df_peta.drop(columns=["hasil_prediksi_kg"]).merge(ringkas_up, on="kecamatan", how="left")
            df_peta["hasil_prediksi_kg"] = df_peta["hasil_prediksi_kg"].fillna(0)

            fokus_kec = str(df_up["kecamatan"].iloc[0])
            nilai_fokus = int(df_up["hasil_prediksi_kg"].sum())
            label_kpi = f"Total Prediksi ({len(df_up)} Baris Excel)"
            prod_awal_sum = float(df_baseline[df_baseline["kecamatan"].isin(df_up["kecamatan"])]["produksi_awal"].sum())
            delta_persen = ((nilai_fokus - prod_awal_sum) / prod_awal_sum * 100) if prod_awal_sum > 0 else 0.0

if not mode_excel:
    kode_kec = le.transform([kecamatan])[0]
    X_new = pd.DataFrame(
        [[jumlah_komoditas, pelaku_budidaya, luas_lahan, jumlah_benih, kode_kec]],
        columns=KOLOM_MODEL,
    )
    y_pred = float(jalankan_prediksi_array(X_new)[0])
    df_peta.loc[df_peta["kecamatan"] == kecamatan, "hasil_prediksi_kg"] = y_pred

    fokus_kec = kecamatan
    nilai_fokus = int(y_pred)
    label_kpi = f"Prediksi Kec. {fokus_kec}"
    prod_sebelumnya = float(df_baseline.loc[df_baseline["kecamatan"] == fokus_kec, "produksi_awal"].values[0])
    delta_persen = ((nilai_fokus - prod_sebelumnya) / prod_sebelumnya * 100) if prod_sebelumnya > 0 else 0.0

df_peta["pertumbuhan_pct"] = np.where(
    df_peta["produksi_awal"] > 0,
    ((df_peta["hasil_prediksi_kg"] - df_peta["produksi_awal"]) / df_peta["produksi_awal"]) * 100,
    0,
)


# ==================== KOLOM TENGAH (PETA GARUT) ====================
with col_tengah:
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Peta Prediksi Produksi Per Kecamatan (Kab. Garut)</div>',
            unsafe_allow_html=True,
        )
        df_peta["kecamatan_peta"] = df_peta["kecamatan"].astype(str).str.strip()

        fig_map = px.choropleth(
            df_peta,
            geojson=geojson_garut,
            locations="kecamatan_peta",
            featureidkey="properties.NAME_3",
            color="hasil_prediksi_kg",
            hover_name="kecamatan",
            hover_data={
                "kecamatan": False,
                "hasil_prediksi_kg": ":,.0f",
                "pertumbuhan_pct": ":+.1f",
            },
        
            labels={
                "hasil_prediksi_kg": "Prediksi (kg)",
                "pertumbuhan_pct": "Selisih Historis (%)",
            },
            color_continuous_scale=["#1D353C", "#2A6F6B", "#4DB6AC", "#A7F3D0"],
        )

        fig_map.update_geos(
            fitbounds="locations",
            visible=False,
            bgcolor="rgba(0,0,0,0)",
        )
        fig_map.update_traces(
            marker_line_width=0.8,
            marker_line_color="#243038",
        )
        fig_map.update_layout(
            margin={"r": 0, "t": 5, "l": 0, "b": 0},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", size=11),
            height=485,
            coloraxis_colorbar=dict(
                title=dict(text="Produksi (kg)", font=dict(size=10.5, color="#CBD5E1")),
                orientation="h",
                yanchor="bottom",
                y=0.01,
                xanchor="center",
                x=0.5,
                len=0.75,
                thickness=10,
                tickfont=dict(size=9.5, color="#CBD5E1"),
            ),
        )
        st.plotly_chart(fig_map, use_container_width=True, config={"displayModeBar": False})


# ==================== KOLOM KANAN (KPI & GRAFIK) ====================
with col_kanan:
    with st.container(border=True):
        st.markdown('<div class="section-title">Hasil Estimasi Produksi</div>', unsafe_allow_html=True)
        k1, k2 = st.columns([1.35, 1])
        with k1:
            tanda = "+" if delta_persen >= 0 else ""
            st.markdown(
                f'<div class="metric-box">'
                f'<div class="sub-label">{label_kpi}</div>'
                f'<div class="kpi-number">{nilai_fokus:,} kg</div>'
                f'<div class="kpi-delta">(&asymp; {nilai_fokus/1000:,.2f} Ton &bull; {tanda}{delta_persen:.1f}%)</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                '<div class="metric-box">'
                '<div class="sub-label">Akurasi Model (R²)</div>'
                '<div class="kpi-number">92.9%</div>'
                '<div class="kpi-delta">MAPE 0.30%</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            f'<div class="section-title">📈 Tren Produksi vs Luas Lahan ({fokus_kec})</div>',
            unsafe_allow_html=True,
        )
        kode_kec_aktif = le.transform([fokus_kec])[0]
        luas_aktif = max(float(luas_lahan), 1.0)
        luas_range = np.linspace(max(0.5, luas_aktif * 0.5), luas_aktif * 1.5, 10)

        df_sim_luas = pd.DataFrame(
            {
                "jumlah_komoditas": [jumlah_komoditas] * len(luas_range),
                "pelaku_budidaya": [pelaku_budidaya] * len(luas_range),
                "luas_lahan": luas_range,
                "jumlah_benih": [jumlah_benih] * len(luas_range),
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
                name="Simulasi",
                line=dict(color="#4DB6AC", width=2.5),
                marker=dict(size=6, color="#4DB6AC"),
                hovertemplate="Luas %{x:.1f} Ha: %{y:,.0f} kg<extra></extra>",
            )
        )
        fig_line.add_trace(
            go.Scatter(
                x=[luas_lahan],
                y=[nilai_fokus if not mode_excel else hasil_tren[len(hasil_tren) // 2]],
                mode="markers",
                name="Input Aktif",
                marker=dict(size=10, color="#FBBF24", line=dict(width=1.5, color="#152026")),
                hovertemplate="Input Saat Ini (%{x:.1f} Ha): %{y:,.0f} kg<extra></extra>",
            )
        )
        fig_line.update_layout(
            margin=dict(l=5, r=10, t=5, b=5),
            height=155,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1", size=10),
            xaxis=dict(title=dict(text="Luas Lahan (Ha)", font=dict(size=9.5)), gridcolor="#3E505B", zeroline=False),
            yaxis=dict(gridcolor="#3E505B", zeroline=False),
            showlegend=False,
        )
        st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": False})

    g_col1, g_col2 = st.columns(2, gap="small")
    with g_col1:
        with st.container(border=True):
            st.markdown('<div class="section-title" style="font-size:0.76rem;">Top 5 Kecamatan (kg)</div>', unsafe_allow_html=True)
            top5 = df_peta.nlargest(5, "hasil_prediksi_kg").sort_values("hasil_prediksi_kg", ascending=True)
            fig_bar = px.bar(
                top5,
                x="hasil_prediksi_kg",
                y="kecamatan",
                orientation="h",
                color_discrete_sequence=["#4DB6AC"],
            )
            fig_bar.update_layout(
                margin=dict(l=0, r=5, t=0, b=0),
                height=155,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#CBD5E1", size=9.5),
                xaxis=dict(visible=False),
                yaxis=dict(title="", tickfont=dict(size=9.5)),
            )
            fig_bar.update_traces(hovertemplate="%{y}: %{x:,.0f} kg<extra></extra>")
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with g_col2:
        with st.container(border=True):
            st.markdown('<div class="section-title" style="font-size:0.76rem;">Proporsi Variabel Input</div>', unsafe_allow_html=True)
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Komoditas", "Pelaku", "Luas (Ha)", "Benih (rb)"],
                        values=[
                            max(jumlah_komoditas, 1),
                            max(pelaku_budidaya, 1),
                            max(luas_lahan, 1),
                            max(jumlah_benih / 1000.0, 1),
                        ],
                        hole=0.58,
                        marker=dict(colors=["#4DB6AC", "#2A7B76", "#80CBC4", "#1F5E5B"]),
                        textinfo="label",
                        textfont=dict(size=9, color="#F1F5F9"),
                    )
                ]
            )
            fig_donut.update_layout(
                margin=dict(l=0, r=0, t=0, b=0),
                height=155,
                paper_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
            )
            st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

if mode_excel and df_hasil_excel is not None:
    with st.container(border=True):
        st.markdown('<div class="section-title">✅ Hasil Prediksi File Excel (.xlsx)</div>', unsafe_allow_html=True)
        st.dataframe(df_hasil_excel, use_container_width=True, height=180)
