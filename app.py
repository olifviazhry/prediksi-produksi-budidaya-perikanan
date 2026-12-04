import json
import pickle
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
    page_title="Dashboard Prediksi Perikanan Budidaya - Kab. Garut",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        /* Menghilangkan ruang kosong berlebih agar muat 1 layar penuh */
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
            font-size: 0.86rem;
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
            font-size: 1.42rem;
            font-weight: 700;
            color: #4DB6AC;
            line-height: 1.2;
        }
        .kpi-delta {
            font-size: 0.75rem;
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
            margin-top: 0.25rem;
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
# 2. MEMUAT MODEL, ENCODER, SCALER, DATA, & PETA GEOJSON
# ---------------------------------------------------------
def load_pickle_file(filepath):
    try:
        return joblib.load(filepath)
    except Exception:
        with open(filepath, "rb") as f:
            return pickle.load(f)


@st.cache_resource
def load_artifacts():
    model = load_pickle_file("model_regresi_linear.pkl")
    le_kec = load_pickle_file("label_encoder_kecamatan.pkl")
    scaler_x = load_pickle_file("scaler_X.pkl")
    scaler_y = load_pickle_file("scaler_y.pkl")
    return model, le_kec, scaler_x, scaler_y


@st.cache_data
def load_data_and_map():
    df = pd.read_excel("data.xlsx")
    df.columns = df.columns.str.strip().str.lower()
    with open("garut_kecamatan.geojson", "r", encoding="utf-8") as f:
        geojson = json.load(f)
    return df, geojson


model, le_kec, scaler_x, scaler_y = load_artifacts()
df_hist, geojson_garut = load_data_and_map()

FITUR_X = [
    "tahun",
    "kecamatan",
    "jumlah_komoditas",
    "pelaku_budidaya",
    "jumlah_benih",
    "luas_lahan",
]


def jalankan_prediksi(df_input: pd.DataFrame) -> np.ndarray:
    data = df_input[FITUR_X].copy()
    data["kecamatan"] = le_kec.transform(data["kecamatan"].astype(str))

    # Menyesuaikan nama & urutan kolom otomatis agar sama persis dengan scaler_X.pkl
    if hasattr(scaler_x, "feature_names_in_"):
        kolom_sesuai = {}
        for col_asli in scaler_x.feature_names_in_:
            col_norm = str(col_asli).strip().lower().replace(" ", "_")
            if "kecamatan" in col_norm:
                kolom_sesuai[col_asli] = data["kecamatan"]
            elif col_norm in data.columns:
                kolom_sesuai[col_asli] = data[col_norm]
            else:
                st.error(f"Kolom '{col_asli}' pada scaler_X tidak ditemukan di data input.")
                st.stop()
        X_siap = pd.DataFrame(kolom_sesuai)
    else:
        X_siap = data.to_numpy()

    X_scaled = scaler_x.transform(X_siap)
    y_pred_scaled = model.predict(X_scaled)
    y_pred = scaler_y.inverse_transform(np.array(y_pred_scaled).reshape(-1, 1)).flatten()
    return np.maximum(y_pred, 0)


# ---------------------------------------------------------
# 3. HEADER DASHBOARD
# ---------------------------------------------------------
st.markdown(
    """
    <div class="dashboard-header">
        <div>
            <p class="header-title">DASHBOARD PREDIKSI PRODUKSI PERIKANAN BUDIDAYA</p>
            <p class="header-subtitle">Kabupaten Garut &bull; Model Regresi Linear Berganda (5-Fold Cross Validation)</p>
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

daftar_kecamatan = sorted(list(le_kec.classes_))
tahun_terakhir = int(df_hist["tahun"].max())

df_baseline = (
    df_hist.sort_values("tahun")
    .groupby("kecamatan", as_index=False)
    .last()[
        [
            "kecamatan",
            "jumlah_komoditas",
            "pelaku_budidaya",
            "jumlah_benih",
            "luas_lahan",
            "hasil_produksi",
        ]
    ]
)
df_baseline.rename(columns={"hasil_produksi": "produksi_awal"}, inplace=True)

# ==================== KOLOM KIRI ====================
with col_kiri:
    with st.container(border=True):
        st.markdown('<div class="section-title">Spesifikasi & Evaluasi Model</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="sub-label">Algoritma</div><div class="sub-value">Regresi Linear Berganda</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="sub-label">Dataset</div><div class="sub-value">{len(df_hist)} Data</div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="sub-label">Periode Data</div><div class="sub-value">{int(df_hist["tahun"].min())}–{tahun_terakhir}</div>', unsafe_allow_html=True)
            st.markdown('<div class="sub-label">Validasi Model</div><div class="sub-value">5-Fold Cross Validation</div>', unsafe_allow_html=True)

        st.markdown('<div class="sub-label" style="margin-top:0.15rem;">Metrik Evaluasi Model</div>', unsafe_allow_html=True)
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
        st.markdown('<div class="section-title">Prediksi dari File Excel (.xlsx)</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Unggah file Excel dengan kolom sesuai template",
            type=["xlsx"],
            label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown('<div class="section-title">Simulasi Prediksi Manual</div>', unsafe_allow_html=True)
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            kec_pilih = st.selectbox("Nama Kecamatan", daftar_kecamatan, index=0)
        with f_col2:
            tahun_pilih = st.number_input("Tahun Prediksi", min_value=2020, max_value=2035, value=tahun_terakhir + 1, step=1)

        row_default = df_baseline[df_baseline["kecamatan"] == kec_pilih]
        def_kom = int(row_default["jumlah_komoditas"].values[0]) if not row_default.empty else 5
        def_pel = int(row_default["pelaku_budidaya"].values[0]) if not row_default.empty else 100
        def_ben = float(row_default["jumlah_benih"].values[0]) if not row_default.empty else 10000.0
        def_luas = float(row_default["luas_lahan"].values[0]) if not row_default.empty else 50.0

        f_col3, f_col4 = st.columns(2)
        with f_col3:
            in_komoditas = st.number_input("Jumlah Komoditas", min_value=1, value=def_kom, step=1)
            in_benih = st.number_input("Jumlah Benih", min_value=0.0, value=def_ben, step=1000.0, format="%.0f")
        with f_col4:
            in_pelaku = st.number_input("Pelaku Budidaya", min_value=0, value=def_pel, step=10)
            in_luas_lahan = st.number_input("Luas Lahan", min_value=0.0, value=def_luas, step=1.0, format="%.2f")

        btn_prediksi = st.button("HITUNG & SIMULASI PREDIKSI", type="primary")

# ---------------------------------------------------------
# 5. PROSES KALKULASI PREDIKSI (EXCEL / SIMULASI MANUAL)
# ---------------------------------------------------------
df_peta = df_baseline.copy()
df_peta["tahun"] = tahun_pilih
df_peta["hasil_prediksi"] = jalankan_prediksi(df_peta)

if uploaded_file is not None:
    df_up = pd.read_excel(uploaded_file)
    df_up.columns = df_up.columns.str.strip().str.lower()
    if all(col in df_up.columns for col in FITUR_X):
        df_up["hasil_prediksi"] = jalankan_prediksi(df_up)
        ringkas_up = df_up.groupby("kecamatan", as_index=False)["hasil_prediksi"].mean()
        df_peta = df_peta.drop(columns=["hasil_prediksi"]).merge(ringkas_up, on="kecamatan", how="left")
        df_peta["hasil_prediksi"] = df_peta["hasil_prediksi"].fillna(0)
        fokus_kec = df_up["kecamatan"].iloc[0]
        nilai_fokus = float(df_up["hasil_prediksi"].sum())
        label_kpi = f"Total Estimasi ({len(df_up)} Baris Excel)"
        produksi_lalu = float(df_baseline[df_baseline["kecamatan"].isin(df_up["kecamatan"])]["produksi_awal"].sum())
        delta_persen = ((nilai_fokus - produksi_lalu) / produksi_lalu * 100) if produksi_lalu > 0 else 0.0
    else:
        st.error(f"Kolom Excel tidak sesuai. Pastikan memuat: {', '.join(FITUR_X)}")
        fokus_kec = kec_pilih
        nilai_fokus = float(df_peta.loc[df_peta["kecamatan"] == fokus_kec, "hasil_prediksi"].values[0])
        label_kpi = f"Estimasi Kec. {fokus_kec} ({tahun_pilih})"
        delta_persen = 0.0
else:
    df_manual = pd.DataFrame(
        [
            {
                "tahun": tahun_pilih,
                "kecamatan": kec_pilih,
                "jumlah_komoditas": in_komoditas,
                "pelaku_budidaya": in_pelaku,
                "jumlah_benih": in_benih,
                "luas_lahan": in_luas_lahan,
            }
        ]
    )
    hasil_manual = float(jalankan_prediksi(df_manual)[0])
    df_peta.loc[df_peta["kecamatan"] == kec_pilih, "hasil_prediksi"] = hasil_manual

    fokus_kec = kec_pilih
    nilai_fokus = hasil_manual
    label_kpi = f"Estimasi Kec. {fokus_kec} ({tahun_pilih})"
    prod_sebelumnya = float(df_baseline.loc[df_baseline["kecamatan"] == fokus_kec, "produksi_awal"].values[0])
    delta_persen = ((nilai_fokus - prod_sebelumnya) / prod_sebelumnya * 100) if prod_sebelumnya > 0 else 0.0

df_peta["pertumbuhan_pct"] = np.where(
    df_peta["produksi_awal"] > 0,
    ((df_peta["hasil_prediksi"] - df_peta["produksi_awal"]) / df_peta["produksi_awal"]) * 100,
    0,
)

# ==================== KOLOM TENGAH (PETA GARUT) ====================
with col_tengah:
    with st.container(border=True):
        st.markdown(
            f'<div class="section-title">Peta Prediksi Produksi Kabupaten Garut ({tahun_pilih})</div>',
            unsafe_allow_html=True,
        )

        fig_map = px.choropleth(
            df_peta,
            geojson=geojson_garut,
            locations="kecamatan",
            featureidkey="properties.NAME_3",
            color="hasil_prediksi",
            hover_name="kecamatan",
            hover_data={
                "kecamatan": False,
                "hasil_prediksi": ":,.2f",
                "pertumbuhan_pct": ":+.1f",
            },
            labels={
                "hasil_prediksi": "Prediksi (Ton)",
                "pertumbuhan_pct": "Perubahan (%)",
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
                title=dict(text="Ton", font=dict(size=11, color="#CBD5E1")),
                orientation="h",
                yanchor="bottom",
                y=0.01,
                xanchor="center",
                x=0.5,
                len=0.75,
                thickness=10,
                tickfont=dict(size=10, color="#CBD5E1"),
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
                f'<div class="kpi-number">{nilai_fokus:,.2f} TON</div>'
                f'<div class="kpi-delta">({tanda}{delta_persen:.1f}% dari tahun {tahun_terakhir})</div>'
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
            f'<div class="section-title">Tren Produksi Kec. {fokus_kec}</div>',
            unsafe_allow_html=True,
        )
        df_tren = df_hist[df_hist["kecamatan"] == fokus_kec].sort_values("tahun")[["tahun", "hasil_produksi"]].copy()
        df_tren["jenis"] = "Historis"

        df_titik_pred = pd.DataFrame(
            [{"tahun": tahun_pilih, "hasil_produksi": nilai_fokus, "jenis": "Prediksi"}]
        )
        df_gabung = pd.concat([df_tren, df_titik_pred], ignore_index=True)

        fig_line = go.Figure()
        fig_line.add_trace(
            go.Scatter(
                x=df_gabung["tahun"],
                y=df_gabung["hasil_produksi"],
                mode="lines+markers",
                line=dict(color="#4DB6AC", width=2.5),
                marker=dict(
                    size=[7 if j == "Historis" else 10 for j in df_gabung["jenis"]],
                    color=["#4DB6AC" if j == "Historis" else "#FBBF24" for j in df_gabung["jenis"]],
                ),
                hovertemplate="Tahun %{x}: %{y:,.2f} Ton<extra></extra>",
            )
        )
        fig_line.update_layout(
            margin=dict(l=5, r=10, t=5, b=5),
            height=155,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1", size=10),
            xaxis=dict(dtick=1, gridcolor="#3E505B", zeroline=False),
            yaxis=dict(gridcolor="#3E505B", zeroline=False),
            showlegend=False,
        )
        st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": False})

    g_col1, g_col2 = st.columns(2, gap="small")
    with g_col1:
        with st.container(border=True):
            st.markdown('<div class="section-title" style="font-size:0.76rem;">Top 5 Kecamatan</div>', unsafe_allow_html=True)
            top5 = df_peta.nlargest(5, "hasil_prediksi").sort_values("hasil_prediksi", ascending=True)
            fig_bar = px.bar(
                top5,
                x="hasil_prediksi",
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
            fig_bar.update_traces(hovertemplate="%{y}: %{x:,.1f} Ton<extra></extra>")
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with g_col2:
        with st.container(border=True):
            st.markdown('<div class="section-title" style="font-size:0.76rem;">Rasio Input Aktif</div>', unsafe_allow_html=True)
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Komoditas", "Pelaku", "Benih (rb)", "Luas Lahan"],
                        values=[in_komoditas, in_pelaku, max(in_benih / 1000.0, 1), max(in_luas_lahan, 1)],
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
