import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from preprocessing import preprocess

st.set_page_config(
    page_title="ADStbi - Deteksi Sarkasme",
    page_icon="💬",
    layout="wide"
)

# tema warna biru muda ala VSCode (dengan kontras teks gelap agar selalu terbaca)
st.markdown("""
<style>
    .stApp {
        background-color: #F4F9FF;
        color: #1E293B;
    }
    .stApp p, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp div {
        color: #1E293B;
    }
    [data-testid="stSidebar"] {
        background-color: #E6F2FF;
        border-right: 2px solid #B8DAFF;
    }
    [data-testid="stSidebar"] * {
        color: #1E293B !important;
    }
    [data-testid="stSidebar"] code {
        background-color: #D0E7FF !important;
        color: #005A9E !important;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
    [data-testid="stHeader"] {
        background-color: #F4F9FF;
    }
    textarea, .stTextArea textarea {
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        border: 1.5px solid #90CAF9 !important;
        border-radius: 8px !important;
    }
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
        color: #1E293B !important;
    }
    button[data-baseweb="tab"] p {
        color: #1E293B !important;
        font-weight: 600;
    }
    .header-box {
        background: linear-gradient(90deg, #007ACC, #3794FF);
        padding: 20px 25px;
        border-radius: 10px;
        color: white;
        margin-bottom: 20px;
    }
    .header-box h1 {
        color: #FFFFFF !important;
        margin: 0;
        font-size: 28px;
    }
    .header-box p {
        color: #E6F2FF !important;
        margin: 5px 0 0 0;
        font-size: 15px;
    }
    .stButton > button {
        background-color: #007ACC !important;
        color: #FFFFFF !important;
        border: none;
        border-radius: 6px;
        padding: 8px 20px;
        font-weight: 600;
    }
    .stButton > button p {
        color: #FFFFFF !important;
    }
    .stButton > button:hover {
        background-color: #005FA3 !important;
    }
    .hasil-sarkas {
        background-color: #FFEAEA;
        border-left: 5px solid #D93025;
        padding: 15px;
        border-radius: 6px;
    }
    .hasil-sarkas h3, .hasil-sarkas p, .hasil-sarkas b {
        color: #7A1C15 !important;
    }
    .hasil-aman {
        background-color: #E6F4EA;
        border-left: 5px solid #1E8E3E;
        padding: 15px;
        border-radius: 6px;
    }
    .hasil-aman h3, .hasil-aman p, .hasil-aman b {
        color: #135325 !important;
    }
</style>
""", unsafe_allow_html=True)

# load model dan vectorizer
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'model', 'model.pkl')
tfidf_path = os.path.join(base_dir, 'model', 'tfidf.pkl')
info_path = os.path.join(base_dir, 'model', 'info.pkl')

@st.cache_resource
def load_aset():
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    info = joblib.load(info_path) if os.path.exists(info_path) else {}
    return model, tfidf, info

# sidebar identitas kelompok dan info model
with st.sidebar:
    st.markdown("### 👥 Anggota Kelompok")
    st.markdown("""
    **1. Yogi Ario Pratama**  
    NPM: `2313020004`  

    **2. .....................**  
    NPM: `..........`  

    **3. .....................**  
    NPM: `..........`  
    """)
    st.divider()
    st.markdown("### ℹ️ Info Model")
    if os.path.exists(model_path):
        model, tfidf, info = load_aset()
        st.write(f"**Algoritma:** {info.get('nama_model', '-')}")
        st.write(f"**Akurasi Evaluasi:** {info.get('akurasi_terbaik', 0)*100:.2f}%")
        st.write(f"**Data Latih:** {info.get('jumlah_train', '-')} baris")
        st.write(f"**Data Uji:** {info.get('jumlah_eval', '-')} baris")
    else:
        st.warning("Model belum dilatih. Jalankan `model.py` terlebih dahulu.")

# header utama
st.markdown("""
<div class="header-box">
    <h1>ADStbi</h1>
    <p>Aplikasi Deteksi Sarkasme Teks Bahasa Indonesia</p>
</div>
""", unsafe_allow_html=True)

if not os.path.exists(model_path):
    st.error("File model belum ditemukan. Silakan jalankan `python model.py` terlebih dahulu.")
    st.stop()

tab1, tab2 = st.tabs(["✍️ Deteksi Teks Satuan", "📂 Deteksi File CSV"])

# tab 1: input manual
with tab1:
    teks_input = st.text_area(
        "Masukkan kalimat atau komentar Bahasa Indonesia:",
        height=120,
        placeholder="Contoh: Wah pinter banget ya, jam segini baru datang padahal rapatnya udah selesai."
    )

    if st.button("Deteksi Sarkasme", key="btn_satuan"):
        if teks_input.strip() == "":
            st.warning("Teks tidak boleh kosong.")
        else:
            teks_bersih = preprocess(teks_input)
            vektor = tfidf.transform([teks_bersih])
            prediksi = model.predict(vektor)[0]
            proba = model.predict_proba(vektor)[0]
            keyakinan = proba[prediksi] * 100

            col1, col2 = st.columns([2, 1])
            with col1:
                if prediksi == 1:
                    st.markdown(f"""
                    <div class="hasil-sarkas">
                        <h3>⚠️ Terdeteksi: SARKASME</h3>
                        <p>Tingkat keyakinan model: <b>{keyakinan:.2f}%</b></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="hasil-aman">
                        <h3>✅ Terdeteksi: NON-SARKASME</h3>
                        <p>Tingkat keyakinan model: <b>{keyakinan:.2f}%</b></p>
                    </div>
                    """, unsafe_allow_html=True)

            with col2:
                st.metric("Probabilitas Sarkasme", f"{proba[1]*100:.1f}%")
                st.metric("Probabilitas Non-Sarkasme", f"{proba[0]*100:.1f}%")

            with st.expander("Lihat hasil preprocessing"):
                st.write("**Teks asli:**", teks_input)
                st.write("**Setelah preprocessing:**", teks_bersih if teks_bersih else "(kosong setelah dibersihkan)")

# tab 2: upload csv
with tab2:
    st.write("Upload file CSV yang memiliki kolom **`text`** untuk deteksi massal.")
    uploaded_file = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if 'text' not in df.columns:
            st.error("File CSV harus memiliki kolom bernama 'text'.")
        else:
            st.write(f"Jumlah data terbaca: **{len(df)}** baris")
            if st.button("Proses Semua Data", key="btn_csv"):
                with st.spinner("Sedang memproses..."):
                    teks_clean = df['text'].fillna('').apply(preprocess)
                    vektor_csv = tfidf.transform(teks_clean)
                    hasil_pred = model.predict(vektor_csv)
                    hasil_prob = model.predict_proba(vektor_csv)

                    df['hasil_preprocessing'] = teks_clean
                    df['prediksi'] = ['Sarkasme' if p == 1 else 'Non-Sarkasme' for p in hasil_pred]
                    df['confidence (%)'] = [round(hasil_prob[i][p] * 100, 2) for i, p in enumerate(hasil_pred)]

                st.success("Selesai memproses!")

                # ringkasan & grafik
                jumlah_sarkas = (hasil_pred == 1).sum()
                jumlah_non = (hasil_pred == 0).sum()

                c1, c2, c3 = st.columns(3)
                c1.metric("Total Data", len(df))
                c2.metric("Sarkasme", int(jumlah_sarkas))
                c3.metric("Non-Sarkasme", int(jumlah_non))

                col_grafik, col_tabel = st.columns([1, 2])
                with col_grafik:
                    fig, ax = plt.subplots(figsize=(4, 4))
                    ax.pie(
                        [jumlah_non, jumlah_sarkas],
                        labels=['Non-Sarkasme', 'Sarkasme'],
                        autopct='%1.1f%%',
                        colors=['#3794FF', '#E74C3C'],
                        startangle=90
                    )
                    ax.set_title("Distribusi Deteksi")
                    st.pyplot(fig)

                with col_tabel:
                    st.dataframe(df[['text', 'prediksi', 'confidence (%)']], use_container_width=True)
