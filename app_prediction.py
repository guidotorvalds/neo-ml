import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings

# Menghapus import shap dan matplotlib.pyplot agar lebih ringan
warnings.filterwarnings('ignore')

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Neonatal Mortality Prediction System",
    layout="wide"
)

# --- Path Files ---
# Menggunakan nama file model yang Anda berikan
MODEL_PATH = "assets/neo_svm.joblib"
SCALER_PATH = "assets/standard_scaler_model.joblib"

# --- Definisi Fitur Kategorikal dan Urutan ---
COMPLICATION_OPTIONS = ['None', 'Sepsis', 'Asphyxia', 'Preeclampsia']
# PERBAIKAN: Menambahkan 'Home' ke dalam opsi
PLACE_OPTIONS = ['Hospital', 'Clinic', 'Home']

# URUTAN FITUR HARUS SAMA PERSIS DENGAN SAAT TRAINING (Hardcoded)
FEATURE_ORDER = [
    'Birth_Weight_kg', 
    'Gestational_Age_weeks', 
    'Maternal_Age_years', 
    'Antenatal_Visits', 
    'Breastfeeding_Initiation_hrs', 
    'Delivery_Complications_None', 
    'Delivery_Complications_Preeclampsia', 
    'Delivery_Complications_Sepsis', 
    'Place_of_Delivery_Home',       
    'Place_of_Delivery_Hospital'    
]

# --- Load Model dan Scaler (Caching) ---
@st.cache_resource
def load_assets():
    """Memuat model dan scaler yang telah disimpan."""
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        st.error(f"Error: Model ({MODEL_PATH}) atau Scaler ({SCALER_PATH}) tidak ditemukan.")
        return None, None

# Load assets
svm_model, scaler = load_assets()

# --- Fungsi Preprocessing Data Input ---
def preprocess_input(input_df):
    """
    Melakukan One-Hot Encoding (OHE) manual dan Scaling.
    """
    # 1. Ambil nilai input
    comp = input_df['Delivery_Complications'].iloc[0]
    place = input_df['Place_of_Delivery'].iloc[0]
    
    # 2. Inisialisasi Dictionary Fitur dengan nilai 0
    data = {feature: 0 for feature in FEATURE_ORDER}
    
    # 3. Isi Fitur Numerik
    data['Birth_Weight_kg'] = input_df['Birth_Weight_kg'].iloc[0]
    data['Gestational_Age_weeks'] = input_df['Gestational_Age_weeks'].iloc[0]
    data['Maternal_Age_years'] = input_df['Maternal_Age_years'].iloc[0]
    data['Antenatal_Visits'] = input_df['Antenatal_Visits'].iloc[0]
    data['Breastfeeding_Initiation_hrs'] = input_df['Breastfeeding_Initiation_hrs'].iloc[0]
    
    # 4. Logika OHE Manual (Komplikasi)
    # Asumsi: 'Asphyxia' adalah baseline (karena drop_first dan urutan alfabet)
    if comp == 'None':
        data['Delivery_Complications_None'] = 1
    elif comp == 'Preeclampsia':
        data['Delivery_Complications_Preeclampsia'] = 1
    elif comp == 'Sepsis':
        data['Delivery_Complications_Sepsis'] = 1
    # Jika Asphyxia, semua tetap 0
        
    # 5. Logika OHE Manual (Tempat Persalinan) - PERBAIKAN LOGIKA HOME
    # Asumsi: 'Clinic' adalah baseline (karena drop_first dan urutan alfabet: Clinic, Home, Hospital)
    if place == 'Home':
        data['Place_of_Delivery_Home'] = 1
        data['Place_of_Delivery_Hospital'] = 0
    elif place == 'Hospital':
        data['Place_of_Delivery_Home'] = 0
        data['Place_of_Delivery_Hospital'] = 1
    elif place == 'Clinic':
        # Baseline: Keduanya 0
        data['Place_of_Delivery_Home'] = 0
        data['Place_of_Delivery_Hospital'] = 0
    
    # 6. Konversi ke DataFrame
    processed_df = pd.DataFrame([data], columns=FEATURE_ORDER)
    
    # 7. Scaling
    scaled_data = scaler.transform(processed_df)
    
    return scaled_data

# =========================================================================
# === START DASHBOARD PREDIKSI ===
# =========================================================================

st.title("🩺 Sistem Prediksi Mortalitas Neonatal")
st.markdown("Masukkan data klinis bayi dan ibu untuk memprediksi luaran neonatal (Alive/Died).")

if svm_model is None or scaler is None:
    st.stop()

# --- Area Input Pengguna ---
st.subheader("Data Klinis Pasien")
with st.form("prediction_form"):
    
    # Row 1
    col_r1_1, col_r1_2, col_r1_3 = st.columns(3)
    birth_weight = col_r1_1.number_input("Berat Lahir (kg)", 0.5, 5.0, 2.5, 0.1)
    gestational_age = col_r1_2.number_input("Usia Kehamilan (minggu)", 20, 45, 35, 1)
    maternal_age = col_r1_3.number_input("Usia Ibu (tahun)", 15, 50, 28, 1)

    # Row 2
    col_r2_1, col_r2_2 = st.columns(2)
    antenatal_visits = col_r2_1.number_input("Kunjungan Antenatal", 0, 20, 4, 1)
    delivery_complications = col_r2_2.selectbox("Komplikasi Persalinan", COMPLICATION_OPTIONS)

    # Row 3
    col_r3_1, col_r3_2 = st.columns(2)
    # PERBAIKAN: Menggunakan PLACE_OPTIONS yang sudah ada 'Home'
    place_of_delivery = col_r3_1.selectbox("Tempat Persalinan", PLACE_OPTIONS) 
    breastfeeding_initiation = col_r3_2.number_input("Inisiasi Menyusui (jam)", 0, 48, 12, 1)
    
    submit_button = st.form_submit_button("Lakukan Prediksi")

# --- Area Output Prediksi ---
if submit_button:
    # 1. Kumpulkan Input
    input_data = pd.DataFrame({
        'Birth_Weight_kg': [birth_weight],
        'Gestational_Age_weeks': [gestational_age],
        'Maternal_Age_years': [maternal_age],
        'Antenatal_Visits': [antenatal_visits],
        'Delivery_Complications': [delivery_complications],
        'Place_of_Delivery': [place_of_delivery],
        'Breastfeeding_Initiation_hrs': [breastfeeding_initiation]
    })
    
    # 2. Preprocessing & Scaling
    try:
        scaled_input = preprocess_input(input_data)
    except Exception as e:
        st.error(f"Kesalahan Fatal dalam Preprocessing Data: {e}")
        st.stop()
        
    # 3. Prediksi
    prediction = svm_model.predict(scaled_input)[0]
    prediction_proba = svm_model.predict_proba(scaled_input)[0]
    
    st.markdown("---")
    st.subheader("🔬 Hasil Prediksi Model")
    
    col_out_1, col_out_2 = st.columns([1, 2])

    if prediction == 1:
        risk_proba = prediction_proba[1]
        col_out_1.error("PREDIKSI: DIED (Risiko Tinggi)")
        col_out_2.metric("Probabilitas Risiko Kematian", f"{risk_proba*100:.2f}%", delta=f"{prediction_proba[0]*100:.2f}% Probabilitas Alive", delta_color="inverse")
        st.warning("⚠️ Peringatan: Model mendeteksi parameter risiko tinggi. Segera konsultasikan dengan dokter.")
        
    else:
        risk_proba = prediction_proba[0]
        col_out_1.success("PREDIKSI: ALIVE (Risiko Rendah)")
        col_out_2.metric("Probabilitas Bertahan Hidup", f"{risk_proba*100:.2f}%", delta=f"{prediction_proba[1]*100:.2f}% Probabilitas Died")
        st.info("✅ Kondisi parameter pasien menunjukkan prognosis yang baik.")

    st.markdown("---")
    st.caption("Catatan: Prediksi ini bersifat probabilistik. Selalu konsultasikan dengan tenaga medis profesional.")