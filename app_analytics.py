import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
import warnings

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
RANDOM_STATE = 42

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Neonatal Mortality Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Path Files ---
# Pastikan dataset ada di folder 'data' atau sesuaikan
DATA_PATH = "data/neonatal_mortality_dataset.csv" 
# Menggunakan nama file model yang Anda berikan
MODEL_PATH = "assets/neo_svm.joblib"
SCALER_PATH = "assets/standard_scaler_model.joblib"

# URUTAN FITUR HARUS SAMA DENGAN SAAT MODEL DILATIH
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

# --- Fungsi Load Aset (Model & Scaler) ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler
    except FileNotFoundError:
        st.error(f"Error: Model ({MODEL_PATH}) atau Scaler ({SCALER_PATH}) tidak ditemukan.")
        return None, None

# --- Fungsi Load Data & Preprocessing untuk Analisis (EDA) ---
@st.cache_data
def load_data_for_analysis():
    try:
        data = pd.read_csv(DATA_PATH)
        data['Delivery_Complications'] = data['Delivery_Complications'].fillna('None') 
        
        alive_count = data['Neonatal_Outcome'].value_counts().get('Alive', 0)
        died_count = data['Neonatal_Outcome'].value_counts().get('Died', 0)
        total = alive_count + died_count
        mortality_rate = (died_count / total) * 100 if total > 0 else 0
        return data, mortality_rate
    except FileNotFoundError:
        st.error(f"File dataset tidak ditemukan di: {DATA_PATH}.")
        return pd.DataFrame(), 0

# --- Fungsi Load Data & Preprocessing untuk Evaluasi Model ---
@st.cache_data
def load_data_for_evaluation(_scaler_obj): 
    try:
        df = pd.read_csv(DATA_PATH)
        df['Delivery_Complications'] = df['Delivery_Complications'].fillna('None') 
        
        # 1. Encoding
        X_raw = df.drop('Neonatal_Outcome', axis=1)
        y = df['Neonatal_Outcome'].map({'Alive': 0, 'Died': 1})
        
        # Lakukan OHE dengan drop_first=True
        X_encoded = pd.get_dummies(X_raw, columns=['Delivery_Complications', 'Place_of_Delivery'], drop_first=True)
        
        # Penyelarasan Kolom dengan FEATURE_ORDER
        # Ini memastikan kolom 'Home' atau 'Hospital' ada dan urutannya benar
        X_final = pd.DataFrame(index=X_encoded.index)
        for col in FEATURE_ORDER:
            if col in X_encoded.columns:
                X_final[col] = X_encoded[col]
            else:
                X_final[col] = 0
                
        X_final = X_final[FEATURE_ORDER]
        
        # 2. Split Data (test_size=0.2, random_state=42, stratify=y)
        X_train, X_test, y_train, y_test = train_test_split(
            X_final, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        # 3. Scaling (Scaling ulang X_test menggunakan scaler yang diload)
        X_test_scaled = _scaler_obj.transform(X_test) 

        return X_train, X_test_scaled, y_train, y_test
        
    except Exception as e:
        st.error(f"Error saat menyiapkan data evaluasi: {e}")
        return None, None, None, None

# =========================================================================
# === PLOT UTILITIES === 
# =========================================================================

def plot_roc_curve(model, X_test_scaled, y_test):
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(loc="lower right")
    return fig, roc_auc

def plot_learning_curve(model, X_train, y_train, scaler):
    # Kita perlu scale X_train juga untuk learning curve
    X_train_scaled = scaler.transform(X_train)
    
    train_sizes, train_scores, test_scores = learning_curve(
        model, 
        X_train_scaled, 
        y_train, 
        cv=5, 
        n_jobs=-1, 
        train_sizes=np.linspace(.1, 1.0, 5), 
        scoring='accuracy'
    )
    
    train_scores_mean = np.mean(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    ax.plot(train_sizes, test_scores_mean, 'o-', color="g", label="CV score")
    ax.set_title("Learning Curve")
    ax.set_xlabel("Training Examples")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="best")
    
    fitting_gap = (train_scores_mean[-1] - test_scores_mean[-1]) * 100
    return fig, fitting_gap

def plot_feature_importance(model, X_test_scaled, y_test, feature_names):
    r = permutation_importance(model, X_test_scaled, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance_Mean': r.importances_mean
    }).sort_values(by='Importance_Mean', ascending=False).head(10)
    
    # Bersihkan nama fitur agar lebih rapi di plot
    importance_df['Feature'] = importance_df['Feature'].str.replace('Delivery_Complications_', '').str.replace('Place_of_Delivery_', '').str.replace('_', ' ')
    
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    sns.barplot(x='Importance_Mean', y='Feature', data=importance_df, ax=ax, palette='viridis')
    ax.set_title('Feature Importance')
    ax.set_xlabel('Mean Decrease in Accuracy')
    ax.set_ylabel('')
    return fig, importance_df

# =========================================================================
# === START DASHBOARD CONTENT ===
# =========================================================================

# Muat Aset
svm_model, scaler = load_assets()
data_eda, mortality_rate = load_data_for_analysis()

if svm_model is None or scaler is None or data_eda.empty:
    st.stop()

st.title("👶 Neonatal Mortality: Analytics Dashboard")

# Tab Layout
tab_data, tab_model = st.tabs(["📊 Analisis Data", "📈 Evaluasi Model"])

# === TAB 1: ANALISIS DATA ===
with tab_data:
    st.header("1. Ringkasan Dataset")
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Sampel", f"{data_eda.shape[0]}")
    col2.metric("Jumlah Fitur", f"{data_eda.shape[1] - 1}")
    col3.metric("Mortality Rate", f"{mortality_rate:.2f}%")
    
    st.subheader("Distribusi Outcome")
    col_target, _ = st.columns([1, 2])
    with col_target:
        fig, ax = plt.subplots(figsize=(3.5, 3))
        sns.countplot(x='Neonatal_Outcome', data=data_eda, ax=ax, palette='coolwarm')
        st.pyplot(fig)

    st.header("2. Analisis Fitur")
    cols = st.columns(3)
    feats = ['Birth_Weight_kg', 'Gestational_Age_weeks', 'Maternal_Age_years']
    for i, f in enumerate(feats):
        with cols[i]:
            fig, ax = plt.subplots(figsize=(3.5, 3))
            sns.histplot(data=data_eda, x=f, hue='Neonatal_Outcome', kde=True, ax=ax, palette={'Alive':'green', 'Died':'red'})
            ax.set_title(f.replace('_', ' '))
            st.pyplot(fig)

# === TAB 2: EVALUASI MODEL ===
with tab_model:
    st.header("3. Performa Model SVM")
    
    # Load Data Evaluasi
    X_train, X_test_scaled, y_train, y_test = load_data_for_evaluation(scaler)
    
    if X_test_scaled is not None:
        # Prediksi
        y_pred = svm_model.predict(X_test_scaled)
        
        # Metrik
        acc = accuracy_score(y_test, y_pred)
        roc = roc_auc_score(y_test, svm_model.predict_proba(X_test_scaled)[:, 1])
        cm = confusion_matrix(y_test, y_pred)
        
        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Accuracy", f"{acc*100:.2f}%")
        col_m2.metric("AUC-ROC", f"{roc:.2f}")
        
        st.markdown("---")
        
        # Plot 1: CM & Report
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Confusion Matrix**")
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm, xticklabels=['Alive', 'Died'], yticklabels=['Alive', 'Died'])
            st.pyplot(fig_cm)
            
        with c2:
            st.markdown("**Classification Report**")
            report = classification_report(y_test, y_pred, output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose())

        st.markdown("---")
        
        # Plot 2: ROC & Learning Curve
        c3, c4 = st.columns(2)
        with c3:
            fig_roc, _ = plot_roc_curve(svm_model, X_test_scaled, y_test)
            st.pyplot(fig_roc)
            
        with c4:
            fig_lc, gap = plot_learning_curve(svm_model, X_train, y_train, scaler)
            st.pyplot(fig_lc)
            st.info(f"Fitting Gap: {gap:.2f}%")
            
        # Plot 3: Feature Importance
        st.markdown("---")
        st.subheader("Feature Importance")
        fig_fi, _ = plot_feature_importance(svm_model, X_test_scaled, y_test, FEATURE_ORDER)
        st.pyplot(fig_fi)