import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Stroke Prediction App", layout="centered")

# Load model dan metadata
@st.cache_resource
def load_model():
    model = joblib.load("model_stroke.pkl")
    df_binned = pd.read_csv("dataset_binned.csv")
    return model, df_binned

model, df_binned = load_model()

st.title("🩺 Stroke Prediction App (Naive Bayes)")
st.markdown("Masukkan data berikut untuk memprediksi kemungkinan stroke.")

# Ambil nama-nama kolom kategorikal dari dataset
feature_cols = [c for c in df_binned.columns if c != "stroke"]
cat_options = {}
for col in feature_cols:
    cat_options[col] = sorted(df_binned[col].dropna().unique())

# Form input pengguna
with st.form("prediction_form"):
    input_data = {}
    for col, options in cat_options.items():
        val = st.selectbox(col, options)
        input_data[col] = val
    submit = st.form_submit_button("Prediksi Stroke")

if submit:
    # Siapkan DataFrame input tunggal
    user_df = pd.DataFrame([input_data])

    # Encoding kategori (harus sesuai urutan kategori dari dataset)
    X_enc = pd.DataFrame()
    for col in feature_cols:
        cat_dtype = pd.CategoricalDtype(categories=sorted(df_binned[col].dropna().unique()))
        user_df[col] = user_df[col].astype(cat_dtype)
        X_enc[col + "_code"] = user_df[col].cat.codes

    # Prediksi
    pred = model.predict(X_enc)[0]
    prob = model.predict_proba(X_enc)[0][pred]

    st.subheader("Hasil Prediksi")
    if pred == 1:
        st.error(f"⚠️ Hasil: BERISIKO STROKE (Probabilitas: {prob:.2f})")
    else:
        st.success(f"✅ Hasil: TIDAK BERISIKO STROKE (Probabilitas: {prob:.2f})")

st.caption("Model: Naive Bayes (CategoricalNB) | Dibuat dengan Streamlit")