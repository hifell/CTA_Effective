# %%
# app.py
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="CTA Analysis Dashboard", layout="wide")

st.title("📊 CTA Effectiveness Dashboard")
st.markdown("Upload dataset kamu, lalu analisis CTA mana yang paling efektif!")

# %%
# ============================
# 1. Baca file Excel langsung
# ============================
# Pastikan file ini ada di folder yang sama dengan app.py
df = pd.read_excel("cta_profile_dummy.xlsx")

st.subheader("🔎 Data Preview")
st.dataframe(df.head())




# %%
# ============================
# 2. Pilih filter interaktif
# ============================
st.sidebar.header("Filter Data")
selected_cta = st.sidebar.multiselect(
    "Pilih CTA Type:",
    options=df["cta_type"].unique(),
    default=df["cta_type"].unique(),
    key="filter_cta"
)

min_imp, max_imp = st.sidebar.slider(
    "Range Impressions:",
    int(df["impressions"].min()), int(df["impressions"].max()),
    (int(df["impressions"].min()), int(df["impressions"].max())),
    key="filter_impressions"
)


filtered_df = df[
    (df["cta_type"].isin(selected_cta)) &
    (df["impressions"].between(min_imp, max_imp))
]

st.subheader("📌 Filtered Data")
st.dataframe(filtered_df)


# %%
# ============================
# 3. Visualisasi
# ============================
st.subheader("📊 Visualisasi CTA Performance")
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Rata-rata Conversion Rate per CTA**")
    fig, ax = plt.subplots()
    sns.barplot(x="cta_type", y="conversion_rate", data=filtered_df, ax=ax)
    st.pyplot(fig)

with col2:
    st.markdown("**Distribusi Impressions per CTA**")
    fig, ax = plt.subplots()
    sns.boxplot(x="cta_type", y="impressions", data=filtered_df, ax=ax)
    st.pyplot(fig)


# %% 
# ============================ 
# 4. Analisis ML (Opsional) 
# ============================ 
st.subheader("🤖 Machine Learning: Prediksi Registrasi")
if st.checkbox("Jalankan ML Prediction"):
    df_ml = filtered_df.copy()

    # encode CTA
    le = LabelEncoder()
    df_ml["cta_encoded"] = le.fit_transform(df_ml["cta_type"])

    X = df_ml[["impressions", "profile_visits", "likes", "shares", "comments", "saves", "cta_encoded"]]
    y = (df_ml["registrations"] > 0).astype(int)  

    # ✅ Cek distribusi target
    st.write("Distribusi kelas target (registrations > 0):")
    st.write(y.value_counts())

    # ✅ Cek jumlah kelas unik
    if len(y.unique()) < 2:
        st.error("❌ Data yang difilter hanya punya 1 kelas (semua registrasi atau semua tidak). Tambahkan variasi data/filter lain supaya model bisa belajar.")
    else:
        # ✅ Split dataset pakai stratify
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        # ✅ Train model
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        # ✅ Evaluasi
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.write(f"**Akurasi Model:** {acc:.2f}")
        st.text("Classification Report:")
        st.text(classification_report(y_test, y_pred))

        # ============================ 
        # Prediksi CTA baru (hanya jika model sukses dibuat) 
        # ============================ 
        st.markdown("### 🔮 Coba Prediksi CTA Baru")
        input_imp = st.number_input("Impressions", min_value=0, value=1000)
        input_visit = st.number_input("Profile Visits", min_value=0, value=100)
        input_like = st.number_input("Likes", min_value=0, value=50)
        input_share = st.number_input("Shares", min_value=0, value=10)
        input_comment = st.number_input("Comments", min_value=0, value=5)
        input_save = st.number_input("Saves", min_value=0, value=5)
        input_cta = st.selectbox("CTA Type", le.classes_)

        input_df = pd.DataFrame([[
            input_imp, input_visit, input_like, input_share, input_comment, input_save,
            le.transform([input_cta])[0]
        ]], columns=X.columns)

        pred = model.predict(input_df)[0]
        st.success(f"Hasil Prediksi: {'Akan Registrasi ✅' if pred==1 else 'Tidak Registrasi ❌'}")


# %%
# ============================
# Input Manual Data
# ============================
st.subheader("✍️ Input Data Manual")

with st.expander("Masukkan Data Secara Manual"):
    input_imp = st.number_input("Impressions", min_value=0, value=1000, step=10)
    input_visit = st.number_input("Profile Visits", min_value=0, value=100, step=5)
    input_like = st.number_input("Likes", min_value=0, value=50, step=5)
    input_share = st.number_input("Shares", min_value=0, value=10, step=1)
    input_comment = st.number_input("Comments", min_value=0, value=5, step=1)
    input_save = st.number_input("Saves", min_value=0, value=5, step=1)
    input_reg = st.number_input("Registrations", min_value=0, value=1, step=1)
    input_cta = st.selectbox("CTA Type", df["cta_type"].unique())

    if st.button("Tambahkan ke Data"):
        new_row = pd.DataFrame([{
            "impressions": input_imp,
            "profile_visits": input_visit,
            "likes": input_like,
            "shares": input_share,
            "comments": input_comment,
            "saves": input_save,
            "registrations": input_reg,
            "cta_type": input_cta,
            "conversion_rate": (input_reg / input_imp) if input_imp > 0 else 0
        }])
        
        # gabungkan dengan data lama
        df = pd.concat([df, new_row], ignore_index=True)
        st.success("✅ Data berhasil ditambahkan!")
        st.dataframe(df.tail(5))



# %%
# CTA terbaik berdasarkan rata-rata conversion_rate
best_cta = (
    filtered_df.groupby("cta_type")["conversion_rate"]
    .mean()
    .sort_values(ascending=False)
    .head(1)
)
st.info(f"✨ CTA Paling Efektif: **{best_cta.index[0]}** "
        f"dengan rata-rata Conversion Rate {best_cta.values[0]:.2f}")




