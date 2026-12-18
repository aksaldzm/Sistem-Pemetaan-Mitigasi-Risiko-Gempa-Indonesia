import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from google import genai

st.set_page_config(page_title="Sistem AI Gempa Indonesia", layout="wide")

st.title("🌋 Sistem Pemetaan & Mitigasi Risiko Gempa Indonesia")
st.markdown("Integrasi **Machine Learning (K-Means)** + **Deep Learning (LSTM)** + **Generative AI (Gemini)**")

# Sidebar untuk API Key & Konfigurasi
with st.sidebar:
    st.header("⚙️ Pengaturan")
    optimal_k = st.slider("Jumlah Klaster (K-Means)", min_value=2, max_value=6, value=4)
    epochs = st.slider("Epochs Training LSTM", min_value=5, max_value=30, value=15)

@st.cache_data
def load_and_cluster(k):
    df = pd.read_csv('katalog_gempa.csv')
    cols = ['tgl', 'lat', 'lon', 'depth', 'mag', 'remark']
    df_clean = df[cols].dropna(subset=['tgl', 'lat', 'lon', 'depth', 'mag']).copy()
    df_clean['tgl'] = pd.to_datetime(df_clean['tgl'], errors='coerce')
    df_clean = df_clean.dropna(subset=['tgl'])
    df_clean = df_clean[df_clean['mag'] > 0]

    # ML: K-Means Clustering
    fitur = ['lat', 'lon', 'depth', 'mag']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[fitur])

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df_clean['Cluster'] = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, df_clean['Cluster'], sample_size=min(10000, len(df_clean)), random_state=42)
    return df_clean, sil_score

# Jalankan Load & K-Means
try:
    df_clean, sil_score = load_and_cluster(optimal_k)
except FileNotFoundError:
    st.error("File `katalog_gempa.csv` tidak ditemukan. Pastikan berada di folder yang sama dengan `app.py`.")
    st.stop()

# ==========================================
# BAGIAN 1: MACHINE LEARNING (K-MEANS)
# ==========================================
st.header("1. Machine Learning: Pemetaan Klaster Gempa (K-Means)")
col1, col2 = st.columns([2, 1])

with col1:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.scatterplot(data=df_clean, x='lon', y='lat', hue='Cluster', palette='viridis', s=12, alpha=0.6, ax=ax)
    ax.set_title(f'Persebaran Klaster Gempa Indonesia (K={optimal_k})')
    ax.set_xlabel('Longitude (Bujur)')
    ax.set_ylabel('Latitude (Lintang)')
    st.pyplot(fig)

with col2:
    st.metric("Silhouette Score", f"{sil_score:.4f}")
    st.write("**Profil Rata-rata Tiap Klaster:**")
    profil = df_clean.groupby('Cluster').agg(
    Jumlah_Gempa=('mag', 'count'),
    Rata_Kedalaman_km=('depth', 'mean'),
    Rata_Magnitudo_SR=('mag', 'mean')
    ).round(2).sort_values(by='Rata_Magnitudo_SR', ascending=False) # urut dari gempa terkuat
    st.dataframe(profil, use_container_width=True)
    

# ==========================================
# BAGIAN 2: DEEP LEARNING (LSTM)
# ==========================================
st.header("2. Deep Learning: Prediksi Magnitudo Maksimum (LSTM)")
target_cluster = st.selectbox("Pilih Klaster untuk Dianalisis & Diprediksi:", sorted(df_clean['Cluster'].unique()))

if st.button("Jalankan Prediksi LSTM & Analisis AI"):
    with st.spinner(f"Melatih model LSTM untuk Klaster {target_cluster}..."):
        df_c = df_clean[df_clean['Cluster'] == target_cluster].copy()
        df_ts = df_c.set_index('tgl').resample('ME')['mag'].max().ffill().dropna()

        if len(df_ts) < 12:
            st.warning("Data deret waktu pada klaster ini terlalu sedikit untuk LSTM.")
            st.stop()

        scaler_ts = MinMaxScaler()
        scaled_ts = scaler_ts.fit_transform(df_ts.values.reshape(-1, 1))

        seq_len = 6
        X_lstm, y_lstm = [], []
        for i in range(len(scaled_ts) - seq_len):
            X_lstm.append(scaled_ts[i:i+seq_len])
            y_lstm.append(scaled_ts[i+seq_len])
        X_lstm, y_lstm = np.array(X_lstm), np.array(y_lstm)

        split = int(len(X_lstm) * 0.8)
        X_tr, X_te = X_lstm[:split], X_lstm[split:]
        y_tr, y_te = y_lstm[:split], y_lstm[split:]

        model = Sequential([
            LSTM(32, activation='relu', input_shape=(seq_len, 1)),
            Dropout(0.2),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_tr, y_tr, epochs=epochs, batch_size=8, verbose=0)

        # Prediksi Test & Bulan Depan
        y_pred_inv = scaler_ts.inverse_transform(model.predict(X_te, verbose=0))
        y_te_inv = scaler_ts.inverse_transform(y_te)
        rmse = np.sqrt(np.mean((y_te_inv - y_pred_inv) ** 2))

        last_seq = scaled_ts[-seq_len:].reshape(1, seq_len, 1)
        next_mag = float(scaler_ts.inverse_transform(model.predict(last_seq, verbose=0))[0][0])

        # Ambil info tambahan dari klaster
        rata_depth = df_c['depth'].mean()
        rata_mag = df_c['mag'].mean()
        top_regions = df_c['remark'].dropna().value_counts().head(3).index.tolist()
        regions_str = ", ".join(top_regions) if top_regions else "Wilayah Indonesia"

        c1, c2, c3 = st.columns(3)
        c1.metric("Prediksi Mag. Maks. Bulan Depan", f"{next_mag:.2f} SR")
        c2.metric("RMSE Evaluasi LSTM", f"{rmse:.3f}")
        c3.metric("Wilayah Dominan", top_regions[0] if top_regions else "-")

        # Grafik Aktual vs Prediksi
        fig2, ax2 = plt.subplots(figsize=(10, 3.5))
        ax2.plot(y_te_inv, label='Aktual (Test Set)', marker='o', markersize=3)
        ax2.plot(y_pred_inv, label='Prediksi LSTM', linestyle='--', marker='x', markersize=3)
        ax2.set_title(f'Evaluasi Prediksi Magnitudo Maksimum Bulanan - Klaster {target_cluster}')
        ax2.set_ylabel('Magnitudo (SR)')
        ax2.legend()
        st.pyplot(fig2)

    # ==========================================
    # BAGIAN 3: GENERATIVE AI (GEMINI)
    # ==========================================
    st.header("3. Generative AI: Rekomendasi Mitigasi Risiko")

    with st.spinner("Menyusun rekomendasi mitigasi dengan Gemini..."):
         client = genai.Client(api_key= st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY"))
         prompt = f"""
Kamu adalah asisten pakar mitigasi bencana gempa bumi Indonesia.
Berikut hasil analisis terintegrasi dari sistem AI kami:
- Klaster Seismik (hasil K-Means): Klaster {target_cluster}
- Wilayah dominan pada klaster ini: {regions_str}
- Rata-rata kedalaman gempa historis: {rata_depth:.1f} km
- Rata-rata magnitudo historis: {rata_mag:.2f} SR
- Prediksi model LSTM untuk magnitudo maksimum bulan depan: {next_mag:.2f} SR (RMSE: {rmse:.3f})

Buatkan laporan singkat dan terstruktur:
1. Interpretasi Tingkat Risiko (apakah tergolong gempa dangkal/menengah/dalam dan apa potensi dampaknya).
2. Rekomendasi Kesiapsiagaan Praktis untuk masyarakat di wilayah {regions_str}.
Gunakan bahasa Indonesia yang jelas, tenang, dan mudah dipahami.
"""
         try:
            response = client.models.generate_content(
                model='gemini-3.5-flash-lite',
                contents=prompt,
            )
            st.success("Analisis AI Selesai!")
            st.markdown(response.text)
         except Exception as e:
            st.warning("Server Gemini sedang sibuk atau mengalami gangguan sementara. Silakan klik tombol lagi beberapa saat.")
