# Retail Location Risk Screening - Kelompok 7

Aplikasi Streamlit untuk Week 13 (Evaluation and Deployment), Data Analysis IS388, UMN.

Model: Random Forest (terpilih dari validation Macro F1 pada Bagian E notebook).
Tugas: memprediksi kategori risiko kriminalitas relatif (Low / Medium / High) tahun berikutnya
dari 5 crime rate per 100.000 penduduk + populasi FBI.

## Isi repository
- app.py              : aplikasi Streamlit
- requirements.txt    : daftar library
- model.pkl           : model Random Forest final (dilatih pada 18.873 pasangan kota-tahun)
- model_meta.json     : fitur, ambang kelas, parameter, ringkasan metrik
- training_data.csv   : data latih; cadangan jika versi scikit-learn berbeda, model dilatih ulang otomatis

## Menjalankan lokal
    pip install -r requirements.txt
    streamlit run app.py

## Keterbatasan
Kategori risiko bersifat relatif terhadap data training, bukan standar resmi. Probabilitas model bukan
probabilitas kejahatan toko. Cakupan pelaporan FBI belum terverifikasi. Hanya untuk penyaringan awal.
