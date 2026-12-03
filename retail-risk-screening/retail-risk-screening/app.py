"""
Retail Location Risk Screening - Kelompok 7 (Week 13: Evaluation and Deployment)

Aplikasi ini memprediksi kategori risiko kriminalitas relatif (Low / Medium / High)
untuk TAHUN BERIKUTNYA pada suatu kota, memakai model Random Forest hasil
notebook Kelompok 7 (fitur: 5 crime rate per 100.000 penduduk + populasi FBI).

File yang harus berada satu folder dengan app.py:
    model.pkl          -> model Random Forest (dibuat oleh notebook)
    model_meta.json    -> daftar fitur, ambang kelas, parameter, ringkasan metrik
    training_data.csv  -> data latih (cadangan: model dilatih ulang jika versi library berbeda)
    requirements.txt   -> daftar library
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
LABELS = ["Low", "Medium", "High"]

# nama kolom model -> (label tampilan, penjelasan singkat, nilai awal contoh)
RATE_FIELDS = {
    "Larceny_Theft_Rate": ("Larceny-Theft", "Pencurian barang/aset (termasuk shoplifting)", 700.0),
    "Burglary_Rate": ("Burglary", "Penerobosan bangunan", 110.0),
    "Robbery_Rate": ("Robbery", "Perampokan", 8.0),
    "Aggravated_Assault_Rate": ("Aggravated Assault", "Penyerangan berat", 120.0),
    "Motor_Vehicle_Theft_Rate": ("Motor Vehicle Theft", "Pencurian kendaraan bermotor", 70.0),
}
ACTIONS = {
    "High": "Detailed security review sebelum keputusan ekspansi.",
    "Medium": "Standard security review + monitoring.",
    "Low": "Pertahankan dalam screening; tetap verifikasi kondisi lokal.",
}
DEFAULT_POPULATION = 8000


# ---------------------------------------------------------------- logika murni
def to_rates(counts: dict, population: float) -> dict:
    """Ubah jumlah kasus menjadi rate per 100.000 penduduk."""
    return {name: counts[name] / population * 100_000 for name in counts}


def risk_class(value: float, q1: float, q2: float) -> str:
    """Kategori risiko relatif dengan ambang tercile dari data training."""
    if value <= q1:
        return "Low"
    if value <= q2:
        return "Medium"
    return "High"


def predict(model, meta: dict, values: dict):
    """Kembalikan (kelas prediksi, probabilitas per kelas urut Low/Medium/High)."""
    X = pd.DataFrame([values])[meta["features"]].astype(float)
    pred = str(model.predict(X)[0])
    proba = dict(zip(model.classes_, model.predict_proba(X)[0]))
    probs = {c: float(proba.get(c, 0.0)) for c in LABELS}
    return pred, probs


def out_of_range(values: dict, meta: dict) -> list:
    """Daftar fitur yang nilainya di luar rentang data training (prediksi kurang andal)."""
    notes = []
    for feat, (lo, hi) in meta.get("train_range", {}).items():
        v = values.get(feat)
        if v is not None and (v < lo or v > hi):
            notes.append(f"{feat} = {v:,.2f} (rentang training {lo:,.2f} - {hi:,.2f})")
    return notes


# ------------------------------------------------------------------ antarmuka
def retrain_model(meta: dict):
    """Latih ulang Random Forest dengan parameter yang sama dari training_data.csv."""
    from sklearn.ensemble import RandomForestClassifier

    data = pd.read_csv(BASE_DIR / "training_data.csv")
    model = RandomForestClassifier(**meta["rf_params"])
    model.fit(data[meta["features"]].astype(float), data["Next_Year_Risk_Class"].astype(str))
    return model


@st.cache_resource
def load_assets():
    meta = json.loads((BASE_DIR / "model_meta.json").read_text(encoding="utf-8"))
    model, source = None, "model.pkl"
    try:  # pakai model.pkl hanya jika versi scikit-learn sama dengan saat training
        import sklearn

        if sklearn.__version__ == meta.get("sklearn_version"):
            model = joblib.load(BASE_DIR / "model.pkl")
    except Exception:
        model = None
    if model is None:  # versi berbeda / file bermasalah -> latih ulang (hasil setara)
        model, source = retrain_model(meta), "training_data.csv (dilatih ulang)"
    meta["model_source"] = source
    return model, meta


def main():
    st.set_page_config(page_title="Retail Location Risk Screening", page_icon="📊", layout="centered")
    st.title("📊 Retail Location Risk Screening")
    st.caption(
        "Kelompok 7 - Data Analysis (IS388) | Prediksi kategori risiko kriminalitas "
        "relatif tahun berikutnya untuk penyaringan awal lokasi ritel di AS."
    )

    try:
        model, meta = load_assets()
    except Exception as exc:  # file belum diunggah / versi library berbeda
        st.error(
            "Model tidak dapat dimuat. Pastikan model.pkl, model_meta.json, dan training_data.csv "
            f"ada di folder yang sama dengan app.py.\n\nDetail: {exc}"
        )
        st.stop()

    q1, q2 = meta["class_q1"], meta["class_q2"]
    m = meta.get("metrics", {})

    with st.sidebar:
        st.header("Tentang model")
        st.write(f"**Algoritma:** {meta.get('model_name', 'Random Forest')}")
        st.caption(f"Sumber model: {meta.get('model_source', 'model.pkl')}")
        st.write("**Target:** kategori risiko tahun t+1 (Low / Medium / High)")
        if m:
            st.write(f"**Macro F1 validation:** {m['val_macro_f1']:.2%}")
            st.write(f"**Macro F1 test (2025):** {m['test_macro_f1']:.2%}")
            st.write(f"**Accuracy test:** {m['test_accuracy']:.2%}")
            st.write(f"**Recall kelas High (test):** {m['test_high_recall']:.2%}")
        st.markdown("**Ambang kelas** (rate gabungan 5 indikator per 100.000):")
        st.markdown(
            f"- Low: ≤ {q1:,.2f}\n- Medium: > {q1:,.2f} s.d. ≤ {q2:,.2f}\n- High: > {q2:,.2f}"
        )

    mode = st.radio(
        "Cara input data",
        ["Rate per 100.000 penduduk", "Jumlah kasus + populasi"],
        horizontal=True,
    )

    values = {}
    if mode == "Rate per 100.000 penduduk":
        st.subheader("Data tahun berjalan (t)")
        for feat, (title, desc, default) in RATE_FIELDS.items():
            values[feat] = st.number_input(
                f"{title} rate", min_value=0.0, value=default, step=1.0, format="%.2f", help=desc
            )
        values["FBI_Population"] = float(
            st.number_input("Populasi yurisdiksi (FBI)", min_value=1, value=DEFAULT_POPULATION, step=100)
        )
    else:
        st.subheader("Data tahun berjalan (t)")
        population = float(
            st.number_input("Populasi yurisdiksi (FBI)", min_value=1, value=DEFAULT_POPULATION, step=100)
        )
        counts = {}
        for feat, (title, desc, default) in RATE_FIELDS.items():
            counts[feat] = float(
                st.number_input(
                    f"Jumlah kasus {title}",
                    min_value=0,
                    value=int(round(default * DEFAULT_POPULATION / 100_000)),
                    step=1,
                    help=desc,
                )
            )
        values = to_rates(counts, population)
        values["FBI_Population"] = population
        st.caption("Rate dihitung otomatis: jumlah kasus / populasi × 100.000.")

    current_rate = sum(values[f] for f in RATE_FIELDS)

    if st.button("Prediksi risiko tahun berikutnya", type="primary"):
        pred, probs = predict(model, meta, values)
        current = risk_class(current_rate, q1, q2)

        st.subheader("Hasil")
        c1, c2, c3 = st.columns(3)
        c1.metric("Rate gabungan saat ini", f"{current_rate:,.1f}")
        c2.metric("Kategori saat ini", current)
        c3.metric("Prediksi tahun berikutnya", pred)

        st.write("**Probabilitas model per kategori**")
        st.bar_chart(pd.Series(probs, name="Probabilitas").reindex(LABELS))
        st.info(f"**Saran tindak lanjut ({pred}):** {ACTIONS[pred]}")

        for note in out_of_range(values, meta):
            st.warning(f"Di luar rentang data training: {note}")

    with st.expander("Keterbatasan penting"):
        st.markdown(
            "- Kategori Low/Medium/High bersifat **relatif** terhadap distribusi data training, "
            "bukan standar risiko resmi.\n"
            "- Probabilitas adalah keluaran model, **bukan** probabilitas kejahatan di toko tertentu.\n"
            "- Data FBI: cakupan pelaporan dan batas geografis belum terverifikasi resmi.\n"
            "- Hanya 4 periode tahunan (2022-2025); model belum diuji pada data aktual 2026.\n"
            "- Alat ini untuk **penyaringan awal**, bukan pengganti analisis kelayakan lokasi."
        )


if __name__ == "__main__":
    main()
