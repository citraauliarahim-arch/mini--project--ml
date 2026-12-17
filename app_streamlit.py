# Jalankan: streamlit run app_streamlit.py
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kelulusan Siswa", page_icon=":mortar_board:")
st.title("Prediksi Kelulusan Siswa")
st.caption("Mini Project Praktikum 12 Pembelajaran Mesin (scikit-learn)")

@st.cache_resource
def muat_model():
    return joblib.load(Path(__file__).parent / "model_siswa.joblib")

model = muat_model()
ya_tidak = {"Ya": "yes", "Tidak": "no"}
waktu = {1: "< 2 jam", 2: "2-5 jam", 3: "5-10 jam", 4: "> 10 jam"}

with st.form("form_siswa"):
    a, b = st.columns(2)
    g1 = a.slider("Nilai periode 1 (0-20)", 0, 20, 10)
    g2 = b.slider("Nilai periode 2 (0-20)", 0, 20, 10)
    studytime = a.selectbox("Waktu belajar per minggu", list(waktu), 1, format_func=waktu.get)
    failures = b.selectbox("Jumlah kegagalan kelas sebelumnya", [0, 1, 2, 3])
    absences = a.number_input("Jumlah ketidakhadiran", 0, 93, 4)
    schoolsup = b.radio("Dukungan belajar dari sekolah", list(ya_tidak), 1, horizontal=True)
    famsup = a.radio("Dukungan belajar dari keluarga", list(ya_tidak), horizontal=True)
    higher = b.radio("Ingin lanjut kuliah", list(ya_tidak), horizontal=True)
    internet = a.radio("Internet di rumah", list(ya_tidak), horizontal=True)
    kirim = st.form_submit_button("Prediksi")

if kirim:
    data = pd.DataFrame([{"G1": g1, "G2": g2, "studytime": studytime, "failures": failures,
                          "absences": absences, "schoolsup": ya_tidak[schoolsup],
                          "famsup": ya_tidak[famsup], "higher": ya_tidak[higher],
                          "internet": ya_tidak[internet]}])
    p = model.predict_proba(data)[0, 1]
    lulus = p >= 0.5
    st.metric("Peluang lulus", f"{p:.1%}")
    st.metric("Keyakinan prediksi", f"{max(p, 1 - p):.1%}")
    if lulus:
        st.success("Model memprediksi siswa LULUS.")
    else:
        st.error("Model memprediksi siswa TIDAK LULUS. Pertimbangkan pendampingan.")

st.info("Keterbatasan: data hanya 395 siswa dari dua sekolah di Portugal (mata pelajaran "
        "matematika). Hasil hanya alat bantu, bukan dasar keputusan tentang siswa.")
