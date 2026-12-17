import joblib
import pandas as pd
import streamlit as st
st.set_page_config(page_title="Prediksi Penumpang Titanic", page_icon=":ship:")
st.title("Prediksi Keselamatan Penumpang Titanic")
st.caption("Model: Random Forest (scikit-learn)")
@st.cache_resource
def muat_model():
    return joblib.load("model_titanic.joblib")
model = muat_model()
with st.form("form_penumpang"):
    kol1, kol2 = st.columns(2)
    pclass = kol1.selectbox("Kelas tiket", [1, 2, 3], index=2)
    sex = kol2.radio("Jenis kelamin", ["male", "female"], horizontal=True)
    age = kol1.slider("Usia", 0, 80, 28)
    fare = kol2.number_input("Harga tiket (Fare)", 0.0, 520.0, 14.45)
    sibsp = kol1.number_input("Jumlah saudara/pasangan (SibSp)", 0, 8, 0)
    parch = kol2.number_input("Jumlah orang tua/anak (Parch)", 0, 6, 0)
    embarked = st.selectbox("Pelabuhan keberangkatan", ["S", "C", "Q"])
    kirim = st.form_submit_button("Prediksi")
if kirim:
    data = pd.DataFrame([{"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
                          "Parch": parch, "Fare": fare, "Embarked": embarked}])
    peluang = model.predict_proba(data)[0, 1]
    st.metric("Peluang selamat", f"{peluang:.1%}")
    if peluang >= 0.5:
        st.success("Model memprediksi penumpang SELAMAT.")
    else:
        st.error("Model memprediksi penumpang TIDAK SELAMAT.")
    st.info("Prediksi berasal dari pola data historis dan bukan kepastian.")
