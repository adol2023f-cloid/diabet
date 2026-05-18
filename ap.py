import streamlit as st
import pickle
import numpy as np

# Modeli yükləmək
model = pickle.load(open('model.pkl', 'rb'))

# Başlıq
st.title("Diabet Proqnoz Sistemi")

st.write("Məlumatları daxil edin:")

# İstifadəçidən məlumat almaq
pregnancies = st.number_input("Pregnancies", min_value=0)
glucose = st.number_input("Glucose", min_value=0)
bloodpressure = st.number_input("Blood Pressure", min_value=0)
skinthickness = st.number_input("Skin Thickness", min_value=0)
insulin = st.number_input("Insulin", min_value=0)
bmi = st.number_input("BMI", min_value=0.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0)
age = st.number_input("Age", min_value=1)

# Düymə
if st.button("Proqnoz et"):

    # Dəyərləri array formasına salmaq
    input_data = np.array([[
        pregnancies,
        glucose,
        bloodpressure,
        skinthickness,
        insulin,
        bmi,
        dpf,
        age
    ]])

    # Proqnoz
    prediction = model.predict(input_data)

    # Nəticə göstərmək
    if prediction[0] == 1:
        st.error("Şəkər xəstəliyi ehtimalı var")
    else:
        st.success("Şəkər xəstəliyi ehtimalı yoxdur")