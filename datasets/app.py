import streamlit as st
import pickle
from streamlit_option_menu import option_menu
import numpy as np

st.set_page_config(page_title="Disease Prediction", page_icon=" ")

# Hide Streamlit default style
theme_hide = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
"""
st.markdown(theme_hide, unsafe_allow_html=True)

# Background image
background_image_url = "https://www.textcodesoftware.com/wp-content/uploads/2021/09/healthcare-solution.jpg"

page_bg_img = f"""
<style>
[data-testid="stAppViewContainer"] {{
background-image: url({background_image_url});
background-size: cover;
background-position: center;
background-repeat: no-repeat;
background-attachment: fixed;
}}
[data-testid="stAppViewContainer"]::before {{
content: "";
position: absolute;
top: 0;
left: 0;
width: 100%;
height: 100%;
background-color: rgba(0, 0, 0, 0.7);
}}
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)

# Load models
models = {
    'Parkinsons': pickle.load(open('Model/parkinsons_model.sav', 'rb')),
    'Heart Disease': pickle.load(open('Model/Heart_disease_model.sav', 'rb')),
    'Lung Cancer': pickle.load(open('Model/LungCancer_model.sav', 'rb'))
}

# Disease selection
selected = st.selectbox(
    'Select a Disease to Predict',
    ['Parkinsons Prediction', 'Heart Disease Prediction', 'Lung Cancer Prediction']
)

def display_input(label, tooltip, key, type="text"):
    if type == "text":
        return st.text_input(label, key=key, help=tooltip)
    elif type == "number":
        return st.number_input(label, key=key, help=tooltip, step=1)

# Parkinson's Prediction
if selected == "Parkinsons Prediction":
    st.title("Parkinson's Disease Prediction")
    st.write("Enter the following details:")
    
    inputs = [
        display_input("MDVP:Fo(Hz)", "Fundamental frequency", "fo", "number"),
        display_input("MDVP:Fhi(Hz)", "Highest fundamental frequency", "fhi", "number"),
        display_input("MDVP:Flo(Hz)", "Lowest fundamental frequency", "flo", "number"),
        display_input("MDVP:Jitter(%)", "Jitter percentage", "jitter", "number")
    ]
    
    if st.button("Predict Parkinson's"):
        result = models['Parkinsons'].predict([np.array(inputs)])
        st.success("Positive for Parkinson's" if result[0] == 1 else "Negative for Parkinson's")

# Heart Disease Prediction
elif selected == "Heart Disease Prediction":
    st.title("Heart Disease Prediction")
    st.write("Enter the following details:")
    
    inputs = [
        display_input('Age', 'Enter age of the person', 'age', 'number'),
        display_input('Sex (1 = male; 0 = female)', 'Enter sex of the person', 'sex', 'number'),
        display_input('Chest Pain types (0-3)', 'Enter chest pain type', 'cp', 'number'),
        display_input('Resting Blood Pressure', 'Enter resting blood pressure', 'trestbps', 'number'),
        display_input('Serum Cholesterol (mg/dl)', 'Enter serum cholesterol', 'chol', 'number'),
        display_input('Fasting Blood Sugar > 120 mg/dl (1 = true; 0 = false)', 'Enter fasting blood sugar', 'fbs', 'number')
    ]
    
    if st.button("Predict Heart Disease"):
        result = models['Heart Disease'].predict([np.array(inputs)])
        st.success("Positive for Heart Disease" if result[0] == 1 else "Negative for Heart Disease")

# Lung Cancer Prediction
elif selected == "Lung Cancer Prediction":
    st.title("Lung Cancer Prediction")
    st.write("Enter the following details:")
    
    inputs = [
        display_input("Age", "Enter age of the person", "lc_age", "number"),
        display_input("Smoking (1 = Yes, 0 = No)", "Smoking history", "smoke", "number"),
        display_input("Yellow Fingers (1 = Yes, 0 = No)", "Yellowing of fingers", "yellow_fingers", "number"),
        display_input("Coughing (1 = Yes, 0 = No)", "Chronic cough", "cough", "number")
    ]
    
    if st.button("Predict Lung Cancer"):
        result = models['Lung Cancer'].predict([np.array(inputs)])
        st.success("Positive for Lung Cancer" if result[0] == 1 else "Negative for Lung Cancer")
