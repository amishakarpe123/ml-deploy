import streamlit as st
import pandas as pd
import numpy as np
import pickle
import requests
from streamlit_lottie import st_lottie

# --- PAGE CONFIG ---
st.set_page_config(page_title="Taxi Fare Predictor", page_icon="🚕", layout="centered")

# --- CUSTOM CSS FOR MODERN UI ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.5em;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF7676 100%);
        color: white;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 15px rgba(255, 75, 75, 0.3);
    }
    .prediction-card {
        padding: 30px;
        background-color: white;
        border-radius: 20px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        text-align: center;
        border: 1px solid #eee;
    }
    </style>
    """, unsafe_allow_html=True)

# --- ANIMATION LOADER ---
def load_lottieurl(url):
    r = requests.get(url)
    return r.json() if r.status_code == 200 else None

lottie_taxi = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_m6cu9jof.json")

# --- FIXED MODEL LOADER ---
@st.cache_resource
def load_model():
    # Updated to the verbatim filename from your source
    with open("model (6).pkl", "rb") as f:
        model = pickle.load(f)
    return model

try:
    model = load_model()
except FileNotFoundError:
    st.error("Error: 'model (6).pkl' not found. Please ensure the file is uploaded to your repository.")
    st.stop()

# --- HEADER ---
if lottie_taxi:
    st_lottie(lottie_taxi, height=200)
st.title("🚕 Smart Fare Estimator")
st.markdown("Predict your ride cost using our **Linear Regression** model.")

# --- INPUT SECTION ---
st.subheader("Trip Parameters")
with st.container():
    col1, col2 = st.columns(2)
    
    with col1:
        dist = st.number_input("Trip Distance (km)", min_value=0.1, value=5.0, help="Total distance of the journey")
        time_day = st.slider("Hour of Day", 0, 23, 12)
        day_week = st.selectbox("Day of Week", options=[0,1,2,3,4,5,6], 
                                format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x])
        passengers = st.number_input("Passengers", 1, 6, 1)
        traffic = st.select_slider("Traffic Density", options=[0, 1, 2], value=1)

    with col2:
        weather = st.selectbox("Weather Condition", options=[0, 1, 2], 
                               format_func=lambda x: ["Clear", "Rainy", "Snowy"][x])
        base_fare = st.number_input("Base Fare ($)", value=2.50)
        per_km = st.number_input("Rate per Km ($)", value=1.50)
        per_min = st.number_input("Rate per Minute ($)", value=0.30)
        duration = st.number_input("Trip Duration (Mins)", min_value=1, value=15)

if st.button("Calculate Ride Total"):
    input_data = np.array([[
        dist, time_day, day_week, passengers, traffic, 
        weather, base_fare, per_km, per_min, duration
    ]])
    
    # 1. Get the prediction array
    prediction_result = model.predict(input_data)
    
    # 2. Convert the 1-D array to a scalar 
    fare = prediction_result.item()
    
    # 3. Format with f-strings safely
    st.markdown(f"""
        <div class="prediction-card">
            <p style="color: #666; font-size: 1.2em;">Estimated Total Fare</p>
            <h1 style="color: #FF4B4B; font-size: 3em; margin: 10px 0;">${max(0, fare):,.2f}</h1>
            <p style="font-size: 0.9em; color: #999;">Final price may vary based on actual route.</p>
        </div>
    """, unsafe_allow_html=True)
    st.balloons()
    st.balloons()
