import streamlit as st
import pandas as pd
import numpy as np
import pickle
from streamlit_lottie import st_lottie
import requests

# --- PAGE CONFIG ---
st.set_page_config(page_title="Taxi Fare Predictor", page_icon="🚕", layout="centered")

# --- CUSTOM CSS FOR ATTRACTIVE UI ---
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        transform: scale(1.02);
    }
    .prediction-box {
        padding: 20px;
        background-color: white;
        border-radius: 15px;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD ASSETS ---
def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_taxi = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_m6cu9jof.json")

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# --- HEADER ---
st_lottie(lottie_taxi, height=200, key="taxi_anim")
st.title("🚕 Ride Fare Predictor")
st.write("Enter the trip details below to estimate the total fare.")

# --- INPUT SECTION ---
st.subheader("Trip Details")
col1, col2 = st.columns(2)

with col1:
    dist = st.number_input("Trip Distance (km)", min_value=0.1, value=5.0)
    time_day = st.slider("Time of Day (Hour 0-23)", 0, 23, 12)
    day_week = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 0)
    passengers = st.number_input("Passenger Count", min_value=1, max_value=6, value=1)
    traffic = st.selectbox("Traffic Conditions (0: Low, 1: Med, 2: High)", [0, 1, 2])

with col2:
    weather = st.selectbox("Weather (0: Clear, 1: Rain, 2: Snow)", [0, 1, 2])
    base_fare = st.number_input("Base Fare ($)", value=2.5)
    per_km = st.number_input("Per Km Rate ($)", value=1.5)
    per_min = st.number_input("Per Minute Rate ($)", value=0.3)
    duration = st.number_input("Trip Duration (Minutes)", min_value=1, value=15)

# --- PREDICTION LOGIC ---
if st.button("Calculate Estimated Fare"):
    # Create feature array based on your model's feature_names_in_
    features = np.array([[
        dist, time_day, day_week, passengers, traffic, 
        weather, base_fare, per_km, per_min, duration
    ]])
    
    prediction = model.predict(features)[0]
    
    st.markdown("---")
    st.markdown(f"""
        <div class="prediction-box">
            <h3>Estimated Fare</h3>
            <h1 style="color: #FF4B4B;">${prediction:,.2f}</h1>
        </div>
    """, unsafe_allow_html=True)
    st.balloons()

st.info("Note: This prediction is based on a Linear Regression model.")
