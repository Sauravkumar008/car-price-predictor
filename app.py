import streamlit as st
import pandas as pd
import joblib
import pickle
import time
from datetime import datetime

# 1. Page Configuration
st.set_page_config(
    layout="wide", 
    page_title="AI Car Valuator",
    page_icon="🚗"
) 

# --- STICKY NAVBAR, THEME, & FIXED FOOTER CSS ---
st.markdown("""
    <style>
    /* Main body background */
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }
    
    /* Hiding default Streamlit headers */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    /* STICKY NAVBAR SYSTEM */
    .sticky-navbar {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border-bottom: 2px solid rgba(56, 189, 248, 0.2);
        padding: 15px 40px;
        z-index: 99999;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    
    .navbar-title {
        font-size: 28px;
        font-weight: 800;
        background: linear-gradient(135deg, #38bdf8 0%, #3b82f6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        display: inline-block;
    }
    
    /* Main content padding to adjust between fixed header and footer */
    .main .block-container {
        padding-top: 100px !important;
        padding-bottom: 80px !important;
    }
    
    /* INPUT CARDS STYLING */
    h3 {
        color: #38bdf8 !important;
        font-size: 20px !important;
        font-weight: 600 !important;
    }
    
    div[data-testid="stVerticalBlock"] > div:has(div.stSubheader) {
        background: rgba(30, 41, 59, 0.7);
        padding: 30px;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        box-shadow: 0 20px 25px -5px rgb(0 0 0 / 0.3);
    }
    
    /* BUTTON & OUTPUT STYLING */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #0ea5e9 0%, #2563eb 100%);
        color: white;
        font-size: 20px;
        font-weight: 700;
        padding: 16px;
        border-radius: 14px;
        border: none;
        letter-spacing: 1px;
        box-shadow: 0 4px 20px rgba(14, 165, 233, 0.4);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        margin-top: 20px;
    }
    
    div.stButton > button:first-child:hover {
        transform: scale(1.01) translateY(-3px);
        box-shadow: 0 10px 30px rgba(14, 165, 233, 0.6);
    }
    
    .price-container {
        background: linear-gradient(135deg, #064e3b 0%, #022c22 100%);
        border: 2px solid #10b981;
        padding: 30px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 0 30px rgba(16, 185, 129, 0.2);
    }
    
    label {
        color: #94a3b8 !important;
        font-weight: 500 !important;
    }

    /* PREMIUM FIXED FOOTER */
    .custom-footer {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
        background-color: #1e293b;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        text-align: center;
        padding: 12px 0;
        font-size: 14px;
        color: #94a3b8;
        font-weight: 500;
        z-index: 99999;
        letter-spacing: 0.5px;
    }
    .custom-footer span {
        color: #38bdf8;
        font-weight: 700;
    }
    </style>
""", unsafe_allow_html=True)

# 2. Data Loading
try:
    model = joblib.load('indian_car_model.joblib')
    with open('indian_app_data.pkl', 'rb') as f:
        app_data = pickle.load(f)

    loaded_brands = app_data['brands']
    loaded_fuelTypes = app_data['fuel_types']
    loaded_sellers = app_data['seller_types']
    loaded_transmissions = app_data['transmissions']
    final_columns = app_data['final_columns']
except FileNotFoundError:
    st.error("🚨 Model files missing! Run 'python train.py' first.")
    st.stop()

# 3. STICKY NAVBAR INJECTION
st.markdown("""
    <div class="sticky-navbar">
        <div class="navbar-title">⚡ AI-Powered Indian Car Valuator</div>
    </div>
""", unsafe_allow_html=True)

# 4. Live Stats Ribbon
CURRENT_YEAR = 2026
stat_col1, stat_col2, stat_col3 = st.columns(3)

# 5. Core Layout
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader('📋 Core Identity')
    selected_brand = st.selectbox('Brand / Manufacturer', loaded_brands, format_func=lambda x: str(x).title())
    selected_fuelType = st.selectbox('Engine Fuel Type', loaded_fuelTypes, format_func=lambda x: str(x).title())
    selected_transmission = st.selectbox('Gearbox Configuration', loaded_transmissions, format_func=lambda x: str(x).title())
    selected_seller = st.selectbox('Distribution Channel (Seller)', loaded_sellers, format_func=lambda x: str(x).title())

with col2:
    st.subheader('⚙️ Condition & History')
    year = st.slider('Year of Production', 2003, CURRENT_YEAR, 2021)
    kms_driven = st.number_input('Odometer Reading (Total Kms)', min_value=0, max_value=500000, value=50000, step=5000)
    # Updated owner dropdown mapping to match new backend (0 to 3)
    owner = st.selectbox('Ownership History Status', options=[0, 1, 2, 3], format_func=lambda x: "First Hand (0)" if x==0 else ("Second Hand (1)" if x==1 else ("Third Hand (2)" if x==2 else "4+ Previous Owners")))

# Live updates inside the Metric Row
with stat_col1:
    st.metric(label="Selected Brand", value=str(selected_brand).title())
with stat_col2:
    st.metric(label="Vehicle Age", value=f"{CURRENT_YEAR - year} Years")
with stat_col3:
    st.metric(label="Usage Intensity", value="Low Mileage" if kms_driven < 50000 else "High Mileage")

st.markdown("<br>", unsafe_allow_html=True)

# 6. Action Button & Prediction (💥 UPDATED LOGIC HERE 💥)
if st.button('🚀 RUN AI VALUATION MATRIX', use_container_width=True):
    with st.spinner('Analyzing market trends...'):
        time.sleep(1.2)
        
    try:
        # Step A: Naya DataFrame banayein strictly backend columns ke naam par
        input_data = pd.DataFrame({
            'brand': [selected_brand],
            'fuel': [selected_fuelType],
            'seller_type': [selected_seller],
            'transmission': [selected_transmission],
            'km_driven': [kms_driven],
            'owner_num': [owner],
            'age': [CURRENT_YEAR - year]
        })

        # Step B: One-hot encode exactly as done in train.py
        input_encoded = pd.get_dummies(input_data, columns=['brand', 'fuel', 'seller_type', 'transmission'])
        
        # Step C: Reindex taaki koi bhi miss hui category (0) se bhar jaye aur order same rahe
        input_encoded = input_encoded.reindex(columns=final_columns, fill_value=0)

        # Step D: Final Prediction run karein
        prediction = model.predict(input_encoded)

        st.markdown("<br>", unsafe_allow_html=True)
        _, mid_col, _ = st.columns([1, 2, 1])
        
        with mid_col:
            st.markdown(f"""
                <div class="price-container">
                    <p style="margin:0; font-size:14px; color:#34d399; font-weight:700; text-transform:uppercase; letter-spacing: 2px;">Predicted Fair Market Value</p>
                    <h1 style="margin:10px 0; color:#10b981; font-size:48px; font-weight:800; text-shadow: 0 0 10px rgba(16,185,129,0.5);">₹ {prediction[0]:.2f} Lakhs</h1>
                    <p style="margin:0; font-size:12px; color:#64748b;">Algorithm accuracy score active. Prices subject to physical condition.</p>
                </div>
            """, unsafe_allow_html=True)
            st.balloons()

    except Exception as e:
        st.error(f"Execution Error: {e}")

# 7. FIXED FOOTER INJECTION
st.markdown("""
    <div class="custom-footer">
        © 2026 Machine Learning Project | Developed by <span>Saurav</span>
    </div>
""", unsafe_allow_html=True)