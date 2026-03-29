# dashboard.py - Neural Night Redesign
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

# Set page config for a widescreen premium feel
st.set_page_config(
    page_title="FraudShield | Neural Night AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
def load_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css('assets/style.css')

# Load Artifacts
@st.cache_resource
def load_artifacts():
    if not os.path.exists('models/artifacts.joblib'):
        return None
    return joblib.load('models/artifacts.joblib')

artifacts = load_artifacts()

# Sidebar Navigation
st.sidebar.title("🛡️ Neural Night AI")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["Overview", "Model Comparison", "Predictions"])

if not artifacts:
    st.error("Model artifacts not found. Please run `python main.py` first to train the models.")
    st.stop()

models = artifacts['models']
results = artifacts['results']
scaler = artifacts['scaler']
feature_names = artifacts['feature_names']
stats = artifacts['train_stats']

# Custom Metric Component
def neural_metric(label, value):
    st.markdown(f"""
    <div class="neural-card">
        <div class="neural-label">{label}</div>
        <div class="neural-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)

# Navigation Logic
if page == "Overview":
    st.title("💳 Neural Fraud Overview")
    st.write("A professional analytic view of the fraud detection pipeline performance.")
    
    # KPIs in a structured container
    with st.container():
        st.markdown("### System Statistics")
        c1, c2, c3, c4 = st.columns(4)
        with c1: neural_metric("Train Records", f"{stats['n_train']:,}")
        with c2: neural_metric("Test Records", f"{stats['n_test']:,}")
        with c3: neural_metric("Fraud Rate (T)", f"{stats['fraud_rate_train']*100:.2f}%")
        with c4: neural_metric("Fraud Rate (V)", f"{stats['fraud_rate_test']*100:.2f}%")

    st.markdown("---")

    # Best Model Performance Highlights
    col_l, col_r = st.columns([1, 1.5])
    
    with col_l:
        st.markdown("### Top Performer: Random Forest")
        rf = results['Random Forest']
        m1, m2 = st.columns(2)
        with m1: neural_metric("Accuracy (F1)", f"{rf['f1']:.4f}")
        with m2: neural_metric("ROC-AUC", f"{rf['roc_auc']:.4f}")
        
        m3, m4 = st.columns(2)
        with m3: neural_metric("Recall", f"{rf['recall']:.4f}")
        with m4: neural_metric("Precision", f"{rf['precision']:.4f}")

    with col_r:
        st.markdown("### Feature Influence")
        importances = models['Random Forest'].feature_importances_
        # Filter for top 10 for cleaner look
        indices = np.argsort(importances)[-10:]
        top_names = [feature_names[i] for i in indices]
        top_imp = importances[indices]
        
        fig_imp = px.bar(
            x=top_imp, 
            y=top_names, 
            orientation='h',
            template="plotly_dark",
            color_discrete_sequence=['#00F5FF']
        )
        fig_imp.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis_title="Significance",
            yaxis_title=None
        )
        st.plotly_chart(fig_imp, use_container_width=True)

elif page == "Model Comparison":
    st.title("📊 Model Benchmarking")
    st.write("Comparative performance across all variations of the fraud detection engine.")

    # Table View
    df_results = pd.DataFrame(results).T.reset_index().rename(columns={'index': 'Model'})
    st.dataframe(df_results, use_container_width=True)

    c_l, c_r = st.columns(2)

    with c_l:
        st.markdown("### ROC-AUC Efficiency")
        fig_comp = px.bar(
            df_results, x='Model', y='roc_auc', 
            color='Model', text='roc_auc',
            template="plotly_dark",
            color_discrete_sequence=['#00F5FF', '#1ED760', '#8B949E']
        )
        fig_comp.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_comp, use_container_width=True)

    with c_r:
        st.markdown("### Precision-Recall Balance")
        fig_radar = go.Figure()
        categories = ['precision', 'recall', 'f1', 'roc_auc']
        for model_name in results.keys():
            fig_radar.add_trace(go.Scatterpolar(
                r=[results[model_name][c] for c in categories],
                theta=categories, fill='toself', name=model_name
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_radar, use_container_width=True)

elif page == "Predictions":
    st.title("🕵️ Live Simulation")
    st.write("Simulate any transaction state and observe the neural response.")

    with st.container():
        col_inp, col_out = st.columns([1.5, 1])

        with col_inp:
            st.markdown("#### Input Parameters")
            amt = st.number_input("Transaction Volume ($)", min_value=0.0, value=125.50)
            
            i1, i2 = st.columns(2)
            with i1: hour = st.slider("Time Offset (H)", 0, 23, 14)
            with i2: day = st.selectbox("Day Type", list(range(7)), format_func=lambda x: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][x])
            
            i3, i4 = st.columns(2)
            with i3: month = st.slider("Cycle Month", 1, 12, 3)
            with i4: age = st.number_input("Subject Age", 18, 100, 35)
            
            st.markdown("#### Geolocation Coords")
            g1, g2 = st.columns(2)
            with g1: lat = st.number_input("Customer Lat", value=34.0522)
            with g2: lon = st.number_input("Customer Lon", value=-118.2437)
            
            g3, g4 = st.columns(2)
            with g3: mlat = st.number_input("Merchant Lat", value=34.0600)
            with g4: mlon = st.number_input("Merchant Lon", value=-118.2500)

        with col_out:
            st.markdown("#### Neural Diagnosis")
            
            # Simple simulation logic
            geo_dist = np.sqrt((lat - mlat)**2 + (lon - mlon)**2)
            gender_enc = 0 # Dummy
            
            # Create input DF matching feature names
            # We must use EXACT column order from feature_engineer
            input_data = pd.DataFrame([[
                amt, lat, lon, 50000, 1610000000, mlat, mlon,
                hour, day, month, age, geo_dist, gender_enc, 0, 0
            ]], columns=feature_names)

            prob = models['Random Forest'].predict_proba(input_data)[0][1]
            
            st.markdown(f"**Calculated Fraud Probability**")
            st.markdown(f"<h1 style='color: {'#ff4b4b' if prob > 0.5 else '#1ed760'};'>{prob*100:.2f}%</h1>", unsafe_allow_html=True)
            
            if prob > 0.5:
                st.markdown('<div class="fraud-result fraud-alert">SYSTEM ALERT: HIGH RISK</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="fraud-result legit-alert">CLEARANCE: LOW RISK</div>', unsafe_allow_html=True)
            
            st.markdown("---")
            st.caption("Diagnosis powered by Random Forest Classifier (Optimized)")
