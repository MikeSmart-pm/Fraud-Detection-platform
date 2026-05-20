import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Page layout configuration
st.set_page_config(
    page_title="Mikronix Fraud Analytics",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Mikronix Intelligent Fraud Detection Platform")
st.markdown("Upload a transaction ledger CSV file to compute risk scores and flag anomalous transactions instantly.")

# --- LOAD THE REAL TRAINED CHAMPION ARTIFACT ---
@st.cache_resource
def load_trained_champion():
    model_path = Path("models/xgboost_fraud_champion.joblib")
    if not model_path.exists():
        st.error(f"❌ Core error: Model binary not found at {model_path}. Please verify training compilation.")
        return None
    return joblib.load(model_path)

model = load_trained_champion()

# --- SIDEBAR: CSV FILE INGESTION ---
st.sidebar.header("Data Ingestion Network")
uploaded_file = st.sidebar.file_uploader("Upload Transactions CSV Matrix", type=["csv"])

# --- CORE INFERENCE LOGIC ---
if uploaded_file is not None and model is not None:
    try:
        # Load user input dataset
        input_df = pd.read_csv(uploaded_file)
        
        st.subheader("📊 Ingested Raw Data Preview")
        st.dataframe(input_df.head(5), use_container_width=True)
        
        # Mirror the clean dataloader logic: strip Target and Time columns if they exist for inference
        features_df = input_df.copy()
        if "Class" in features_df.columns:
            features_df = features_df.drop(columns=["Class"])
        if "Time" in features_df.columns:
            features_df = features_df.drop(columns=["Time"])
            
        # UI Button execution trigger
        if st.button("🚀 Run Fraud Risk Analysis"):
            with st.spinner("Processing structural vectors through XGBoost network..."):
                
                # Run actual inference using your frozen model file
                probabilities = model.predict_proba(features_df)[:, 1]
                predictions = model.predict(features_df)
                
                # Create a clean final output DataFrame
                output_df = input_df.copy()
                
                # --- NEW APPENDED COLUMNS FOR THE USER ---
                output_df["Fraud Probability Score"] = probabilities
                output_df["Prediction Status"] = np.where(predictions == 1, "❌ FRAUDULENT", "✅ LEGITIMATE")
                
                # Metrics Dashboard Summary
                total_transactions = len(output_df)
                fraud_count = int(sum(predictions == 1))
                fraud_percentage = (fraud_count / total_transactions) * 100 if total_transactions > 0 else 0
                
                st.markdown("---")
                st.subheader("📈 System Diagnostic Report")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Rows Evaluated", f"{total_transactions:,}")
                col2.metric("Flagged Fraud Instances", f"{fraud_count:,}", delta=f"{fraud_percentage:.2f}% Flag Rate", delta_color="inverse")
                col3.metric("Avg Evaluated Risk Score", f"{probabilities.mean():.4f}")
                
                # Highlighted Data Presentation
                st.subheader("🔍 Detailed Risk Assessment Table")
                
                # Conditional coloring layout highlighting fraud lines gracefully
                def style_fraud(val):
                    if val == "❌ FRAUDULENT":
                        return 'background-color: #ffccd5; color: #800020; font-weight: bold;'
                    elif val == "✅ LEGITIMATE":
                        return 'background-color: #d8f3dc; color: #081c15;'
                    return ''
                
                # FIX: Switched from .applymap() to .map() to match modern Pandas API
                styled_df = output_df.head(100).style.map(style_fraud, subset=['Prediction Status'])
                st.dataframe(styled_df, use_container_width=True)
                
                # Re-export data compilation for download
                csv_buffer = output_df.to_csv(index=False).encode('utf-8')
                st.markdown("### 📥 Export Final Assessment Ledger")
                st.markdown("Click the button below to download the processed CSV containing your original data alongside the newly generated evaluation columns.")
                st.download_button(
                    label="📥 Download Results CSV",
                    data=csv_buffer,
                    file_name="fraud_risk_assessment_report.csv",
                    mime="text/csv"
                )
                
    except Exception as e:
        st.error(f"An error occurred during feature processing extraction: {e}")
else:
    st.info("💡 System standby. Upload a transaction matrix `.csv` structure via the left ingestion network panel to begin processing.")