import streamlit as st
import pandas as pd
import joblib
import os

# Set page configuration for a better look
st.set_page_config(page_title="Fraud Detection App", page_icon="🚨", layout="centered")

# Cache the model so it doesn't reload on every button click (makes it faster!)
@st.cache_resource
def load_model():
    # Use os.path to always find the file relative to the script's folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "fraud_detection_pipeline.pkl")
    return joblib.load(model_path)

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()

st.title("🚨 Fraud Detection Prediction App")
st.markdown("Please enter the transaction details below and click the **Predict** button to check for fraud.")

st.divider()

# Use columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "DEPOSIT"])
    amount = st.number_input("Amount ($)", min_value=0.0, value=1000.0, step=100.0)
    oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value=10000.0, step=1000.0)

with col2:
    newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value=9000.0, step=1000.0)
    oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0, step=1000.0)
    newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value=0.0, step=1000.0)

st.divider()

# Predict button centered 
if st.button("Predict Fraud", use_container_width=True, type="primary"):
    
    #  calculate the smarter clues behind the scenes!
    calc_balanceDiffOrig = oldbalanceOrg - newbalanceOrig
    calc_balanceDiffDest = newbalanceDest - oldbalanceDest
    calc_amount_ratio = amount / (oldbalanceOrg + 0.001)
    calc_is_empty_dest = 1 if oldbalanceDest == 0 else 0

    input_data = pd.DataFrame([{
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
        
        # hand the new clues to the model
        "balanceDiffOrig": calc_balanceDiffOrig,
        "balanceDiffDest": calc_balanceDiffDest,
        "amount_to_balance_ratio": calc_amount_ratio,
        "is_empty_dest": calc_is_empty_dest
    }])

    with st.spinner("Analyzing transaction with Advanced Smart Clues..."):
        try:
            prediction = model.predict(input_data)[0]
            
            if prediction == 1:
                st.error("⚠️ **Warning!** This transaction is highly likely to be FRAUDULENT.")
            else:
                st.success("✅ **Safe!** This transaction appears to be LEGITIMATE (Not Fraud).")
        except Exception as e:
            st.error(f"Error! Make sure you retrained your model to understand the new clues! Error: {e}")
