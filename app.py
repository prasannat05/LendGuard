import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

try:
    model = joblib.load('lendguard_model.pkl')
    scaler = joblib.load('lendguard_scaler.pkl')
    explainer = joblib.load('shap_explainer.pkl')
    features_ordered = joblib.load('feature_names.pkl')
    medians = joblib.load('feature_medians.pkl')
except Exception as e:
    st.error("System Error: Required decision modules not found. Please run the training engine.")
    st.stop()

st.set_page_config(page_title="LendGuard Decision System", layout="wide")

st.title("LendGuard: Credit Risk Decision System")
st.write("Quantitative analysis for loan application assessment and risk stratification.")

# 3. Input Section
with st.form("risk_assessment_form"):
    st.subheader("Applicant Financial Profile")
    c1, c2, c3 = st.columns(3)
    
    with c1:
        loan_amnt = st.number_input("Loan Amount requested (USD)", min_value=500, value=15000, step=500)
        annual_inc = st.number_input("Annual Gross Income (USD)", min_value=0, value=60000, step=1000)
        fico = st.slider("FICO Credit Score", 300, 850, 710)
    
    with c2:
        dti = st.number_input("Debt-to-Income Ratio (%)", min_value=0.0, max_value=100.0, value=18.0)
        int_rate = st.number_input("Applied Interest Rate (%)", min_value=0.0, max_value=40.0, value=12.0)
        term_val = st.selectbox("Repayment Term", options=[0, 1], format_func=lambda x: "36 Months" if x==0 else "60 Months")
    
    with c3:
        mort_acc = st.number_input("Mortgage Accounts", min_value=0, value=1)
        open_acc = st.number_input("Active Credit Lines", min_value=0, value=10)
        emp_len = st.number_input("Years of Employment", min_value=0, max_value=50, value=5)

    submit = st.form_submit_button("Generate Risk Assessment")

if submit:
    # --- 1. Data Processing ---
    input_dict = medians.to_dict()
    input_dict.update({
        'loan_amnt': loan_amnt, 'annual_inc': annual_inc, 'fico_range_low': fico,
        'fico_range_high': fico+4, 'dti': dti, 'int_rate': int_rate, 'term': term_val,
        'mort_acc': mort_acc, 'open_acc': open_acc, 'emp_length': emp_len
    })
    
    df_input = pd.DataFrame([input_dict])[features_ordered]
    scaled_input = scaler.transform(df_input)
    
    # --- 2. Inference ---
    prob = model.predict_proba(scaled_input)[0][1]
    shap_values = explainer.shap_values(scaled_input)

    # --- 3. Decision Logic ---
    if prob >= 0.85:
        decision, risk_level, color_name = "APPROVED", "Low Risk", "green"
    elif 0.65 <= prob < 0.85:
        decision, risk_level, color_name = "APPROVED", "Moderate Risk", "orange"
    else:
        decision, risk_level, color_name = "REJECTED", "High Risk", "red"

    st.divider()

    # --- 4. Styled Results Header ---
    # Using Streamlit's colored text syntax for theme-safe visibility
    st.markdown(f"## Loan Decision: :{color_name}[{decision}]")
    
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        st.metric("Repayment Probability", f"{round(prob*100, 2)}%")
        st.write(f"**Assessed Risk Level:** {risk_level}")
        st.progress(float(prob))
        
        st.write("---")
        st.write("**Key Decision Drivers:**")
        
        # SHAP impact processing
        impact_df = pd.DataFrame({'Feature': features_ordered, 'Impact': shap_values[0]})
        impact_df = impact_df.sort_values(by='Impact', key=abs, ascending=False).head(5)
        
        for _, row in impact_df.iterrows():
            label = "Positive impact" if row['Impact'] > 0 else "Negative impact"
            # Replacing bullet points with professional formatting
            st.write(f"**{row['Feature'].replace('_', ' ').title()}**: {label}")

    with res_col2:
        st.write("**Statistical Feature Contribution (SHAP)**")
        
        # Professional Matplotlib styling for visibility
        fig, ax = plt.subplots(figsize=(8, 5))
        
        # Determine a safe text color (Light Gray/White works on most dark themes)
        # Or use 'silver' which is visible on both dark and light backgrounds
        text_color = '#4F4F4F' # Dark gray for light mode
        # If your Streamlit is specifically Dark, change this to '#E0E0E0'
        
        chart_colors = ['#28a745' if x > 0 else '#dc3545' for x in impact_df['Impact']]
        ax.barh(impact_df['Feature'].str.replace('_', ' ').str.title(), impact_df['Impact'], color=chart_colors)
        
        # --- FIXED VISIBILITY SETTINGS ---
        ax.set_xlabel('Contribution to Probability', color='gray')
        ax.tick_params(axis='x', colors='gray') # Fixes horizontal axis numbers
        ax.tick_params(axis='y', colors='gray') # Fixes vertical feature names
        
        # Remove borders for a cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('gray')
        ax.spines['bottom'].set_color('gray')
        
        # Set transparent background to blend with Streamlit
        fig.patch.set_alpha(0)
        ax.set_facecolor('none')
        
        st.pyplot(fig)

    st.caption("Verification Note: This assessment is generated via quantitative risk modeling based on historical data.")