
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CreditIQ | Credit Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "credit_risk_calibrated_model.pkl"
IMAGE_DIR = BASE_DIR / "images"

THRESHOLD = 0.38


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #101D35;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .main-title {
        font-size: 38px;
        font-weight: 750;
        color: #14243D;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #64748B;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 700;
        color: #14243D;
        margin-top: 15px;
    }

    .info-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        margin-bottom: 12px;
    }

    .risk-result {
        background-color: white;
        padding: 25px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        text-align: center;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }

    .stButton > button {
        background-color: #2457D6;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 22px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #183FA5;
        color: white;
    }

    hr {
        border-color: #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:
    st.markdown("# CREDITIQ")
    st.caption("CREDIT RISK ANALYTICS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Loan Risk Prediction",
            "Model Performance",
            "Methodology"
        ]
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")
    st.caption("Algorithm: Logistic Regression")
    st.caption("Calibration: Sigmoid")
    st.caption("Classification threshold: 0.38")

    st.divider()

    st.caption("Developed as a Data Science portfolio project.")


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.markdown(
        '<div class="main-title">Credit Risk Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">An interactive machine learning application '
        'for estimating borrower default risk.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ROC-AUC", "0.8070")
    col2.metric("KS Statistic", "46.90%")
    col3.metric("Precision", "62.64%")
    col4.metric("Recall", "51.76%")

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        """
        This project develops a machine learning model to estimate the
        probability that a borrower will default on a loan.

        Using borrower characteristics, financial information, and loan
        attributes, the application produces an estimated default
        probability to demonstrate how predictive analytics can support
        credit risk assessment.
        """
    )

    st.markdown("### What the application offers")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Borrower Risk Prediction**

        Enter borrower information and generate a predicted probability
        of loan default using the trained model.
        """)

        st.markdown("""
        **Risk Segmentation**

        Explore how the model separates borrowers into different levels
        of estimated default risk.
        """)

    with col2:
        st.markdown("""
        **Model Evaluation**

        Review ROC-AUC, KS, precision, recall, calibration, and other
        classification metrics.
        """)

        st.markdown("""
        **Transparent Methodology**

        Explore the dataset, preprocessing decisions, model development,
        and limitations.
        """)

    st.info(
        "Navigate to Loan Risk Prediction in the sidebar to try the model."
    )


# --------------------------------------------------
# LOAN RISK PREDICTION
# --------------------------------------------------

elif page == "Loan Risk Prediction":

    st.markdown(
        '<div class="main-title">Loan Risk Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter borrower information to estimate '
        'the probability of loan default.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Borrower Information")

    with st.form("credit_risk_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Borrower Age",
                min_value=18,
                max_value=100,
                value=30,
                step=1
            )

            income = st.number_input(
                "Annual Income ($)",
                min_value=1000,
                max_value=6000000,
                value=65000,
                step=1000
            )

            home_ownership = st.selectbox(
                "Home Ownership",
                ["RENT", "MORTGAGE", "OWN", "OTHER"]
            )

            employment_length = st.number_input(
                "Employment Length (Years)",
                min_value=0.0,
                max_value=50.0,
                value=4.0,
                step=0.5
            )

        with col2:
            loan_intent = st.selectbox(
                "Loan Purpose",
                [
                    "PERSONAL",
                    "EDUCATION",
                    "MEDICAL",
                    "VENTURE",
                    "HOMEIMPROVEMENT",
                    "DEBTCONSOLIDATION"
                ]
            )

            loan_amount = st.number_input(
                "Loan Amount ($)",
                min_value=500,
                max_value=35000,
                value=10000,
                step=500
            )

            previous_default = st.selectbox(
                "Previous Credit Default on File?",
                ["N", "Y"]
            )

            credit_history = st.number_input(
                "Credit History Length (Years)",
                min_value=2,
                max_value=30,
                value=5,
                step=1
            )

        st.markdown("---")

        submitted = st.form_submit_button(
            "Calculate Default Risk",
            use_container_width=True
        )

    if submitted:

        loan_percent_income = loan_amount / income

        borrower = pd.DataFrame([{
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home_ownership,
            "person_emp_length": employment_length,
            "loan_intent": loan_intent,
            "loan_amnt": loan_amount,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": previous_default,
            "cb_person_cred_hist_length": credit_history
        }])

        probability = model.predict_proba(borrower)[0][1]

        prediction = int(probability >= THRESHOLD)

        st.markdown("---")
        st.markdown("### Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Estimated Default Probability",
                f"{probability:.1%}"
            )

        with col2:
            if prediction == 1:
                st.metric("Risk Classification", "Above Threshold")
            else:
                st.metric("Risk Classification", "Below Threshold")

        st.progress(float(probability))

        if prediction == 1:
            st.error(
                f"The predicted default probability is above the "
                f"{THRESHOLD:.0%} classification threshold."
            )
        else:
            st.success(
                f"The predicted default probability is below the "
                f"{THRESHOLD:.0%} classification threshold."
            )

        st.caption(
            "The classification is based on the model's selected "
            "0.38 threshold. It is a model output, not a lending decision."
        )

        with st.expander("View submitted borrower information"):
            st.dataframe(borrower, use_container_width=True)


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.markdown(
        '<div class="main-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Evaluation of the final calibrated '
        'logistic regression model.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ROC-AUC", "0.8070")
    col2.metric("Gini", "0.6139")
    col3.metric("Brier Score", "0.1242")
    col4.metric("Accuracy", "82.74%")

    col1, col2, col3 = st.columns(3)

    col1.metric("Default Precision", "62.64%")
    col2.metric("Default Recall", "51.76%")
    col3.metric("Default F1 Score", "0.5668")

    st.markdown("---")

    charts = [
        (
            "ROC Curve",
            "roc_curve.png",
            "The ROC curve evaluates the model's ability to distinguish "
            "between borrowers who default and those who do not."
        ),
        (
            "Confusion Matrix",
            "confusion_matrix.png",
            "Classification results using the selected 0.38 probability "
            "threshold."
        ),
        (
            "Calibration Curve",
            "calibration_curve.png",
            "The calibration curve compares predicted probabilities "
            "with observed default frequencies."
        ),
        (
            "Risk Decile Analysis",
            "risk_deciles.png",
            "Borrowers are grouped into ten segments based on predicted "
            "risk, from lowest to highest."
        )
    ]

    for title, filename, description in charts:

        st.markdown(f"### {title}")

        image_path = IMAGE_DIR / filename

        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning(f"Chart not found: {filename}")

        st.caption(description)
        st.markdown("---")

    st.markdown("### Final Test Set Results")

    results = pd.DataFrame({
        "Metric": [
            "ROC-AUC",
            "Gini",
            "KS Statistic",
            "Brier Score",
            "Accuracy",
            "Default Precision",
            "Default Recall",
            "Default F1 Score"
        ],
        "Result": [
            "0.8070",
            "0.6139",
            "46.90%",
            "0.1242",
            "82.74%",
            "62.64%",
            "51.76%",
            "0.5668"
        ]
    })

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )


# --------------------------------------------------
# METHODOLOGY
# --------------------------------------------------

elif page == "Methodology":

    st.markdown(
        '<div class="main-title">Model Methodology</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understanding the data and modeling '
        'decisions behind the application.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 1. Dataset")

    st.write(
        """
        The project uses the Credit Risk Dataset published by laotse
        on Kaggle. It contains 32,581 borrower records and information
        about personal finances, employment, loan characteristics,
        and credit history.
        """
    )

    st.markdown(
        "[View the original dataset on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)"
    )

    st.markdown("### 2. Data Preparation")

    st.write(
        """
        Data preparation included examining missing values, identifying
        extreme observations, and addressing implausible age and
        employment-length values.

        Numerical features were imputed using the median and standardized.
        Categorical variables were imputed using the most frequent value
        and transformed using one-hot encoding.
        """
    )

    st.markdown("### 3. Machine Learning Model")

    st.write(
        """
        Logistic regression was selected as the classification algorithm.
        Class weighting was used to address the imbalance between
        default and non-default observations.

        The model was wrapped in a preprocessing pipeline to keep
        transformations within the training process and reduce
        data leakage.
        """
    )

    st.markdown("### 4. Probability Calibration")

    st.write(
        """
        Sigmoid calibration was applied using cross-validation to improve
        the reliability of predicted probabilities.

        The final model was trained on the training data and evaluated
        on a separate held-out test set.
        """
    )

    st.markdown("### 5. Classification Threshold")

    st.write(
        """
        A classification threshold of 0.38 was selected using a separate
        validation dataset by evaluating the F1 score.

        This threshold determines how predicted probabilities are
        converted into binary classifications.
        """
    )

    st.markdown("### Limitations")

    st.warning(
        """
        This application is an educational portfolio demonstration,
        not a production credit underwriting system.

        Predictions depend on the training dataset and its limitations.
        They should not be used to approve or deny real loans.

        The model does not establish causal relationships, and its
        performance on historical data does not guarantee future results.
        """
    )

    st.markdown("### Disclaimer")

    st.caption(
        "This project is for educational and demonstration purposes only. "
        "It is not financial advice or a substitute for a regulated "
        "credit decisioning process."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "CreditIQ | Credit Risk Analytics | "
    "Machine Learning Portfolio Project"
)
