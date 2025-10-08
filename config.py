"""
Configuration file for the Customer Churn Prediction App
"""

import os

# Application Configuration
APP_NAME = "Customer Churn Prediction Dashboard"
APP_VERSION = "1.0.0"
DEBUG = os.getenv("DEBUG", "False").lower() == "true"

# Server Configuration
STREAMLIT_SERVER_PORT = int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
STREAMLIT_SERVER_ADDRESS = os.getenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")

# Data Configuration
DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = "models"
MODEL_FILE = "best_model.pkl"
SCALER_FILE = "scaler.pkl"
FEATURE_IMPORTANCE_FILE = "feature_importance.pkl"
FEATURE_NAMES_FILE = "feature_names.pkl"
SHAP_EXPLAINER_FILE = "shap_explainer.pkl"

# Model Configuration
DEFAULT_MODEL = "XGBoost"
DEFAULT_THRESHOLD = 0.5
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Feature Engineering Configuration
FEATURE_ENGINEERING = {
    "create_clv": True,
    "create_risk_scores": True,
    "create_customer_segments": True,
    "create_service_count": True
}

# Risk Categories
RISK_CATEGORIES = {
    "high": {"min_prob": 0.7, "color": "#f44336"},
    "medium": {"min_prob": 0.4, "max_prob": 0.7, "color": "#ff9800"},
    "low": {"max_prob": 0.4, "color": "#4caf50"}
}

# UI Configuration
UI_CONFIG = {
    "page_title": "📊 Customer Churn Prediction",
    "page_icon": "📊",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": "app.log"
}

