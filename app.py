"""
Customer Churn Prediction Web App
A comprehensive Streamlit application for churn prediction with SHAP explanations
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import joblib
import io
import base64
from ml_pipeline import EnhancedChurnPipeline
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .prediction-high {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #f44336;
    }
    .prediction-medium {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ff9800;
    }
    .prediction-low {
        background-color: #e8f5e8;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the dataset with caching."""
    try:
        df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure 'WA_Fn-UseC_-Telco-Customer-Churn.csv' is in the current directory.")
        return None

def load_model():
    """Load the trained model with caching."""
    try:
        pipeline = EnhancedChurnPipeline()
        if pipeline.load_models():
            return pipeline
        else:
            st.warning("No saved model found. Training new model...")
            pipeline.run_complete_pipeline()
            return pipeline
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

def create_eda_plots(df):
    """Create exploratory data analysis plots."""
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            'Churn Distribution', 'Tenure by Churn', 'Monthly Charges by Churn',
            'Contract Type vs Churn', 'Payment Method vs Churn', 'Internet Service vs Churn',
            'Senior Citizen vs Churn', 'Partner vs Churn', 'Dependents vs Churn'
        ],
        specs=[[{"type": "pie"}, {"type": "histogram"}, {"type": "histogram"}],
               [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
               [{"type": "bar"}, {"type": "bar"}, {"type": "bar"}]]
    )
    
    # Churn distribution
    churn_counts = df['Churn'].value_counts()
    fig.add_trace(go.Pie(labels=churn_counts.index, values=churn_counts.values, name="Churn"), row=1, col=1)
    
    # Tenure distribution by churn
    for churn_val in df['Churn'].unique():
        data = df[df['Churn'] == churn_val]['tenure']
        fig.add_trace(go.Histogram(x=data, name=f'Churn: {churn_val}', opacity=0.7), row=1, col=2)
    
    # Monthly charges by churn
    for churn_val in df['Churn'].unique():
        data = df[df['Churn'] == churn_val]['MonthlyCharges']
        fig.add_trace(go.Histogram(x=data, name=f'Churn: {churn_val}', opacity=0.7), row=1, col=3)
    
    # Contract type vs churn
    contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index')
    for churn_val in contract_churn.columns:
        fig.add_trace(go.Bar(x=contract_churn.index, y=contract_churn[churn_val], name=f'Churn: {churn_val}'), row=2, col=1)
    
    # Payment method vs churn
    payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index')
    for churn_val in payment_churn.columns:
        fig.add_trace(go.Bar(x=payment_churn.index, y=payment_churn[churn_val], name=f'Churn: {churn_val}'), row=2, col=2)
    
    # Internet service vs churn
    internet_churn = pd.crosstab(df['InternetService'], df['Churn'], normalize='index')
    for churn_val in internet_churn.columns:
        fig.add_trace(go.Bar(x=internet_churn.index, y=internet_churn[churn_val], name=f'Churn: {churn_val}'), row=2, col=3)
    
    # Senior citizen vs churn
    senior_churn = pd.crosstab(df['SeniorCitizen'], df['Churn'], normalize='index')
    for churn_val in senior_churn.columns:
        fig.add_trace(go.Bar(x=senior_churn.index, y=senior_churn[churn_val], name=f'Churn: {churn_val}'), row=3, col=1)
    
    # Partner vs churn
    partner_churn = pd.crosstab(df['Partner'], df['Churn'], normalize='index')
    for churn_val in partner_churn.columns:
        fig.add_trace(go.Bar(x=partner_churn.index, y=partner_churn[churn_val], name=f'Churn: {churn_val}'), row=3, col=2)
    
    # Dependents vs churn
    dependents_churn = pd.crosstab(df['Dependents'], df['Churn'], normalize='index')
    for churn_val in dependents_churn.columns:
        fig.add_trace(go.Bar(x=dependents_churn.index, y=dependents_churn[churn_val], name=f'Churn: {churn_val}'), row=3, col=3)
    
    fig.update_layout(height=1200, showlegend=True, title_text="Exploratory Data Analysis Dashboard")
    return fig

def create_feature_importance_plot(feature_importance_df):
    """Create feature importance plot."""
    fig = px.bar(
        feature_importance_df.head(20),
        x='importance',
        y='feature',
        orientation='h',
        title='Top 20 Feature Importance',
        labels={'importance': 'Importance Score', 'feature': 'Feature'}
    )
    fig.update_layout(height=600)
    return fig

def create_shap_plot(shap_values, feature_names, max_display=20):
    """Create SHAP summary plot."""
    # Create a simple bar plot of SHAP values
    if len(shap_values.shape) == 2:
        # Multiple samples - take mean absolute values
        shap_means = np.abs(shap_values).mean(0)
    else:
        # Single sample
        shap_means = np.abs(shap_values)
    
    # Get top features
    top_indices = np.argsort(shap_means)[-max_display:]
    top_features = [feature_names[i] for i in top_indices]
    top_values = shap_means[top_indices]
    
    fig = px.bar(
        x=top_values,
        y=top_features,
        orientation='h',
        title='SHAP Feature Importance',
        labels={'x': 'SHAP Value', 'y': 'Feature'}
    )
    fig.update_layout(height=600)
    return fig

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">📊 Customer Churn Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Load data and model
    df = load_data()
    if df is None:
        return
    
    pipeline = load_model()
    if pipeline is None:
        return
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["📈 Dashboard", "🔮 Single Prediction", "📊 Batch Prediction", "🔍 Model Analysis", "📋 Data Explorer"]
    )
    
    # Main content based on selected page
    if page == "📈 Dashboard":
        show_dashboard(df, pipeline)
    elif page == "🔮 Single Prediction":
        show_single_prediction(pipeline)
    elif page == "📊 Batch Prediction":
        show_batch_prediction(pipeline)
    elif page == "🔍 Model Analysis":
        show_model_analysis(pipeline)
    elif page == "📋 Data Explorer":
        show_data_explorer(df)

def show_dashboard(df, pipeline):
    """Display the main dashboard."""
    st.header("📈 Business Intelligence Dashboard")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", f"{len(df):,}")
    
    with col2:
        churn_rate = df['Churn'].value_counts(normalize=True)['Yes']
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    
    with col3:
        avg_tenure = df['tenure'].mean()
        st.metric("Avg Tenure (months)", f"{avg_tenure:.1f}")
    
    with col4:
        avg_monthly_charges = df['MonthlyCharges'].mean()
        st.metric("Avg Monthly Charges", f"${avg_monthly_charges:.2f}")
    
    # EDA Plots
    st.subheader("📊 Data Overview")
    eda_fig = create_eda_plots(df)
    st.plotly_chart(eda_fig, use_container_width=True)
    
    # Feature importance
    if pipeline.feature_importance is not None:
        st.subheader("🎯 Feature Importance")
        importance_fig = create_feature_importance_plot(pipeline.feature_importance)
        st.plotly_chart(importance_fig, use_container_width=True)

def show_single_prediction(pipeline):
    """Display single customer prediction interface."""
    st.header("🔮 Single Customer Prediction")
    
    # Create input form
    with st.form("single_prediction_form"):
        st.subheader("Customer Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        
        with col2:
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        
        col3, col4 = st.columns(2)
        
        with col3:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        
        with col4:
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", 
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0, step=1.0)
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=500.0, step=1.0)
        
        # Probability threshold
        threshold = st.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.05)
        
        submitted = st.form_submit_button("Predict Churn Risk")
    
    if submitted:
        # Prepare customer data
        customer_data = {
            'gender': gender,
            'SeniorCitizen': senior_citizen,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'MultipleLines': multiple_lines,
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'Contract': contract,
            'PaperlessBilling': paperless_billing,
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }
        
        # Convert to DataFrame and preprocess
        customer_df = pd.DataFrame([customer_data])
        
        # Preprocess the data (simplified version)
        customer_processed = preprocess_customer_data(customer_df, pipeline)
        
        # Make prediction
        prediction = pipeline.predict_single(customer_processed, threshold=threshold)
        
        # Display results
        st.subheader("🎯 Prediction Results")
        
        # Risk level styling
        if prediction['churn_risk'] == 'High':
            risk_class = "prediction-high"
        elif prediction['churn_risk'] == 'Medium':
            risk_class = "prediction-medium"
        else:
            risk_class = "prediction-low"
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f'<div class="{risk_class}">', unsafe_allow_html=True)
            st.metric("Churn Risk", prediction['churn_risk'])
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.metric("Probability", f"{prediction['probability']:.1%}")
        
        with col3:
            st.metric("Prediction", "Churn" if prediction['prediction'] == 1 else "No Churn")
        
        # SHAP explanation
        if pipeline.explainer is not None:
            st.subheader("🔍 Feature Explanation (SHAP)")
            try:
                shap_values = pipeline.get_shap_values(customer_processed)
                shap_fig = create_shap_plot(shap_values, pipeline.feature_names)
                st.plotly_chart(shap_fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not generate SHAP explanation: {e}")

def show_batch_prediction(pipeline):
    """Display batch prediction interface."""
    st.header("📊 Batch Prediction")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV file with customer data",
        type=['csv'],
        help="CSV should contain customer data with the same columns as the training data"
    )
    
    if uploaded_file is not None:
        try:
            # Read uploaded file
            df_uploaded = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded {len(df_uploaded)} customers")
            
            # Display sample data
            st.subheader("📋 Sample Data")
            st.dataframe(df_uploaded.head())
            
            # Prediction threshold
            threshold = st.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.05)
            
            if st.button("Run Batch Prediction"):
                with st.spinner("Processing predictions..."):
                    # Preprocess data
                    df_processed = preprocess_customer_data(df_uploaded, pipeline)
                    
                    # Make predictions
                    predictions = pipeline.predict_batch(df_processed, threshold=threshold)
                    
                    # Convert to DataFrame
                    results_df = pd.DataFrame(predictions)
                    
                    # Display results
                    st.subheader("📊 Prediction Results")
                    st.dataframe(results_df)
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Customers", len(results_df))
                    
                    with col2:
                        churn_predictions = sum(results_df['prediction'])
                        st.metric("Predicted Churn", churn_predictions)
                    
                    with col3:
                        churn_rate = churn_predictions / len(results_df)
                        st.metric("Predicted Churn Rate", f"{churn_rate:.1%}")
                    
                    with col4:
                        avg_prob = results_df['probability'].mean()
                        st.metric("Avg Probability", f"{avg_prob:.1%}")
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="Download Predictions as CSV",
                        data=csv,
                        file_name="churn_predictions.csv",
                        mime="text/csv"
                    )
        
        except Exception as e:
            st.error(f"Error processing file: {e}")

def show_model_analysis(pipeline):
    """Display model analysis and performance metrics."""
    st.header("🔍 Model Analysis")
    
    if pipeline.models:
        # Model performance comparison
        st.subheader("📊 Model Performance")
        
        model_names = list(pipeline.models.keys())
        auc_scores = [pipeline.models[name]['auc'] for name in model_names]
        f1_scores = [pipeline.models[name]['f1'] for name in model_names]
        precision_scores = [pipeline.models[name]['precision'] for name in model_names]
        recall_scores = [pipeline.models[name]['recall'] for name in model_names]
        
        # Create performance comparison chart
        fig = go.Figure()
        
        fig.add_trace(go.Bar(name='AUC', x=model_names, y=auc_scores))
        fig.add_trace(go.Bar(name='F1 Score', x=model_names, y=f1_scores))
        fig.add_trace(go.Bar(name='Precision', x=model_names, y=precision_scores))
        fig.add_trace(go.Bar(name='Recall', x=model_names, y=recall_scores))
        
        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Model",
            yaxis_title="Score",
            barmode='group'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        if pipeline.feature_importance is not None:
            st.subheader("🎯 Feature Importance")
            importance_fig = create_feature_importance_plot(pipeline.feature_importance)
            st.plotly_chart(importance_fig, use_container_width=True)
    
    else:
        st.warning("No model data available. Please train a model first.")

def show_data_explorer(df):
    """Display data exploration interface."""
    st.header("📋 Data Explorer")
    
    # Data overview
    st.subheader("📊 Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Total Rows", len(df))
        st.metric("Total Columns", len(df.columns))
    
    with col2:
        st.metric("Missing Values", df.isnull().sum().sum())
        st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Data types
    st.subheader("📋 Data Types")
    st.dataframe(df.dtypes.to_frame('Data Type'))
    
    # Sample data
    st.subheader("📄 Sample Data")
    st.dataframe(df.head())
    
    # Column selection for analysis
    st.subheader("🔍 Column Analysis")
    selected_column = st.selectbox("Select a column to analyze", df.columns)
    
    if selected_column:
        col_data = df[selected_column]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Basic Statistics**")
            if col_data.dtype in ['int64', 'float64']:
                st.write(col_data.describe())
            else:
                st.write(col_data.value_counts())
        
        with col2:
            st.write("**Visualization**")
            if col_data.dtype in ['int64', 'float64']:
                fig = px.histogram(df, x=selected_column, title=f"Distribution of {selected_column}")
                st.plotly_chart(fig, use_container_width=True)
            else:
                fig = px.bar(col_data.value_counts(), title=f"Count of {selected_column}")
                st.plotly_chart(fig, use_container_width=True)

def preprocess_customer_data(df, pipeline):
    """Preprocess customer data for prediction using the same pipeline as training."""
    try:
        # Use the same preprocessing pipeline as training
        df_processed = df.copy()
        
        # Handle TotalCharges - check if column exists first
        if 'TotalCharges' in df_processed.columns:
            df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
            df_processed['TotalCharges'].fillna(df_processed['TotalCharges'].median(), inplace=True)
        else:
            # If TotalCharges doesn't exist, create it as 0
            df_processed['TotalCharges'] = 0
        
        # Remove customerID if present
        if 'customerID' in df_processed.columns:
            df_processed = df_processed.drop('customerID', axis=1)
        
        # Remove Churn column if present (it's the target, not a feature)
        if 'Churn' in df_processed.columns:
            df_processed = df_processed.drop('Churn', axis=1)
        
        # Encode categorical variables
        categorical_columns = df_processed.select_dtypes(include=['object']).columns.tolist()
        
        # Create dummy variables
        df_encoded = pd.get_dummies(df_processed, columns=categorical_columns, drop_first=True)
        
        # Now apply the same feature engineering as in training
        # 1. Customer lifetime value (CLV)
        df_encoded['CLV'] = df_encoded['TotalCharges'] / (df_encoded['tenure'] + 1)
        
        # 2. Monthly charges per tenure
        df_encoded['MonthlyChargesPerTenure'] = df_encoded['MonthlyCharges'] / (df_encoded['tenure'] + 1)
        
        # 3. High value customer flag
        df_encoded['HighValueCustomer'] = ((df_encoded['MonthlyCharges'] > df_encoded['MonthlyCharges'].quantile(0.75)) & 
                                          (df_encoded['tenure'] > df_encoded['tenure'].quantile(0.5))).astype(int)
        
        # 4. New customer flag
        df_encoded['NewCustomer'] = (df_encoded['tenure'] < 12).astype(int)
        
        # 5. Long-term customer flag
        df_encoded['LongTermCustomer'] = (df_encoded['tenure'] > 60).astype(int)
        
        # 6. Service count
        service_columns = [col for col in df_encoded.columns if col.startswith(('Online', 'Streaming', 'Phone', 'Internet'))]
        df_encoded['ServiceCount'] = df_encoded[service_columns].sum(axis=1)
        
        # 7. Contract risk score
        def ensure_cols(frame, cols):
            for c in cols:
                if c not in frame:
                    frame[c] = 0
            return frame
        
        ensure_cols(df_encoded, ['Contract_Month-to-month', 'Contract_One year', 'Contract_Two year'])
        df_encoded['ContractRisk'] = df_encoded['Contract_Month-to-month'].map({1: 3, 0: 0}) + \
                                    df_encoded['Contract_One year'].map({1: 2, 0: 0}) + \
                                    df_encoded['Contract_Two year'].map({1: 1, 0: 0})
        
        # 8. Payment risk score
        ensure_cols(df_encoded, [
            'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check',
            'PaymentMethod_Bank transfer (automatic)', 'PaymentMethod_Credit card (automatic)'
        ])
        df_encoded['PaymentRisk'] = df_encoded['PaymentMethod_Electronic check'].map({1: 3, 0: 0}) + \
                                    df_encoded['PaymentMethod_Mailed check'].map({1: 2, 0: 0}) + \
                                    df_encoded['PaymentMethod_Bank transfer (automatic)'].map({1: 1, 0: 0}) + \
                                    df_encoded['PaymentMethod_Credit card (automatic)'].map({1: 1, 0: 0})
        
        # 9. Internet service risk
        ensure_cols(df_encoded, ['InternetService_Fiber optic', 'InternetService_DSL', 'InternetService_No'])
        df_encoded['InternetRisk'] = df_encoded['InternetService_Fiber optic'].map({1: 3, 0: 0}) + \
                                     df_encoded['InternetService_DSL'].map({1: 2, 0: 0}) + \
                                     df_encoded['InternetService_No'].map({1: 1, 0: 0})
        
        # 10. Overall risk score
        df_encoded['OverallRiskScore'] = (df_encoded['ContractRisk'] + 
                                          df_encoded['PaymentRisk'] + 
                                          df_encoded['InternetRisk'] + 
                                          df_encoded['NewCustomer'] * 2)
        
        # Handle any NaN values
        df_encoded = df_encoded.fillna(0)
        
        # Ensure all expected features are present
        if hasattr(pipeline, 'feature_names') and pipeline.feature_names:
            expected_features = pipeline.feature_names
            for feature in expected_features:
                if feature not in df_encoded.columns:
                    df_encoded[feature] = 0
            
            # Reorder columns to match training data
            df_encoded = df_encoded[expected_features]
        
        return df_encoded
        
    except Exception as e:
        st.error(f"Error in preprocessing: {str(e)}")
        return None

if __name__ == "__main__":
    main()
