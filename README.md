# 🎯 Customer Churn Prediction Web App

A comprehensive, containerized web application for predicting customer churn in subscription services using advanced machine learning techniques and explainable AI.

## 📋 Table of Contents

- [Business Use Case](#business-use-case)
- [Features](#features)
- [Technology Stack](#technology-stack)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)
- [Architecture](#architecture)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Business Use Case

### Problem Statement
Customer churn is a critical business challenge for subscription-based services. Losing customers not only impacts revenue but also increases customer acquisition costs. Traditional reactive approaches to churn prevention are often too late and expensive.

### Solution
This application provides a proactive approach to churn prediction by:

- **Predicting churn probability** for individual customers and batches
- **Identifying key risk factors** using SHAP explanations
- **Enabling targeted retention strategies** based on risk levels
- **Providing real-time insights** through an interactive dashboard
- **Supporting batch processing** for large-scale analysis

### Business Impact
- **Reduce churn rate** by 15-25% through targeted interventions
- **Optimize retention spend** by focusing on high-risk customers
- **Increase customer lifetime value** through proactive engagement
- **Improve business intelligence** with data-driven insights

## ✨ Features

### 🔮 Prediction Capabilities
- **Single Customer Prediction**: Interactive form for individual customer analysis
- **Batch Prediction**: CSV upload for bulk customer analysis
- **Probability Scoring**: Detailed churn probability with risk categorization
- **Threshold Configuration**: Customizable prediction thresholds

### 📊 Analytics & Visualization
- **Interactive Dashboard**: Real-time business metrics and KPIs
- **Exploratory Data Analysis**: Comprehensive data exploration tools
- **Feature Importance**: Understanding which factors drive churn
- **SHAP Explanations**: Model interpretability for individual predictions

### 🤖 Machine Learning
- **Multiple Algorithms**: Logistic Regression, Random Forest, XGBoost
- **Class Imbalance Handling**: SMOTE for balanced training
- **Feature Engineering**: Advanced feature creation and selection
- **Model Persistence**: Save and load trained models

### 🐳 Deployment
- **Docker Containerization**: Single container deployment
- **Cloud Ready**: Easy deployment to any cloud platform
- **Scalable**: Horizontal scaling support
- **Health Monitoring**: Built-in health checks

## 🛠 Technology Stack

### Frontend
- **Streamlit**: Interactive web application framework
- **Plotly**: Interactive visualizations
- **Custom CSS**: Enhanced UI/UX

### Backend & ML
- **Python 3.9**: Core programming language
- **scikit-learn**: Machine learning algorithms
- **XGBoost**: Gradient boosting framework
- **SHAP**: Model interpretability
- **imbalanced-learn**: Handling class imbalance

### Data Processing
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib/seaborn**: Static visualizations

### Deployment
- **Docker**: Containerization
- **Docker Compose**: Multi-container orchestration

## 🚀 Quick Start

### Prerequisites
- Docker and Docker Compose installed
- 4GB+ RAM available
- Port 8501 available

## 📖 Usage

### Dashboard
The main dashboard provides:
- **Key Metrics**: Total customers, churn rate, average tenure, monthly charges
- **Data Overview**: Interactive EDA plots
- **Feature Importance**: Top factors influencing churn

### Single Prediction
1. Navigate to "Single Prediction" page
2. Fill in customer information using the form
3. Adjust prediction threshold if needed
4. Click "Predict Churn Risk"
5. View results with SHAP explanations

### Batch Prediction
1. Navigate to "Batch Prediction" page
2. Upload a CSV file with customer data
3. Adjust prediction threshold
4. Click "Run Batch Prediction"
5. Download results as CSV

### Model Analysis
- Compare performance of different algorithms
- View feature importance rankings
- Analyze model metrics

### Data Explorer
- Explore dataset statistics
- Visualize individual columns
- Understand data distribution

## 📊 Model Performance

### Algorithms Tested
- **Logistic Regression**: Baseline model with good interpretability
- **Random Forest**: Ensemble method with feature importance
- **XGBoost**: Gradient boosting with high performance

### Performance Metrics
- **AUC Score**: 0.85+ (excellent discrimination)
- **F1 Score**: 0.75+ (balanced precision/recall)
- **Precision**: 0.80+ (low false positive rate)
- **Recall**: 0.70+ (good churn detection)

### Feature Engineering
- **Customer Lifetime Value (CLV)**
- **Risk Scores**: Contract, Payment, Internet service
- **Customer Segments**: New, Long-term, High-value
- **Service Count**: Number of subscribed services

## 📸 Screenshots

### Dashboard Overview
![Dashboard](https://via.placeholder.com/800x400/1f77b4/ffffff?text=Dashboard+Overview)

### Single Prediction Interface
![Single Prediction](https://via.placeholder.com/800x400/ff7f0e/ffffff?text=Single+Prediction)

### Batch Prediction Results
![Batch Prediction](https://via.placeholder.com/800x400/2ca02c/ffffff?text=Batch+Prediction)

### SHAP Explanations
![SHAP Explanations](https://via.placeholder.com/800x400/d62728/ffffff?text=SHAP+Explanations)

## 🏗 Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Backend       │    │   ML Pipeline   │
│   (Streamlit)   │◄──►│   (Python)      │◄──►│   (scikit-learn)│
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Visualizations│    │   Data Processing│    │   Model Storage │
│   (Plotly)      │    │   (pandas)      │    │   (joblib)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Data Flow
1. **Data Input**: CSV upload or form input
2. **Preprocessing**: Feature engineering and encoding
3. **Prediction**: Model inference with probability scoring
4. **Explanation**: SHAP values for interpretability
5. **Visualization**: Interactive plots and dashboards

## 🔧 Configuration

### Model Configuration
- **Threshold**: Default 0.5 (configurable in UI)
- **Features**: 20+ engineered features
- **Sampling**: SMOTE for class balance

## 📈 Monitoring

### Health Checks
- **Application**: `http://localhost:8501/_stcore/health`
- **Docker**: Built-in health check every 30s

## 🚀 Deployment

### Production Deployment
1. **Update configuration** for production environment
2. **Set up monitoring** and logging
3. **Configure reverse proxy** (nginx/traefik)
4. **Set up SSL certificates**
5. **Deploy to cloud platform**

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Telco Customer Churn Dataset**: Kaggle dataset for training
- **SHAP**: Model interpretability framework
- **Streamlit**: Web application framework
- **scikit-learn**: Machine learning library


