"""
Data generator for Telco Customer Churn dataset simulation.
This creates a realistic dataset based on the Kaggle Telco Customer Churn dataset structure.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_telco_churn_data(n_samples=7043):
    """
    Generate synthetic Telco Customer Churn data that mimics the real dataset.
    
    Args:
        n_samples (int): Number of samples to generate
        
    Returns:
        pd.DataFrame: Generated dataset
    """
    np.random.seed(42)
    random.seed(42)
    
    # Customer demographics
    customer_ids = [f'7590-VHVEG_{i:04d}' for i in range(n_samples)]
    
    # Gender distribution
    gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.5, 0.5])
    
    # Senior citizen (skewed towards non-seniors)
    senior_citizen = np.random.choice([0, 1], n_samples, p=[0.84, 0.16])
    
    # Partner distribution
    partner = np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52])
    
    # Dependents distribution
    dependents = np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7])
    
    # Tenure (months) - exponential distribution with some long-term customers
    tenure = np.random.exponential(scale=20, size=n_samples)
    tenure = np.clip(tenure, 0, 72)  # Cap at 72 months
    
    # Phone service (most customers have it)
    phone_service = np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1])
    
    # Multiple lines
    multiple_lines = []
    for phone in phone_service:
        if phone == 'No':
            multiple_lines.append('No phone service')
        else:
            multiple_lines.append(np.random.choice(['Yes', 'No'], p=[0.4, 0.6]))
    
    # Internet service
    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.45, 0.2])
    
    # Online security, backup, device protection, tech support
    online_services = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport']
    service_features = {}
    
    for service in online_services:
        service_features[service] = []
        for internet in internet_service:
            if internet == 'No':
                service_features[service].append('No internet service')
            else:
                service_features[service].append(np.random.choice(['Yes', 'No'], p=[0.3, 0.7]))
    
    # Streaming services
    streaming_services = ['StreamingTV', 'StreamingMovies']
    for service in streaming_services:
        service_features[service] = []
        for internet in internet_service:
            if internet == 'No':
                service_features[service].append('No internet service')
            else:
                service_features[service].append(np.random.choice(['Yes', 'No'], p=[0.4, 0.6]))
    
    # Contract type (affects churn probability)
    contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.21, 0.24])
    
    # Paperless billing
    paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4])
    
    # Payment method
    payment_method = np.random.choice([
        'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
    ], n_samples, p=[0.34, 0.19, 0.22, 0.25])
    
    # Monthly charges (varies by contract and services)
    monthly_charges = []
    for i in range(n_samples):
        base_charge = 20
        if internet_service[i] == 'DSL':
            base_charge += np.random.normal(25, 5)
        elif internet_service[i] == 'Fiber optic':
            base_charge += np.random.normal(45, 10)
        
        # Add charges for additional services
        if service_features['OnlineSecurity'][i] == 'Yes':
            base_charge += np.random.normal(5, 1)
        if service_features['OnlineBackup'][i] == 'Yes':
            base_charge += np.random.normal(5, 1)
        if service_features['DeviceProtection'][i] == 'Yes':
            base_charge += np.random.normal(5, 1)
        if service_features['TechSupport'][i] == 'Yes':
            base_charge += np.random.normal(5, 1)
        if service_features['StreamingTV'][i] == 'Yes':
            base_charge += np.random.normal(10, 2)
        if service_features['StreamingMovies'][i] == 'Yes':
            base_charge += np.random.normal(10, 2)
        
        monthly_charges.append(max(18, base_charge))
    
    # Total charges (monthly charges * tenure + some variation)
    total_charges = []
    for i in range(n_samples):
        if tenure[i] == 0:
            total_charges.append(0)
        else:
            # Add some variation to total charges
            variation = np.random.normal(1, 0.1)
            total_charges.append(max(0, monthly_charges[i] * tenure[i] * variation))
    
    # Generate churn based on features (realistic churn factors)
    churn_prob = []
    for i in range(n_samples):
        prob = 0.1  # Base churn probability
        
        # Contract type affects churn significantly
        if contract[i] == 'Month-to-month':
            prob += 0.3
        elif contract[i] == 'One year':
            prob += 0.1
        
        # Payment method affects churn
        if payment_method[i] == 'Electronic check':
            prob += 0.2
        
        # Tenure affects churn (newer customers more likely to churn)
        if tenure[i] < 12:
            prob += 0.2
        elif tenure[i] > 60:
            prob -= 0.1
        
        # Monthly charges affect churn
        if monthly_charges[i] > 70:
            prob += 0.15
        
        # Senior citizens less likely to churn
        if senior_citizen[i] == 1:
            prob -= 0.1
        
        # Partners less likely to churn
        if partner[i] == 'Yes':
            prob -= 0.1
        
        churn_prob.append(min(0.95, max(0.05, prob)))
    
    # Generate actual churn based on probabilities
    churn = [1 if np.random.random() < prob else 0 for prob in churn_prob]
    
    # Create DataFrame
    data = {
        'customerID': customer_ids,
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure.astype(int),
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': service_features['OnlineSecurity'],
        'OnlineBackup': service_features['OnlineBackup'],
        'DeviceProtection': service_features['DeviceProtection'],
        'TechSupport': service_features['TechSupport'],
        'StreamingTV': service_features['StreamingTV'],
        'StreamingMovies': service_features['StreamingMovies'],
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': [round(x, 2) for x in monthly_charges],
        'TotalCharges': [round(x, 2) for x in total_charges],
        'Churn': ['Yes' if x == 1 else 'No' for x in churn]
    }
    
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    # Generate the dataset
    df = generate_telco_churn_data()
    
    # Save to CSV
    df.to_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv', index=False)
    print(f"Generated dataset with {len(df)} samples")
    print(f"Churn rate: {df['Churn'].value_counts(normalize=True)['Yes']:.2%}")
    print("\nDataset shape:", df.shape)
    print("\nFirst few rows:")
    print(df.head())

