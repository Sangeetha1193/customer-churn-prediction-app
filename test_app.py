"""
Test script for the Customer Churn Prediction App
"""

import sys
import os
import pandas as pd
import numpy as np
from ml_pipeline import EnhancedChurnPipeline

def test_data_loading():
    """Test data loading functionality."""
    print("🧪 Testing data loading...")
    
    # Check if data file exists
    if not os.path.exists('WA_Fn-UseC_-Telco-Customer-Churn.csv'):
        print("❌ Data file not found. Generating sample data...")
        from data_generator import generate_telco_churn_data
        df = generate_telco_churn_data()
        df.to_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv', index=False)
        print("✅ Sample data generated successfully!")
    else:
        print("✅ Data file found!")
    
    # Test loading with pipeline
    pipeline = EnhancedChurnPipeline()
    df = pipeline.load_data()
    
    assert df is not None, "Data loading failed"
    assert len(df) > 0, "Data is empty"
    print("✅ Data loading test passed!")

def test_model_training():
    """Test model training functionality."""
    print("🧪 Testing model training...")
    
    try:
        pipeline = EnhancedChurnPipeline()
        
        # Load and preprocess data
        pipeline.load_data()
        pipeline.preprocess_data()
        pipeline.engineer_features()
        pipeline.split_data()
        pipeline.handle_class_imbalance()
        
        # Train models
        pipeline.train_models()
        
        assert len(pipeline.models) > 0, "No models trained"
        print("✅ Model training test passed!")
        
    except Exception as e:
        print(f"❌ Model training test failed: {e}")
        return False
    
    return True

def test_prediction():
    """Test prediction functionality."""
    print("🧪 Testing prediction...")
    
    try:
        pipeline = EnhancedChurnPipeline()
        
        # Load and preprocess data
        pipeline.load_data()
        pipeline.preprocess_data()
        pipeline.engineer_features()
        pipeline.split_data()
        pipeline.handle_class_imbalance()
        pipeline.train_models()
        
        # Create sample customer data
        sample_data = pd.DataFrame({
            'gender': ['Male'],
            'SeniorCitizen': [0],
            'Partner': ['No'],
            'Dependents': ['No'],
            'tenure': [12],
            'PhoneService': ['Yes'],
            'MultipleLines': ['No'],
            'InternetService': ['DSL'],
            'OnlineSecurity': ['No'],
            'OnlineBackup': ['No'],
            'DeviceProtection': ['No'],
            'TechSupport': ['No'],
            'StreamingTV': ['No'],
            'StreamingMovies': ['No'],
            'Contract': ['Month-to-month'],
            'PaperlessBilling': ['Yes'],
            'PaymentMethod': ['Electronic check'],
            'MonthlyCharges': [50.0],
            'TotalCharges': [600.0]
        })
        
        # Preprocess sample data
        sample_processed = preprocess_sample_data(sample_data, pipeline)
        
        # Make prediction
        prediction = pipeline.predict_single(sample_processed)
        
        assert 'prediction' in prediction, "Prediction missing"
        assert 'probability' in prediction, "Probability missing"
        assert 'churn_risk' in prediction, "Churn risk missing"
        
        print("✅ Prediction test passed!")
        
    except Exception as e:
        print(f"❌ Prediction test failed: {e}")
        return False
    
    return True

def preprocess_sample_data(df, pipeline):
    """Preprocess sample data for testing."""
    # This is a simplified version of the preprocessing
    df_processed = df.copy()
    
    # Handle TotalCharges
    df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
    df_processed['TotalCharges'].fillna(df_processed['TotalCharges'].median(), inplace=True)
    
    # Encode categorical variables
    categorical_columns = df_processed.select_dtypes(include=['object']).columns.tolist()
    df_encoded = pd.get_dummies(df_processed, columns=categorical_columns, drop_first=True)
    
    # Ensure all expected features are present
    expected_features = pipeline.feature_names if hasattr(pipeline, 'feature_names') else []
    for feature in expected_features:
        if feature not in df_encoded.columns:
            df_encoded[feature] = 0
    
    # Reorder columns to match training data
    if expected_features:
        df_encoded = df_encoded[expected_features]
    
    return df_encoded

def main():
    """Run all tests."""
    print("🚀 Starting Customer Churn Prediction App Tests")
    print("=" * 50)
    
    tests = [
        test_data_loading,
        test_model_training,
        test_prediction
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✅ All tests passed! The app is ready to use.")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

