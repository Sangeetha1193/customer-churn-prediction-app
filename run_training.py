"""
Training script for the Customer Churn Prediction model
Run this script to train and save the model before starting the web app
"""

import os
import sys
from ml_pipeline import EnhancedChurnPipeline

def main():
    """Train the model and save it for the web app."""
    print("🚀 Starting model training...")
    print("=" * 50)
    
    # Check if data file exists
    data_file = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
    if not os.path.exists(data_file):
        print(f"❌ Error: Data file '{data_file}' not found!")
        print("Please ensure the dataset is in the current directory.")
        sys.exit(1)
    
    try:
        # Initialize pipeline
        pipeline = EnhancedChurnPipeline(data_file)
        
        # Run complete training pipeline
        best_model = pipeline.run_complete_pipeline()
        
        print("\n✅ Model training completed successfully!")
        print("🎯 You can now start the web app with: streamlit run app.py")
        print("🐳 Or with Docker: docker-compose up --build")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

