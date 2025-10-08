"""
Enhanced ML Pipeline for Customer Churn Prediction
Includes SMOTE, XGBoost, SHAP integration, and model persistence
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import precision_recall_curve, f1_score, recall_score, precision_score
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

class EnhancedChurnPipeline:
    """
    Enhanced churn prediction pipeline with advanced ML techniques
    """
    
    def __init__(self, data_path='WA_Fn-UseC_-Telco-Customer-Churn.csv'):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_importance = None
        self.explainer = None
        self.feature_names = None
        
    def load_data(self):
        """Load and perform initial data inspection."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data loaded successfully. Shape: {self.df.shape}")
        print(f"Churn rate: {self.df['Churn'].value_counts(normalize=True)['Yes']:.2%}")
        return self.df
    
    def preprocess_data(self):
        """Clean and preprocess the data for modeling."""
        print("\n" + "="*50)
        print("DATA PREPROCESSING")
        print("="*50)
        
        # Create a copy for preprocessing
        df_processed = self.df.copy()
        
        # Handle TotalCharges - convert to numeric and fill missing values
        print("1. Handling TotalCharges...")
        df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
        df_processed['TotalCharges'].fillna(df_processed['TotalCharges'].median(), inplace=True)
        
        # Remove customerID as it's not useful for prediction
        df_processed = df_processed.drop('customerID', axis=1)
        
        # Encode categorical variables
        print("2. Encoding categorical variables...")
        categorical_columns = df_processed.select_dtypes(include=['object']).columns.tolist()
        categorical_columns.remove('Churn')  # Don't encode target variable yet
        
        # Create dummy variables
        df_encoded = pd.get_dummies(df_processed, columns=categorical_columns, drop_first=True)
        
        # Encode target variable
        df_encoded['Churn'] = df_encoded['Churn'].map({'Yes': 1, 'No': 0})
        
        print(f"Shape after preprocessing: {df_encoded.shape}")
        print(f"Features: {list(df_encoded.columns)}")
        
        self.df_processed = df_encoded
        return df_encoded
    
    def engineer_features(self):
        """Create new features to improve model performance."""
        print("\n" + "="*50)
        print("FEATURE ENGINEERING")
        print("="*50)
        
        df_featured = self.df_processed.copy()
        
        # 1. Customer lifetime value (CLV) - total charges per month
        print("1. Creating Customer Lifetime Value...")
        df_featured['CLV'] = df_featured['TotalCharges'] / (df_featured['tenure'] + 1)
        df_featured['CLV'] = df_featured['CLV'].fillna(0)  # Handle any NaN values
        
        # 2. Monthly charges per tenure (average monthly spending trend)
        print("2. Creating monthly charges trend...")
        df_featured['MonthlyChargesPerTenure'] = df_featured['MonthlyCharges'] / (df_featured['tenure'] + 1)
        df_featured['MonthlyChargesPerTenure'] = df_featured['MonthlyChargesPerTenure'].fillna(0)  # Handle any NaN values
        
        # 3. High value customer flag
        print("3. Creating high value customer flag...")
        df_featured['HighValueCustomer'] = ((df_featured['MonthlyCharges'] > df_featured['MonthlyCharges'].quantile(0.75)) & 
                                          (df_featured['tenure'] > df_featured['tenure'].quantile(0.5))).astype(int)
        
        # 4. New customer flag (tenure < 12 months)
        print("4. Creating new customer flag...")
        df_featured['NewCustomer'] = (df_featured['tenure'] < 12).astype(int)
        
        # 5. Long-term customer flag (tenure > 60 months)
        print("5. Creating long-term customer flag...")
        df_featured['LongTermCustomer'] = (df_featured['tenure'] > 60).astype(int)
        
        # 6. Service count (number of services subscribed)
        print("6. Creating service count...")
        service_columns = [col for col in df_featured.columns if col.startswith(('Online', 'Streaming', 'Phone', 'Internet'))]
        df_featured['ServiceCount'] = df_featured[service_columns].sum(axis=1)
        
        # Utility to ensure expected one-hot columns exist when drop_first=True
        def ensure_cols(frame, cols):
            for c in cols:
                if c not in frame:
                    frame[c] = 0
            return frame

        # 7. Contract risk score (month-to-month = high risk)
        print("7. Creating contract risk score...")
        ensure_cols(
            df_featured,
            [
                'Contract_Month-to-month',
                'Contract_One year',
                'Contract_Two year'
            ],
        )
        df_featured['ContractRisk'] = df_featured['Contract_Month-to-month'].map({1: 3, 0: 0}) + \
                                    df_featured['Contract_One year'].map({1: 2, 0: 0}) + \
                                    df_featured['Contract_Two year'].map({1: 1, 0: 0})
        
        # 8. Payment risk score (electronic check = high risk)
        print("8. Creating payment risk score...")
        ensure_cols(
            df_featured,
            [
                'PaymentMethod_Electronic check',
                'PaymentMethod_Mailed check',
                'PaymentMethod_Bank transfer (automatic)',
                'PaymentMethod_Credit card (automatic)'
            ],
        )
        df_featured['PaymentRisk'] = df_featured['PaymentMethod_Electronic check'].map({1: 3, 0: 0}) + \
                                    df_featured['PaymentMethod_Mailed check'].map({1: 2, 0: 0}) + \
                                    df_featured['PaymentMethod_Bank transfer (automatic)'].map({1: 1, 0: 0}) + \
                                    df_featured['PaymentMethod_Credit card (automatic)'].map({1: 1, 0: 0})
        
        # 9. Internet service risk (fiber optic = higher churn risk)
        print("9. Creating internet service risk...")
        ensure_cols(
            df_featured,
            [
                'InternetService_Fiber optic',
                'InternetService_DSL',
                'InternetService_No'
            ],
        )
        df_featured['InternetRisk'] = df_featured['InternetService_Fiber optic'].map({1: 3, 0: 0}) + \
                                     df_featured['InternetService_DSL'].map({1: 2, 0: 0}) + \
                                     df_featured['InternetService_No'].map({1: 1, 0: 0})
        
        # 10. Overall risk score
        print("10. Creating overall risk score...")
        df_featured['OverallRiskScore'] = (df_featured['ContractRisk'] + 
                                          df_featured['PaymentRisk'] + 
                                          df_featured['InternetRisk'] + 
                                          df_featured['NewCustomer'] * 2)
        
        print(f"Shape after feature engineering: {df_featured.shape}")
        print(f"New features created: {[col for col in df_featured.columns if col not in self.df_processed.columns]}")
        
        # Check for and handle any remaining NaN values
        print("11. Checking for NaN values...")
        nan_count = df_featured.isnull().sum().sum()
        if nan_count > 0:
            print(f"Found {nan_count} NaN values. Filling with 0...")
            df_featured = df_featured.fillna(0)
        else:
            print("No NaN values found.")
        
        self.df_featured = df_featured
        return df_featured
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        print("\n" + "="*50)
        print("DATA SPLITTING")
        print("="*50)
        
        # Separate features and target
        X = self.df_featured.drop('Churn', axis=1)
        y = self.df_featured['Churn']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Test set shape: {self.X_test.shape}")
        print(f"Training churn rate: {self.y_train.mean():.2%}")
        print(f"Test churn rate: {self.y_test.mean():.2%}")
        
        # Store feature names for later use
        self.feature_names = list(self.X_train.columns)
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def handle_class_imbalance(self, method='smote'):
        """Handle class imbalance using various techniques."""
        print("\n" + "="*50)
        print("HANDLING CLASS IMBALANCE")
        print("="*50)
        
        print(f"Original class distribution:")
        print(f"Class 0 (No Churn): {sum(self.y_train == 0)} ({sum(self.y_train == 0)/len(self.y_train):.2%})")
        print(f"Class 1 (Churn): {sum(self.y_train == 1)} ({sum(self.y_train == 1)/len(self.y_train):.2%})")
        
        if method == 'smote':
            print("Applying SMOTE...")
            # Check for NaN values before applying SMOTE
            nan_count = self.X_train.isnull().sum().sum()
            if nan_count > 0:
                print(f"Found {nan_count} NaN values in training data. Filling with 0...")
                self.X_train = self.X_train.fillna(0)
            
            smote = SMOTE(random_state=42)
            self.X_train_balanced, self.y_train_balanced = smote.fit_resample(self.X_train, self.y_train)
        elif method == 'undersample':
            print("Applying Random Under Sampling...")
            undersampler = RandomUnderSampler(random_state=42)
            self.X_train_balanced, self.y_train_balanced = undersampler.fit_resample(self.X_train, self.y_train)
        else:
            print("Using original data with class weights...")
            self.X_train_balanced, self.y_train_balanced = self.X_train, self.y_train
        
        print(f"Class distribution after balancing:")
        print(f"Class 0 (No Churn): {sum(self.y_train_balanced == 0)} ({sum(self.y_train_balanced == 0)/len(self.y_train_balanced):.2%})")
        print(f"Class 1 (Churn): {sum(self.y_train_balanced == 1)} ({sum(self.y_train_balanced == 1)/len(self.y_train_balanced):.2%})")
        
        return self.X_train_balanced, self.y_train_balanced
    
    def train_models(self):
        """Train multiple models including XGBoost and compare their performance."""
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(self.X_train_balanced)
        X_test_scaled = self.scaler.transform(self.X_test)
        
        # Define models with balanced class weights
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'),
            'XGBoost': xgb.XGBClassifier(
                random_state=42,
                eval_metric='logloss',
                scale_pos_weight=len(self.y_train_balanced[self.y_train_balanced == 0]) / len(self.y_train_balanced[self.y_train_balanced == 1])
            )
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            if name == 'XGBoost':
                model.fit(self.X_train_balanced, self.y_train_balanced)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                model.fit(X_train_scaled, self.y_train_balanced)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # Calculate metrics
            auc_score = roc_auc_score(self.y_test, y_pred_proba)
            f1 = f1_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            
            # Store results
            results[name] = {
                'model': model,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'auc': auc_score,
                'f1': f1,
                'precision': precision,
                'recall': recall
            }
            
            print(f"{name} - AUC: {auc_score:.3f}, F1: {f1:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}")
        
        self.models = results
        return results
    
    def create_shap_explainer(self, model_name='XGBoost'):
        """Create SHAP explainer for model interpretation."""
        print(f"\nCreating SHAP explainer for {model_name}...")
        
        model = self.models[model_name]['model']
        X_train_scaled = self.scaler.transform(self.X_train_balanced)
        
        # Create SHAP explainer
        if model_name == 'XGBoost':
            self.explainer = shap.TreeExplainer(model)
        else:
            self.explainer = shap.Explainer(model, X_train_scaled)
        
        print("SHAP explainer created successfully!")
        return self.explainer
    
    def get_shap_values(self, X_sample, model_name='XGBoost'):
        """Get SHAP values for a sample or batch of samples."""
        if self.explainer is None:
            self.create_shap_explainer(model_name)
        
        model = self.models[model_name]['model']
        
        if model_name == 'XGBoost':
            shap_values = self.explainer.shap_values(X_sample)
        else:
            X_sample_scaled = self.scaler.transform(X_sample)
            shap_values = self.explainer(X_sample_scaled)
        
        return shap_values
    
    def get_feature_importance(self):
        """Extract and visualize feature importance."""
        print("\n" + "="*50)
        print("FEATURE IMPORTANCE")
        print("="*50)
        
        # Get feature importance from XGBoost (if available) or Random Forest
        if 'XGBoost' in self.models:
            model = self.models['XGBoost']['model']
            importance_scores = model.feature_importances_
        else:
            model = self.models['Random Forest']['model']
            importance_scores = model.feature_importances_
        
        # Create feature importance DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        self.feature_importance = feature_importance_df
        return feature_importance_df
    
    def predict_single(self, customer_data, model_name='Logistic Regression', threshold=0.5):
        """Make prediction for a single customer."""
        # Use the first available model if the specified one doesn't exist
        available_models = list(self.models.keys())
        if model_name not in available_models:
            model_name = available_models[0]
        
        model = self.models[model_name]['model']
        
        # For Logistic Regression, we need to scale the data
        customer_data_scaled = self.scaler.transform(customer_data)
        probability = model.predict_proba(customer_data_scaled)[0][1]
        
        prediction = 1 if probability >= threshold else 0
        
        return {
            'prediction': prediction,
            'probability': probability,
            'churn_risk': 'High' if probability >= 0.7 else 'Medium' if probability >= 0.4 else 'Low'
        }
    
    def predict_batch(self, batch_data, model_name='Logistic Regression', threshold=0.5):
        """Make predictions for a batch of customers."""
        # Use the first available model if the specified one doesn't exist
        available_models = list(self.models.keys())
        if model_name not in available_models:
            model_name = available_models[0]
        
        model = self.models[model_name]['model']
        
        # For Logistic Regression, we need to scale the data
        batch_data_scaled = self.scaler.transform(batch_data)
        probabilities = model.predict_proba(batch_data_scaled)[:, 1]
        
        predictions = (probabilities >= threshold).astype(int)
        
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                'customer_id': i,
                'prediction': pred,
                'probability': prob,
                'churn_risk': 'High' if prob >= 0.7 else 'Medium' if prob >= 0.4 else 'Low'
            })
        
        return results
    
    def save_models(self, model_name='best_model'):
        """Save the best performing model and preprocessing objects."""
        print("\n" + "="*50)
        print("SAVING MODELS")
        print("="*50)
        
        # Select best model based on AUC score
        best_model_name = max(self.models.keys(), key=lambda x: self.models[x]['auc'])
        best_model = self.models[best_model_name]['model']
        
        print(f"Best model: {best_model_name} (AUC: {self.models[best_model_name]['auc']:.3f})")
        
        # Create model_files directory if it doesn't exist
        import os
        os.makedirs('model_files', exist_ok=True)
        
        # Save model and scaler to persistent volume
        joblib.dump(best_model, f'model_files/{model_name}.pkl')
        joblib.dump(self.scaler, 'model_files/scaler.pkl')
        joblib.dump(self.feature_importance, 'model_files/feature_importance.pkl')
        joblib.dump(self.feature_names, 'model_files/feature_names.pkl')
        
        # Save SHAP explainer if available
        if self.explainer is not None:
            joblib.dump(self.explainer, 'model_files/shap_explainer.pkl')
        
        # Also save to current directory for immediate access
        joblib.dump(best_model, f'{model_name}.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        joblib.dump(self.feature_importance, 'feature_importance.pkl')
        joblib.dump(self.feature_names, 'feature_names.pkl')
        
        if self.explainer is not None:
            joblib.dump(self.explainer, 'shap_explainer.pkl')
        
        print(f"Model saved as '{model_name}.pkl'")
        print("Scaler saved as 'scaler.pkl'")
        print("Feature importance saved as 'feature_importance.pkl'")
        print("Feature names saved as 'feature_names.pkl'")
        if self.explainer is not None:
            print("SHAP explainer saved as 'shap_explainer.pkl'")
        
        return best_model_name, best_model
    
    def load_models(self, model_name='best_model'):
        """Load saved models and preprocessing objects."""
        print("Loading saved models...")
        
        import os
        
        # Check both current directory and model_files directory
        model_paths = [
            f'{model_name}.pkl',
            f'model_files/{model_name}.pkl'
        ]
        
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if not model_path:
            print(f"Model file {model_name}.pkl not found in any location")
            return False
        
        try:
            # Load the best model and set it as the default model
            best_model = joblib.load(model_path)
            self.models = {'Logistic Regression': {'model': best_model}}  # Set as Logistic Regression since it was the best
            
            # Try to load other files from the same directory as the model
            base_dir = os.path.dirname(model_path) if os.path.dirname(model_path) else '.'
            
            self.scaler = joblib.load(f'{base_dir}/scaler.pkl')
            self.feature_importance = joblib.load(f'{base_dir}/feature_importance.pkl')
            self.feature_names = joblib.load(f'{base_dir}/feature_names.pkl')
            
            # Try to load SHAP explainer
            try:
                self.explainer = joblib.load(f'{base_dir}/shap_explainer.pkl')
                print("SHAP explainer loaded successfully!")
            except:
                print("SHAP explainer not found, will create new one if needed")
            
            print("Models loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def run_complete_pipeline(self):
        """Run the complete enhanced pipeline."""
        print("STARTING ENHANCED CHURN PREDICTION PIPELINE")
        print("="*60)
        
        # Load and preprocess data
        self.load_data()
        self.preprocess_data()
        self.engineer_features()
        
        # Split data and handle imbalance
        self.split_data()
        self.handle_class_imbalance(method='smote')
        
        # Train models
        self.train_models()
        
        # Create SHAP explainer
        self.create_shap_explainer('XGBoost')
        
        # Get feature importance
        self.get_feature_importance()
        
        # Save models
        best_model_name, best_model = self.save_models()
        
        print("\n" + "="*60)
        print("ENHANCED PIPELINE COMPLETE!")
        print(f"Best performing model: {best_model_name}")
        print("="*60)
        
        return best_model

if __name__ == "__main__":
    # Initialize enhanced pipeline
    pipeline = EnhancedChurnPipeline()
    
    # Run complete pipeline
    best_model = pipeline.run_complete_pipeline()
