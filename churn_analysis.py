"""
Customer Churn Prediction Analysis Pipeline
This module contains the complete analysis pipeline for customer churn prediction.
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
# from imblearn.over_sampling import SMOTE
# from imblearn.under_sampling import RandomUnderSampler
# from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ChurnAnalyzer:
    """
    A comprehensive class for customer churn analysis and prediction.
    """
    
    def __init__(self, data_path='WA_Fn-UseC_-Telco-Customer-Churn.csv'):
        """
        Initialize the ChurnAnalyzer with data loading and basic setup.
        
        Args:
            data_path (str): Path to the CSV file containing customer data
        """
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.feature_importance = None
        
    def load_data(self):
        """Load and perform initial data inspection."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data loaded successfully. Shape: {self.df.shape}")
        print(f"Churn rate: {self.df['Churn'].value_counts(normalize=True)['Yes']:.2%}")
        return self.df
    
    def explore_data(self):
        """Perform comprehensive exploratory data analysis."""
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic info
        print("\n1. Dataset Overview:")
        print(f"Shape: {self.df.shape}")
        print(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Missing values
        print("\n2. Missing Values:")
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found.")
        
        # Data types
        print("\n3. Data Types:")
        print(self.df.dtypes)
        
        # Target variable distribution
        print("\n4. Target Variable Distribution:")
        churn_counts = self.df['Churn'].value_counts()
        print(churn_counts)
        print(f"Churn rate: {churn_counts['Yes'] / len(self.df):.2%}")
        
        # Numerical features summary
        print("\n5. Numerical Features Summary:")
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        print(self.df[numerical_cols].describe())
        
        return self.df
    
    def visualize_data(self, save_plots=True):
        """Create comprehensive visualizations for EDA."""
        print("\n" + "="*50)
        print("CREATING VISUALIZATIONS")
        print("="*50)
        
        # Set up the plotting area
        fig = plt.figure(figsize=(20, 24))
        
        # 1. Churn distribution
        plt.subplot(4, 3, 1)
        churn_counts = self.df['Churn'].value_counts()
        plt.pie(churn_counts.values, labels=churn_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title('Churn Distribution', fontsize=14, fontweight='bold')
        
        # 2. Tenure distribution by churn
        plt.subplot(4, 3, 2)
        sns.histplot(data=self.df, x='tenure', hue='Churn', kde=True, alpha=0.7)
        plt.title('Tenure Distribution by Churn', fontsize=14, fontweight='bold')
        plt.xlabel('Tenure (months)')
        
        # 3. Monthly charges distribution by churn
        plt.subplot(4, 3, 3)
        sns.histplot(data=self.df, x='MonthlyCharges', hue='Churn', kde=True, alpha=0.7)
        plt.title('Monthly Charges Distribution by Churn', fontsize=14, fontweight='bold')
        plt.xlabel('Monthly Charges ($)')
        
        # 4. Contract type vs churn
        plt.subplot(4, 3, 4)
        contract_churn = pd.crosstab(self.df['Contract'], self.df['Churn'], normalize='index')
        contract_churn.plot(kind='bar', stacked=True)
        plt.title('Contract Type vs Churn Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Contract Type')
        plt.ylabel('Proportion')
        plt.xticks(rotation=45)
        plt.legend(title='Churn')
        
        # 5. Payment method vs churn
        plt.subplot(4, 3, 5)
        payment_churn = pd.crosstab(self.df['PaymentMethod'], self.df['Churn'], normalize='index')
        payment_churn.plot(kind='bar', stacked=True)
        plt.title('Payment Method vs Churn Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Payment Method')
        plt.ylabel('Proportion')
        plt.xticks(rotation=45)
        plt.legend(title='Churn')
        
        # 6. Internet service vs churn
        plt.subplot(4, 3, 6)
        internet_churn = pd.crosstab(self.df['InternetService'], self.df['Churn'], normalize='index')
        internet_churn.plot(kind='bar', stacked=True)
        plt.title('Internet Service vs Churn Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Internet Service')
        plt.ylabel('Proportion')
        plt.xticks(rotation=45)
        plt.legend(title='Churn')
        
        # 7. Senior citizen vs churn
        plt.subplot(4, 3, 7)
        senior_churn = pd.crosstab(self.df['SeniorCitizen'], self.df['Churn'], normalize='index')
        senior_churn.plot(kind='bar', stacked=True)
        plt.title('Senior Citizen vs Churn Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Senior Citizen')
        plt.ylabel('Proportion')
        plt.legend(title='Churn')
        
        # 8. Partner vs churn
        plt.subplot(4, 3, 8)
        partner_churn = pd.crosstab(self.df['Partner'], self.df['Churn'], normalize='index')
        partner_churn.plot(kind='bar', stacked=True)
        plt.title('Partner vs Churn Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Has Partner')
        plt.ylabel('Proportion')
        plt.legend(title='Churn')
        
        # 9. Dependents vs churn
        plt.subplot(4, 3, 9)
        dependents_churn = pd.crosstab(self.df['Dependents'], self.df['Churn'], normalize='index')
        dependents_churn.plot(kind='bar', stacked=True)
        plt.title('Dependents vs Churn Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Has Dependents')
        plt.ylabel('Proportion')
        plt.legend(title='Churn')
        
        # 10. Correlation heatmap
        plt.subplot(4, 3, 10)
        # Select only numerical columns for correlation
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.df[numerical_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Numerical Features Correlation', fontsize=14, fontweight='bold')
        
        # 11. Monthly charges vs tenure colored by churn
        plt.subplot(4, 3, 11)
        scatter = plt.scatter(self.df['tenure'], self.df['MonthlyCharges'], 
                            c=self.df['Churn'].map({'Yes': 1, 'No': 0}), 
                            alpha=0.6, cmap='RdYlBu_r')
        plt.colorbar(scatter, label='Churn (1=Yes, 0=No)')
        plt.xlabel('Tenure (months)')
        plt.ylabel('Monthly Charges ($)')
        plt.title('Tenure vs Monthly Charges by Churn', fontsize=14, fontweight='bold')
        
        # 12. Total charges distribution by churn
        plt.subplot(4, 3, 12)
        sns.histplot(data=self.df, x='TotalCharges', hue='Churn', kde=True, alpha=0.7)
        plt.title('Total Charges Distribution by Churn', fontsize=14, fontweight='bold')
        plt.xlabel('Total Charges ($)')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('churn_eda_plots.png', dpi=300, bbox_inches='tight')
            print("EDA plots saved as 'churn_eda_plots.png'")
        
        plt.show()
        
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
        
        # 2. Monthly charges per tenure (average monthly spending trend)
        print("2. Creating monthly charges trend...")
        df_featured['MonthlyChargesPerTenure'] = df_featured['MonthlyCharges'] / (df_featured['tenure'] + 1)
        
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
        
        # 7. Contract risk score (month-to-month = high risk)
        print("7. Creating contract risk score...")
        contract_risk = {'Month-to-month': 3, 'One year': 2, 'Two year': 1}
        df_featured['ContractRisk'] = df_featured['Contract_Month-to-month'].map({1: 3, 0: 0}) + \
                                    df_featured['Contract_One year'].map({1: 2, 0: 0}) + \
                                    df_featured['Contract_Two year'].map({1: 1, 0: 0})
        
        # 8. Payment risk score (electronic check = high risk)
        print("8. Creating payment risk score...")
        df_featured['PaymentRisk'] = df_featured['PaymentMethod_Electronic check'].map({1: 3, 0: 0}) + \
                                    df_featured['PaymentMethod_Mailed check'].map({1: 2, 0: 0}) + \
                                    df_featured['PaymentMethod_Bank transfer (automatic)'].map({1: 1, 0: 0}) + \
                                    df_featured['PaymentMethod_Credit card (automatic)'].map({1: 1, 0: 0})
        
        # 9. Internet service risk (fiber optic = higher churn risk)
        print("9. Creating internet service risk...")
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
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def handle_class_imbalance(self, method='none'):
        """Handle class imbalance using various techniques."""
        print("\n" + "="*50)
        print("HANDLING CLASS IMBALANCE")
        print("="*50)
        
        print(f"Original class distribution:")
        print(f"Class 0 (No Churn): {sum(self.y_train == 0)} ({sum(self.y_train == 0)/len(self.y_train):.2%})")
        print(f"Class 1 (Churn): {sum(self.y_train == 1)} ({sum(self.y_train == 1)/len(self.y_train):.2%})")
        
        # For now, we'll use class_weight='balanced' in the models instead
        print("Using class_weight='balanced' in models instead of resampling...")
        self.X_train_balanced, self.y_train_balanced = self.X_train, self.y_train
        
        print(f"Class distribution (using balanced weights):")
        print(f"Class 0 (No Churn): {sum(self.y_train_balanced == 0)} ({sum(self.y_train_balanced == 0)/len(self.y_train_balanced):.2%})")
        print(f"Class 1 (Churn): {sum(self.y_train_balanced == 1)} ({sum(self.y_train_balanced == 1)/len(self.y_train_balanced):.2%})")
        
        return self.X_train_balanced, self.y_train_balanced
    
    def train_models(self):
        """Train multiple models and compare their performance."""
        print("\n" + "="*50)
        print("MODEL TRAINING")
        print("="*50)
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(self.X_train_balanced)
        X_test_scaled = self.scaler.transform(self.X_test)
        
        # Define models with balanced class weights
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced')
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train_scaled, self.y_train_balanced)
            
            # Make predictions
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
    
    def evaluate_models(self):
        """Comprehensive model evaluation with visualizations."""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Create evaluation plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. ROC Curves
        ax1 = axes[0, 0]
        for name, results in self.models.items():
            fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
            ax1.plot(fpr, tpr, label=f"{name} (AUC = {results['auc']:.3f})")
        ax1.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves')
        ax1.legend()
        ax1.grid(True)
        
        # 2. Precision-Recall Curves
        ax2 = axes[0, 1]
        for name, results in self.models.items():
            precision, recall, _ = precision_recall_curve(self.y_test, results['probabilities'])
            ax2.plot(recall, precision, label=f"{name}")
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curves')
        ax2.legend()
        ax2.grid(True)
        
        # 3. Confusion Matrices
        for i, (name, results) in enumerate(self.models.items()):
            ax = axes[1, i]
            cm = confusion_matrix(self.y_test, results['predictions'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title(f'{name} Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Print detailed classification reports
        for name, results in self.models.items():
            print(f"\n{name} Classification Report:")
            print(classification_report(self.y_test, results['predictions']))
    
    def get_feature_importance(self):
        """Extract and visualize feature importance."""
        print("\n" + "="*50)
        print("FEATURE IMPORTANCE")
        print("="*50)
        
        # Get feature importance from Random Forest
        rf_model = self.models['Random Forest']['model']
        feature_names = self.X_train.columns
        importance_scores = rf_model.feature_importances_
        
        # Create feature importance DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        # Plot top 20 features
        plt.figure(figsize=(10, 8))
        top_features = feature_importance_df.head(20)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title('Top 20 Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        self.feature_importance = feature_importance_df
        return feature_importance_df
    
    def save_model(self, model_name='best_model'):
        """Save the best performing model and preprocessing objects."""
        print("\n" + "="*50)
        print("SAVING MODEL")
        print("="*50)
        
        # Select best model based on AUC score
        best_model_name = max(self.models.keys(), key=lambda x: self.models[x]['auc'])
        best_model = self.models[best_model_name]['model']
        
        print(f"Best model: {best_model_name} (AUC: {self.models[best_model_name]['auc']:.3f})")
        
        # Save model and scaler
        joblib.dump(best_model, f'{model_name}.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        joblib.dump(self.feature_importance, 'feature_importance.pkl')
        
        # Save feature names for later use
        feature_names = list(self.X_train.columns)
        joblib.dump(feature_names, 'feature_names.pkl')
        
        print(f"Model saved as '{model_name}.pkl'")
        print("Scaler saved as 'scaler.pkl'")
        print("Feature importance saved as 'feature_importance.pkl'")
        print("Feature names saved as 'feature_names.pkl'")
        
        return best_model_name, best_model
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline."""
        print("STARTING COMPLETE CHURN ANALYSIS PIPELINE")
        print("="*60)
        
        # Load and explore data
        self.load_data()
        self.explore_data()
        self.visualize_data()
        
        # Preprocess and engineer features
        self.preprocess_data()
        self.engineer_features()
        
        # Split data and handle imbalance
        self.split_data()
        self.handle_class_imbalance()
        
        # Train and evaluate models
        self.train_models()
        self.evaluate_models()
        self.get_feature_importance()
        
        # Save the best model
        best_model_name, best_model = self.save_model()
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE!")
        print(f"Best performing model: {best_model_name}")
        print("="*60)
        
        return best_model

if __name__ == "__main__":
    # Initialize analyzer
    analyzer = ChurnAnalyzer()
    
    # Run complete analysis
    best_model = analyzer.run_complete_analysis()
