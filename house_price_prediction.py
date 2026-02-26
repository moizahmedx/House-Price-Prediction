import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

class HousePricePredictor:
    def __init__(self, data_path):
        self.data = pd.read_csv(data_path)
        self.scaler = StandardScaler()
        self.models = {}
        
    def preprocess_data(self):
        """Preprocess features and handle missing values"""
        print("Dataset shape:", self.data.shape)
        print("\nColumns:", self.data.columns.tolist())
        print("\nMissing values:\n", self.data.isnull().sum())
        
        # Handle missing values
        self.data = self.data.dropna()
        
        # Define target column
        target_col = 'Y house price of unit area'
        
        # Select feature columns (exclude 'No' as it's just an index)
        feature_cols = [col for col in self.data.columns if col not in ['No', target_col]]
        
        self.X = self.data[feature_cols]
        self.y = self.data[target_col]
        
        print(f"\nFeatures used: {feature_cols}")
        print(f"Target: {target_col}")
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\nTraining set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_models(self):
        """Train Linear Regression and Gradient Boosting models"""
        # Linear Regression
        lr_model = LinearRegression()
        lr_model.fit(self.X_train_scaled, self.y_train)
        self.models['Linear Regression'] = lr_model
        
        # Gradient Boosting
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        gb_model.fit(self.X_train, self.y_train)
        self.models['Gradient Boosting'] = gb_model
        
        print("Models trained successfully!")
        
    def evaluate_models(self):
        """Evaluate models with MAE and RMSE"""
        results = {}
        
        for name, model in self.models.items():
            if name == 'Linear Regression':
                y_pred = model.predict(self.X_test_scaled)
            else:
                y_pred = model.predict(self.X_test)
            
            mae = mean_absolute_error(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            r2 = r2_score(self.y_test, y_pred)
            
            results[name] = {
                'MAE': mae,
                'RMSE': rmse,
                'R2': r2,
                'predictions': y_pred
            }
            
            print(f"\n{name}:")
            print(f"  MAE: ${mae:,.2f}")
            print(f"  RMSE: ${rmse:,.2f}")
            print(f"  R² Score: {r2:.4f}")
        
        self.results = results
        return results
    
    def visualize_results(self):
        """Create visualizations comparing predictions to actual prices"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Predicted vs Actual for both models
        for idx, (name, result) in enumerate(self.results.items()):
            ax = axes[0, idx]
            ax.scatter(self.y_test, result['predictions'], alpha=0.5)
            ax.plot([self.y_test.min(), self.y_test.max()], 
                   [self.y_test.min(), self.y_test.max()], 
                   'r--', lw=2)
            ax.set_xlabel('Actual Price')
            ax.set_ylabel('Predicted Price')
            ax.set_title(f'{name}: Predicted vs Actual')
            ax.grid(True, alpha=0.3)
        
        # Residual plots
        for idx, (name, result) in enumerate(self.results.items()):
            ax = axes[1, idx]
            residuals = self.y_test - result['predictions']
            ax.scatter(result['predictions'], residuals, alpha=0.5)
            ax.axhline(y=0, color='r', linestyle='--', lw=2)
            ax.set_xlabel('Predicted Price')
            ax.set_ylabel('Residuals')
            ax.set_title(f'{name}: Residual Plot')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        print("\nVisualization saved as 'model_evaluation.png'")
        
    def plot_feature_importance(self):
        """Plot feature importance for Gradient Boosting"""
        gb_model = self.models['Gradient Boosting']
        feature_importance = pd.DataFrame({
            'feature': self.X.columns,
            'importance': gb_model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=feature_importance, x='importance', y='feature')
        plt.title('Top 10 Feature Importance (Gradient Boosting)')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("Feature importance plot saved as 'feature_importance.png'")

if __name__ == "__main__":
    # Initialize predictor
    predictor = HousePricePredictor('Real estate.csv')
    
    # Preprocess data
    predictor.preprocess_data()
    
    # Train models
    predictor.train_models()
    
    # Evaluate models
    predictor.evaluate_models()
    
    # Create visualizations
    predictor.visualize_results()
    predictor.plot_feature_importance()
