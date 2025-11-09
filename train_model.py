"""
Model Training Script for EV Price Prediction
This script trains a linear regression model on EV car data
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pickle
import warnings
warnings.filterwarnings('ignore')

def train_ev_model():
    """Train the EV price prediction model"""
    
    # Load data
    print("Loading data...")
    try:
        df = pd.read_csv('EV_cars.csv')
        print(f"✓ Data loaded successfully: {len(df)} records")
    except FileNotFoundError:
        print("❌ Error: EV_cars.csv not found!")
        print("Please ensure the dataset file exists in the project directory.")
        return None
    
    # Select features
    features = ['Battery_Capacity_kWh', 'Efficiency_Wh_per_km', 'Fast_Charging_Power_kW', 
                'Range_km', 'Top_Speed_km_h', 'Acceleration_0_100_km_h_sec']
    
    # Check if all features exist
    available_features = [f for f in features if f in df.columns]
    missing_features = [f for f in features if f not in df.columns]
    
    if missing_features:
        print(f"⚠️ Warning: Missing features: {missing_features}")
        print(f"Using available features: {available_features}")
    
    if len(available_features) < 3:
        print("❌ Error: Not enough features available for training!")
        return None
    
    # Get target variable
    if 'Price_USD' in df.columns:
        target = 'Price_USD'
    else:
        # Assume last column is price
        target = df.select_dtypes(include=[np.number]).columns[-1]
        print(f"Using '{target}' as target variable")
    
    # Prepare data
    X = df[available_features]
    y = df[target]
    
    # Remove rows with missing values
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]
    
    print(f"✓ Data prepared: {len(X)} samples after removing missing values")
    
    if len(X) < 10:
        print("❌ Error: Not enough data for training!")
        return None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"✓ Data split: {len(X_train)} training samples, {len(X_test)} test samples")
    
    # Train model
    print("Training model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("✓ Model trained successfully!")
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # Display results
    print("\n" + "="*50)
    print("MODEL PERFORMANCE METRICS")
    print("="*50)
    print(f"\nTraining Set:")
    print(f"  R² Score:  {train_r2:.4f}")
    print(f"  MAE:       ${train_mae:,.2f}")
    print(f"  RMSE:      ${train_rmse:,.2f}")
    
    print(f"\nTest Set:")
    print(f"  R² Score:  {test_r2:.4f}")
    print(f"  MAE:       ${test_mae:,.2f}")
    print(f"  RMSE:      ${test_rmse:,.2f}")
    
    # Feature importance (coefficients)
    print(f"\nFeature Coefficients:")
    for feature, coef in zip(available_features, model.coef_):
        print(f"  {feature:30s}: {coef:10.2f}")
    print(f"  {'Intercept':30s}: {model.intercept_:10.2f}")
    
    # Save model
    model_filename = 'ev_price_model.pkl'
    with open(model_filename, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Model saved to {model_filename}")
    print("="*50)
    
    return model

if __name__ == "__main__":
    print("="*50)
    print("EV PRICE PREDICTION MODEL TRAINING")
    print("="*50)
    print()
    
    model = train_ev_model()
    
    if model:
        print("\n✅ Training completed successfully!")
    else:
        print("\n❌ Training failed!")

