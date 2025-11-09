"""
Sample Dataset Generator for EV Price Prediction
This script generates a sample EV_cars.csv dataset for testing
"""

import pandas as pd
import numpy as np

def generate_sample_data(n_samples=100):
    """Generate sample EV car data"""
    
    np.random.seed(42)
    
    # Generate realistic EV data
    data = {
        'Battery_Capacity_kWh': np.random.normal(75, 20, n_samples).clip(30, 150),
        'Efficiency_Wh_per_km': np.random.normal(180, 30, n_samples).clip(120, 250),
        'Fast_Charging_Power_kW': np.random.normal(150, 50, n_samples).clip(50, 350),
        'Range_km': np.random.normal(400, 100, n_samples).clip(200, 700),
        'Top_Speed_km_h': np.random.normal(180, 30, n_samples).clip(120, 250),
        'Acceleration_0_100_km_h_sec': np.random.normal(5.5, 1.5, n_samples).clip(2.5, 10)
    }
    
    # Calculate price based on features (with some randomness)
    # Price formula: base price + feature contributions + noise
    base_price = 30000
    price = (
        base_price +
        data['Battery_Capacity_kWh'] * 200 +  # Battery contributes to price
        data['Range_km'] * 50 +  # Range contributes
        data['Top_Speed_km_h'] * 100 +  # Speed contributes
        (12 - data['Acceleration_0_100_km_h_sec']) * 2000 +  # Faster = more expensive
        data['Fast_Charging_Power_kW'] * 50 +  # Fast charging contributes
        np.random.normal(0, 10000, n_samples)  # Random noise
    )
    
    # Ensure price is positive and reasonable
    data['Price_USD'] = price.clip(20000, 150000)
    
    # Round values
    data['Battery_Capacity_kWh'] = data['Battery_Capacity_kWh'].round(1)
    data['Efficiency_Wh_per_km'] = data['Efficiency_Wh_per_km'].round(1)
    data['Fast_Charging_Power_kW'] = data['Fast_Charging_Power_kW'].round(1)
    data['Range_km'] = data['Range_km'].round(0)
    data['Top_Speed_km_h'] = data['Top_Speed_km_h'].round(0)
    data['Acceleration_0_100_km_h_sec'] = data['Acceleration_0_100_km_h_sec'].round(1)
    data['Price_USD'] = data['Price_USD'].round(0)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv('EV_cars.csv', index=False)
    
    print(f"✓ Generated {n_samples} sample EV records")
    print(f"✓ Saved to EV_cars.csv")
    print(f"\nDataset Preview:")
    print(df.head())
    print(f"\nDataset Statistics:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    print("="*50)
    print("EV SAMPLE DATA GENERATOR")
    print("="*50)
    print()
    
    n_samples = int(input("Enter number of samples to generate (default 100): ") or "100")
    
    df = generate_sample_data(n_samples)
    
    print("\n✅ Sample dataset generated successfully!")
    print("You can now train the model using: python train_model.py")

