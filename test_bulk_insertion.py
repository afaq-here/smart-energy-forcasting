import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys
sys.path.append(os.path.abspath('.'))
from src.features import create_features
from src.database import insert_predictions
import joblib

def generate_and_insert():
    print("Generating 5000 rows of massive dummy data...")
    # Generate 5000 hours of data starting from 2026-01-01
    start_date = datetime(2026, 1, 1)
    dates = [start_date + timedelta(hours=i) for i in range(5000)]
    
    # Generate realistic looking data
    np.random.seed(42)
    energy = np.random.normal(loc=100, scale=30, size=5000)
    energy = np.clip(energy, 20, 200) # Ensure no negative energy
    
    # Simulate diurnal temperature
    hours = np.array([d.hour for d in dates])
    temperature = 15 + 10 * np.sin((hours - 8) * np.pi / 12) + np.random.normal(0, 2, 5000)
    humidity = np.clip(np.random.normal(loc=60, scale=15, size=5000), 20, 100)
    
    df = pd.DataFrame({
        'time': dates,
        'energy': energy,
        'temperature': temperature,
        'humidity': humidity
    })
    
    print("Saving to dummy_bulk_data.csv just in case you want to use it in Streamlit...")
    df.to_csv("dummy_bulk_data.csv", index=False)
    
    print("Simulating the Streamlit Bulk Data Processing logic...")
    df['time'] = pd.to_datetime(df['time'])
    
    # Feature engineering
    print("Extracting features...")
    df_features = create_features(df)
    df_features = df_features.dropna().reset_index()
    
    # Load Models
    print("Loading LightGBM models...")
    import json
    with open('models/metadata.json', 'r') as f:
         metadata = json.load(f)
         
    model_1h = joblib.load('models/lgbm_1h.pkl')
    model_1d = joblib.load('models/lgbm_1d.pkl')
    
    features_1h = metadata['LightGBM (1h)']['features']
    features_1d = metadata['LightGBM (1d)']['features']
    
    print("Running bulk predictions...")
    df_features['predicted_1h'] = model_1h.predict(df_features[features_1h])
    df_features['predicted_1d'] = model_1d.predict(df_features[features_1d])
    
    print("Inserting into SQLite Database...")
    insert_predictions(df_features)
    print(f"Success! Inserted {len(df_features)} predicted records into the database.")
    
    import sqlite3
    conn = sqlite3.connect('data/energy_data.db')
    count = pd.read_sql("SELECT COUNT(*) as c FROM predictions", conn).iloc[0]['c']
    print(f"Total rows currently in SQLite Database: {count}")

if __name__ == "__main__":
    generate_and_insert()
