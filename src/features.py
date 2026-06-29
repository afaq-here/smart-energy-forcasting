import pandas as pd
import numpy as np
import os

def create_features(df):
    """Generate features for energy forecasting."""
    df = df.copy()
    
    # Sort by time just in case
    df = df.sort_values('time')
    
    # Time-based features
    df['hour_of_day'] = df['time'].dt.hour
    df['day_of_week'] = df['time'].dt.dayofweek
    df['month'] = df['time'].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Cyclical encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Lags (since frequency is 1 hour, shift by hours)
    df['lag_1h'] = df['energy'].shift(1)
    df['lag_24h'] = df['energy'].shift(24)
    df['lag_7d'] = df['energy'].shift(24 * 7)
    
    # Rolling mean
    df['rolling_mean_24h'] = df['energy'].shift(1).rolling(window=24, min_periods=1).mean()
    
    # We must drop rows with NaN values created by lag_7d (which will drop the first 7 days)
    df = df.dropna().reset_index(drop=True)
    
    return df

def train_val_test_split(df):
    """Chronological split 70% train, 15% val, 15% test."""
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    return train_df, val_df, test_df

def main():
    os.makedirs('data/processed', exist_ok=True)
    
    # Load clean data
    if not os.path.exists('data/processed/clean_energy_data.parquet'):
        print("clean_energy_data.parquet not found. Please run data_pipeline.py first.")
        return
        
    df = pd.read_parquet('data/processed/clean_energy_data.parquet')
    
    # Create features
    features_df = create_features(df)
    
    # Split
    train_df, val_df, test_df = train_val_test_split(features_df)
    
    # Save splits
    train_df.to_parquet('data/processed/train.parquet', index=False)
    val_df.to_parquet('data/processed/val.parquet', index=False)
    test_df.to_parquet('data/processed/test.parquet', index=False)
    
    print(f"Features created and data split chronologically.")
    print(f"Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")

if __name__ == '__main__':
    main()
