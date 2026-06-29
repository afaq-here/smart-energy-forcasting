import pandas as pd
import numpy as np
import requests
from ucimlrepo import fetch_ucirepo
import os

def fetch_energy_data():
    """Fetch UCI Appliances Energy Prediction dataset."""
    print("Fetching UCI dataset...")
    import time
    for attempt in range(5):
        try:
            ds = fetch_ucirepo(id=374)
            X = ds.data.features
            y = ds.data.targets
            df = pd.concat([X, y], axis=1)
            return df
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(2)
            
    raise Exception("Failed to fetch UCI dataset after 5 attempts.")

def fetch_weather_data(start_date, end_date):
    """Fetch hourly weather data from Open-Meteo for Belgium (Brussels approximate)."""
    print(f"Fetching Open-Meteo data from {start_date} to {end_date}...")
    url = f"https://archive-api.open-meteo.com/v1/archive?latitude=50.85&longitude=4.35&start_date={start_date}&end_date={end_date}&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation&timezone=auto"
    response = requests.get(url)
    response.raise_for_status()
    data = response.json()
    
    weather_df = pd.DataFrame(data['hourly'])
    weather_df['time'] = pd.to_datetime(weather_df['time'])
    weather_df = weather_df.rename(columns={
        'temperature_2m': 'temperature',
        'relative_humidity_2m': 'humidity',
        'wind_speed_10m': 'wind_speed'
    })
    return weather_df

def process_data(energy_df, weather_df):
    """Clean and merge datasets."""
    print("Processing and merging data...")
    report = []
    
    initial_rows = len(energy_df)
    report.append(f"- **Initial energy rows:** {initial_rows}")
    
    # Ensure date column is datetime
    if 'date' in energy_df.columns:
        # Fix missing spaces in date strings (e.g. 2016-01-1117:00:00)
        energy_df['date'] = energy_df['date'].astype(str).str.replace(r'^(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})$', r'\1 \2', regex=True)
        energy_df['date'] = pd.to_datetime(energy_df['date'])
    else:
        # Fallback if there's no date column but index is date
        if isinstance(energy_df.index, pd.DatetimeIndex):
            energy_df['date'] = energy_df.index
        else:
            raise ValueError("No 'date' column found in energy dataset.")
            
    energy_df = energy_df.sort_values('date')
    energy_df = energy_df.drop_duplicates(subset=['date'])
    report.append(f"- **Rows after deduplication:** {len(energy_df)}")
    
    # Rename target column to 'energy' if it's Appliances
    if 'Appliances' in energy_df.columns:
        energy_df = energy_df.rename(columns={'Appliances': 'energy'})
    
    # Resample energy data to hourly
    # First set index to date
    energy_df.set_index('date', inplace=True)
    
    # Calculate initial missing values percentage before resampling
    missing_before = energy_df['energy'].isna().mean() * 100
    report.append(f"- **Missing energy percentage (raw):** {missing_before:.2f}%")
    
    # Resample to hourly. Use mean for continuous variables.
    energy_hourly = energy_df.resample('1h').mean()
    report.append(f"- **Rows after hourly resampling:** {len(energy_hourly)}")
    
    # Interpolate small gaps (up to 3 hours)
    energy_hourly['energy'] = energy_hourly['energy'].interpolate(method='linear', limit=3)
    
    # Drop rows that are still NaN in energy (longer gaps)
    remaining_nan = energy_hourly['energy'].isna().sum()
    report.append(f"- **Rows dropped due to >3h gaps:** {remaining_nan}")
    energy_hourly = energy_hourly.dropna(subset=['energy'])
    
    # Remove outliers using rolling median + IQR
    # Window of 7 days (168 hours)
    rolling_median = energy_hourly['energy'].rolling(window=168, center=True, min_periods=1).median()
    rolling_q1 = energy_hourly['energy'].rolling(window=168, center=True, min_periods=1).quantile(0.25)
    rolling_q3 = energy_hourly['energy'].rolling(window=168, center=True, min_periods=1).quantile(0.75)
    rolling_iqr = rolling_q3 - rolling_q1
    
    upper_bound = rolling_median + 3 * rolling_iqr
    lower_bound = rolling_median - 3 * rolling_iqr
    
    # We will cap outliers to bounds rather than dropping to preserve sequence, 
    # but the instructions say "Remove outliers using IQR or z-score within rolling windows".
    # Since we need to keep time series continuous for lag features, 
    # replacing them with bounds or interpolating is better than dropping, 
    # but let's drop them and interpolate them back.
    
    outliers = (energy_hourly['energy'] > upper_bound) | (energy_hourly['energy'] < lower_bound)
    num_outliers = outliers.sum()
    report.append(f"- **Outliers removed (and interpolated):** {num_outliers} ({(num_outliers/len(energy_hourly))*100:.2f}%)")
    
    energy_hourly.loc[outliers, 'energy'] = np.nan
    energy_hourly['energy'] = energy_hourly['energy'].interpolate(method='linear', limit=5)
    energy_hourly = energy_hourly.dropna(subset=['energy'])
    
    # Merge with weather data
    energy_hourly = energy_hourly.reset_index()
    energy_hourly = energy_hourly.rename(columns={'date': 'time'})
    weather_df['time'] = pd.to_datetime(weather_df['time'])
    
    # Align timezones if needed. The open-meteo data is usually local or UTC.
    # The UCI dataset is from Belgium (local time). If Open-Meteo was queried with timezone=auto, it matches.
    # Both are tz-naive usually, or we make them naive.
    if energy_hourly['time'].dt.tz is not None:
        energy_hourly['time'] = energy_hourly['time'].dt.tz_localize(None)
    if weather_df['time'].dt.tz is not None:
        weather_df['time'] = weather_df['time'].dt.tz_localize(None)
        
    merged = pd.merge(energy_hourly, weather_df[['time', 'temperature', 'humidity', 'wind_speed', 'precipitation']], 
                      on='time', how='inner')
                      
    report.append(f"- **Final rows after merging with weather:** {len(merged)}")
    
    return merged, "\n".join(report)

def main():
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    energy_df = fetch_energy_data()
    
    # Ensure 'date' exists
    if 'date' not in energy_df.columns:
        if isinstance(energy_df.index, pd.DatetimeIndex):
            energy_df['date'] = energy_df.index
            
    if 'date' in energy_df.columns:
        energy_df['date'] = energy_df['date'].astype(str).str.replace(r'^(\d{4}-\d{2}-\d{2})(\d{2}:\d{2}:\d{2})$', r'\1 \2', regex=True)
            
    start_date = pd.to_datetime(energy_df['date']).min().strftime('%Y-%m-%d')
    end_date = pd.to_datetime(energy_df['date']).max().strftime('%Y-%m-%d')
    
    weather_df = fetch_weather_data(start_date, end_date)
    
    clean_data, report_content = process_data(energy_df, weather_df)
    
    clean_data.to_parquet('data/processed/clean_energy_data.parquet', index=False)
    
    with open('reports/data_quality_report.md', 'w') as f:
        f.write("# Data Quality Report\n\n")
        f.write(report_content)
        
    print("Data pipeline completed successfully.")

if __name__ == '__main__':
    main()
