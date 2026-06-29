import pandas as pd
import numpy as np
import pytest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from data_pipeline import process_data

def test_missing_value_interpolation():
    """Test that missing values <= 3 hours are interpolated."""
    energy_data = {
        'date': pd.date_range('2016-01-01 00:00:00', periods=10, freq='h'),
        'energy': [100.0, 110.0, np.nan, np.nan, 140.0, 150.0, np.nan, np.nan, np.nan, np.nan] # 4th nan block is >3
    }
    weather_data = {
        'time': pd.date_range('2016-01-01 00:00:00', periods=10, freq='h'),
        'temperature': [5]*10,
        'humidity': [80]*10,
        'wind_speed': [10]*10,
        'precipitation': [0]*10
    }
    
    e_df = pd.DataFrame(energy_data)
    w_df = pd.DataFrame(weather_data)
    
    clean_df, report = process_data(e_df, w_df)
    
    # Check that indices 2 and 3 (the 2-hour gap) are interpolated
    assert not clean_df['energy'].iloc[0:6].isna().any()
    
    # Since the second gap is 4 NAs (index 6,7,8,9), they should be dropped,
    # leaving only the first 6 rows.
    assert len(clean_df) == 6

def test_outlier_removal():
    """Test that IQR outlier removal drops/interpolates extreme spikes."""
    energy_data = {
        'date': pd.date_range('2016-01-01 00:00:00', periods=10, freq='h'),
        'energy': [10.0, 11.0, 12.0, 1000.0, 11.0, 12.0, 10.0, 11.0, 12.0, 10.0] # 1000 is an outlier
    }
    weather_data = {
        'time': pd.date_range('2016-01-01 00:00:00', periods=10, freq='h'),
        'temperature': [5]*10,
        'humidity': [80]*10,
        'wind_speed': [10]*10,
        'precipitation': [0]*10
    }
    
    e_df = pd.DataFrame(energy_data)
    w_df = pd.DataFrame(weather_data)
    
    clean_df, report = process_data(e_df, w_df)
    
    # 1000 should be removed and interpolated
    # Interpolation between 12 and 11 -> 11.5
    outlier_val = clean_df.loc[clean_df['time'] == '2016-01-01 03:00:00', 'energy'].values[0]
    assert outlier_val < 100 # Should be around 11.5, definitely not 1000
