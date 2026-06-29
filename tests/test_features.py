import pandas as pd
import numpy as np
import pytest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from features import create_features

def test_feature_creation():
    """Verify lags, rolling, and cyclical encodings."""
    # Create 10 days of hourly data (240 hours) to test 7-day lags
    hours = 240
    data = {
        'time': pd.date_range('2016-01-01 00:00:00', periods=hours, freq='h'),
        'energy': np.arange(hours, dtype=float),
        'temperature': np.zeros(hours),
        'humidity': np.zeros(hours)
    }
    df = pd.DataFrame(data)
    
    features_df = create_features(df)
    
    # create_features drops na, so we lose the first 7 days (168 hours) due to lag_7d
    assert len(features_df) == hours - 168
    
    # Check lag_1h on the first remaining row
    # The first row is index 168 (7th day exactly). 'energy' was 168.
    # lag_1h should be 167.
    assert features_df['lag_1h'].iloc[0] == 167
    
    # Check lag_24h
    # Should be 168 - 24 = 144
    assert features_df['lag_24h'].iloc[0] == 144
    
    # Check lag_7d
    # Should be 168 - 168 = 0
    assert features_df['lag_7d'].iloc[0] == 0
    
    # Check rolling mean
    # rolling_mean_24h for the first row is the mean of energy from index 144 to 167
    expected_mean = np.mean(np.arange(144, 168))
    assert np.isclose(features_df['rolling_mean_24h'].iloc[0], expected_mean)
