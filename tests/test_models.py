import pandas as pd
import numpy as np
import pytest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from models import get_feature_columns

def test_feature_columns_leakage():
    """Ensure 1-day model does not use features from < 24 hours ago."""
    features_1d = get_feature_columns('1d')
    
    assert 'lag_1h' not in features_1d, "Leakage: lag_1h used in 1d model"
    assert 'rolling_mean_24h' not in features_1d, "Leakage: rolling_mean_24h used in 1d model"
    
    # Check that appropriate lags are used
    assert 'lag_24h' in features_1d
    assert 'lag_7d' in features_1d
    assert 'hour_sin' in features_1d
    assert 'temperature' in features_1d

def test_metrics_generation():
    """Dummy integration test checking if metrics summary is well-formed if it exists."""
    import json
    
    metrics_path = 'reports/metrics_summary.json'
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            data = json.load(f)
            
        assert 'Linear Regression (1h)' in data
        assert 'Random Forest (1h)' in data
        
        rf_metrics = data['Random Forest (1h)']
        assert 'RMSE' in rf_metrics
        assert 'MAE' in rf_metrics
        assert 'MAPE' in rf_metrics
        assert 'R2' in rf_metrics
        assert 'Latency_Mean_ms' in rf_metrics
