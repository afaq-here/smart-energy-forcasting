import pandas as pd
import numpy as np
import os
import joblib
import optuna
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def get_feature_columns(horizon_type):
    """Return feature list based on horizon type."""
    base_features = [
        'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 
        'month_sin', 'month_cos', 'is_weekend',
        'temperature', 'humidity',
        'lag_24h', 'lag_7d'
    ]
    if horizon_type == '1h':
        # Can use recent history
        return base_features + ['lag_1h', 'rolling_mean_24h']
    else:
        # 1-day ahead cannot use data from the last 23 hours
        return base_features

def optimize_and_train_lgbm(X_train, y_train, X_val, y_val):
    """Use Optuna to find best hyperparameters for LightGBM and train it."""
    print("Tuning and training LightGBM with Optuna...")
    
    def objective(trial):
        param = {
            'objective': 'regression',
            'metric': 'rmse',
            'verbosity': -1,
            'boosting_type': 'gbdt',
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.1, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        }
        
        gbm = lgb.LGBMRegressor(**param, n_estimators=100, random_state=42)
        gbm.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        
        preds = gbm.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        return rmse

    study = optuna.create_study(direction='minimize')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=20)
    
    print(f"Best params: {study.best_params}")
    
    best_model = lgb.LGBMRegressor(**study.best_params, n_estimators=100, random_state=42)
    best_model.fit(X_train, y_train)
    return best_model

def train_models():
    os.makedirs('models', exist_ok=True)
    
    print("Loading data...")
    train_df = pd.read_parquet('data/processed/train.parquet')
    val_df = pd.read_parquet('data/processed/val.parquet')
    test_df = pd.read_parquet('data/processed/test.parquet')
    
    # We are predicting 'energy'
    target = 'energy'
    
    for horizon in ['1h', '1d']:
        print(f"\n--- Training {horizon} models ---")
        features = get_feature_columns(horizon)
        
        # Prepare datasets
        # For 1d, target is still 'energy' at time t. The features for 1d don't include lag_1h.
        # This naturally means predicting energy at t using only data available at t-24.
        X_train = train_df[features]
        y_train = train_df[target]
        X_val = val_df[features]
        y_val = val_df[target]
        
        # 1. Linear Regression (Baseline)
        print("Training Linear Regression...")
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        
        if horizon == '1h':
            # Save LR baseline
            joblib.dump(lr, 'models/linear_regression.pkl')
            
        # 2. LightGBM
        print("Tuning and training LightGBM...")
        lgbm_best = optimize_and_train_lgbm(X_train, y_train, X_val, y_val)
        
        # Save LGBM model
        joblib.dump(lgbm_best, f'models/lgbm_{horizon}.pkl')
        
        # Extract metadata
        import datetime
        metadata = {
            'training_date': datetime.datetime.now().isoformat(),
            'features': features,
            'horizon': horizon
        }
        # We will save comprehensive metadata later in evaluate.py
        
    print("Models trained and saved successfully.")

if __name__ == '__main__':
    train_models()
