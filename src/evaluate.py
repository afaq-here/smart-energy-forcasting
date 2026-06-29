import pandas as pd
import numpy as np
import os
import time
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def calculate_mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100

def measure_latency(model, X, n_iters=100):
    latencies = []
    # Take a single row
    single_row = X.iloc[[0]]
    
    # Warmup
    model.predict(single_row)
    
    for _ in range(n_iters):
        start = time.perf_counter()
        model.predict(single_row)
        end = time.perf_counter()
        latencies.append((end - start) * 1000) # ms
        
    return np.mean(latencies), np.percentile(latencies, 95)

def evaluate_models():
    os.makedirs('reports', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    print("Loading test data...")
    test_df = pd.read_parquet('data/processed/test.parquet')
    
    # Need get_feature_columns from models
    import sys
    sys.path.append('src')
    from models import get_feature_columns
    
    models_to_eval = {
        'Linear Regression (1h)': ('models/linear_regression.pkl', '1h'),
        'LightGBM (1h)': ('models/lgbm_1h.pkl', '1h'),
        'LightGBM (1d)': ('models/lgbm_1d.pkl', '1d')
    }
    
    metrics = {}
    metadata = {}
    
    # Setup for plotting
    fig_actual_pred, ax_ap = plt.subplots(figsize=(15, 6))
    fig_resid, ax_resid = plt.subplots(figsize=(15, 6))
    
    # Plot actuals first (last 100 hours to make it readable)
    plot_idx = test_df.index[-100:]
    ax_ap.plot(test_df['time'].loc[plot_idx], test_df['energy'].loc[plot_idx], label='Actual', color='black', linewidth=2)
    
    feature_importances = {}
    
    for model_name, (model_path, horizon) in models_to_eval.items():
        if not os.path.exists(model_path):
            continue
            
        print(f"Evaluating {model_name}...")
        model = joblib.load(model_path)
        features = get_feature_columns(horizon)
        
        X_test = test_df[features]
        y_test = test_df['energy']
        
        preds = model.predict(X_test)
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        mape = calculate_mape(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        mean_lat, p95_lat = measure_latency(model, X_test)
        
        metrics[model_name] = {
            'RMSE': float(rmse),
            'MAE': float(mae),
            'MAPE': float(mape),
            'Accuracy': float(100.0 - mape),
            'R2': float(r2),
            'Latency_Mean_ms': float(mean_lat),
            'Latency_P95_ms': float(p95_lat)
        }
        
        # Plotting predicted
        ax_ap.plot(test_df['time'].loc[plot_idx], preds[-100:], label=f'Pred {model_name}', alpha=0.8)
        
        # Residuals
        sns.kdeplot(y_test - preds, ax=ax_resid, label=model_name)
        
        # Feature importances for LightGBM
        if 'LightGBM' in model_name:
            importances = model.feature_importances_
            feature_importances[model_name] = {f: float(i) for f, i in zip(features, importances)}
            
            # Save to metadata
            import datetime
            metadata[model_name] = {
                'training_date': datetime.datetime.now().isoformat(),
                'features': features,
                'horizon': horizon,
                'feature_importance': feature_importances[model_name],
                'metrics': metrics[model_name]
            }

    # Formatting actual vs pred plot
    ax_ap.set_title('Actual vs Predicted Energy Usage (Last 100 Hours of Test Set)')
    ax_ap.set_xlabel('Time')
    ax_ap.set_ylabel('Energy')
    ax_ap.legend()
    fig_actual_pred.tight_layout()
    fig_actual_pred.savefig('reports/actual_vs_predicted.png')
    
    # Formatting residual plot
    ax_resid.set_title('Residuals Distribution (Actual - Predicted)')
    ax_resid.set_xlabel('Error')
    ax_resid.set_ylabel('Density')
    ax_resid.legend()
    fig_resid.tight_layout()
    fig_resid.savefig('reports/residuals.png')
    
    # Feature importance plot
    if feature_importances:
        # Plot for LightGBM 1h as primary
        rf_1h_name = 'LightGBM (1h)'
        if rf_1h_name in feature_importances:
            fi = pd.Series(feature_importances[rf_1h_name]).sort_values(ascending=True)
            plt.figure(figsize=(10, 8))
            fi.plot(kind='barh')
            plt.title('Feature Importances (LightGBM 1h-ahead)')
            plt.tight_layout()
            plt.savefig('reports/feature_importance.png')
            
    # Save JSONs
    with open('reports/metrics_summary.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    with open('models/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("Evaluation completed. Reports and metadata generated.")

if __name__ == '__main__':
    evaluate_models()
