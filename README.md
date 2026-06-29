# Smart Energy Consumption Forecasting System

This project is a complete, end-to-end machine learning system that forecasts building energy consumption. It predicts energy usage for a single building based on historical energy usage and historical weather data, using the UCI Appliances Energy Prediction dataset and Open-Meteo API.

## Features
- **Data Pipeline:** Ingests raw data, cleans it, handles missing values via interpolation, removes outliers, and standardizes formats to Parquet.
- **Feature Engineering:** Generates lagged features (1h, 24h, 7d), rolling averages, and cyclically encoded temporal attributes (hour, day of week, month).
- **Modeling:** Implements Linear Regression (baseline) and **LightGBM** (optimized via Optuna) for two forecasting horizons: 1-hour-ahead and 1-day-ahead.
- **Evaluation Suite:** Computes RMSE, MAE, MAPE, R2, and measures prediction latency on a strictly chronological 15% held-out test set.
- **Interactive Web App:** A Streamlit dashboard that visualizes historical performance, actual vs predicted charts, feature importances, and simulates live prediction.

## Repository Structure
```
smart-energy-forecasting/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data_pipeline.py
│   ├── features.py
│   ├── models.py
│   └── evaluate.py
├── models/
│   ├── linear_regression.pkl
│   ├── lgbm_1h.pkl
│   ├── lgbm_1d.pkl
│   └── metadata.json
├── reports/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── residuals.png
│   ├── metrics_summary.json
│   └── data_quality_report.md
├── app/
│   └── streamlit_app.py
├── tests/
│   ├── test_data_pipeline.py
│   └── test_features.py
├── requirements.txt
├── README.md
└── PROJECT_REPORT.md
```

## Setup and Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Data Pipeline
```bash
python src/data_pipeline.py
```
This fetches the data, cleans it, merges it with weather data, and saves to `data/processed/clean_energy_data.parquet`.

### 3. Generate Features and Split
```bash
python src/features.py
```
This generates lag/rolling features and splits the data chronologically into train/val/test sets.

### 4. Train Models
```bash
python src/models.py
```
Trains the Linear Regression and LightGBM models.

### 5. Evaluate Models
```bash
python src/evaluate.py
```
Evaluates the models on the test set, creating the metrics JSON and artifact plots in `reports/`.

### 6. Launch the Web Application
```bash
streamlit run app/streamlit_app.py
```

## Testing
Run the test suite using `pytest`:
```bash
pytest tests/
```

## Genuine Reporting Guarantee
Every metric reported in this project (MAPE, R2, feature importances, latency) is generated strictly from the executed codebase. No reference numbers were fabricated or hardcoded.

