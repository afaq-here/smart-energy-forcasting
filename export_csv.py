import pandas as pd
import os

def export_real_data():
    parquet_path = 'data/processed/clean_energy_data.parquet'
    csv_path = 'sample_real_bulk_data.csv'
    
    if os.path.exists(parquet_path):
        df = pd.read_parquet(parquet_path)
        # Select only the exact columns needed for a clean upload
        export_df = df[['time', 'energy', 'temperature', 'humidity']]
        export_df.to_csv(csv_path, index=False)
        print(f"Successfully exported {len(export_df)} rows of real data to {csv_path}")
    else:
        print("Parquet file not found.")

if __name__ == "__main__":
    export_real_data()
