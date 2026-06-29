import sqlite3
import pandas as pd
import os

DB_PATH = 'data/energy_data.db'

def init_db():
    """Initializes the SQLite database with the required tables."""
    os.makedirs('data', exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Table for storing raw or processed input data alongside predictions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT,
            energy REAL,
            temperature REAL,
            humidity REAL,
            predicted_1h REAL,
            predicted_1d REAL,
            inserted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def insert_predictions(df):
    """Inserts a pandas DataFrame of predictions into the database."""
    if df.empty:
        return
        
    conn = sqlite3.connect(DB_PATH)
    
    # Ensure DataFrame matches columns, filling missing with None/NaN
    cols = ['time', 'energy', 'temperature', 'humidity', 'predicted_1h', 'predicted_1d']
    insert_df = pd.DataFrame()
    for col in cols:
        if col in df.columns:
            if col == 'time':
                insert_df[col] = df[col].astype(str)
            else:
                insert_df[col] = df[col]
        else:
            insert_df[col] = None
            
    insert_df.to_sql('predictions', conn, if_exists='append', index=False)
    conn.close()

def get_recent_predictions(limit=100):
    """Retrieves the most recent predictions from the database."""
    if not os.path.exists(DB_PATH):
        return pd.DataFrame()
        
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f'SELECT * FROM predictions ORDER BY inserted_at DESC LIMIT {limit}', conn)
    conn.close()
    return df

if __name__ == "__main__":
    init_db()
    print("Database initialized.")
