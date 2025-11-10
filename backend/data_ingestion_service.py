# data_ingestion_service.py
import time
from datetime import datetime
import yfinance as yf
import pandas as pd
from data_pipeline import get_db_connection

# --- Configuration ---
TICKERS_TO_TRACK = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'BTC-USD']
# Use '1d' for daily, '60m' for hourly
DATA_INTERVAL = '1d' 
# How far back to fetch? yfinance handles fetching only new data efficiently.
# We fetch 5 days just to be safe and fill any gaps.
FETCH_PERIOD = "5d" 

def fetch_and_store(ticker, interval, period, collections):
    """Fetches new data for a single ticker and stores it."""
    try:
        print(f"Fetching {interval} data for {ticker} (period: {period})")
        hist_data = yf.Ticker(ticker).history(period=period, interval=interval)
        
        if hist_data.empty:
            print(f"No new data found for {ticker}.")
            return 0
        
        hist_data.reset_index(inplace=True)
        # Ensure correct column name for MongoDB
        if 'Datetime' in hist_data.columns:
            hist_data.rename(columns={'Datetime': 'Date'}, inplace=True)
        if 'Date' not in hist_data.columns:
             # Handle other date column names if necessary
             date_col = hist_data.columns[0]
             print(f"Warning: 'Date' column not found. Using '{date_col}' as date.")
             hist_data.rename(columns={date_col: 'Date'}, inplace=True)

        
        records = hist_data.to_dict('records')
        count = 0
        
        for record in records:
            record['ticker'] = ticker
            # Use date and ticker as a unique key (upsert)
            result = collections['historical_prices'].update_one(
                {'Date': record['Date'], 'ticker': ticker},
                {'$set': record},
                upsert=True
            )
            if result.upserted_id:
                count += 1
        
        print(f"Stored {count} new records for {ticker}.")
        return count
        
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return 0

def run_ingestion_service():
    """Main loop for the data ingestion service."""
    print("Starting Data Ingestion Service...")
    db, collections = get_db_connection()
    if db is None:
        print("Cannot connect to MongoDB. Exiting.")
        return

    while True:
        print(f"\n--- Running ingestion cycle at {datetime.now()} ---")
        total_new_records = 0
        for ticker in TICKERS_TO_TRACK:
            total_new_records += fetch_and_store(
                ticker, 
                DATA_INTERVAL, 
                FETCH_PERIOD, 
                collections
            )
        
        print(f"Ingestion cycle complete. Added {total_new_records} total new records.")
        
        # Wait for the next cycle
        wait_hours = 24 if DATA_INTERVAL == '1d' else 1
        print(f"Sleeping for {wait_hours} hours...")
        time.sleep(wait_hours * 60 * 60) # Sleep for 24 hours or 1 hour

if __name__ == "__main__":
    run_ingestion_service()