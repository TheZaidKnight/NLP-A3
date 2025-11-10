# training_evaluation_service.py
import time
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import os
from data_pipeline import get_db_connection
from models import (
    get_arima_forecast, get_lstm_forecast, get_gru_forecast, 
    get_moving_average_forecast, get_ensemble_forecast, get_model_metrics
)
from config import Config

# --- Configuration ---
TICKERS_TO_TRACK = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'BTC-USD']
# Use '1d' for daily, '60m' for hourly
DATA_INTERVAL = '1d'
# How much historical data to use for training
TRAINING_HISTORY_DAYS = 180
# How far to forecast
FORECAST_HORIZON = 7 # 7 days
# Base directory to save model artifacts
ARTIFACTS_BASE_DIR = "model_artifacts"
# Simple portfolio strategy threshold
STRATEGY_BUY_THRESHOLD = 1.02  # Buy if forecast is > 2% above current price
STRATEGY_SELL_THRESHOLD = 0.98 # Sell if forecast is < 2% below current price

db, collections = get_db_connection()

def initialize_portfolio():
    """Sets up the initial portfolio if it doesn't exist."""
    if collections['portfolio'].count_documents({}) == 0:
        print("Initializing new portfolio...")
        collections['portfolio'].insert_one({
            'ticker': 'CASH',
            'quantity': Config.PORTFOLIO_STARTING_CASH,
            'current_price': 1.0
        })
        collections['portfolio_history'].insert_one({
            'timestamp': datetime.utcnow(),
            'total_value': Config.PORTFOLIO_STARTING_CASH,
            'holdings': [{'ticker': 'CASH', 'quantity': Config.PORTFOLIO_STARTING_CASH}]
        })

def run_continuous_evaluation(ticker):
    """
    Compares yesterday's forecast with today's actual price and saves metrics.
    (A3 Task 2: Continuous Evaluation)
    """
    print(f"Running continuous evaluation for {ticker}...")
    try:
        # 1. Get today's actual prices
        # We look for data from the last 2 days to find the most recent closing price
        today_marker = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        start_date = today_marker - timedelta(days=2)
        
        actual_data_cursor = collections['historical_prices'].find(
            {'ticker': ticker, 'Date': {'$gte': start_date}}
        ).sort('Date', -1).limit(1)
        
        actual_data = list(actual_data_cursor)
        if not actual_data:
            print(f"No recent ground-truth data found for {ticker} to evaluate.")
            return
        
        actual_price = actual_data[0]['Close']
        actual_date = actual_data[0]['Date']
        
        # 2. Find the forecast *for* today (which was made *yesterday*)
        forecast_data = collections['predictions'].find_one(
            {'ticker': ticker, 'forecast_for_date': actual_date}
        )
        
        if not forecast_data:
            print(f"No prediction found for {ticker} for date {actual_date}.")
            return
            
        # 3. Calculate metrics
        metrics_doc = {
            'ticker': ticker,
            'evaluation_timestamp': datetime.utcnow(),
            'actual_date': actual_date,
            'actual_price': actual_price,
            'model_metrics': {}
        }
        
        all_models_present = True
        for model_name, model_data in forecast_data['models'].items():
            if 'forecast_price' not in model_data:
                all_models_present = False
                continue
            
            pred_price = model_data['forecast_price']
            metrics = get_model_metrics([actual_price], [pred_price])
            metrics_doc['model_metrics'][model_name] = {
                'forecast_price': pred_price,
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'MAPE': metrics['MAPE']
            }
        
        if not all_models_present:
            print("Warning: Some models were missing 'forecast_price'.")
            
        # 4. Save to monitoring_metrics
        collections['monitoring_metrics'].insert_one(metrics_doc)
        print(f"Saved evaluation metrics for {ticker} for {actual_date}.")
        
    except Exception as e:
        print(f"Error during continuous evaluation for {ticker}: {e}")


def run_adaptive_training_and_forecasting(ticker):
    """
    Loads, fine-tunes, and saves new models, then generates new forecasts.
    (A3 Task 1: Adaptive Learning)
    """
    print(f"Running adaptive training for {ticker}...")
    
    # 1. Get historical data for training
    data_cursor = collections['historical_prices'].find(
        {'ticker': ticker}
    ).sort('Date', -1).limit(TRAINING_HISTORY_DAYS)
    
    historical_data = pd.DataFrame(list(data_cursor)).sort_values('Date')
    if historical_data.empty or len(historical_data) < 30:
        print(f"Insufficient historical data for {ticker} to train.")
        return None
    historical_data.set_index('Date', inplace=True)
    
    # 2. Find previous model versions
    model_version_doc = collections['model_versions'].find_one({'ticker': ticker})
    if model_version_doc is None:
        model_version_doc = {'ticker': ticker, 'versions': {}}
    
    versions = model_version_doc.get('versions', {})
    
    # 3. Define paths for saving new models
    run_timestamp = datetime.utcnow().strftime('%Y%m%d')
    ticker_artifact_dir = os.path.join(ARTIFACTS_BASE_DIR, ticker, run_timestamp)
    
    # --- Run Models (with fine-tuning) ---
    
    # ARIMA (retrains from scratch, as it's fast)
    arima_export_dir = os.path.join(ticker_artifact_dir, 'arima')
    arima_preds = get_arima_forecast(historical_data, FORECAST_HORIZON, export_dir=arima_export_dir)
    
    # LSTM (adaptive fine-tuning)
    lstm_export_dir = os.path.join(ticker_artifact_dir, 'lstm')
    prev_lstm = versions.get('lstm', {}).get('model_path')
    prev_lstm_scaler = versions.get('lstm', {}).get('scaler_path')
    lstm_preds = get_lstm_forecast(
        historical_data, FORECAST_HORIZON, 
        export_dir=lstm_export_dir,
        previous_model_path=prev_lstm,
        previous_scaler_path=prev_lstm_scaler
    )
    
    # GRU (adaptive fine-tuning)
    gru_export_dir = os.path.join(ticker_artifact_dir, 'gru')
    prev_gru = versions.get('gru', {}).get('model_path')
    prev_gru_scaler = versions.get('gru', {}).get('scaler_path')
    gru_preds = get_gru_forecast(
        historical_data, FORECAST_HORIZON,
        export_dir=gru_export_dir,
        previous_model_path=prev_gru,
        previous_scaler_path=prev_gru_scaler
    )
    
    # MA Baseline
    ma_preds = get_moving_average_forecast(historical_data, FORECAST_HORIZON)
    
    # --- Calculate Validation Metrics for Ensemble ---
    # (This is the same logic from your A2, needed to weigh the ensemble)
    validation_size = min(10, len(historical_data) // 4)
    train_data = historical_data.iloc[:-validation_size]
    validation_data_actual = historical_data['Close'].tail(validation_size).values
    
    arima_val_preds = get_arima_forecast(train_data, validation_size)
    lstm_val_preds = get_lstm_forecast(train_data, validation_size)
    gru_val_preds = get_gru_forecast(train_data, validation_size)
    ma_val_preds = get_moving_average_forecast(train_data, validation_size)
    
    arima_metrics = get_model_metrics(validation_data_actual, arima_val_preds)
    lstm_metrics = get_model_metrics(validation_data_actual, lstm_val_preds)
    gru_metrics = get_model_metrics(validation_data_actual, gru_val_preds)
    ma_metrics = get_model_metrics(validation_data_actual, ma_val_preds)
    
    # --- Ensemble ---
    ensemble_preds = get_ensemble_forecast(
        [('ARIMA', arima_val_preds, arima_metrics),
         ('LSTM', lstm_val_preds, lstm_metrics),
         ('MA', ma_val_preds, ma_metrics),
         ('GRU', gru_val_preds, gru_metrics)],
        [arima_preds, lstm_preds, ma_preds, gru_preds]
    )
    
    # 4. Save new model versions to DB
    new_versions = {
        'lstm': {'model_path': os.path.join(lstm_export_dir, 'model.keras'), 'scaler_path': os.path.join(lstm_export_dir, 'scaler.pkl')},
        'gru': {'model_path': os.path.join(gru_export_dir, 'model.keras'), 'scaler_path': os.path.join(gru_export_dir, 'scaler.pkl')},
        'arima': {'params_path': os.path.join(arima_export_dir, 'params.json')},
        'last_updated': datetime.utcnow()
    }
    collections['model_versions'].update_one(
        {'ticker': ticker},
        {'$set': {'versions': new_versions}},
        upsert=True
    )
    print(f"Updated model versions in DB for {ticker}.")
    
    # 5. Save the new *future* predictions
    
    # Generate future dates
    last_date = historical_data.index[-1]
    if DATA_INTERVAL == '1d':
        forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=FORECAST_HORIZON)
    else:
        forecast_dates = pd.date_range(start=last_date + pd.Timedelta(hours=1), periods=FORECAST_HORIZON, freq='H')

    # Delete old *future* predictions for this ticker
    collections['predictions'].delete_many({'ticker': ticker})
    
    # Insert new predictions, one document *per future day*
    predictions_to_insert = []
    for i in range(FORECAST_HORIZON):
        doc = {
            'ticker': ticker,
            'forecast_generated_at': datetime.utcnow(),
            'forecast_for_date': forecast_dates[i].to_pydatetime(),
            'current_price_at_generation': historical_data['Close'].iloc[-1],
            'models': {
                'ARIMA': {'forecast_price': float(arima_preds[i])},
                'LSTM': {'forecast_price': float(lstm_preds[i])},
                'GRU': {'forecast_price': float(gru_preds[i])},
                'MA': {'forecast_price': float(ma_preds[i])},
                'Ensemble': {'forecast_price': float(ensemble_preds[i])}
            }
        }
        predictions_to_insert.append(doc)
    
    collections['predictions'].insert_many(predictions_to_insert)
    print(f"Inserted {len(predictions_to_insert)} new future forecasts for {ticker}.")
    
    # Return the 1-step-ahead forecast for the portfolio manager
    return predictions_to_insert[0]


def run_portfolio_strategy(ticker, latest_forecast):
    """
    Executes a simple buy/sell/hold strategy based on the new forecast.
    (A3 Task 3: Portfolio Management)
    """
    if latest_forecast is None:
        return

    print(f"Running portfolio strategy for {ticker}...")
    try:
        current_price = latest_forecast['current_price_at_generation']
        # Use the ensemble forecast for decisions
        forecast_price = latest_forecast['models']['Ensemble']['forecast_price']
        
        # Get current holdings
        cash_doc = collections['portfolio'].find_one({'ticker': 'CASH'})
        cash_on_hand = cash_doc['quantity']
        
        holding_doc = collections['portfolio'].find_one({'ticker': ticker})
        quantity_held = 0
        if holding_doc:
            quantity_held = holding_doc['quantity']
            
        # --- Strategy Logic ---
        action = "HOLD"
        quantity_to_trade = 0
        
        # Decision to BUY
        if forecast_price > (current_price * STRATEGY_BUY_THRESHOLD):
            # Buy 10% of our cash value
            investment_amount = cash_on_hand * 0.10
            if investment_amount > 10: # Minimum trade
                quantity_to_trade = investment_amount / current_price
                action = "BUY"
        
        # Decision to SELL
        elif forecast_price < (current_price * STRATEGY_SELL_THRESHOLD):
            # Sell 20% of our holdings
            if quantity_held > 0:
                quantity_to_trade = quantity_held * 0.20
                action = "SELL"
                
        # --- Execute Trade ---
        if action == "BUY":
            new_cash = cash_on_hand - (quantity_to_trade * current_price)
            new_quantity = quantity_held + quantity_to_trade
            
            collections['portfolio'].update_one({'ticker': 'CASH'}, {'$set': {'quantity': new_cash}})
            collections['portfolio'].update_one(
                {'ticker': ticker}, 
                {'$set': {'quantity': new_quantity, 'current_price': current_price}}, 
                upsert=True
            )
            print(f"Action: BUY {quantity_to_trade:.2f} {ticker} @ ${current_price:.2f}")

        elif action == "SELL":
            new_cash = cash_on_hand + (quantity_to_trade * current_price)
            new_quantity = quantity_held - quantity_to_trade
            
            collections['portfolio'].update_one({'ticker': 'CASH'}, {'$set': {'quantity': new_cash}})
            collections['portfolio'].update_one(
                {'ticker': ticker}, 
                {'$set': {'quantity': new_quantity, 'current_price': current_price}}, 
                upsert=True
            )
            print(f"Action: SELL {quantity_to_trade:.2f} {ticker} @ ${current_price:.2f}")
        else:
            print(f"Action: HOLD {ticker}")
            
        # Update current price for all holdings
        collections['portfolio'].update_one(
            {'ticker': ticker}, 
            {'$set': {'current_price': current_price}}, 
            upsert=True
        )

    except Exception as e:
        print(f"Error in portfolio strategy for {ticker}: {e}")

def log_portfolio_value():
    """Calculates and logs the total portfolio value."""
    try:
        holdings = list(collections['portfolio'].find({}))
        total_value = 0
        
        for holding in holdings:
            if holding['ticker'] == 'CASH':
                total_value += holding['quantity']
            else:
                total_value += holding['quantity'] * holding.get('current_price', 0)
        
        collections['portfolio_history'].insert_one({
            'timestamp': datetime.utcnow(),
            'total_value': total_value,
            'holdings': holdings
        })
        print(f"Logged new portfolio value: ${total_value:.2f}")
    except Exception as e:
        print(f"Error logging portfolio value: {e}")


def run_training_service():
    """Main loop for the training, evaluation, and portfolio service."""
    if db is None:
        print("Cannot connect to MongoDB. Exiting.")
        return
        
    initialize_portfolio()
    
    while True:
        print(f"\n--- Running full cycle at {datetime.now()} ---")
        
        for ticker in TICKERS_TO_TRACK:
            print(f"\n--- Processing {ticker} ---")
            # 1. Evaluate yesterday's forecast
            run_continuous_evaluation(ticker)
            
            # 2. Train/tune models and make new forecast
            latest_forecast = run_adaptive_training_and_forecasting(ticker)
            
            # 3. Run portfolio strategy
            run_portfolio_strategy(ticker, latest_forecast)
        
        # 4. Log portfolio value
        log_portfolio_value()
        
        # Wait for the next cycle
        wait_hours = 24 if DATA_INTERVAL == '1d' else 1
        print(f"\nCycle complete. Sleeping for {wait_hours} hours...")
        time.sleep(wait_hours * 60 * 60)

if __name__ == "__main__":
    run_training_service()