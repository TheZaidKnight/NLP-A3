# Enhanced Flask App with Full A3 Features - FIXED PORTFOLIO ROUTE
# Author: CS4063 A3 Solution
# Features: Error overlays, portfolio visualization, monitoring dashboard

from flask import Flask, render_template, request, flash, redirect, url_for
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import traceback

# --- IMPORTS ---
from data_pipeline import get_db_connection
from visualisation import (
    create_forecast_chart, 
    create_monitoring_chart, 
    create_performance_over_time_chart, 
    create_portfolio_chart,
    create_monitoring_dashboard_with_multiple_metrics
)
# --- END IMPORTS ---

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# --- DB Connection on Startup ---
try:
    db, collections = get_db_connection()
    if db is None:
        print("FATAL: Could not connect to MongoDB. The app will not function.")
    ALL_TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'BTC-USD']
except Exception as e:
    print(f"FATAL: MongoDB connection error: {e}")
    db = None
    collections = None
    ALL_TICKERS = ['AAPL']


@app.route('/', methods=['GET', 'POST'])
def index():
    """
    Main forecast page: Fetches pre-computed forecasts from database.
    Displays latest predictions with chart visualization.
    """
    if db is None:
        flash('Database connection error. Please try again later.', 'error')
        return render_template('index.html')
        
    if request.method == 'POST':
        try:
            ticker = request.form.get('ticker', 'AAPL').upper().strip()
            
            # Fetch latest future forecasts from DB
            forecast_docs = list(collections['predictions'].find(
                {'ticker': ticker}
            ).sort('forecast_for_date', 1))
            
            if not forecast_docs:
                flash(f'No pre-computed forecast found for {ticker}. Please wait for the next training cycle.', 'error')
                return redirect(url_for('index'))
                
            # Fetch historical data for chart (last 90 days)
            data_cursor = collections['historical_prices'].find(
                {'ticker': ticker}
            ).sort('Date', -1).limit(90)
            
            historical_data = pd.DataFrame(list(data_cursor)).sort_values('Date')
            if historical_data.empty:
                flash(f'No historical data found for {ticker}.', 'error')
                return redirect(url_for('index'))
            
            historical_data.set_index('Date', inplace=True)
            
            # Format forecast data for chart
            forecasts = {}
            for model_name in forecast_docs[0]['models'].keys():
                forecasts[model_name] = [doc['models'][model_name]['forecast_price'] for doc in forecast_docs]

            # ENHANCED: Include error overlay data
            chart_html = create_forecast_chart(historical_data, forecasts, ticker, horizon_unit='days')
            
            # Get latest forecast for display
            last_forecast = forecast_docs[-1]
            first_forecast = forecast_docs[0]
            current_price = first_forecast['current_price_at_generation']
            
            predictions = {}
            prediction_changes = {}
            
            for model_name, data in last_forecast['models'].items():
                last_price = data['forecast_price']
                predictions[model_name] = f"${last_price:.2f}"
                change = ((last_price - current_price) / current_price) * 100
                prediction_changes[model_name] = f"{change:+.2f}%"

            return render_template('results.html', 
                                   ticker=ticker, 
                                   chart_html=chart_html,
                                   predictions=predictions,
                                   prediction_changes=prediction_changes,
                                   current_price=f"${current_price:.2f}",
                                   days_history=90,
                                   forecast_horizon=len(forecast_docs),
                                   horizon_unit='days')

        except Exception as e:
            print(traceback.format_exc())
            flash(f'An error occurred: {e}', 'error')
            return redirect(url_for('index'))

    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    """
    ENHANCED MONITORING DASHBOARD
    Displays:
    1. MAE, RMSE, MAPE metrics over time
    2. Error overlay on candlestick chart
    3. Model performance comparison
    """
    if db is None:
        flash('Database connection error.', 'error')
        return render_template('dashboard.html', 
                             all_tickers=ALL_TICKERS, 
                             selected_ticker=None, 
                             performance_chart_html="",
                             monitoring_chart_html="",
                             metrics_summary={})

    selected_ticker = request.args.get('ticker', ALL_TICKERS[0])
    
    # ===== 1. ENHANCED: Multi-metric Performance Charts =====
    metrics_data = list(collections['monitoring_metrics'].find(
        {'ticker': selected_ticker}
    ).sort('evaluation_timestamp', -1).limit(90))
    
    # Build metrics dataframe with MAE, RMSE, MAPE
    metrics_list = []
    if metrics_data:
        for doc in metrics_data:
            for model, metrics in doc.get('model_metrics', {}).items():
                metrics_list.append({
                    'evaluation_timestamp': doc['evaluation_timestamp'],
                    'model': model,
                    'MAE': metrics.get('MAE', 0),
                    'RMSE': metrics.get('RMSE', 0),
                    'MAPE': metrics.get('MAPE', 0)
                })
    
    metrics_df = pd.DataFrame(metrics_list)
    
    # ENHANCED: Create dashboard with all three metrics
    if not metrics_df.empty:
        performance_chart_html = create_monitoring_dashboard_with_multiple_metrics(metrics_df, selected_ticker)
    else:
        performance_chart_html = "<p>No monitoring metrics available yet. Check back after the next training cycle.</p>"

    # ===== 2. Error Overlay Chart =====
    # Get last 90 days of historical data
    hist_cursor = collections['historical_prices'].find(
        {'ticker': selected_ticker}
    ).sort('Date', -1).limit(90)
    historical_df = pd.DataFrame(list(hist_cursor)).sort_values('Date').set_index('Date')
    
    # Get evaluation records (past predictions with errors)
    start_date = datetime.utcnow() - timedelta(days=90)
    preds_cursor = collections['monitoring_metrics'].find(
        {'ticker': selected_ticker, 'evaluation_timestamp': {'$gte': start_date}}
    ).sort('evaluation_timestamp', 1)
    
    past_preds_list = []
    for doc in preds_cursor:
        row = {'Date': doc.get('actual_date', datetime.utcnow())}
        for model, data in doc.get('model_metrics', {}).items():
            row[model] = data.get('forecast_price', None)
        past_preds_list.append(row)
        
    past_predictions_df = pd.DataFrame(past_preds_list)
    if not past_predictions_df.empty:
        past_predictions_df = past_predictions_df.set_index('Date')

    monitoring_chart_html = create_monitoring_chart(historical_df, past_predictions_df, selected_ticker)

    # ===== 3. Metrics Summary Stats =====
    metrics_summary = {}
    if not metrics_df.empty:
        latest_metrics = metrics_df.sort_values('evaluation_timestamp').iloc[-1]
        metrics_summary = {
            'timestamp': latest_metrics['evaluation_timestamp'],
            'model': latest_metrics['model'],
            'mae': f"{latest_metrics['MAE']:.4f}",
            'rmse': f"{latest_metrics['RMSE']:.4f}",
            'mape': f"{latest_metrics['MAPE']:.4f}%"
        }

    return render_template('dashboard.html',
                           all_tickers=ALL_TICKERS,
                           selected_ticker=selected_ticker,
                           performance_chart_html=performance_chart_html,
                           monitoring_chart_html=monitoring_chart_html,
                           metrics_summary=metrics_summary)


@app.route('/portfolio')
def portfolio():
    """
    ENHANCED PORTFOLIO DASHBOARD (FIXED & ROBUST)
    Displays:
    1. Portfolio value over time with buy/sell/hold event annotations
    2. Current holdings table
    3. Total portfolio value
    4. Performance metrics (total return, etc.)
    """
    if db is None:
        flash('Database connection error.', 'error')
        return render_template('portfolio.html', 
                             portfolio_chart_html="",
                             current_holdings=[], 
                             total_portfolio_value=0,
                             portfolio_metrics={})

    try:
        # ===== 1. Portfolio Value Chart with Event Annotations =====
        history_data = list(collections['portfolio_history'].find().sort('timestamp', 1))
        
        if history_data:
            portfolio_history_df = pd.DataFrame(history_data)
            # Ensure 'total_value' column exists and is numeric
            if 'total_value' in portfolio_history_df.columns:
                portfolio_history_df['total_value'] = pd.to_numeric(
                    portfolio_history_df['total_value'], 
                    errors='coerce'
                )
        else:
            portfolio_history_df = pd.DataFrame()
            portfolio_chart_html = "<p>No portfolio history available yet. Start trading to see your performance!</p>"
            print("WARNING: No portfolio history found in database")

        # ENHANCED: Include buy/sell/hold events
        if not portfolio_history_df.empty:
            portfolio_chart_html = create_portfolio_chart(portfolio_history_df)
        else:
            portfolio_chart_html = "<p>No portfolio history available yet. Start trading to see your performance!</p>"

        # ===== 2. Current Holdings - FIXED WITH ROBUST ERROR HANDLING =====
        current_holdings = list(collections['portfolio'].find())
        total_portfolio_value = 0.0

        for holding in current_holdings:
            try:
                # Safely get ticker, default to empty string
                ticker = holding.get('ticker', 'UNKNOWN')
                quantity = float(holding.get('quantity', 0))

                if ticker == 'CASH':
                    # CASH holdings are always $1.00 per unit
                    holding['current_price'] = 1.0
                    holding['value'] = quantity
                    total_portfolio_value += holding['value']
                    
                else:
                    # Fetch latest price from historical data
                    try:
                        latest_price_doc = collections['historical_prices'].find_one(
                            {'ticker': ticker}, 
                            sort=[('Date', -1)]
                        )
                        if latest_price_doc and 'Close' in latest_price_doc:
                            holding['current_price'] = float(latest_price_doc['Close'])
                        else:
                            # Fallback to stored price or 0
                            holding['current_price'] = float(holding.get('current_price', 0))
                    except Exception as price_error:
                        print(f"ERROR fetching price for {ticker}: {price_error}")
                        holding['current_price'] = float(holding.get('current_price', 0))

                    # Calculate holding value
                    holding['value'] = quantity * holding['current_price']
                    total_portfolio_value += holding['value']

                # Ensure all numeric fields are properly formatted
                holding['quantity'] = quantity
                holding['value'] = round(holding['value'], 2)
                holding['current_price'] = round(holding['current_price'], 2)

            except Exception as holding_error:
                print(f"ERROR processing holding {holding}: {holding_error}")
                # Ensure holding has default values even if there's an error
                holding['quantity'] = 0
                holding['current_price'] = 0
                holding['value'] = 0
                continue

        # ===== 3. Portfolio Performance Metrics =====
        portfolio_metrics = {}
        
        if not portfolio_history_df.empty and 'total_value' in portfolio_history_df.columns:
            try:
                # Remove NaN values for calculation
                valid_values = portfolio_history_df['total_value'].dropna()
                
                if len(valid_values) > 0:
                    initial_value = float(valid_values.iloc[0])
                    final_value = float(valid_values.iloc[-1])
                    max_value = float(valid_values.max())
                    min_value = float(valid_values.min())
                    
                    # Handle division by zero
                    if initial_value != 0:
                        total_return = ((final_value - initial_value) / initial_value) * 100
                    else:
                        total_return = 0
                    
                    portfolio_metrics = {
                        'initial_value': f"${initial_value:,.2f}",
                        'current_value': f"${final_value:,.2f}",
                        'total_return': f"{total_return:+.2f}%",
                        'days_trading': len(portfolio_history_df),
                        'max_value': f"${max_value:,.2f}",
                        'min_value': f"${min_value:,.2f}"
                    }
                else:
                    print("WARNING: No valid portfolio values found")
                    portfolio_metrics = {}
                    
            except Exception as metrics_error:
                print(f"ERROR calculating portfolio metrics: {metrics_error}")
                portfolio_metrics = {}
        else:
            print("WARNING: Portfolio history is empty or missing 'total_value' column")

        return render_template('portfolio.html',
                               portfolio_chart_html=portfolio_chart_html,
                               current_holdings=current_holdings,
                               total_portfolio_value=round(total_portfolio_value, 2),
                               portfolio_metrics=portfolio_metrics)

    except Exception as e:
        print(f"FATAL ERROR in /portfolio route: {traceback.format_exc()}")
        flash(f'An error occurred while loading portfolio: {str(e)}', 'error')
        return render_template('portfolio.html',
                               portfolio_chart_html="<p>Error loading portfolio data. Please try again later.</p>",
                               current_holdings=[],
                               total_portfolio_value=0,
                               portfolio_metrics={})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)