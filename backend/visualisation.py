# Enhanced Visualisation Module for A3
# Features: Error overlays, multi-metric dashboards, annotated portfolio charts

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def create_forecast_chart(historical_df, forecasts, ticker, *, horizon_unit: str = 'days'):
    """
    Creates an enhanced Plotly candlestick chart with forecast overlays and technical indicators.
    
    Args:
        historical_df (pd.DataFrame): DataFrame with OHLC data
        forecasts (dict): Model names -> forecast arrays
        ticker (str): Stock ticker symbol
    """
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
        subplot_titles=(f'{ticker} Price Forecast', 'Volume'),
        row_heights=[0.7, 0.3]
    )

    # 1. Add candlestick chart
    fig.add_trace(go.Candlestick(
        x=historical_df.index,
        open=historical_df['Open'],
        high=historical_df['High'],
        low=historical_df['Low'],
        close=historical_df['Close'],
        name='Historical Price',
        increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350'
    ), row=1, col=1)

    # 2. Add moving average if available
    if '7_day_MA' in historical_df.columns:
        fig.add_trace(go.Scatter(
            x=historical_df.index,
            y=historical_df['7_day_MA'],
            mode='lines',
            name='7-Day MA',
            line=dict(color='orange', width=2, dash='dash')
        ), row=1, col=1)

    # 3. Add forecast data
    if forecasts:
        forecast_length = len(next(iter(forecasts.values())))
        last_date = historical_df.index[-1]

        if horizon_unit == 'hours':
            forecast_dates = pd.date_range(start=last_date + pd.Timedelta(hours=1), 
                                          periods=forecast_length, freq='H')
        else:
            forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), 
                                           periods=forecast_length)

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        for i, (model_name, forecast_values) in enumerate(forecasts.items()):
            color = colors[i % len(colors)]
            fig.add_trace(go.Scatter(
                x=forecast_dates,
                y=forecast_values,
                mode='lines+markers',
                name=f'{model_name} Forecast',
                line=dict(color=color, width=3),
                marker=dict(size=6)
            ), row=1, col=1)

    # 4. Add volume
    if 'Volume' in historical_df.columns:
        fig.add_trace(go.Bar(
            x=historical_df.index,
            y=historical_df['Volume'],
            name='Volume',
            marker_color='lightblue',
            opacity=0.7
        ), row=2, col=1)

    # 5. Add confidence intervals
    if len(forecasts) > 1:
        forecast_values_list = list(forecasts.values())
        forecast_mean = np.mean(forecast_values_list, axis=0)
        forecast_std = np.std(forecast_values_list, axis=0)

        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_mean + 2*forecast_std,
            mode='lines',
            line=dict(width=0),
            showlegend=False,
            hoverinfo='skip'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_mean - 2*forecast_std,
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(0,100,80,0.2)',
            name='Confidence Interval',
            hoverinfo='skip'
        ), row=1, col=1)

    # 6. Update layout
    fig.update_layout(
        title=dict(text=f'📈 {ticker} Stock Price Forecast & Analysis', x=0.5, font=dict(size=20)),
        template='plotly_white',
        xaxis_rangeslider_visible=False,
        height=600,
        showlegend=True,
        margin=dict(l=60, r=60, t=110, b=90)
    )

    fig.update_yaxes(tickformat='$.2f')

    return fig.to_html(full_html=False, config={'displayModeBar': True, 'displaylogo': False})


def create_monitoring_chart(historical_df, past_predictions_df, ticker):
    """
    Creates candlestick chart with PAST predictions and ERROR OVERLAY.
    Error is shown as (Actual - Ensemble) on a secondary subplot.
    """
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
        subplot_titles=(f'{ticker} Price vs. Past Forecasts', 'Forecast Error (Actual - Ensemble)'),
        row_heights=[0.7, 0.3]
    )

    # 1. Add candlestick
    fig.add_trace(go.Candlestick(
        x=historical_df.index,
        open=historical_df['Open'],
        high=historical_df['High'],
        low=historical_df['Low'],
        close=historical_df['Close'],
        name='Actual Price'
    ), row=1, col=1)

    # 2. Add past predictions
    if not past_predictions_df.empty:
        models_to_plot = ['Ensemble', 'LSTM', 'ARIMA']
        colors = {'Ensemble': '#FF7F0E', 'LSTM': '#1F77B4', 'ARIMA': '#2CA02C'}
        
        for model in models_to_plot:
            if model in past_predictions_df.columns:
                fig.add_trace(go.Scatter(
                    x=past_predictions_df.index,
                    y=past_predictions_df[model],
                    mode='markers',
                    name=f'Past {model} Forecast',
                    marker=dict(color=colors.get(model), size=8, symbol='x')
                ), row=1, col=1)

    # 3. Add ERROR OVERLAY (Actual - Ensemble)
    if 'Ensemble' in past_predictions_df.columns and 'Close' in historical_df.columns:
        combined = historical_df.join(past_predictions_df, how='inner')
        combined['Error'] = combined['Close'] - combined['Ensemble']
        combined['PercentError'] = (combined['Error'] / combined['Close'] * 100).round(2)

        fig.add_trace(go.Bar(
            x=combined.index,
            y=combined['Error'],
            name='Error (Actual - Ensemble)',
            marker_color=np.where(combined['Error'] > 0, '#26a69a', '#ef5350'),
            text=combined['PercentError'].astype(str) + '%',
            textposition='outside',
            hovertemplate='<b>Date:</b> %{x}<br><b>Error:</b> $%{y:.2f}<br><extra></extra>'
        ), row=2, col=1)

    fig.update_layout(
        title=f'📊 Continuous Evaluation: {ticker} (Error Overlay)',
        template='plotly_white',
        xaxis_rangeslider_visible=False,
        height=700,
        showlegend=True
    )

    fig.update_yaxes(tickformat='$.2f', row=1, col=1)

    return fig.to_html(full_html=False, include_plotlyjs='cdn')


def create_monitoring_dashboard_with_multiple_metrics(metrics_df, ticker):
    """
    ENHANCED: Creates a multi-metric dashboard with MAE, RMSE, and MAPE over time.
    Uses subplots to show all three metrics for comparison.
    """
    if metrics_df.empty:
        return "<p>No monitoring metrics available yet.</p>"

    # Create subplots for MAE, RMSE, MAPE
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Mean Absolute Error (MAE) Over Time',
                       'Root Mean Squared Error (RMSE) Over Time',
                       'Mean Absolute Percentage Error (MAPE) Over Time'),
        vertical_spacing=0.12,
        shared_xaxes=True
    )

    # Get unique models
    models = metrics_df['model'].unique()
    colors = px.colors.qualitative.Plotly

    # 1. MAE Plot
    for i, model in enumerate(models):
        model_data = metrics_df[metrics_df['model'] == model].sort_values('evaluation_timestamp')
        fig.add_trace(go.Scatter(
            x=model_data['evaluation_timestamp'],
            y=model_data['MAE'],
            mode='lines+markers',
            name=f'{model} (MAE)',
            line=dict(color=colors[i % len(colors)]),
            marker=dict(size=6)
        ), row=1, col=1)

    # 2. RMSE Plot
    for i, model in enumerate(models):
        model_data = metrics_df[metrics_df['model'] == model].sort_values('evaluation_timestamp')
        fig.add_trace(go.Scatter(
            x=model_data['evaluation_timestamp'],
            y=model_data['RMSE'],
            mode='lines+markers',
            name=f'{model} (RMSE)',
            line=dict(color=colors[i % len(colors)]),
            marker=dict(size=6),
            showlegend=False
        ), row=2, col=1)

    # 3. MAPE Plot
    for i, model in enumerate(models):
        model_data = metrics_df[metrics_df['model'] == model].sort_values('evaluation_timestamp')
        fig.add_trace(go.Scatter(
            x=model_data['evaluation_timestamp'],
            y=model_data['MAPE'],
            mode='lines+markers',
            name=f'{model} (MAPE)',
            line=dict(color=colors[i % len(colors)]),
            marker=dict(size=6),
            showlegend=False
        ), row=3, col=1)

    fig.update_layout(
        title=f'📈 Model Performance Metrics Over Time - {ticker}',
        template='plotly_white',
        height=900,
        showlegend=True,
        hovermode='x unified'
    )

    fig.update_yaxes(title_text='MAE ($)', row=1, col=1)
    fig.update_yaxes(title_text='RMSE ($)', row=2, col=1)
    fig.update_yaxes(title_text='MAPE (%)', row=3, col=1)
    fig.update_xaxes(title_text='Evaluation Timestamp', row=3, col=1)

    return fig.to_html(full_html=False, include_plotlyjs='cdn')


def create_performance_over_time_chart(metrics_df, ticker):
    """
    Plots MAE for all models over time (legacy function, kept for compatibility).
    """
    if metrics_df.empty:
        return "<p>No monitoring metrics available yet.</p>"

    fig = px.line(
        metrics_df,
        x='evaluation_timestamp',
        y='MAE',
        color='model',
        title=f'📊 Model MAE Over Time for {ticker}',
        markers=True,
        template='plotly_white'
    )

    fig.update_layout(height=500)

    return fig.to_html(full_html=False, include_plotlyjs='cdn')


def create_portfolio_chart(portfolio_history_df):
    """
    ENHANCED: Plots portfolio value over time with BUY/SELL/HOLD event annotations.
    Marks trading actions as colored markers on the chart.
    """
    if portfolio_history_df.empty:
        return "<p>No portfolio history available yet.</p>"

    fig = go.Figure()

    # Main portfolio value line
    fig.add_trace(go.Scatter(
        x=portfolio_history_df['timestamp'],
        y=portfolio_history_df['total_value'],
        mode='lines',
        name='Portfolio Value',
        line=dict(color='#1f77b4', width=3),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.1)',
        hovertemplate='<b>Date:</b> %{x}<br><b>Value:</b> $%{y:,.2f}<extra></extra>'
    ))

    # Add BUY/SELL/HOLD event markers if 'action' column exists
    if 'action' in portfolio_history_df.columns:
        # BUY events (green upward triangles)
        buy_events = portfolio_history_df[portfolio_history_df['action'] == 'BUY']
        if not buy_events.empty:
            fig.add_trace(go.Scatter(
                x=buy_events['timestamp'],
                y=buy_events['total_value'],
                mode='markers',
                name='BUY Event',
                marker=dict(size=12, color='#2ca02c', symbol='triangle-up', line=dict(width=2, color='darkgreen')),
                hovertemplate='<b>BUY</b><br>Date: %{x}<br>Portfolio Value: $%{y:,.2f}<extra></extra>'
            ))

        # SELL events (red downward triangles)
        sell_events = portfolio_history_df[portfolio_history_df['action'] == 'SELL']
        if not sell_events.empty:
            fig.add_trace(go.Scatter(
                x=sell_events['timestamp'],
                y=sell_events['total_value'],
                mode='markers',
                name='SELL Event',
                marker=dict(size=12, color='#d62728', symbol='triangle-down', line=dict(width=2, color='darkred')),
                hovertemplate='<b>SELL</b><br>Date: %{x}<br>Portfolio Value: $%{y:,.2f}<extra></extra>'
            ))

        # HOLD events (blue circles)
        hold_events = portfolio_history_df[portfolio_history_df['action'] == 'HOLD']
        if not hold_events.empty:
            fig.add_trace(go.Scatter(
                x=hold_events['timestamp'],
                y=hold_events['total_value'],
                mode='markers',
                name='HOLD Event',
                marker=dict(size=8, color='#ff7f0e', symbol='circle', opacity=0.6),
                hovertemplate='<b>HOLD</b><br>Date: %{x}<br>Portfolio Value: $%{y:,.2f}<extra></extra>'
            ))

    fig.update_layout(
        title='💰 Portfolio Value Over Time with Trading Events',
        template='plotly_white',
        xaxis_title='Date',
        yaxis_title='Total Value (USD)',
        height=600,
        showlegend=True,
        hovermode='x unified',
        margin=dict(l=60, r=60, t=100, b=80)
    )

    fig.update_yaxes(tickformat='$,.0f')

    return fig.to_html(full_html=False, include_plotlyjs='cdn')