"""
Price Dashboard with BTC-USD, Gold (GC), Silver (SI), and Aggregate Charts

Displays real-time price data with scaling multipliers:
- BTC-USD: × 1.023
- Gold (GC): × 7.5
- Silver (SI): × 100
- Aggregate: Sum of all scaled values
"""

import dash
from dash import html, dcc
import dash_bootstrap_components as dbc
from dash.dependencies import Input, Output
import plotly.graph_objs as go
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
from collections import deque
import time
from werkzeug.middleware.proxy_fix import ProxyFix

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)
app.title = "Price Dashboard"

# Configure server for proxy/Cloudflare compatibility
app.server.config['SERVER_NAME'] = None  # Allow any hostname

# Add ProxyFix middleware to handle Cloudflare proxy headers
# This ensures the app works correctly when accessed through Cloudflare
try:
    app.server.wsgi_app = ProxyFix(
        app.server.wsgi_app,
        x_for=1,      # Trust X-Forwarded-For header
        x_proto=1,    # Trust X-Forwarded-Proto header
        x_host=1,     # Trust X-Forwarded-Host header
        x_port=1,     # Trust X-Forwarded-Port header
        x_prefix=1    # Trust X-Forwarded-Prefix header
    )
except Exception as e:
    # If ProxyFix is not available, continue without it
    print(f"Warning: Could not apply ProxyFix middleware: {e}")

# Configuration
REFRESH_INTERVAL = 5000  # milliseconds (5 seconds) - UI refresh rate
MAX_DATA_POINTS = 100  # Maximum number of data points to keep in memory

# Data fetch timing (module-level state)
last_fetch_epoch = 0.0  # Timestamp of last successful data fetch
last_fetch_time_str = "Never"  # Human-readable last fetch time

# Vol-adjusted scaling for macro meters (module-level state)
typical_move_pct_map = {}  # Maps macro_key -> typical daily move % (80th percentile of abs returns)

# Multipliers (now used as quantities in position table, not for chart display)
# Charts now display raw prices (× 1)
MULTIPLIERS = {
    'BTC-USD': 1.0,  # Charts show raw price
    'GC': 1.0,       # Charts show raw price
    'SI': 1.0        # Charts show raw price
}

# Yahoo Finance symbols
SYMBOLS = {
    'BTC-USD': 'BTC-USD',
    'GC': 'GC=F',  # Gold futures
    'SI': 'SI=F'   # Silver futures
}

# Macro products for daily change meter (5 products)
MACRO_SYMBOLS = {
    'DXY': 'DX=F',      # Dollar Index
    'TNX': '^TNX',      # US 10Y Yield
    'VIX': '^VIX',      # Volatility Index
    'GSPC': '^GSPC',    # S&P 500
    'CL': 'CL=F'        # Crude Oil
}

# Macro product labels for display
MACRO_LABELS = {
    'DXY': 'DXY',
    'TNX': '10Y',
    'VIX': 'VIX',
    'GSPC': 'SPX',
    'CL': 'OIL'
}

# Combined symbols (all products to fetch)
ALL_SYMBOLS = {**SYMBOLS, **MACRO_SYMBOLS}

# Entry prices for positions (raw prices)
ENTRY_PRICES = {
    'BTC-USD': 97750.0,
    'GC': 4691.5,  # Updated: 4621.5 + 70
    'SI': 91.31    # Updated: 86.31 + 5
}

# Quantities for positions (using the old multipliers as quantities)
QUANTITIES = {
    'BTC-USD': 1.023,  # Old multiplier now used as quantity
    'GC': 7.5,         # Old multiplier now used as quantity
    'SI': 100.0        # Old multiplier now used as quantity
}

# Data storage (using deque for efficient append/pop)
# Initialize storage for all symbols (main + macro)
data_storage = {}
for symbol_key in ALL_SYMBOLS.keys():
    data_storage[symbol_key] = {
        'timestamps': deque(maxlen=MAX_DATA_POINTS),
        'raw_prices': deque(maxlen=MAX_DATA_POINTS),
        'scaled_prices': deque(maxlen=MAX_DATA_POINTS),
        'last_update': None,
        'previous_day_price': None
    }

def get_local_time():
    """Get current local time as HH:MM:SS string"""
    return datetime.now().strftime("%H:%M:%S")

def compute_typical_daily_move(macro_key, num_days=20):
    """Compute typical daily move for a macro symbol using recent history.
    
    Returns the 80th percentile of absolute daily returns over the last N trading days.
    Falls back to default scale if computation fails.
    
    Args:
        macro_key: One of 'DXY', 'TNX', 'VIX', 'GSPC', 'CL'
        num_days: Number of trading days to look back (default: 20)
    
    Returns:
        Typical daily move percentage (float) or None if computation fails
    """
    # Fallback scales per symbol
    fallback_scales = {
        'DXY': 0.8,
        'TNX': 2.0,
        'VIX': 6.0,
        'GSPC': 1.2,
        'CL': 3.0
    }
    
    try:
        yf_symbol = MACRO_SYMBOLS[macro_key]
        ticker = yf.Ticker(yf_symbol)
        
        # Fetch daily data (need more days to get N trading days)
        # Request 2x num_days to account for weekends/holidays
        hist = ticker.history(period=f"{max(30, num_days * 2)}d", interval="1d")
        
        if hist.empty or len(hist) < 2:
            return fallback_scales.get(macro_key, 2.0)
        
        # Compute daily returns
        closes = hist['Close'].values
        daily_returns = []
        for i in range(1, len(closes)):
            if closes[i-1] > 0:
                pct_change = abs((closes[i] / closes[i-1] - 1) * 100)
                daily_returns.append(pct_change)
        
        if len(daily_returns) < 5:  # Need at least 5 days
            return fallback_scales.get(macro_key, 2.0)
        
        # Take last N returns (most recent)
        recent_returns = daily_returns[-num_days:] if len(daily_returns) >= num_days else daily_returns
        
        # Compute 80th percentile
        typical_move = np.percentile(recent_returns, 80)
        
        # Clamp to minimum (avoid giant bars) and maximum (avoid tiny bars)
        min_scale = 0.1
        max_scale = 20.0
        typical_move = max(min_scale, min(typical_move, max_scale))
        
        return float(typical_move)
        
    except Exception as e:
        print(f"Error computing typical move for {macro_key}: {e}")
        return fallback_scales.get(macro_key, 2.0)

def update_typical_moves():
    """Update typical daily move map for all macro symbols.
    Called when data fetch happens (not on every UI refresh).
    """
    global typical_move_pct_map
    
    for macro_key in MACRO_SYMBOLS.keys():
        typical_move = compute_typical_daily_move(macro_key)
        typical_move_pct_map[macro_key] = typical_move

def fetch_price(symbol_key):
    """
    Fetch the latest price for a symbol from Yahoo Finance.
    Returns (raw_price, scaled_price, timestamp, previous_day_price) or (None, None, None, None) on error.
    """
    try:
        yf_symbol = ALL_SYMBOLS[symbol_key]
        ticker = yf.Ticker(yf_symbol)
        
        # Get daily data to have previous day's price
        hist_daily = ticker.history(period="5d", interval="1d")
        
        # Try to get the latest price from minute data
        hist = ticker.history(period="1d", interval="1m")
        
        if hist.empty:
            # Fallback to daily data
            hist = hist_daily
        
        if not hist.empty and 'Close' in hist.columns:
            raw_price = float(hist['Close'].iloc[-1])
            
            # Validate price
            if pd.isna(raw_price) or raw_price <= 0:
                return None, None, None, None
            
            # Get previous day's price from daily data
            previous_day_price = None
            if not hist_daily.empty and len(hist_daily) > 1:
                previous_day_price = float(hist_daily['Close'].iloc[-2])
            
            # Charts now show raw price (scaled_price = raw_price for display)
            # Use multiplier if exists, otherwise default to 1.0 (for macro symbols)
            multiplier = MULTIPLIERS.get(symbol_key, 1.0)
            scaled_price = raw_price * multiplier
            timestamp = datetime.now()
            
            return raw_price, scaled_price, timestamp, previous_day_price
        
    except Exception as e:
        print(f"Error fetching {symbol_key}: {e}")
        return None, None, None, None
    
    return None, None, None, None

def update_data():
    """Update data for all symbols (main + macro). Returns True if fetch was successful, False otherwise."""
    global last_fetch_epoch, last_fetch_time_str
    
    fetch_success = False
    for symbol_key in ALL_SYMBOLS.keys():
        try:
            raw_price, scaled_price, timestamp, previous_day_price = fetch_price(symbol_key)
            
            if raw_price is not None:
                data_storage[symbol_key]['timestamps'].append(timestamp)
                data_storage[symbol_key]['raw_prices'].append(raw_price)
                data_storage[symbol_key]['scaled_prices'].append(scaled_price)
                data_storage[symbol_key]['last_update'] = timestamp
                if previous_day_price is not None:
                    data_storage[symbol_key]['previous_day_price'] = previous_day_price
                fetch_success = True
        except Exception as e:
            print(f"Error updating {symbol_key}: {e}")
            # Continue with other symbols even if one fails
    
    # Update last fetch time only if at least one symbol fetched successfully
    if fetch_success:
        last_fetch_epoch = time.time()
        last_fetch_time_str = get_local_time()
        # Update typical moves for macro symbols (only when data fetch happens)
        update_typical_moves()
    
    return fetch_success

def create_chart(symbol_key, title):
    """
    Create a Plotly chart for a single symbol.
    Shows scaled price as the line, with overlay information.
    """
    data = data_storage[symbol_key]
    
    # Define background colors for each asset
    bg_colors = {
        'BTC-USD': '#FFE8D6',  # Light orange
        'GC': '#FFFACD',        # Light yellow
        'SI': '#E0E0E0'         # Light silver
    }
    bg_color = bg_colors.get(symbol_key, 'white')
    
    if not data['timestamps']:
        # Return empty chart with message
        fig = go.Figure()
        fig.add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Price",
            plot_bgcolor=bg_color,
            paper_bgcolor=bg_color
        )
        return fig
    
    # Get latest values for overlay
    latest_raw = data['raw_prices'][-1]
    latest_time = data['last_update']
    
    # Calculate price change from previous day
    price_change = 0.0
    price_change_pct = 0.0
    if data['previous_day_price'] is not None:
        price_change = latest_raw - data['previous_day_price']
        price_change_pct = ((latest_raw - data['previous_day_price']) / data['previous_day_price'] * 100) if data['previous_day_price'] > 0 else 0.0
    
    # Convert timestamps to list for plotting
    # Charts now show raw prices (not scaled)
    timestamps = list(data['timestamps'])
    raw_prices = list(data['raw_prices'])
    
    # Hard-coded Y-axis limits for each asset
    y_axis_limits = {
        'BTC-USD': [94000, 100000],
        'GC': [4575, 4675],
        'SI': [85, 95]
    }
    y_axis_range = y_axis_limits.get(symbol_key, None)
    
    # Create the main line trace (raw price)
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=raw_prices,
        mode='lines',
        name='Price',
        line=dict(color='#0D3562', width=2),
        hovertemplate='<b>Time:</b> %{x}<br><b>Price:</b> %{y:.2f}<extra></extra>'
    ))
    
    # Add overlay text annotation with price change information
    time_str = latest_time.strftime("%H:%M:%S") if latest_time else "N/A"
    change_sign = "+" if price_change >= 0 else ""
    change_pct_sign = "+" if price_change_pct >= 0 else ""
    change_color = "green" if price_change >= 0 else "red"
    
    fig.add_annotation(
        text=f"<b>Price: {latest_raw:.2f}</b><br>" +
             f"Price Change: <span style='color:{change_color}'>{change_sign}{price_change:.2f}</span><br>" +
             f"Price Change %: <span style='color:{change_color}'>{change_pct_sign}{price_change_pct:.2f}%</span><br>" +
             f"Updated: {time_str}",
        xref="paper", yref="paper",
        x=0.98, y=0.98,
        xanchor="right", yanchor="top",
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="gray",
        borderwidth=1,
        borderpad=5,
        font=dict(size=11),
        showarrow=False
    )
    
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            font=dict(size=14, color='black')
        ),
        xaxis_title="Time",
        yaxis_title="Price",
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        margin=dict(l=50, r=50, t=60, b=50),
        hovermode='x unified',
        showlegend=False
    )
    
    # Set Y-axis range using hard-coded limits
    if y_axis_range is not None:
        fig.update_yaxes(
            range=y_axis_range,
            autorange=False
        )
    
    return fig

def create_aggregate_chart():
    """Create the aggregate chart showing sum of all scaled prices"""
    # Calculate aggregate values by finding common timestamps
    timestamps = []
    aggregate_values = []
    
    # Check if we have any data
    all_empty = all(len(data_storage[s]['timestamps']) == 0 for s in SYMBOLS.keys())
    
    if all_empty:
        fig = go.Figure()
        fig.add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            title="Equity Curve (BTC×1.023 + GC×7.5 + SI×100)",
            xaxis_title="Time",
            yaxis_title="Total Value",
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        return fig
    
    # For real-time updates, use the latest available value from each symbol
    # and create aggregate points whenever any symbol updates
    # Aggregate = BTC×1.023 + GC×7.5 + SI×100 (using quantities)
    all_timestamps = []
    timestamp_to_values = {}
    
    # Collect all timestamps and their corresponding raw prices
    for symbol_key in SYMBOLS.keys():
        symbol_data = data_storage[symbol_key]
        symbol_timestamps = list(symbol_data['timestamps'])
        symbol_raw = list(symbol_data['raw_prices'])
        quantity = QUANTITIES[symbol_key]  # Use quantity as multiplier for aggregate
        
        for i, ts in enumerate(symbol_timestamps):
            if ts not in timestamp_to_values:
                timestamp_to_values[ts] = {}
            # Multiply raw price by quantity for aggregate calculation
            timestamp_to_values[ts][symbol_key] = symbol_raw[i] * quantity
            if ts not in all_timestamps:
                all_timestamps.append(ts)
    
    # Sort timestamps
    all_timestamps.sort()
    
    # Calculate aggregate for each timestamp using latest available values
    # For each timestamp, use the most recent value from each symbol
    current_values = {}
    for ts in all_timestamps:
        # Update current values with any new data at this timestamp
        if ts in timestamp_to_values:
            current_values.update(timestamp_to_values[ts])
        
        # Calculate aggregate from current values
        total = sum(current_values.values()) if current_values else 0.0
        
        if total > 0:  # Only add if we have valid data
            timestamps.append(ts)
            aggregate_values.append(total)
    
    # Get latest aggregate value and calculate change
    latest_aggregate = aggregate_values[-1] if aggregate_values else 0
    latest_time = timestamps[-1] if timestamps else None
    time_str = latest_time.strftime("%H:%M:%S") if latest_time else "N/A"
    
    # Calculate aggregate price change from previous day
    aggregate_price_change = 0.0
    aggregate_price_change_pct = 0.0
    if len(aggregate_values) > 1:
        # Get previous day's aggregate by finding the value from ~24 hours ago
        # For simplicity, use the first value in the series as previous day reference
        # Or calculate from individual symbol previous day prices
        prev_aggregate = 0.0
        for symbol_key in SYMBOLS.keys():
            symbol_data = data_storage[symbol_key]
            if symbol_data['previous_day_price'] is not None:
                prev_aggregate += symbol_data['previous_day_price'] * QUANTITIES[symbol_key]
        
        if prev_aggregate > 0:
            aggregate_price_change = latest_aggregate - prev_aggregate
            aggregate_price_change_pct = (aggregate_price_change / prev_aggregate * 100) if prev_aggregate > 0 else 0.0
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=aggregate_values,
        mode='lines',
        name='Aggregate',
        line=dict(color='#0D3562', width=2),
        hovertemplate='<b>Time:</b> %{x}<br><b>Total:</b> %{y:.2f}<extra></extra>'
    ))
    
    # Add overlay text annotation with price change information
    change_sign = "+" if aggregate_price_change >= 0 else ""
    change_pct_sign = "+" if aggregate_price_change_pct >= 0 else ""
    change_color = "green" if aggregate_price_change >= 0 else "red"
    
    fig.add_annotation(
        text=f"<b>Price: {latest_aggregate:.2f}</b><br>" +
             f"Price Change: <span style='color:{change_color}'>{change_sign}{aggregate_price_change:.2f}</span><br>" +
             f"Price Change %: <span style='color:{change_color}'>{change_pct_sign}{aggregate_price_change_pct:.2f}%</span><br>" +
             f"Updated: {time_str}",
        xref="paper", yref="paper",
        x=0.98, y=0.98,
        xanchor="right", yanchor="top",
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="gray",
        borderwidth=1,
        borderpad=5,
        font=dict(size=11),
        showarrow=False
    )
    
    # Hard-coded Y-axis limits for equity curve
    y_axis_range = [140000, 145000]
    
    fig.update_layout(
        title=dict(
            text="Equity Curve (BTC×1.023 + GC×7.5 + SI×100)",
            x=0.5,
            font=dict(size=14, color='black')
        ),
        xaxis_title="Time",
        yaxis_title="Total Value",
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=50, r=50, t=60, b=50),
        hovermode='x unified',
        showlegend=False
    )
    
    # Set Y-axis range using hard-coded limits
    fig.update_yaxes(
        range=y_axis_range,
        autorange=False
    )
    
    return fig

def get_macro_impact(macro_key, pct):
    """Get impact legend for macro product showing effect on BTC, Gold, Silver.
    
    Returns list of html.Span elements for colored display.
    
    Args:
        macro_key: One of 'DXY', 'TNX', 'VIX', 'GSPC', 'CL'
        pct: Daily percentage change (float) or None
    
    Returns:
        List of html.Span elements representing (B?,G?,S?)
    """
    # Define impact mappings
    impact_map = {
        'DXY': {
            'up': ('↓', '↓', '↓'),    # UP: (B↓,G↓,S↓)
            'down': ('↑', '↑', '↑'),  # DOWN: (B↑,G↑,S↑)
        },
        'TNX': {
            'up': ('↓', '↓', '↓'),    # UP: (B↓,G↓,S↓)
            'down': ('↑', '↑', '↑'),  # DOWN: (B↑,G↑,S↑)
        },
        'VIX': {
            'up': ('↓', '↑', '-'),    # UP: (B↓,G↑,S-)
            'down': ('↑', '↓', '-'),  # DOWN: (B↑,G↓,S-)
        },
        'GSPC': {
            'up': ('↑', '-', '↑'),    # UP: (B↑,G-,S↑)
            'down': ('↓', '-', '↓'),  # DOWN: (B↓,G-,S↓)
        },
        'CL': {
            'up': ('-', '↑', '↑'),    # UP: (B-,G↑,S↑)
            'down': ('-', '↓', '↓'),  # DOWN: (B-,G↓,S↓)
        }
    }
    
    # Determine direction or neutral
    if pct is None or pct == 0.0:
        b_arrow, g_arrow, s_arrow = '-', '-', '-'
    elif pct > 0:
        b_arrow, g_arrow, s_arrow = impact_map[macro_key]['up']
    else:
        b_arrow, g_arrow, s_arrow = impact_map[macro_key]['down']
    
    # Color mapping
    def get_color(arrow):
        if arrow == '↑':
            return '#00AA00'  # Green
        elif arrow == '↓':
            return '#DD0000'  # Red
        else:
            return '#808080'  # Gray
    
    # Build spans with colored arrows
    spans = [
        html.Span('('),
        html.Span('B', style={'color': '#333'}),
        html.Span(b_arrow, style={'color': get_color(b_arrow)}),
        html.Span(',', style={'color': '#333'}),
        html.Span('G', style={'color': '#333'}),
        html.Span(g_arrow, style={'color': get_color(g_arrow)}),
        html.Span(',', style={'color': '#333'}),
        html.Span('S', style={'color': '#333'}),
        html.Span(s_arrow, style={'color': get_color(s_arrow)}),
        html.Span(')', style={'color': '#333'})
    ]
    
    return spans

def create_daily_change_meter():
    """Create a daily % change meter for 5 macro products (Bookmap-style vertical bars)"""
    
    # Container for all 5 meters
    meter_containers = []
    
    # Count net arrows across all macro products for title
    b_up_count = 0
    b_down_count = 0
    g_up_count = 0
    g_down_count = 0
    s_up_count = 0
    s_down_count = 0
    
    for symbol_key in ['DXY', 'TNX', 'VIX', 'GSPC', 'CL']:
        data = data_storage.get(symbol_key, {})
        base_label = MACRO_LABELS[symbol_key]
        
        # Get current price
        current_price = None
        if data.get('raw_prices'):
            current_price = data['raw_prices'][-1]
        
        # Format label with current price
        if current_price is not None:
            label = f"{base_label} = {current_price:.2f}"
        else:
            label = f"{base_label} = N/A"
        
        # Calculate daily % change
        pct_change = 0.0
        pct_str = "N/A"
        bar_color = "#808080"  # Gray for N/A
        bar_height = "0%"
        bar_position = "bottom"
        
        if current_price is not None and data.get('previous_day_price') is not None:
            previous_price = data['previous_day_price']
            
            if previous_price > 0:
                pct_change = ((current_price - previous_price) / previous_price) * 100
                pct_str = f"{pct_change:+.2f}%"
                
                # Determine color
                if pct_change > 0:
                    bar_color = "#00AA00"  # Green
                elif pct_change < 0:
                    bar_color = "#DD0000"  # Red
                else:
                    bar_color = "#808080"  # Gray
                
                # Calculate bar height using vol-adjusted scaling
                # Get typical move for this macro symbol
                typical_move = typical_move_pct_map.get(symbol_key)
                
                # Fallback scales if typical move not computed yet
                fallback_scales = {
                    'DXY': 0.8,
                    'TNX': 2.0,
                    'VIX': 6.0,
                    'GSPC': 1.2,
                    'CL': 3.0
                }
                
                scale = typical_move if typical_move is not None else fallback_scales.get(symbol_key, 2.0)
                
                # Normalize magnitude: abs(move) / scale, clamped to 1.0
                magnitude = min(abs(pct_change) / scale, 1.0)
                bar_height = f"{magnitude * 50}%"  # 50% of container = full scale
                
                # Position: positive grows up, negative grows down
                if pct_change > 0:
                    bar_position = "bottom"
                else:
                    bar_position = "top"
        
        # Create single meter
        meter = html.Div([
            # Label at top (with current price)
            html.Div(label, style={
                'fontSize': '11px',
                'fontWeight': 'bold',
                'textAlign': 'center',
                'marginBottom': '4px',
                'color': '#333'
            }),
            # Meter container
            html.Div([
                # Center line
                html.Div(style={
                    'position': 'absolute',
                    'top': '50%',
                    'left': '0',
                    'right': '0',
                    'height': '1px',
                    'backgroundColor': '#999',
                    'zIndex': '1'
                }),
                # Bar
                html.Div(style={
                    'position': 'absolute',
                    'left': '20%',
                    'right': '20%',
                    'height': bar_height,
                    bar_position: '50%',
                    'backgroundColor': bar_color,
                    'zIndex': '2',
                    'transition': 'all 0.3s ease'
                })
            ], style={
                'position': 'relative',
                'height': '100px',
                'backgroundColor': '#f5f5f5',
                'border': '1px solid #ddd',
                'borderRadius': '4px'
            }),
            # Value label at bottom (with impact legend)
            html.Div([
                html.Span(pct_str, style={
                    'fontSize': '12px',
                    'fontWeight': 'bold',
                    'color': bar_color
                }),
                html.Span(' '),
                *get_macro_impact(symbol_key, pct_change if current_price is not None and data.get('previous_day_price') is not None else None)
            ], style={
                'fontSize': '12px',
                'fontWeight': 'bold',
                'textAlign': 'center',
                'marginTop': '4px'
            })
        ], style={
            'flex': '1',
            'minWidth': '80px',
            'margin': '0 8px'
        })
        
        meter_containers.append(meter)
        
        # Count arrows for title summary
        if current_price is not None and data.get('previous_day_price') is not None:
            # Determine impact arrows for this macro product using same logic as get_macro_impact
            impact_map = {
                'DXY': {'up': ('↓', '↓', '↓'), 'down': ('↑', '↑', '↑')},
                'TNX': {'up': ('↓', '↓', '↓'), 'down': ('↑', '↑', '↑')},
                'VIX': {'up': ('↓', '↑', '-'), 'down': ('↑', '↓', '-')},
                'GSPC': {'up': ('↑', '-', '↑'), 'down': ('↓', '-', '↓')},
                'CL': {'up': ('-', '↑', '↑'), 'down': ('-', '↓', '↓')}
            }
            
            if pct_change == 0.0:
                b_arrow, g_arrow, s_arrow = '-', '-', '-'
            elif pct_change > 0:
                b_arrow, g_arrow, s_arrow = impact_map[symbol_key]['up']
            else:
                b_arrow, g_arrow, s_arrow = impact_map[symbol_key]['down']
            
            # Count arrows
            if b_arrow == '↑':
                b_up_count += 1
            elif b_arrow == '↓':
                b_down_count += 1
            
            if g_arrow == '↑':
                g_up_count += 1
            elif g_arrow == '↓':
                g_down_count += 1
            
            if s_arrow == '↑':
                s_up_count += 1
            elif s_arrow == '↓':
                s_down_count += 1
    
    # Calculate net arrows for title
    b_net = b_up_count - b_down_count
    g_net = g_up_count - g_down_count
    s_net = s_up_count - s_down_count
    
    # Format title with net arrows
    title_parts = []
    if b_net != 0:
        title_parts.append(f"{b_net:+d}B")
    else:
        title_parts.append("0B")
    
    if g_net != 0:
        title_parts.append(f"{g_net:+d}G")
    else:
        title_parts.append("0G")
    
    if s_net != 0:
        title_parts.append(f"{s_net:+d}S")
    else:
        title_parts.append("0S")
    
    title_suffix = f" ({', '.join(title_parts)})"
    title_text = f"Daily Change Meter{title_suffix}"
    
    # Wrapper
    return html.Div([
        html.H4(title_text, style={
            'textAlign': 'center',
            'marginBottom': '16px',
            'color': '#333'
        }),
        html.Div(meter_containers, style={
            'display': 'flex',
            'justifyContent': 'center',
            'alignItems': 'stretch',
            'padding': '16px',
            'backgroundColor': '#fff',
            'borderRadius': '8px',
            'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'
        })
    ], style={
        'marginTop': '24px',
        'marginBottom': '24px'
    })

def create_position_table(buying_premium_on=True):
    """Create a position table with P/L and daily change information
    
    Args:
        buying_premium_on: If True, use premium-adjusted entry prices. If False, remove premium.
    """
    rows = []
    
    # Calculate totals
    total_unrealized_pl = 0.0
    total_daily_change = 0.0
    total_market_value = 0.0
    total_entry_value = 0.0
    
    for symbol_key in ['BTC-USD', 'GC', 'SI']:
        data = data_storage[symbol_key]
        entry_price = ENTRY_PRICES[symbol_key]
        quantity = QUANTITIES[symbol_key]
        
        # Adjust entry price based on buying premium toggle
        if not buying_premium_on:
            if symbol_key == 'GC':
                entry_price = entry_price - 70.0  # Remove $70 premium
            elif symbol_key == 'SI':
                entry_price = entry_price - 5.0   # Remove $5 premium
        
        # Get current price
        if data['raw_prices']:
            current_price = data['raw_prices'][-1]
            
            # Calculate market value
            market_value = current_price * quantity
            
            # Calculate unrealized P/L
            unrealized_pl = (current_price - entry_price) * quantity
            unrealized_pl_pct = ((current_price - entry_price) / entry_price * 100) if entry_price > 0 else 0.0
            
            # Calculate daily change
            daily_change = 0.0
            daily_change_pct = 0.0
            if data['previous_day_price'] is not None:
                daily_change = (current_price - data['previous_day_price']) * quantity
                daily_change_pct = ((current_price - data['previous_day_price']) / data['previous_day_price'] * 100) if data['previous_day_price'] > 0 else 0.0
            
            # Format values
            entry_str = f"${entry_price:,.2f}"
            current_str = f"${current_price:,.2f}"
            market_value_str = f"${market_value:,.2f}"
            # Format quantity - show decimals when needed (up to 4 decimal places, remove trailing zeros)
            if quantity == int(quantity):
                qty_str = f"{int(quantity):,}"
            else:
                # Format with up to 4 decimal places and remove trailing zeros
                qty_str = f"{quantity:,.4f}".rstrip('0').rstrip('.')
            
            # Color coding for P/L
            pl_color = "green" if unrealized_pl >= 0 else "red"
            pl_pct_color = "green" if unrealized_pl_pct >= 0 else "red"
            daily_color = "green" if daily_change >= 0 else "red"
            daily_pct_color = "green" if daily_change_pct >= 0 else "red"
            
            # Format P/L values
            pl_sign = "+" if unrealized_pl >= 0 else ""
            pl_pct_sign = "+" if unrealized_pl_pct >= 0 else ""
            daily_sign = "+" if daily_change >= 0 else ""
            daily_pct_sign = "+" if daily_change_pct >= 0 else ""
            
            rows.append(
                html.Tr([
                    html.Td(symbol_key, style={'font-weight': 'bold'}),
                    html.Td(qty_str, style={'text-align': 'right'}),
                    html.Td(entry_str, style={'text-align': 'right'}),
                    html.Td(current_str, style={'text-align': 'right'}),
                    html.Td(market_value_str, style={'text-align': 'right'}),
                    html.Td(
                        f"{pl_sign}${unrealized_pl:,.2f}",
                        style={'text-align': 'right', 'color': pl_color, 'font-weight': 'bold'}
                    ),
                    html.Td(
                        f"{pl_pct_sign}{unrealized_pl_pct:.2f}%",
                        style={'text-align': 'right', 'color': pl_pct_color}
                    ),
                    html.Td(
                        f"{daily_sign}${daily_change:,.2f}",
                        style={'text-align': 'right', 'color': daily_color}
                    ),
                    html.Td(
                        f"{daily_pct_sign}{daily_change_pct:.2f}%",
                        style={'text-align': 'right', 'color': daily_pct_color}
                    ),
                ])
            )
            
            total_unrealized_pl += unrealized_pl
            total_daily_change += daily_change
            total_market_value += market_value
            total_entry_value += entry_price * quantity
        else:
            # No data available
            # Format quantity - show decimals when needed (up to 4 decimal places, remove trailing zeros)
            if quantity == int(quantity):
                qty_str = f"{int(quantity):,}"
            else:
                # Format with up to 4 decimal places and remove trailing zeros
                qty_str = f"{quantity:,.4f}".rstrip('0').rstrip('.')
            rows.append(
                html.Tr([
                    html.Td(symbol_key, style={'font-weight': 'bold'}),
                    html.Td(qty_str, style={'text-align': 'right'}),
                    html.Td(f"${entry_price:,.2f}", style={'text-align': 'right'}),
                    html.Td("N/A", style={'text-align': 'right'}),
                    html.Td("N/A", style={'text-align': 'right'}),
                    html.Td("N/A", style={'text-align': 'right'}),
                    html.Td("N/A", style={'text-align': 'right'}),
                    html.Td("N/A", style={'text-align': 'right'}),
                    html.Td("N/A", style={'text-align': 'right'}),
                ])
            )
    
    # Add total row
    total_pl_color = "green" if total_unrealized_pl >= 0 else "red"
    total_daily_color = "green" if total_daily_change >= 0 else "red"
    total_pl_sign = "+" if total_unrealized_pl >= 0 else ""
    total_daily_sign = "+" if total_daily_change >= 0 else ""
    
    # Calculate total daily change % as (total_daily_change $) / (total_market_value) * 100
    total_daily_change_pct = (total_daily_change / total_market_value * 100) if total_market_value > 0 else 0.0
    total_daily_pct_sign = "+" if total_daily_change_pct >= 0 else ""
    
    # Calculate total unrealized P/L % as (total_unrealized_pl $) / (total_entry_value) * 100
    total_unrealized_pl_pct = (total_unrealized_pl / total_entry_value * 100) if total_entry_value > 0 else 0.0
    total_pl_pct_sign = "+" if total_unrealized_pl_pct >= 0 else ""
    
    rows.append(
        html.Tr([
            html.Td("TOTAL", style={'font-weight': 'bold', 'border-top': '2px solid #000'}),
            html.Td("", style={'border-top': '2px solid #000'}),
            html.Td("", style={'border-top': '2px solid #000'}),
            html.Td("", style={'border-top': '2px solid #000'}),
            html.Td(
                f"${total_market_value:,.2f}",
                style={'text-align': 'right', 'font-weight': 'bold', 'border-top': '2px solid #000'}
            ),
            html.Td(
                f"{total_pl_sign}${total_unrealized_pl:,.2f}",
                style={'text-align': 'right', 'color': total_pl_color, 'font-weight': 'bold', 'border-top': '2px solid #000'}
            ),
            html.Td(
                f"{total_pl_pct_sign}{total_unrealized_pl_pct:.2f}%",
                style={'text-align': 'right', 'color': total_pl_color, 'font-weight': 'bold', 'border-top': '2px solid #000'}
            ),
            html.Td(
                f"{total_daily_sign}${total_daily_change:,.2f}",
                style={'text-align': 'right', 'color': total_daily_color, 'font-weight': 'bold', 'border-top': '2px solid #000'}
            ),
            html.Td(
                f"{total_daily_pct_sign}{total_daily_change_pct:.2f}%",
                style={'text-align': 'right', 'color': total_daily_color, 'font-weight': 'bold', 'border-top': '2px solid #000'}
            ),
        ])
    )
    
    table = dbc.Table([
        html.Thead([
            html.Tr([
                html.Th("Asset", style={'text-align': 'left'}),
                html.Th("Quantity", style={'text-align': 'right'}),
                html.Th("Avg Entry Price", style={'text-align': 'right'}),
                html.Th("Current Price", style={'text-align': 'right'}),
                html.Th("Market Value", style={'text-align': 'right'}),
                html.Th("Unrealized P/L ($)", style={'text-align': 'right'}),
                html.Th("Unrealized P/L (%)", style={'text-align': 'right'}),
                html.Th("Daily Change ($)", style={'text-align': 'right'}),
                html.Th("Daily Change (%)", style={'text-align': 'right'}),
            ])
        ]),
        html.Tbody(rows)
    ], bordered=True, hover=True, responsive=True, striped=True, className="mt-4")
    
    return table

# Initial data fetch on startup (before first callback)
update_data()

# Define the app layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.H1("Price Dashboard", className="text-center mb-4"),
            html.P("Real-time price monitoring with scaling multipliers", 
                   className="text-center text-muted mb-4")
        ])
    ]),
    
    # Position table at the top
    dbc.Row([
        dbc.Col([
            dbc.Row([
                dbc.Col([
                    html.H3("Position Table", className="mb-3 d-inline-block me-3")
                ], width="auto"),
                dbc.Col([
                    html.Div([
                        html.Label("Considering Buying Premium: ", className="me-2", style={'font-weight': 'normal'}),
                        dcc.Checklist(
                            id='buying-premium-toggle',
                            options=[
                                {'label': '', 'value': 'on'}
                            ],
                            value=['on'],  # Default to ON
                            inline=True,
                            labelStyle={'margin-left': '5px', 'cursor': 'pointer'}
                        ),
                        html.Label("Faster refreshes: ", className="me-2 ms-3", style={'font-weight': 'normal'}),
                        dcc.Checklist(
                            id='faster-refresh-toggle',
                            options=[
                                {'label': '', 'value': 'on'}
                            ],
                            value=[],  # Default to OFF (60s cadence)
                            inline=True,
                            labelStyle={'margin-left': '5px', 'cursor': 'pointer'}
                        ),
                        html.Label("Slower refreshes: ", className="me-2 ms-3", style={'font-weight': 'normal'}),
                        dcc.Checklist(
                            id='slower-refresh-toggle',
                            options=[
                                {'label': '', 'value': 'on'}
                            ],
                            value=[],  # Default to OFF (60s cadence)
                            inline=True,
                            labelStyle={'margin-left': '5px', 'cursor': 'pointer'}
                        )
                    ], className="d-flex align-items-center", style={'margin-top': '0.75rem'})
                ], width="auto")
            ]),
            html.Div(id='position-table')
        ], width=12)
    ]),
    
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='btc-chart')
        ], width=12, className="mb-3")
    ]),
    
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='gc-chart')
        ], width=12, className="mb-3")
    ]),
    
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='si-chart')
        ], width=12, className="mb-3")
    ]),
    
    dbc.Row([
        dbc.Col([
            dcc.Graph(id='aggregate-chart')
        ], width=12, className="mb-3")
    ]),
    
    # Daily change meter (5 macro products)
    dbc.Row([
        dbc.Col([
            html.Div(id='daily-change-meter')
        ], width=12)
    ]),
    
    # Auto-refresh interval
    dcc.Interval(
        id='interval-component',
        interval=REFRESH_INTERVAL,
        n_intervals=0
    ),
    
    # Status indicator
    html.Div(id='status', className="text-center text-muted mt-3")
    
], fluid=True)

# Callbacks for updating charts, position table, and macro meter
@app.callback(
    [Output('btc-chart', 'figure'),
     Output('gc-chart', 'figure'),
     Output('si-chart', 'figure'),
     Output('aggregate-chart', 'figure'),
     Output('position-table', 'children'),
     Output('daily-change-meter', 'children'),
     Output('status', 'children')],
    [Input('interval-component', 'n_intervals'),
     Input('buying-premium-toggle', 'value'),
     Input('faster-refresh-toggle', 'value'),
     Input('slower-refresh-toggle', 'value')]
)
def update_charts(n, buying_premium_value, faster_refresh_value, slower_refresh_value):
    """Update all charts and position table on interval
    
    This callback runs every 5 seconds (UI refresh), but data fetching
    is gated based on the refresh toggles:
    - Faster refreshes ON: Fetch data every 15 seconds
    - Slower refreshes ON: Fetch data every 300 seconds (5 minutes)
    - Both OFF (default): Fetch data every 60 seconds
    """
    global last_fetch_epoch
    
    # Determine fetch cadence based on toggles (faster takes priority)
    faster_refresh_on = 'on' in (faster_refresh_value or [])
    slower_refresh_on = 'on' in (slower_refresh_value or [])
    
    if faster_refresh_on:
        fetch_cadence = 15  # seconds
    elif slower_refresh_on:
        fetch_cadence = 300  # seconds (5 minutes)
    else:
        fetch_cadence = 60  # seconds (default)
    
    # Fetch gate: only call update_data() if enough time has passed
    current_time = time.time()
    time_since_last_fetch = current_time - last_fetch_epoch
    
    # On first run (last_fetch_epoch == 0), always fetch
    if last_fetch_epoch == 0.0 or time_since_last_fetch >= fetch_cadence:
        update_data()  # Attempt to fetch new data (handles errors internally)
    
    # Determine buying premium state from checklist value
    buying_premium_on = 'on' in (buying_premium_value or [])
    
    # Create charts (now showing raw prices, multipliers moved to position table)
    # Charts use cached data_storage, which is updated only when fetch gate allows
    btc_fig = create_chart('BTC-USD', 'BTC-USD')
    gc_fig = create_chart('GC', 'Gold (GC)')
    si_fig = create_chart('SI', 'Silver (SI)')
    aggregate_fig = create_aggregate_chart()
    
    # Create position table with buying premium toggle state
    position_table = create_position_table(buying_premium_on=buying_premium_on)
    
    # Create daily change meter for macro products
    daily_meter = create_daily_change_meter()
    
    # Status message: show UI refresh, fetch cadence, and last fetch time
    status_msg = (f"UI refresh: {REFRESH_INTERVAL/1000}s | "
                  f"Fetch cadence: {fetch_cadence}s | "
                  f"Last fetch: {last_fetch_time_str}")
    
    return btc_fig, gc_fig, si_fig, aggregate_fig, position_table, daily_meter, status_msg

if __name__ == '__main__':
    # Configure for both local and Cloudflare proxy access
    app.run(
        debug=True,
        host='0.0.0.0',
        port=8002,
        threaded=True,  # Enable threading for better performance
        # Don't set SERVER_NAME to allow proxy forwarding
    )

