"""Quick test to verify data fetching works"""
import yfinance as yf

print("Testing data fetch for BTC-USD, GC, and SI...")

symbols = {
    'BTC-USD': 'BTC-USD',
    'GC': 'GC=F',
    'SI': 'SI=F'
}

for name, symbol in symbols.items():
    try:
        print(f"\nFetching {name} ({symbol})...")
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1d", interval="1m")
        
        if hist.empty:
            print(f"  ⚠ No minute data, trying daily...")
            hist = ticker.history(period="5d", interval="1d")
        
        if not hist.empty and 'Close' in hist.columns:
            price = float(hist['Close'].iloc[-1])
            print(f"  SUCCESS! Price: ${price:.2f}")
        else:
            print(f"  FAILED: No data available")
    except Exception as e:
        print(f"  ERROR: {e}")

print("\nTest complete!")

