# Price Dashboard

A real-time dashboard displaying price data for BTC-USD, Gold (GC), and Silver (SI) with scaling multipliers and an aggregate chart.

## Features

- **4 Charts:**
  - BTC-USD (scaled by × 1.023)
  - Gold (GC) (scaled by × 7.5)
  - Silver (SI) (scaled by × 100)
  - Aggregate (sum of all scaled values)

- **Real-time Updates:** Auto-refreshes every 5 seconds
- **Price Overlays:** Each chart displays:
  - Scaled Price (bold, primary)
  - Raw Market Price
  - Last Updated Timestamp (HH:MM:SS, local time)
- **Error Handling:** Gracefully handles missing or delayed data

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the dashboard:
```bash
python app.py
```

The dashboard will be available at `http://localhost:3000`

## Configuration

- **Refresh Interval:** Set in `app.py` (default: 5000ms = 5 seconds)
- **Multipliers:** Defined in `MULTIPLIERS` dictionary
- **Max Data Points:** Set `MAX_DATA_POINTS` to control memory usage (default: 100)

## Data Sources

Uses Yahoo Finance API (via `yfinance`) for free, near-real-time price data:
- BTC-USD: `BTC-USD`
- Gold: `GC=F` (Gold futures)
- Silver: `SI=F` (Silver futures)

## Notes

- Charts display scaled prices as the plotted line
- Raw prices are shown in the overlay for reference
- The aggregate chart sums all three scaled values
- Missing data is handled gracefully without crashing the dashboard

