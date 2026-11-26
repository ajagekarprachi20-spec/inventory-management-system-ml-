# StockSense AI — Inventory Analytics and 30-Day Demand Forecasting

This enhanced version preserves the original Streamlit dashboard structure, CSS theme, existing stock-level prediction form, and prediction-result components. It adds a separate product-wise 30-day demand forecast panel.

## Existing functionality preserved
- Original StockSense AI dashboard styling and layout
- Original quantity, price, category, temperature, date and hour inputs
- Existing Random Forest stock-percentage prediction
- Existing inventory health status and prediction summary
- Original sales and sensor datasets and saved stock-model artifacts

## Improvements
- Removes development-oriented About/Model project text from the sidebar.
- Changes the stock model's holdout split to chronological order and reports MAE, RMSE, R² and a simple mean baseline.
- Adds a separate daily product-demand forecasting pipeline.
- Demand model uses product-specific daily sales history, lag-1, lag-7, rolling 7-day average and day of week.
- Demand evaluation uses a chronological 7-day holdout and compares Random Forest with a seasonal-naive lag-7 baseline.
- Adds 30-day product forecasts, charts, daily forecast table and CSV export.
- If the sales history is too short, the dashboard displays a clearly labelled historical-average baseline rather than pretending a trained model exists.

## Important data limitation
The supplied sales records span March 1–7, 2022 (7 calendar days). This is not enough history to validate a 30-day demand model. The training pipeline requires at least 35 calendar days before it saves the separate demand model. Add genuine additional sales history before relying on 30-day ML predictions. Do not fabricate sales records.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Train models
```powershell
python train_model.py
```
This trains the original stock-percentage model and attempts to train the separate daily demand model. With the original seven-day sales dataset, the demand model will intentionally not be saved.

## Run the dashboard
```powershell
python -m streamlit run app.py
```
Open http://localhost:8501.

## Demand data format
`sales.csv` must include `timestamp`, `product_id`, `category`, and `quantity`. Each row should represent a real transaction. The system aggregates transactions to product/day totals and treats missing product-days within the observed date span as zero sales.
