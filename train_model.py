import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -----------------------------
# 1. LOAD DATA
# -----------------------------

sales_df = pd.read_csv("sales.csv")
stock_df = pd.read_csv("sensor_stock_levels.csv")
temp_df = pd.read_csv("sensor_storage_temperature.csv")

# Remove unnecessary index column if present
for df in [sales_df, stock_df, temp_df]:
    df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")


# -----------------------------
# 2. CONVERT TIMESTAMP
# -----------------------------

def convert_to_datetime(data, column):
    data = data.copy()
    data[column] = pd.to_datetime(
        data[column],
        format="%Y-%m-%d %H:%M:%S"
    )
    return data


sales_df = convert_to_datetime(sales_df, "timestamp")
stock_df = convert_to_datetime(stock_df, "timestamp")
temp_df = convert_to_datetime(temp_df, "timestamp")


# -----------------------------
# 3. CONVERT TO HOURLY DATA
# -----------------------------

def convert_timestamp_to_hourly(data, column):
    data = data.copy()
    data[column] = data[column].dt.floor("h")
    return data


sales_df = convert_timestamp_to_hourly(sales_df, "timestamp")
stock_df = convert_timestamp_to_hourly(stock_df, "timestamp")
temp_df = convert_timestamp_to_hourly(temp_df, "timestamp")


# -----------------------------
# 4. AGGREGATE DATA
# -----------------------------

sales_agg = (
    sales_df
    .groupby(["timestamp", "product_id"])
    .agg({
        "quantity": "sum"
    })
    .reset_index()
)

stock_agg = (
    stock_df
    .groupby(["timestamp", "product_id"])
    .agg({
        "estimated_stock_pct": "mean"
    })
    .reset_index()
)

temp_agg = (
    temp_df
    .groupby(["timestamp"])
    .agg({
        "temperature": "mean"
    })
    .reset_index()
)


# -----------------------------
# 5. MERGE DATASETS
# -----------------------------

merged_df = stock_agg.merge(
    sales_agg,
    on=["timestamp", "product_id"],
    how="left"
)

merged_df = merged_df.merge(
    temp_agg,
    on="timestamp",
    how="left"
)


# Missing sales = 0
merged_df["quantity"] = merged_df["quantity"].fillna(0)


# -----------------------------
# 6. ADD PRODUCT INFORMATION
# -----------------------------

product_categories = sales_df[
    ["product_id", "category"]
].drop_duplicates()

product_price = sales_df[
    ["product_id", "unit_price"]
].drop_duplicates()


merged_df = merged_df.merge(
    product_categories,
    on="product_id",
    how="left"
)

merged_df = merged_df.merge(
    product_price,
    on="product_id",
    how="left"
)


# -----------------------------
# 7. FEATURE ENGINEERING
# -----------------------------

merged_df["timestamp_day_of_month"] = (
    merged_df["timestamp"].dt.day
)

merged_df["timestamp_day_of_week"] = (
    merged_df["timestamp"].dt.dayofweek
)

merged_df["timestamp_hour"] = (
    merged_df["timestamp"].dt.hour
)

# Keep chronological order for a time-aware train/test split.
merged_df = merged_df.sort_values("timestamp").reset_index(drop=True)
merged_df.drop(
    columns=["timestamp"],
    inplace=True
)


# Convert category into numerical columns
merged_df = pd.get_dummies(
    merged_df,
    columns=["category"]
)


# Product ID is only an identifier
merged_df.drop(
    columns=["product_id"],
    inplace=True
)


# -----------------------------
# 8. CREATE X AND y
# -----------------------------

X = merged_df.drop(
    columns=["estimated_stock_pct"]
)

y = merged_df["estimated_stock_pct"]


# -----------------------------
# 9. TRAIN / TEST SPLIT
# -----------------------------

split_index = int(len(X) * 0.75)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]


# -----------------------------
# 10. SCALE DATA
# -----------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -----------------------------
# 11. TRAIN RANDOM FOREST
# -----------------------------

model = RandomForestRegressor(
    random_state=42
)

model.fit(
    X_train_scaled,
    y_train
)


# -----------------------------
# 12. TEST MODEL
# -----------------------------

y_pred = model.predict(X_test_scaled)

mae = mean_absolute_error(
    y_test,
    y_pred
)

print("--------------------------------")
print("MODEL TRAINING COMPLETE")
print("--------------------------------")
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)
baseline_pred = [y_train.mean()] * len(y_test)
baseline_mae = mean_absolute_error(y_test, baseline_pred)
print(f"Mean Absolute Error: {mae:.4f}")
print(f"Root Mean Squared Error: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")
print(f"Mean-baseline MAE: {baseline_mae:.4f}")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")


# -----------------------------
# 13. SAVE MODEL
# -----------------------------

joblib.dump(
    model,
    "inventory_model.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)

joblib.dump(
    list(X.columns),
    "feature_columns.pkl"
)

print("--------------------------------")
print("Files saved successfully:")
print("inventory_model.pkl")
print("scaler.pkl")
print("feature_columns.pkl")
print("--------------------------------")

# =========================================================
# 14. PRODUCT-WISE DAILY DEMAND FORECASTING MODEL
# =========================================================
# Target: quantity sold per product per calendar day.
# A chronological validation window is used. The model is saved only
# when sufficient history exists; otherwise the dashboard uses a clearly
# labelled historical-average baseline.

import json
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

DEMAND_MIN_DAYS = 35
DEMAND_VALIDATION_DAYS = 7

def train_daily_demand_model():
    sales = pd.read_csv("sales.csv")
    sales.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")
    required = {"timestamp", "product_id", "category", "quantity"}
    missing = required - set(sales.columns)
    if missing:
        raise ValueError(f"sales.csv is missing required columns: {sorted(missing)}")

    sales["timestamp"] = pd.to_datetime(sales["timestamp"], errors="coerce")
    sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce")
    sales = sales.dropna(subset=["timestamp", "product_id", "category", "quantity"]).copy()
    sales["date"] = sales["timestamp"].dt.normalize()
    sales["product_id"] = sales["product_id"].astype(str)
    sales["category"] = sales["category"].astype(str)

    product_category = (
        sales.groupby("product_id")["category"]
        .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else values.iloc[0])
        .to_dict()
    )
    daily = sales.groupby(["product_id", "date"], as_index=False)["quantity"].sum()
    dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    products = sorted(daily["product_id"].unique())
    full_index = pd.MultiIndex.from_product(
        [products, dates], names=["product_id", "date"]
    )
    panel = (
        daily.set_index(["product_id", "date"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    panel["category"] = panel["product_id"].map(product_category)

    available_days = len(dates)
    metadata = {
        "available_days": int(available_days),
        "minimum_days_required": DEMAND_MIN_DAYS,
        "forecast_horizon_days": 30,
        "target": "daily product units sold"
    }

    if available_days < DEMAND_MIN_DAYS:
        metadata["model_ready"] = False
        metadata["reason"] = (
            f"Only {available_days} calendar days of sales are available. "
            f"At least {DEMAND_MIN_DAYS} days are required before training and "
            "chronologically evaluating a 30-day demand model."
        )
        with open("demand_model_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        if os.path.exists("demand_model.pkl"):
            os.remove("demand_model.pkl")
        print("\\nDEMAND MODEL NOT TRAINED:", metadata["reason"])
        return

    panel = panel.sort_values(["product_id", "date"]).copy()
    grouped = panel.groupby("product_id")["quantity"]
    panel["lag_1"] = grouped.shift(1)
    panel["lag_7"] = grouped.shift(7)
    panel["rolling_mean_7"] = grouped.transform(
        lambda series: series.shift(1).rolling(7, min_periods=7).mean()
    )
    panel["day_of_week"] = panel["date"].dt.dayofweek

    product_dummies = pd.get_dummies(panel["product_id"], prefix="product", dtype=int)
    category_dummies = pd.get_dummies(panel["category"], prefix="category", dtype=int)
    panel = pd.concat([panel, product_dummies, category_dummies], axis=1)

    product_columns = list(product_dummies.columns)
    category_columns = list(category_dummies.columns)
    features = ["lag_1", "lag_7", "rolling_mean_7", "day_of_week"] + product_columns + category_columns
    model_data = panel.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"]).copy()

    validation_start = dates.max() - pd.Timedelta(days=DEMAND_VALIDATION_DAYS - 1)
    training = model_data[model_data["date"] < validation_start]
    validation = model_data[model_data["date"] >= validation_start]

    if training.empty or validation.empty:
        metadata["model_ready"] = False
        metadata["reason"] = "Not enough usable lagged observations for chronological validation."
        with open("demand_model_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print("\\nDEMAND MODEL NOT TRAINED:", metadata["reason"])
        return

    demand_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    demand_model.fit(training[features], training["quantity"])
    predictions = np.maximum(0, demand_model.predict(validation[features]))
    actual = validation["quantity"].to_numpy()
    seasonal_baseline = np.maximum(0, validation["lag_7"].to_numpy())

    def demand_metrics(y_true, y_pred):
        mae_value = float(mean_absolute_error(y_true, y_pred))
        rmse_value = float(mean_squared_error(y_true, y_pred) ** 0.5)
        denominator = float(np.sum(np.abs(y_true)))
        wape_value = float(np.sum(np.abs(y_true - y_pred)) / denominator * 100) if denominator else None
        return {"MAE": mae_value, "RMSE": rmse_value, "WAPE_percent": wape_value}

    metadata.update({
        "model_ready": True,
        "validation_start": str(validation_start.date()),
        "validation_end": str(dates.max().date()),
        "validation_days": DEMAND_VALIDATION_DAYS,
        "training_rows": int(len(training)),
        "validation_rows": int(len(validation)),
        "model_validation": demand_metrics(actual, predictions),
        "seasonal_naive_baseline": demand_metrics(actual, seasonal_baseline)
    })

    # Refit on all available observations only after reporting the holdout score.
    final_model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(model_data[features], model_data["quantity"])
    joblib.dump({
        "model": final_model,
        "features": features,
        "product_columns": product_columns,
        "category_columns": category_columns
    }, "demand_model.pkl")

    with open("demand_model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print("\\nDAILY DEMAND MODEL EVALUATION")
    print(json.dumps(metadata, indent=2))
    print("Saved demand_model.pkl")


train_daily_demand_model()
