import streamlit as st
import pandas as pd
import joblib
import os
import json


# =========================================================
# LOAD MODEL
# =========================================================

model = joblib.load("inventory_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

sales_df = pd.read_csv("sales.csv")
sales_df.drop(columns=["Unnamed: 0"], inplace=True, errors="ignore")

categories = sorted(
    sales_df["category"].dropna().unique().tolist()
)


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="StockSense AI",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* ---------- GENERAL ---------- */

    .stApp {
        background: #f7f9fc;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Hide Streamlit branding */
    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    /* ---------- HEADER ---------- */

    .hero {
        background: linear-gradient(
            135deg,
            #111827 0%,
            #1e293b 55%,
            #334155 100%
        );

        padding: 38px 42px;
        border-radius: 24px;
        margin-bottom: 28px;
        box-shadow: 0 12px 35px rgba(15, 23, 42, 0.15);
    }

    .hero-title {
        color: white;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 8px;
        letter-spacing: -1px;
    }

    .hero-subtitle {
        color: #cbd5e1;
        font-size: 17px;
        line-height: 1.6;
        max-width: 760px;
    }

    .hero-tag {
        display: inline-block;
        background: rgba(255,255,255,0.12);
        color: #e2e8f0;
        padding: 7px 14px;
        border-radius: 20px;
        font-size: 13px;
        margin-bottom: 18px;
    }

    /* ---------- SECTION TITLES ---------- */

    .section-title {
        font-size: 24px;
        font-weight: 750;
        color: #111827;
        margin-top: 12px;
        margin-bottom: 16px;
    }

    .section-description {
        color: #64748b;
        margin-bottom: 20px;
    }

    /* ---------- CARDS ---------- */

    .card {
        background: white;
        padding: 24px;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 5px 18px rgba(15, 23, 42, 0.05);
    }

    .card-title {
        font-size: 16px;
        font-weight: 700;
        color: #334155;
        margin-bottom: 8px;
    }

    .card-value {
        font-size: 30px;
        font-weight: 800;
        color: #111827;
    }

    .card-label {
        font-size: 13px;
        color: #94a3b8;
        margin-top: 5px;
    }

    /* ---------- RESULT ---------- */

    .result-card {
        background: white;
        border-radius: 24px;
        padding: 34px;
        border: 1px solid #e5e7eb;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.07);
        text-align: center;
    }

    .result-label {
        color: #64748b;
        font-size: 15px;
        margin-bottom: 8px;
    }

    .result-number {
        color: #111827;
        font-size: 58px;
        font-weight: 850;
        letter-spacing: -2px;
    }

    .result-small {
        color: #94a3b8;
        font-size: 13px;
        margin-top: 5px;
    }

    /* ---------- STATUS ---------- */

    .status {
        display: inline-block;
        padding: 8px 18px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 14px;
        margin-top: 18px;
    }

    .status-low {
        background: #fee2e2;
        color: #b91c1c;
    }

    .status-medium {
        background: #fef3c7;
        color: #92400e;
    }

    .status-good {
        background: #dcfce7;
        color: #166534;
    }

    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        background: #111827;
    }

    section[data-testid="stSidebar"] * {
        color: #e5e7eb;
    }

    /* ---------- BUTTON ---------- */

    .stButton > button {
        width: 100%;
        height: 52px;
        border-radius: 12px;
        border: none;
        font-size: 16px;
        font-weight: 700;
        background: #111827;
        color: white;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background: #334155;
        transform: translateY(-1px);
    }

    /* ---------- INPUT ---------- */

    div[data-baseweb="input"] {
        border-radius: 10px;
    }

    /* ---------- FOOTER ---------- */

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 13px;
        margin-top: 35px;
        padding-top: 20px;
        border-top: 1px solid #e2e8f0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <h2 style="color:white; margin-bottom:5px;">
        StockSense AI
        </h2>

        <p style="color:#94a3b8;">
        Intelligent Inventory Analytics
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Inventory Analytics")
    st.write("Explore product demand forecasts and inventory insights.")
    
st.title("📦 Inventory Intelligence")
st.write("AI-powered inventory demand forecasting using Random Forest Machine Learning.")

# =========================================================
# TOP KPI CARDS
# =========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">ML Algorithm</div>
            <div class="card-value">RF</div>
            <div class="card-label">Random Forest Regression</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">Data Sources</div>
            <div class="card-value">03</div>
            <div class="card-label">Sales & Sensor datasets</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">Prediction</div>
            <div class="card-value">Stock %</div>
            <div class="card-label">Estimated inventory level</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col4:
    st.markdown(
        """
        <div class="card">
            <div class="card-title">Application</div>
            <div class="card-value">AI</div>
            <div class="card-label">Inventory decision support</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.write("")


# =========================================================
# INPUT AREA
# =========================================================

st.markdown(
    '<div class="section-title">Prediction Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Enter the current product and environmental information '
    'to estimate the inventory stock level.'
    '</div>',
    unsafe_allow_html=True
)


left, right = st.columns([1.15, 0.85])


with left:

    st.markdown(
        '<div class="card-title">Product Information</div>',
        unsafe_allow_html=True
    )

    input1, input2 = st.columns(2)

    with input1:

        quantity = st.number_input(
            "Quantity Sold",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        unit_price = st.number_input(
            "Unit Price",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

    with input2:

        category = st.selectbox(
            "Product Category",
            categories
        )

        temperature = st.number_input(
            "Storage Temperature °C",
            value=25.0,
            step=0.5
        )


with right:

    st.markdown(
        '<div class="card-title">Time Information</div>',
        unsafe_allow_html=True
    )

    day_of_month = st.number_input(
        "Day of Month",
        min_value=1,
        max_value=31,
        value=15
    )

    day_names = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    day_of_week = st.selectbox(
        "Day of Week",
        range(7),
        format_func=lambda x: day_names[x]
    )

    hour = st.slider(
        "Hour of Day",
        0,
        23,
        12
    )


st.write("")

predict = st.button(
    "Predict Inventory Level",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if predict:

    input_data = pd.DataFrame({
        "quantity": [quantity],
        "unit_price": [unit_price],
        "temperature": [temperature],
        "timestamp_day_of_month": [day_of_month],
        "timestamp_day_of_week": [day_of_week],
        "timestamp_hour": [hour]
    })


    # Category encoding

    for column in feature_columns:

        if column.startswith("category_"):
            input_data[column] = 0


    category_column = "category_" + str(category)

    if category_column in input_data.columns:
        input_data[category_column] = 1


    # Make sure every model feature exists

    for column in feature_columns:

        if column not in input_data.columns:
            input_data[column] = 0


    input_data = input_data[feature_columns]


    # Scale

    input_scaled = scaler.transform(input_data)


    # Prediction

    prediction = model.predict(input_scaled)[0]

    prediction_percentage = prediction * 100

    prediction_percentage = max(
        0,
        min(100, prediction_percentage)
    )


    # =====================================================
    # RESULT
    # =====================================================

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-title">Prediction Result</div>',
        unsafe_allow_html=True
    )


    result_left, result_right = st.columns(
        [1, 1.25]
    )


    # ---------------- RESULT CARD ----------------

    with result_left:

        st.markdown(
            f"""
            <div class="result-card">

                <div class="result-label">
                    ESTIMATED STOCK LEVEL
                </div>

                <div class="result-number">
                    {prediction_percentage:.2f}%
                </div>

                <div class="result-small">
                    Predicted by Random Forest Regression
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


    # ---------------- STATUS ----------------

    with result_right:

        st.markdown(
            '<div class="card-title">Inventory Health</div>',
            unsafe_allow_html=True
        )

        st.progress(
            int(prediction_percentage)
        )

        if prediction_percentage < 20:

            status = "LOW STOCK"

            st.markdown(
                '<div class="status status-low">'
                'LOW STOCK'
                '</div>',
                unsafe_allow_html=True
            )

            st.error(
                "Inventory replenishment may be required."
            )


        elif prediction_percentage < 50:

            status = "MEDIUM STOCK"

            st.markdown(
                '<div class="status status-medium">'
                'MEDIUM STOCK'
                '</div>',
                unsafe_allow_html=True
            )

            st.warning(
                "Continue monitoring inventory levels."
            )


        else:

            status = "HEALTHY STOCK"

            st.markdown(
                '<div class="status status-good">'
                'HEALTHY STOCK'
                '</div>',
                unsafe_allow_html=True
            )

            st.success(
                "Current inventory level is healthy."
            )


    # =====================================================
    # PREDICTION DETAILS
    # =====================================================

    st.write("")
    st.markdown(
        '<div class="section-title">Prediction Details</div>',
        unsafe_allow_html=True
    )


    d1, d2, d3, d4 = st.columns(4)


    with d1:
        st.metric(
            "Category",
            category
        )


    with d2:
        st.metric(
            "Quantity",
            f"{quantity:.0f}"
        )


    with d3:
        st.metric(
            "Unit Price",
            f"₹{unit_price:.2f}"
        )


    with d4:
        st.metric(
            "Temperature",
            f"{temperature:.1f}°C"
        )


    # =====================================================
    # SUMMARY
    # =====================================================

    with st.expander("View Prediction Summary"):

        summary = pd.DataFrame({
            "Parameter": [
                "Product Category",
                "Quantity Sold",
                "Unit Price",
                "Temperature",
                "Day of Month",
                "Day of Week",
                "Hour",
                "Estimated Stock",
                "Inventory Status"
            ],

            "Value": [
                category,
                quantity,
                f"₹ {unit_price:.2f}",
                f"{temperature:.1f} °C",
                day_of_month,
                day_names[day_of_week],
                hour,
                f"{prediction_percentage:.2f}%",
                status
            ]
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )




# =========================================================
# 30-DAY PRODUCT DEMAND FORECAST
# =========================================================

st.write("")
st.divider()
st.markdown(
    '<div class="section-title">30-Day Product Demand Forecast</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="section-description">'
    'Select a product to estimate its daily demand for the next 30 days.'
    '</div>',
    unsafe_allow_html=True
)

demand_sales = sales_df.copy()
demand_sales["timestamp"] = pd.to_datetime(demand_sales["timestamp"], errors="coerce")
demand_sales["quantity"] = pd.to_numeric(demand_sales["quantity"], errors="coerce")
demand_sales = demand_sales.dropna(subset=["timestamp", "product_id", "category", "quantity"])
demand_sales["date"] = demand_sales["timestamp"].dt.normalize()

product_lookup = (
    demand_sales.groupby("product_id")
    .agg(category=("category", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
         product_name=("product_id", "first"))
    .reset_index()
)
product_lookup["product_id"] = product_lookup["product_id"].astype(str)

demand_categories = sorted(demand_sales["category"].dropna().astype(str).unique().tolist())
fc1, fc2 = st.columns([0.8, 1.2])
with fc1:
    demand_category = st.selectbox(
        "Forecast Category",
        demand_categories,
        key="demand_category"
    )

filtered_products = (
    demand_sales[demand_sales["category"].astype(str) == demand_category]["product_id"]
    .astype(str).drop_duplicates().sort_values().tolist()
)
with fc2:
    selected_product = st.selectbox(
        "Select Product",
        filtered_products,
        key="demand_product"
    )

product_history = (
    demand_sales[demand_sales["product_id"].astype(str) == selected_product]
    .groupby("date")["quantity"].sum().sort_index()
)
if not product_history.empty:
    full_dates = pd.date_range(product_history.index.min(), product_history.index.max(), freq="D")
    product_history = product_history.reindex(full_dates, fill_value=0).astype(float)

forecast_button = st.button(
    "Generate 30-Day Demand Forecast",
    use_container_width=True,
    key="generate_demand_forecast"
)

if forecast_button:
    if product_history.empty:
        st.error("No sales history is available for this product.")
    else:
        demand_model_path = "demand_model.pkl"
        demand_meta_path = "demand_model_metrics.json"
        demand_model_artifact = None
        demand_meta = {}

        if os.path.exists(demand_meta_path):
            try:
                with open(demand_meta_path, "r", encoding="utf-8") as meta_file:
                    demand_meta = json.load(meta_file)
            except (OSError, json.JSONDecodeError):
                demand_meta = {}

        if os.path.exists(demand_model_path):
            try:
                demand_model_artifact = joblib.load(demand_model_path)
            except Exception as model_error:
                st.warning(f"Demand model could not be loaded: {model_error}")

        forecast_dates = pd.date_range(
            product_history.index.max() + pd.Timedelta(days=1),
            periods=30,
            freq="D"
        )
        forecast_values = []
        forecast_method = "Historical average baseline"

        if demand_model_artifact is not None and len(product_history) >= 7:
            try:
                demand_model = demand_model_artifact["model"]
                demand_features = demand_model_artifact["features"]
                product_columns = demand_model_artifact["product_columns"]
                category_columns = demand_model_artifact["category_columns"]
                values = list(product_history.astype(float).values)

                for forecast_date in forecast_dates:
                    row = {
                        "lag_1": values[-1],
                        "lag_7": values[-7],
                        "rolling_mean_7": float(pd.Series(values[-7:]).mean()),
                        "day_of_week": forecast_date.dayofweek
                    }
                    for col in product_columns:
                        row[col] = int(col == "product_" + str(selected_product))
                    for col in category_columns:
                        row[col] = int(col == "category_" + str(demand_category))
                    model_input = pd.DataFrame([row]).reindex(
                        columns=demand_features, fill_value=0
                    )
                    estimate = max(0.0, float(demand_model.predict(model_input)[0]))
                    forecast_values.append(estimate)
                    values.append(estimate)

                forecast_method = "Random Forest demand model"
            except Exception as forecast_error:
                st.warning(
                    "The trained demand model could not forecast this product. "
                    f"Using a historical baseline instead. Details: {forecast_error}"
                )
                forecast_values = []

        if not forecast_values:
            average_daily_demand = float(product_history.mean())
            forecast_values = [average_daily_demand] * 30

        forecast_df = pd.DataFrame({
            "Forecast Date": forecast_dates,
            "Predicted Demand (Units)": [round(x, 2) for x in forecast_values]
        })
        total_demand = float(sum(forecast_values))
        average_demand = float(pd.Series(forecast_values).mean())

        if forecast_method == "Historical average baseline":
            st.warning(
                "This is a baseline estimate, not a validated machine-learning forecast. "
                "The supplied sales history is only seven days long, which is insufficient "
                "to validate a 30-day demand model."
            )
        else:
            st.caption(
                "Forecasts are recursive estimates. Prediction uncertainty generally increases "
                "farther into the 30-day horizon."
            )

        r1, r2, r3 = st.columns(3)
        r1.metric("Expected 30-Day Demand", f"{total_demand:,.1f} units")
        r2.metric("Average Daily Demand", f"{average_demand:,.2f} units")
        r3.metric("Forecast Method", forecast_method)

        st.markdown('<div class="card-title">Daily Demand Forecast</div>', unsafe_allow_html=True)
        chart_data = forecast_df.set_index("Forecast Date")["Predicted Demand (Units)"]
        st.line_chart(chart_data, use_container_width=True)

        with st.expander("View 30-Day Forecast Table", expanded=True):
            st.dataframe(forecast_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download 30-Day Forecast CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8"),
            file_name=f"stocksense_30_day_forecast_{selected_product[:8]}.csv",
            mime="text/csv",
            use_container_width=True
        )

        if demand_meta.get("model_validation"):
            st.markdown('<div class="card-title">Demand Model Evaluation</div>', unsafe_allow_html=True)
            st.caption(
                "Chronological holdout evaluation. Compare the model against the baseline; "
                "lower MAE, RMSE and WAPE are better."
            )
            eval1, eval2 = st.columns(2)
            with eval1:
                st.write("**Random Forest**")
                st.json(demand_meta["model_validation"])
            with eval2:
                st.write("**Seasonal-naive baseline**")
                st.json(demand_meta["seasonal_naive_baseline"])


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        StockSense AI • Inventory Management & Forecasting
        <br>
        Powered by Random Forest Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)