import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


st.set_page_config(page_title="Car Price Predictor", page_icon="🚘", layout="centered")


@st.cache_data
def load_data():
    csv_path = "quikr_car.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError("quikr_car.csv app.py ke saath same folder mein hona chahiye.")

    cars = pd.read_csv(csv_path).rename(columns={"Price": "price"})
    required_columns = ["name", "company", "year", "price", "kms_driven", "fuel_type"]
    missing_columns = sorted(set(required_columns) - set(cars.columns))
    if missing_columns:
        raise ValueError(f"Dataset mein columns missing hain: {missing_columns}")

    cars = cars[required_columns].copy()
    cars["price"] = (
        cars["price"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9.]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )
    cars["kms_driven"] = (
        cars["kms_driven"].astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9.]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )
    cars["year"] = pd.to_numeric(cars["year"], errors="coerce")
    for column in ["name", "company", "fuel_type"]:
        cars[column] = cars[column].astype("string").str.strip()

    cars = cars.dropna(subset=required_columns)
    cars = cars[(cars["price"] > 0) & (cars["kms_driven"] >= 0)]
    cars["year"] = cars["year"].astype(int)
    return cars


@st.cache_resource
def train_model(cars):
    features = ["name", "company", "year", "kms_driven", "fuel_type"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["name", "company", "fuel_type"]),
            ("numeric", "passthrough", ["year", "kms_driven"]),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
        ]
    )
    model.fit(cars[features], cars["price"])
    return model


st.markdown(
    """
    <style>
    :root { --ink: #17324d; --muted: #617387; --teal: #176b73; --gold: #e9a23b; }
    .stApp { background: #f3f7f8; }
    [data-testid="stToolbar"], [data-testid="stDecoration"],
    [data-testid="stStatusWidget"], .stAppDeployButton,
    [data-testid="stActionButton"], [data-testid="stAppDeployButton"],
    [class*="viewerBadge"], [class*="stStatusWidget"],
    [class*="stActionButton"], #MainMenu, footer { visibility: hidden !important;
                                                 display: none !important; }
    .block-container { max-width: 980px; padding: 2.8rem 2rem 4rem; }
    .hero { background: linear-gradient(120deg, #123b55 0%, #176b73 100%); color: white;
            padding: 2.3rem 2.6rem; border-radius: 18px; margin-bottom: 1.4rem;
            box-shadow: 0 12px 30px rgba(23, 50, 77, .16); }
    .hero h1 { margin: 0; font-size: 2.5rem; letter-spacing: 0; }
    .hero p { margin: .7rem 0 0; color: #dceff0; font-size: 1.05rem; }
    .section-title { color: var(--ink); font-size: 1.35rem; font-weight: 700;
                     margin: .3rem 0 1rem; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #dce6ea;
                                    border-radius: 12px; padding: .9rem 1rem; }
    div[data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stMetricValue"] { color: var(--ink); }
    div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
        color: var(--ink); font-weight: 600; }
    div.stButton > button { width: 100%; min-height: 3.1rem; background: var(--gold);
                            color: #17324d; border: 0; border-radius: 9px;
                            font-size: 1.05rem; font-weight: 700; }
    div.stButton > button:hover { background: #f2b85c; color: #17324d; }
    div[data-testid="stAlert"] { border-radius: 12px; }
    .prediction-label { color: var(--muted); font-size: .95rem; margin-bottom: .2rem; }
    .prediction-value { color: var(--teal); font-size: 2.1rem; font-weight: 800; }
    </style>
    <div class="hero">
      <h1>Car Price Predictor</h1>
      <p>Reliable used-car price estimates powered by your historical dataset.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    cars = load_data()
    model = train_model(cars)
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

metric_columns = st.columns(3)
metric_columns[0].metric("Clean records", f"{len(cars):,}")
metric_columns[1].metric("Companies", f"{cars['company'].nunique():,}")
metric_columns[2].metric("Fuel types", f"{cars['fuel_type'].nunique():,}")

st.markdown('<div class="section-title">Enter car details</div>', unsafe_allow_html=True)
form_columns = st.columns(2, gap="large")
with form_columns[0]:
    companies = sorted(cars["company"].unique().tolist())
    company = st.selectbox("Company", companies)
    company_models = sorted(cars.loc[cars["company"] == company, "name"].unique().tolist())
    car_name = st.selectbox("Model", company_models)
    year = st.selectbox("Purchase year", sorted(cars["year"].unique(), reverse=True))
with form_columns[1]:
    fuel_type = st.selectbox("Fuel type", sorted(cars["fuel_type"].unique().tolist()))
    kms_driven = st.number_input(
        "Kilometres driven",
        min_value=0,
        max_value=1_000_000,
        value=30_000,
        step=1_000,
        help="Approximate total kilometres driven by the car.",
    )
    st.write("")
    predict_clicked = st.button("Predict Price", type="primary")

if predict_clicked:
    input_car = pd.DataFrame([{
        "name": car_name,
        "company": company,
        "year": year,
        "kms_driven": kms_driven,
        "fuel_type": fuel_type,
    }])
    predicted_price = model.predict(input_car)[0]
    st.markdown(
        f'<div class="prediction-label">Estimated selling price</div>'
        f'<div class="prediction-value">₹{predicted_price:,.2f}</div>',
        unsafe_allow_html=True,
    )
    st.caption("Estimate historical dataset ke prices par based hai.")

st.divider()
st.caption("Car Price Predictor • Random Forest regression model")