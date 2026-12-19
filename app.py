"""Streamlit interactive price prediction interface matching Chapter 1, Section 14."""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Used-Car Resale Price Predictor", layout="wide")
st.title("Used-Car Resale Price Predictor")
st.caption("SJB Institute of Technology • Dept. of AI&ML • ANUSHRAJ K B [1JB24AI005]")


@st.cache_resource
def load_assets():
    df = pd.read_csv("used_cars_cleaned.csv")
    preprocessor = joblib.load("preprocessor.joblib")
    models = {
        "Tuned Random Forest": joblib.load("tuned_random_forest.joblib"),
        "Tuned Decision Tree": joblib.load("tuned_decision_tree.joblib"),
        "Linear Regression": joblib.load("linear_regression.joblib"),
    }
    comp = pd.read_csv("used_cars_model_comparison.csv")
    return df, preprocessor, models, comp


df, preprocessor, models, comp = load_assets()

with st.sidebar:
    st.header("Vehicle Specifications")
    brands = sorted(df["Brand"].dropna().unique())
    brand = st.selectbox("Brand", brands, index=brands.index("Hyundai") if "Hyundai" in brands else 0)
    brand_models = sorted(df[df["Brand"] == brand]["model"].dropna().unique())
    model_name = st.selectbox("Model", brand_models)
    year = st.slider("Manufacturing Year", int(df["Year"].min()), int(df["Year"].max()), 2019)
    age = max(0, 2025 - year)
    km = st.number_input("Kilometres Driven", min_value=0, max_value=500000, value=42500, step=1000)
    fuel = st.selectbox("Fuel Type", sorted(df["FuelType"].dropna().unique()))
    transmission = st.selectbox("Transmission", sorted(df["Transmission"].dropna().unique()))
    owner = st.selectbox("Owner", sorted(df["Owner"].dropna().unique()))
    posted_month = st.slider("Posted Month", 1, 12, 10)
    chosen = st.selectbox("Model Selection", list(models.keys()))

sample = pd.DataFrame([{
    "Brand": brand,
    "model": model_name,
    "Year": year,
    "Age": age,
    "kmDriven": km,
    "Transmission": transmission,
    "Owner": owner,
    "FuelType": fuel,
    "PostedYear": 2024,
    "PostedMonth": posted_month,
}])

if st.button("Predict Asking Price", type="primary"):
    X_in = preprocessor.transform(sample)
    pred = float(models[chosen].predict(X_in)[0])
    mae = float(comp.loc[comp["Model"] == chosen, "MAE"].values[0])
    st.success(f"### Estimated Asking Price: ₹ {pred:,.0f}")
    st.write(f"Expected range (based on test MAE): ₹ {max(0, pred - mae):,.0f} – ₹ {pred + mae:,.0f}")

st.subheader("Model Comparison")
st.dataframe(comp, use_container_width=True)
