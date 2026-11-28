import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


def add_features(df):
    df = df.copy()
    df["BedroomRatio"] = df["AveBedrms"] / df["AveRooms"]
    df["IncomePerRoom"] = df["MedInc"] / df["AveRooms"]
    d_sf = np.sqrt((df["Latitude"] - 37.77) ** 2 + (df["Longitude"] + 122.42) ** 2)
    d_la = np.sqrt((df["Latitude"] - 34.05) ** 2 + (df["Longitude"] + 118.24) ** 2)
    df["DistNearestCity"] = np.minimum(d_sf, d_la)
    return df


@st.cache_resource(show_spinner="Training model (first load only)...")
def train():
    raw = fetch_california_housing(as_frame=True).frame
    data = add_features(raw)
    X, y = data.drop(columns=["MedHouseVal"]), data["MedHouseVal"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    r2 = r2_score(y_te, pred)
    mae = mean_absolute_error(y_te, pred) * 100000
    sample = X_te.sample(min(1500, len(X_te)), random_state=1)
    imp = permutation_importance(model, sample, y_te.loc[sample.index],
                                 scoring="r2", n_repeats=3, random_state=42)
    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    map_df = raw[["Latitude", "Longitude"]].rename(
        columns={"Latitude": "lat", "Longitude": "lon"}).sample(min(2500, len(raw)), random_state=1)
    return model, r2, mae, importance, map_df, list(X.columns)


# ---- UI ----
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")
model, r2, mae, importance, map_df, columns = train()

st.title("🏠 California House Price Predictor")
st.caption("Machine learning model (Gradient Boosting) trained on 20,640 California districts. "
           "Adjust the inputs and get an estimated median house value.")

CITIES = {"San Francisco": (37.77, -122.42), "Los Angeles": (34.05, -118.24),
          "San Diego": (32.72, -117.16), "Sacramento": (38.58, -121.49),
          "Custom location": None}

left, right = st.columns([1, 1])
with left:
    st.subheader("District details")
    city = st.selectbox("Location", list(CITIES.keys()))
    if CITIES[city] is None:
        lat = st.slider("Latitude", 32.5, 42.0, 36.5)
        lon = st.slider("Longitude", -124.3, -114.3, -119.5)
    else:
        lat, lon = CITIES[city]
    income = st.slider("Median household income ($10,000s)", 0.5, 15.0, 4.0, 0.1)
    age = st.slider("Median house age (years)", 1, 52, 25)
    rooms = st.slider("Average rooms per household", 2.0, 10.0, 5.5, 0.1)
    bedrooms = st.slider("Average bedrooms per household", 0.8, 2.0, 1.1, 0.05)
    population = st.slider("District population", 100, 5000, 1500, 50)
    occupancy = st.slider("Average people per household", 1.0, 6.0, 3.0, 0.1)

row = add_features(pd.DataFrame([{
    "MedInc": income, "HouseAge": age, "AveRooms": rooms, "AveBedrms": bedrooms,
    "Population": population, "AveOccup": occupancy, "Latitude": lat, "Longitude": lon}]))[columns]
price = float(model.predict(row)[0]) * 100000

with right:
    st.subheader("Estimated price")
    st.metric("Median house value", f"${price:,.0f}")
    st.caption(f"Typical model error: about ±${mae:,.0f}")
    st.map(pd.concat([map_df, pd.DataFrame({"lat": [lat], "lon": [lon]})]), size=60)
    st.caption("Dots show districts in the dataset. Your chosen location is included.")

st.divider()
c1, c2 = st.columns([1, 2])
with c1:
    st.subheader("Model performance")
    st.metric("R² score (test set)", f"{r2:.3f}")
    st.metric("Mean absolute error", f"${mae:,.0f}")
with c2:
    st.subheader("What drives prices?")
    st.bar_chart(importance)
