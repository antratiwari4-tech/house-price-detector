# California House Price Predictor
https://house-price-detector-bnhmaddfqn7ftmy6wvitvb.streamlit.app/
A web app that estimates median house value for a California district using machine learning.

**Live demo:** _paste your Streamlit link here_

## What it does
- Trains a Gradient Boosting regression model on the California Housing dataset (20,640 districts)
- Lets users change income, house age, rooms, population and location, and returns a price estimate
- Shows model performance (R², mean absolute error) and which features drive prices
- Includes engineered features: bedroom ratio, income per room, distance to nearest major coastal city

## Results
- R² on held-out test set: 0.849
- Mean absolute error:$29256
- Strongest drivers: median income and location

## Tech
Python, pandas, scikit-learn, Streamlit

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
Data is from the 1990 census and house values are capped at $500,000, so predictions are for learning purposes, not real estate advice.
