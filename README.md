# Airbnb NYC Price Prediction

## Overview
This project is part of my Data Analytics internship at **Algonive** (Month 2). It analyzes Airbnb NYC listings to understand what drives pricing and builds a machine learning model to predict listing prices based on features like location, room type, and availability.

## Dataset
- **Source:** Kaggle — New York City Airbnb Open Data (AB_NYC_2019)
- **Size:** ~48,900 listings, cleaned down to ~48,400 after removing invalid/outlier prices

## Approach
1. Data cleaning (handled missing values, removed $0 and extreme outlier prices using the 99th percentile cutoff)
2. Exploratory Data Analysis (price by room type, borough, and geographic distribution)
3. Feature engineering (one-hot encoding for room type and borough)
4. Trained and compared two models: Linear Regression and Random Forest Regressor
5. Evaluated using RMSE and R² Score
6. Visualized actual vs predicted prices and feature importance

## Results
- **Random Forest** outperformed Linear Regression — RMSE ~$73, R² ~0.51
- Location (latitude/longitude) and room type were the strongest predictors of price

## Tools Used
- Python (Pandas, NumPy)
- Matplotlib, Seaborn (visualization)
- Scikit-learn (Linear Regression, Random Forest, train/test split, metrics)
- Streamlit (interactive dashboard)

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
streamlit run app.py
```

## Files
- `AB_NYC_2019.csv` — raw dataset
- `airbnb_price_prediction.ipynb` — full analysis notebook
- `app.py` — Streamlit dashboard
- `README.md` — project documentation
