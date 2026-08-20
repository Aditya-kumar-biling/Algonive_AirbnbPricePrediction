import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.title("Airbnb NYC Price Prediction Dashboard")
st.write("Algonive Data Analytics Internship — Month 2, Task 2")

# Load and clean data
df = pd.read_csv('AB_NYC_2019.csv/AB_NYC_2019.csv')
df = df.drop(['id', 'name', 'host_name', 'last_review'], axis=1)
df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
df = df[df['price'] > 0]
price_cap = df['price'].quantile(0.99)
df = df[df['price'] <= price_cap]
df = df.drop(['neighbourhood', 'host_id'], axis=1)
df = pd.get_dummies(df, columns=['room_type', 'neighbourhood_group'], drop_first=True)

# Train model
X = df.drop('price', axis=1)
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
r2 = r2_score(y_test, rf_predictions)

# Show metrics
st.subheader("Model Performance")
col1, col2 = st.columns(2)
col1.metric("RMSE", f"${rmse:.2f}")
col2.metric("R² Score", f"{r2:.3f}")

# Actual vs Predicted
st.subheader("Actual vs Predicted Price")
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(y_test, rf_predictions, alpha=0.3)
ax.plot([0, 800], [0, 800], color='red', linestyle='--')
ax.set_xlabel('Actual Price')
ax.set_ylabel('Predicted Price')
st.pyplot(fig)

# Feature importance
st.subheader("Feature Importance")
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
fig2, ax2 = plt.subplots(figsize=(10, 6))
sns.barplot(x=importances.values, y=importances.index, ax=ax2)
st.pyplot(fig2)

# Dataset preview
st.subheader("Dataset Preview")
st.dataframe(df.head())