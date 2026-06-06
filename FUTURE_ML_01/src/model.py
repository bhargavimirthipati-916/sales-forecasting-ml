from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
import os

# ===== Paths =====
current_path = os.path.dirname(__file__)
output_path = os.path.join(current_path, '..', 'output', 'forecast.png')
os.makedirs(os.path.join(current_path, '..', 'output'), exist_ok=True)

# ===== Load Data =====
df = pd.read_csv("C:/Users/Bhargavi/Desktop/FUTURE_ML_01/data/sales.csv")

print("Columns in dataset:", df.columns)

# ===== Data Preprocessing =====
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

# Group by date
df = df.groupby('Order Date')['Sales'].sum().reset_index()
df.columns = ['Date', 'Sales']

# Sort by date (IMPORTANT)
df = df.sort_values('Date')

# ===== Feature Engineering =====
df['time_index'] = np.arange(len(df))

X = df[['time_index']]
y = df['Sales']

# ===== Train-Test Split (TIME SERIES STYLE) =====
split_size = int(len(df) * 0.8)

X_train = X[:split_size]
X_test = X[split_size:]

y_train = y[:split_size]
y_test = y[split_size:]

# ===== Model =====
model = LinearRegression()
model.fit(X_train, y_train)

# ===== Predictions =====
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# ===== Accuracy Metrics =====
mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_test_pred)

print("\n📊 Model Accuracy on TEST data:\n")
print(f"MAE  : {mae:.2f}")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# ===== Forecast Future =====
future_steps = 6
future_index = pd.DataFrame({
    'time_index': np.arange(len(df), len(df) + future_steps)
})

future_predictions = model.predict(future_index)

# Future dates
future_dates = pd.date_range(
    start=df['Date'].iloc[-1],
    periods=future_steps + 1,
    freq='W'
)[1:]

# ===== Plot =====
plt.figure(figsize=(12, 6))

# Actual
plt.plot(df['Date'], df['Sales'], label='Actual Sales')

# Train prediction
plt.plot(df['Date'][:split_size], y_train_pred, label='Train Prediction')

# Test prediction
plt.plot(df['Date'][split_size:], y_test_pred, label='Test Prediction')

# Future forecast
plt.plot(future_dates, future_predictions, linestyle='dashed', label='Future Forecast')

plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales Forecasting (Upgraded Project)')
plt.legend()

# ===== Save =====
plt.savefig(output_path)
plt.show()

# ===== Output Table =====
forecast_df = pd.DataFrame({
    'Date': future_dates,
    'Predicted_Sales': future_predictions
})

print("\n🔮 Future Predictions:\n")
print(forecast_df)