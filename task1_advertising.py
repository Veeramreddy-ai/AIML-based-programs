# Task 1: Advertising vs Sales (Linear Regression)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("tasks.py/advertising_large.csv")
print("Dataset shape:", df.shape)
print("First 20 rows:\n", df.head(20))

# Features and target
X = df[["Advertising"]]
y = df["Sales"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MSE:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Plot
plt.scatter(X_test, y_test, color="blue")
plt.plot(X_test, y_pred, color="red")
plt.xlabel("Advertising")
plt.ylabel("Sales")
plt.title("Sales vs Advertising (Linear Regression)")
plt.show()
