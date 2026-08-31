# CodeAlpha Internship - Task 3
# Car Price Prediction with Machine Learning

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

df = pd.read_csv("CarPrice_Assignment.csv")

print("First 5 rows:")
print(df.head())


# --------------------------------------------------
# 2. Dataset Information
# --------------------------------------------------

print("\nDataset Information:")
df.info()


# --------------------------------------------------
# 3. Missing Values
# --------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())


# --------------------------------------------------
# 4. Separate Features and Target
# --------------------------------------------------

X = df.drop("price", axis=1)
y = df["price"]


# Remove car_ID because it is only an identifier
if "car_ID" in X.columns:
    X = X.drop("car_ID", axis=1)


# --------------------------------------------------
# 5. Identify Numerical and Categorical Columns
# --------------------------------------------------

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    exclude=["object"]
).columns.tolist()


print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)


# --------------------------------------------------
# 6. Preprocessing
# --------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ),
        (
            "numerical",
            "passthrough",
            numerical_columns
        )
    ]
)


# --------------------------------------------------
# 7. Create Machine Learning Model
# --------------------------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)


# Create pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# --------------------------------------------------
# 8. Split Dataset
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------------------------
# 9. Train Model
# --------------------------------------------------

pipeline.fit(X_train, y_train)


# --------------------------------------------------
# 10. Make Predictions
# --------------------------------------------------

y_pred = pipeline.predict(X_test)


# --------------------------------------------------
# 11. Evaluate Model
# --------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)


print("\n----- MODEL PERFORMANCE -----")

print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")
print(f"Root Mean Squared Error: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")


# --------------------------------------------------
# 12. Actual vs Predicted Prices
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred
)

plt.xlabel("Actual Car Price")
plt.ylabel("Predicted Car Price")
plt.title("Actual vs Predicted Car Prices")

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 13. Prediction Comparison
# --------------------------------------------------

comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

print("\nActual vs Predicted Prices:")
print(comparison.head(10))


# --------------------------------------------------
# 14. Final Message
# --------------------------------------------------

print("\nTask 3 completed successfully!")