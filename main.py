
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("Data/Housing.csv")

print("DATASET LOADED SUCCESSFULLY!")

print("\nFirst 5 Rows:")
print(df.head())



print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


categorical_columns = df.select_dtypes(
    include=["object"]
).columns

print("\nCategorical Columns:")
print(categorical_columns.tolist())

df_encoded = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)


X = df_encoded.drop("price", axis=1)
y = df_encoded["price"]

print("\nPreprocessing Completed!")

print("\nInput Features Shape:")
print(X.shape)

print("\nTarget Variable Shape:")
print(y.shape)

print("\nProcessed Dataset:")
print(df_encoded.head())


from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN-TEST SPLIT COMPLETED!")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)


from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("\nLINEAR REGRESSION MODEL TRAINED SUCCESSFULLY!")


y_pred = model.predict(X_test)

print("\nActual House Prices:")
print(y_test.head())

print("\nPredicted House Prices:")
print(y_pred[:5])


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)


print("\nMODEL EVALUATION RESULTS")

print("Mean Absolute Error (MAE):", mae)

print("Mean Squared Error (MSE):", mse)

print("R2 Score:", r2)


plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

min_price = min(y_test.min(), y_pred.min())
max_price = max(y_test.max(), y_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    color="red",
    linewidth=2,
    label="Perfect Prediction"
)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")

plt.show()


print("\nMODEL COEFFICIENT INTERPRETATION")

# Display model intercept
print("\nModel Intercept:")
print(model.intercept_)


coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Coefficients:")
print(coefficients)


coefficients = coefficients.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nSorted Feature Coefficients:")
print(coefficients)



# ==========================================
# STEP 11: SIMPLE LINEAR REGRESSION
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Use only area as the input feature
X_simple = df[["area"]]
y_simple = df["price"]

# Split the data
X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
    X_simple,
    y_simple,
    test_size=0.2,
    random_state=42
)


simple_model = LinearRegression()

simple_model.fit(X_train_simple, y_train_simple)


y_pred_simple = simple_model.predict(X_test_simple)

print("\nSIMPLE LINEAR REGRESSION")
print("Model trained successfully!")

print("\nCoefficient:", simple_model.coef_[0])
print("Intercept:", simple_model.intercept_)


plt.figure(figsize=(8, 6))

plt.scatter(X_test_simple["area"], y_test_simple,
            label="Actual Prices", alpha=0.6)


sorted_indices = np.argsort(X_test_simple["area"].values)

plt.plot(
    X_test_simple["area"].values[sorted_indices],
    y_pred_simple[sorted_indices],
    color="red",
    label="Regression Line"
)

plt.xlabel("Area")
plt.ylabel("House Price")
plt.title("Simple Linear Regression: Area vs House Price")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("simple_linear_regression.png")
plt.show()


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

simple_mae = mean_absolute_error(y_test_simple, y_pred_simple)

simple_mse = mean_squared_error(y_test_simple, y_pred_simple)

simple_r2 = r2_score(y_test_simple, y_pred_simple)

print("\nSIMPLE LINEAR REGRESSION EVALUATION")

print("MAE:", simple_mae)
print("MSE:", simple_mse)
print("R2 Score:", simple_r2)


comparison = pd.DataFrame({
    "Model": [
        "Simple Linear Regression",
        "Multiple Linear Regression"
    ],
    "MAE": [
        simple_mae,
        mae
    ],
    "MSE": [
        simple_mse,
        mse
    ],
    "R2 Score": [
        simple_r2,
        r2
    ]
})

print("\nMODEL COMPARISON")
print(comparison)

plt.figure(figsize=(8, 5))

plt.bar(comparison["Model"], comparison["R2 Score"])

plt.title("Simple vs Multiple Linear Regression")
plt.ylabel("R2 Score")
plt.xlabel("Regression Models")

plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()
