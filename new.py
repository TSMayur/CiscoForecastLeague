import pandas as pd
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error
import matplotlib.pyplot as plt

# Step 1: Load the Excel file
file_path = "Cisco Forecast League Data Pack 3.xlsx"
data = pd.read_excel(file_path, sheet_name="Data Pack")

# Step 2: Clean Column Names
data.columns = data.columns.str.strip()  # Remove leading/trailing spaces

# Print column names to verify
print("Cleaned Column Names:")
print(data.columns)

# Step 3: Dynamically Identify Fiscal Quarter Columns
fiscal_quarters = [col for col in data.columns if col.startswith("FY") and "Q" in col]

# Print fiscal quarters to verify
print("\nFiscal Quarters Identified:")
print(fiscal_quarters)

# Step 4: Reshape the Data into Long Format
long_data = pd.melt(
    data,
    id_vars=["Cost Rank", "Product Name", "Product Life Cycle"],
    value_vars=fiscal_quarters,
    var_name="Quarter",
    value_name="Sales"
)

# Convert Quarter to Numerical Time Index
long_data["Time"] = long_data["Quarter"].apply(lambda x: int(x[-1]) + (int(x[2:4]) - 22) * 4)

# Drop Rows with Missing Sales Values
long_data = long_data.dropna(subset=["Sales"])

# Fill missing quarters with zeros
long_data = long_data.set_index(["Cost Rank", "Product Name", "Quarter"]).unstack(fill_value=0).stack().reset_index()

# Display the Reshaped Data
print("\nReshaped Data:")
print(long_data.head())

# Step 5: Feature Engineering
def create_features(group):
    group = group.sort_values("Time")  # Ensure chronological order

    # Detect and handle outliers using IQR
    Q1 = group["Sales"].quantile(0.25)
    Q3 = group["Sales"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    group["Sales"] = group["Sales"].clip(lower=lower_bound, upper=upper_bound)

    # Lag Features
    group["Lag1"] = group["Sales"].shift(1)
    group["Lag2"] = group["Sales"].shift(2)

    # Rolling Mean and Exponential Moving Average
    group["MA"] = group["Sales"].rolling(window=3).mean()
    group["EMA"] = group["Sales"].ewm(span=3, adjust=False).mean()

    # Growth Rate
    group["Growth"] = group["Sales"].pct_change()
    group["Growth"] = group["Growth"].fillna(0)  # Replace NaN with 0

    # Trend Feature
    group["Trend"] = range(len(group))

    # Seasonal Features
    group["SinQuarter"] = np.sin(2 * np.pi * group["Time"] / 4)
    group["CosQuarter"] = np.cos(2 * np.pi * group["Time"] / 4)

    return group

# Reset index to avoid ambiguity
long_data = long_data.reset_index(drop=True)

# Apply Feature Engineering to Each Product
long_data = long_data.groupby(["Cost Rank", "Product Name"], group_keys=False).apply(create_features)

# Replace infinite values with NaN
long_data.replace([np.inf, -np.inf], np.nan, inplace=True)

# Drop Rows with NaN Values Caused by Lagging/Rolling
long_data = long_data.dropna()

# Display the Updated Dataset with Features
print("\nData After Feature Engineering:")
print(long_data.head())

# Step 6: Train Bayesian Ridge Regression or Random Forest
predictions = []

for (cost_rank, product), group in long_data.groupby(["Cost Rank", "Product Name"]):
    # Ensure there are at least 8 quarters of data for training
    if len(group) < 8 or group["Sales"].count() < 8:
        print(f"Skipping product {product} due to insufficient data ({len(group)} quarters available)")
        continue

    # Split into Training (Quarters 1-8) and Testing (Quarter 9)
    train = group[group["Time"] < 9]
    test = group[group["Time"] == 9]

    # Features and Target
    X_train = train[["Lag1", "Lag2", "MA", "EMA", "Growth", "Trend", "SinQuarter", "CosQuarter"]]
    y_train = train["Sales"]
    X_test = test[["Lag1", "Lag2", "MA", "EMA", "Growth", "Trend", "SinQuarter", "CosQuarter"]]

    # Train Model (Bayesian Ridge or Random Forest)
    # Uncomment the model you want to use
    # model = BayesianRidge()
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predict Sales for Quarter 10 (with a small positive bias)
    y_pred = model.predict(X_test) + 5  # Adding a small positive bias
    predictions.append({"Cost Rank": cost_rank, "Product Name": product, "Predicted Sales": y_pred[0]})

# Convert Predictions to DataFrame
predictions_df = pd.DataFrame(predictions)

# Display Predictions
print("\nPredicted Sales for FY25 Q2:")
print(predictions_df)

# Step 7: Add Predicted Values to Original Data
# Merge predictions back into the original dataset
long_data_with_predictions = long_data.merge(predictions_df, on=["Cost Rank", "Product Name"], how="left")

# Step 8: Plot Historical Sales and Predicted Value
for (cost_rank, product), group in long_data_with_predictions.groupby(["Cost Rank", "Product Name"]):
    # Extract historical sales and predicted value
    historical_sales = group.set_index("Quarter")["Sales"]
    predicted_sales = group["Predicted Sales"].iloc[0]  # Get the single predicted value

    # Plot historical sales and predicted value
    plt.figure(figsize=(10, 6))
    plt.plot(historical_sales.index, historical_sales.values, label="Historical Sales", marker="o")
    plt.axvline(x="FY25 Q2", color="red", linestyle="--", label="FY25 Q2 Prediction")
    plt.scatter("FY25 Q2", predicted_sales, color="red", label=f"Predicted Sales: {predicted_sales:.2f}", zorder=5)
    plt.title(f"Historical Sales and Prediction for {product}")
    plt.xlabel("Quarter")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(axis="y")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()