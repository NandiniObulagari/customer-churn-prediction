import pandas as pd
import numpy as np

# -------------------------------
# 1. Load Data
# -------------------------------
# Replace 'online_retail.csv' with your file path
df = pd.read_csv("Online Retail.csv", encoding="ISO-8859-1")

# -------------------------------
# 2. Basic Cleaning
# -------------------------------
# Drop rows without CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove returns (negative Quantity)
df = df[df["Quantity"] > 0]

# Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Compute total price
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# -------------------------------
# 3. Define churn reference date
# -------------------------------
# Let's say churn = no purchases in the last 90 days of dataset
max_date = df["InvoiceDate"].max()
churn_threshold = max_date - pd.Timedelta(days=90)

# -------------------------------
# 4. Aggregate features per CustomerID
# -------------------------------
customer_df = df.groupby("CustomerID").agg({
    "InvoiceDate": [lambda x: (max_date - x.max()).days,  # Recency
                    "count"],                            # Frequency
    "TotalPrice": "sum",                                 # Monetary
    "InvoiceNo": pd.Series.nunique,                      # Unique orders
    "StockCode": pd.Series.nunique,                      # Unique products
    "Quantity": ["mean", "sum"]                          # Avg basket size, total qty
})

# Flatten multi-level column names
customer_df.columns = ["Recency", "Frequency", "Monetary", 
                       "UniqueOrders", "UniqueProducts", 
                       "AvgQuantity", "TotalQuantity"]

customer_df = customer_df.reset_index()

# -------------------------------
# 5. Create Churn Label
# -------------------------------
# If customer's last purchase date < churn_threshold → churned
last_purchase = df.groupby("CustomerID")["InvoiceDate"].max().reset_index()
last_purchase["Churn"] = np.where(last_purchase["InvoiceDate"] < churn_threshold, 1, 0)

# Merge with features
final_df = customer_df.merge(last_purchase[["CustomerID", "Churn"]], on="CustomerID")

# -------------------------------
# 6. Normalize numeric features (optional, for NN input)
# -------------------------------
from sklearn.preprocessing import StandardScaler

features = ["Recency", "Frequency", "Monetary", 
            "UniqueOrders", "UniqueProducts", 
            "AvgQuantity", "TotalQuantity"]

scaler = StandardScaler()
final_df[features] = scaler.fit_transform(final_df[features])

# -------------------------------
# 7. Final Dataset Ready
# -------------------------------
print(final_df.head())

# Save for modeling
final_df.to_csv("customer_churn_dataset.csv", index=False)
