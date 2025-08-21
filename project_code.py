import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

output_dir = 'store_model_plots'
os.makedirs(output_dir, exist_ok=True)

#### Preparing the Data

# Load dataset
df = pd.read_csv("Walmart_Sales.csv")

# Try parsing dates flexibly (handles both MM/DD/YY and DD/MM/YY)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce', dayfirst=True)

# Extract components as Series (not added permanently yet)
day_col = df['Date'].dt.day
month_col = df['Date'].dt.month
year_col = df['Date'].dt.year

# Build new dataframe with time columns replacing Date
cols = df.columns.tolist()
date_index = cols.index('Date')

# Keep all columns except Date
cols = cols[:date_index] + cols[date_index+1:]

# Reconstruct dataframe: insert new time columns at Date's position
df = pd.concat([
    df.iloc[:, :date_index],                 # columns before Date
    pd.DataFrame({
        'Day': day_col,
        'Month': month_col,
        'Year': year_col,
    }, index=df.index),                      # new time columns
    df.iloc[:, date_index+1:]                # columns after Date
], axis=1)

print(df)

#### Correlation Matrices for All Stores

# Get all unique store IDs
store_ids = df['Store'].unique()

# Dictionary to hold adjacency matrices
adjacency_matrices = {}

for store_id in store_ids:
    store_df = df[df['Store'] == store_id]

    # Drop the Store column before correlation
    store_df = store_df.drop(columns=['Store'], errors='ignore')

    # Compute correlation matrix for this store
    corr_matrix = store_df.corr(numeric_only=True)

    # Skip if matrix is empty or invalid
    if corr_matrix.empty or corr_matrix.isnull().values.all():
        print(f"Skipping Store {store_id}: no valid data.")
        continue

    # Store in dictionary 
    adjacency_matrices[store_id] = corr_matrix

    # Optional: Visualize it as a heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title(f'Correlation Matrix - Store {store_id}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"store_{store_id}_correlation_matrix.png"))
    plt.close()

print(f"Generated correlation matrices for {len(adjacency_matrices)} stores.")

##### Linear Regression Plots

store_ids = df['Store'].unique()
store_models = {}

for store_id in store_ids:
    store_df = df[df['Store'] == store_id]
    numeric_df = store_df.select_dtypes(include=[np.number])

    if 'Weekly_Sales' not in numeric_df.columns or numeric_df.shape[0] < 10:
        continue

    # Get correlation with Weekly_Sales
    correlations = numeric_df.corr()['Weekly_Sales'].drop('Weekly_Sales')
    top_features = correlations[correlations.abs() > 0.3].index.tolist()

    # Ensure macro features are always included if present
    for feature in ['Unemployment', 'CPI', 'Fuel_Price']:
        if feature in numeric_df.columns and feature not in top_features:
            top_features.append(feature)

    if not top_features:
        continue

    X = numeric_df[top_features]
    y = numeric_df['Weekly_Sales']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    # Store model info
    store_models[store_id] = {
        'model': model,
        'features': top_features,
        'r2_score': r2,
        'mse': mse,
        'rmse': rmse,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred
    }

    # --- Plot: Predicted vs Actual ---
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='purple')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    plt.xlabel("Actual Weekly Sales")
    plt.ylabel("Predicted Weekly Sales")
    plt.title(f"Predicted vs Actual - Store {store_id}\nR²={r2:.2f}, RMSE={rmse:.2f}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"store_{store_id}_pred_vs_actual.png"))
    plt.close()

print(f"Visualizations and RMSE calculated for {len(store_models)} stores.")