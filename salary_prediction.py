# salary_prediction.py

import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# Step 1: Create Dataset
# -------------------------------
np.random.seed(42)

data = pd.DataFrame({
    "Experience": np.random.randint(1, 10, 50),
    "Test_Score": np.random.randint(40, 100, 50),
    "Interview_Score": np.random.randint(50, 100, 50)
})

# Salary formula (synthetic)
data["Salary"] = (
    data["Experience"] * 5000 +
    data["Test_Score"] * 100 +
    data["Interview_Score"] * 150 +
    np.random.randint(-5000, 5000, 50)
)

print("Dataset Sample:\n", data.head())

# -------------------------------
# Step 2: Train-Test Split
# -------------------------------
X_multi = data[["Experience", "Test_Score", "Interview_Score"]]
X_single = data[["Experience"]]
y = data["Salary"]

X_train_m, X_test_m, y_train, y_test = train_test_split(X_multi, y, test_size=0.2, random_state=42)
X_train_s, X_test_s, _, _ = train_test_split(X_single, y, test_size=0.2, random_state=42)

# -------------------------------
# Step 3: Train Models
# -------------------------------
model_multi = LinearRegression()
model_single = LinearRegression()

model_multi.fit(X_train_m, y_train)
model_single.fit(X_train_s, y_train)

# -------------------------------
# Step 4: Predictions
# -------------------------------
y_pred_multi = model_multi.predict(X_test_m)
y_pred_single = model_single.predict(X_test_s)

# -------------------------------
# Step 5: Evaluation
# -------------------------------
rmse_multi = np.sqrt(mean_squared_error(y_test, y_pred_multi))
r2_multi = r2_score(y_test, y_pred_multi)

rmse_single = np.sqrt(mean_squared_error(y_test, y_pred_single))
r2_single = r2_score(y_test, y_pred_single)

print("\nMultiple Feature Model:")
print("RMSE:", rmse_multi)
print("R2 Score:", r2_multi)

print("\nSingle Feature Model:")
print("RMSE:", rmse_single)
print("R2 Score:", r2_single)

# -------------------------------
# Step 6: Compare & Save Best Model
# -------------------------------
if r2_multi > r2_single:
    best_model = model_multi
    model_name = "multiple_feature_model.pkl"
    print("\nBest Model: Multiple Feature Model")
else:
    best_model = model_single
    model_name = "single_feature_model.pkl"
    print("\nBest Model: Single Feature Model")

# Save model
with open(model_name, "wb") as f:
    pickle.dump(best_model, f)

print(f"Model saved as {model_name}")