
import pandas as pd

# Load dataset
df = pd.read_csv("Books data.csv")

print("Original Dataset Shape:", df.shape)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove extra spaces from text columns
for col in df.select_dtypes(include="str").columns:
    df[col] = df[col].str.strip()

# Convert Price into numeric format
df["Price (TK)"] = (
    df["Price (TK)"]
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Convert Copies Left into numeric format
# Assumption: 50+ is represented as 50
df["Copies Left"] = (
    df["Copies Left"]
    .str.replace("+", "", regex=False)
    .astype(float)
)

# Convert Wished Users into numeric format
df["Wished Users"] = pd.to_numeric(
    df["Wished Users"].str.replace(",", "", regex=False),
    errors="coerce"
)

# Rename Ratings column
df = df.rename(columns={"Ratings": "Ratings"})

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())

# Save cleaned dataset
df.to_csv("Cleaned_Books_Data.csv", index=False)

print("\nData preprocessing completed!")
print("Cleaned dataset saved successfully.")


# Step 2: Variable Selection

# Select dependent and independent variables
model_data = df[
    ["Copies Left", "Price (TK)", "Book Length (Pages)"]
].dropna()

# Define dependent variable
Y = model_data["Copies Left"]

# Define independent variables
X = model_data[["Price (TK)", "Book Length (Pages)"]]

print("\n--- Variable Selection ---")
print("Dependent Variable: Copies Left")
print("Independent Variables:")
print("1. Price (TK)")
print("2. Book Length (Pages)")

print("\nRegression Dataset Shape:", model_data.shape)

print("\nIndependent Variables:")
print(X.head())

print("\nDependent Variable:")
print(Y.head())

print("\nStep 2 completed successfully!")


# Step 3: Multiple Linear Regression

import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Add constant for intercept
X_reg = sm.add_constant(X)

# Build and train regression model
model = sm.OLS(Y, X_reg).fit()

# Generate predictions
predictions = model.predict(X_reg)

# Display regression results
print("\n--- Multiple Linear Regression Results ---")

print("\nRegression Coefficients:")
print(model.params)

print("\nR-squared:", round(model.rsquared, 4))
print("Adjusted R-squared:", round(model.rsquared_adj, 4))

print("\nF-statistic:", round(model.fvalue, 4))
print("Model P-value:", round(model.f_pvalue, 4))

# Calculate error metrics
mae = mean_absolute_error(Y, predictions)
mse = mean_squared_error(Y, predictions)
rmse = np.sqrt(mse)

print("\nMean Absolute Error:", round(mae, 4))
print("Mean Squared Error:", round(mse, 4))
print("Root Mean Squared Error:", round(rmse, 4))

print("\nConfidence Intervals:")
print(model.conf_int())

print("\nStep 3 completed successfully!")


# Step 4: Hypothesis Testing using F-test

alpha = 0.05

print("\n--- Hypothesis Testing ---")

print("H0: Price and Book Length have no significant")
print("    linear relationship with Copies Left.")

print("H1: At least one variable has a significant")
print("    linear relationship with Copies Left.")

print("\nSignificance Level:", alpha)
print("F-statistic:", round(model.fvalue, 4))
print("P-value:", round(model.f_pvalue, 4))

if model.f_pvalue < alpha:
    print("\nDecision: Reject the Null Hypothesis (H0).")
    print("Conclusion: The overall regression model is statistically significant.")
else:
    print("\nDecision: Fail to Reject the Null Hypothesis (H0).")
    print("Conclusion: The overall regression model is not statistically significant.")

print("\nStep 4 completed successfully!")


# Step 5: Regression Visualization

import matplotlib.pyplot as plt

# Graph 1: Actual vs Predicted Copies Left
plt.figure(figsize=(8, 5))
plt.scatter(Y, predictions)
plt.xlabel("Actual Copies Left")
plt.ylabel("Predicted Copies Left")
plt.title("Actual vs Predicted Book Availability")
plt.grid(True)
plt.savefig("actual_vs_predicted.png")
plt.show()

# Graph 2: Residual Plot
residuals = Y - predictions

plt.figure(figsize=(8, 5))
plt.scatter(predictions, residuals)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Copies Left")
plt.ylabel("Residuals")
plt.title("Regression Residual Plot")
plt.grid(True)
plt.savefig("regression_residuals.png")
plt.show()

print("\nStep 5: Graphs generated successfully!")


# MMD Task 6 - Step 1: Check ML Target

print("\n--- TASK 6: ML TARGET ANALYSIS ---")

print("\nStock Status Data Types:")
print(df["Stock Status"].dtype)

print("\nStock Status Categories:")
print(df["Stock Status"].value_counts(dropna=False))

print("\nUnique Stock Status Values:")
print(df["Stock Status"].unique())

print("\nStep 1: ML target analysis completed!")


# TASK 6 - STEP 2: FEATURE SELECTION

print("\n--- TASK 6: FEATURE SELECTION ---")

# Input features
X_ml = df[
    ["Price (TK)", "Book Length (Pages)"]
]

# Target variable
y_ml = df["Copies Left"]

# Remove missing values
ml_data = pd.concat([X_ml, y_ml], axis=1).dropna()

X_ml = ml_data[["Price (TK)", "Book Length (Pages)"]]
y_ml = ml_data["Copies Left"]

print("Input Features:")
print(X_ml.head())

print("\nTarget Variable:")
print(y_ml.head())

print("\nTotal ML Records:", len(ml_data))

print("\nFeature Selection Completed!")


# TASK 6 - STEP 3: MODEL TRAINING AND TESTING

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import pandas as pd

print("\n--- TASK 6: MODEL TRAINING AND TESTING ---")

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_ml, y_ml, test_size=0.20, random_state=42
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Initialize three ML models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    )
}

# Train and evaluate models
results = []

for name, ml_model in models.items():

    # Train model
    ml_model.fit(X_train, y_train)

    # Predict test data
    y_pred = ml_model.predict(X_test)

    # Calculate performance metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("\nModel:", name)
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

# Display model comparison
comparison = pd.DataFrame(results)

print("\n--- MODEL COMPARISON ---")
print(comparison.to_string(index=False))

print("\nStep 3: Model training and testing completed!")

# TASK 6 - STEP 4: ERROR ANALYSIS

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("\n--- TASK 6: ERROR ANALYSIS ---")

# Train the best-performing model
best_model = LinearRegression()
best_model.fit(X_train, y_train)

# Predict testing data
y_pred_best = best_model.predict(X_test)

# Compare actual and predicted values
error_analysis = pd.DataFrame({
    "Actual Copies Left": y_test.values,
    "Predicted Copies Left": np.round(y_pred_best, 2)
})

error_analysis["Absolute Error"] = abs(
    error_analysis["Actual Copies Left"] -
    error_analysis["Predicted Copies Left"]
)

print("\nActual vs Predicted Values:")
print(error_analysis.to_string(index=False))

# Calculate average prediction error
mae = mean_absolute_error(y_test, y_pred_best)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_best))

print("\nMean Absolute Error:", round(mae, 4))
print("Root Mean Squared Error:", round(rmse, 4))

# Graph 1: Actual vs Predicted
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred_best)
plt.xlabel("Actual Copies Left")
plt.ylabel("Predicted Copies Left")
plt.title("Task 6 - Actual vs Predicted Values")
plt.grid(True)
plt.savefig("task6_actual_vs_predicted.png")
plt.show()

# Graph 2: Prediction Errors
residuals = y_test.values - y_pred_best

plt.figure(figsize=(8, 5))
plt.scatter(y_pred_best, residuals)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Copies Left")
plt.ylabel("Prediction Error")
plt.title("Task 6 - Residual Error Analysis")
plt.grid(True)
plt.savefig("task6_residual_errors.png")
plt.show()

print("\nStep 4: Error analysis completed!")

# TASK 6 - STEP 5: 5-FOLD CROSS-VALIDATION

from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import numpy as np

print("\n--- TASK 6: 5-FOLD CROSS-VALIDATION ---")

# Define cross-validation strategy
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Define models
cv_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

# Define evaluation metrics
scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

cv_results = []

# Evaluate each model
for name, model in cv_models.items():

    scores = cross_validate(
        model,
        X_ml,
        y_ml,
        cv=cv,
        scoring=scoring
    )

    mean_mae = -scores["test_MAE"].mean()
    mean_rmse = -scores["test_RMSE"].mean()
    mean_r2 = scores["test_R2"].mean()

    cv_results.append({
        "Model": name,
        "Mean MAE": mean_mae,
        "Mean RMSE": mean_rmse,
        "Mean R2": mean_r2
    })

    print("\nModel:", name)
    print("Mean MAE:", round(mean_mae, 4))
    print("Mean RMSE:", round(mean_rmse, 4))
    print("Mean R2:", round(mean_r2, 4))

# Display comparison
cv_comparison = pd.DataFrame(cv_results)

print("\n--- CROSS-VALIDATION COMPARISON ---")
print(cv_comparison.to_string(index=False))

print("\nStep 5: Cross-validation completed!")

# TASK 6 - STEP 6: HYPERPARAMETER TUNING

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

print("\n--- TASK 6: RANDOM FOREST HYPERPARAMETER TUNING ---")

# Initialize Random Forest
rf_model = RandomForestRegressor(random_state=42)

# Define parameter combinations
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [2, 3, None],
    "min_samples_leaf": [1, 2, 4]
}

# Perform Grid Search using training data only
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=5,
    scoring="neg_mean_absolute_error"
)

grid_search.fit(X_train, y_train)

# Display best parameters
print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation MAE:")
print(round(-grid_search.best_score_, 4))

# Evaluate tuned model on separate test data
best_rf_model = grid_search.best_estimator_
tuned_predictions = best_rf_model.predict(X_test)

tuned_mae = mean_absolute_error(y_test, tuned_predictions)
tuned_rmse = np.sqrt(mean_squared_error(y_test, tuned_predictions))
tuned_r2 = r2_score(y_test, tuned_predictions)

print("\n--- TUNED RANDOM FOREST TEST RESULTS ---")
print("MAE:", round(tuned_mae, 4))
print("RMSE:", round(tuned_rmse, 4))
print("R2 Score:", round(tuned_r2, 4))

print("\nStep 6: Hyperparameter tuning completed!")













