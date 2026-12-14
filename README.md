# Maincrafts Technology — AI & ML Task 1
## California House Price Predictor (Linear Regression)

### 1. Project Overview
This project implements an end-to-end supervised machine learning pipeline using **Ordinary Least Squares (OLS) Linear Regression** to predict median house values (`MedHouseVal`) across California districts. The workflow covers dataset inspection, Exploratory Data Analysis (EDA), feature correlation analysis, train/test splitting, model evaluation, residual diagnostics, and model serialization.

* **Dataset:** California Housing (`sklearn.datasets.fetch_california_housing`)
* **Samples & Features:** 20,640 districts × 8 numerical features (`MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`)
* **Target Variable:** `MedHouseVal` (Median house value in units of $100,000, capped at `5.0`)
* **Tech Stack:** Python, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`

---

### 2. Exploratory Data Analysis (EDA) Findings
* **Data Completeness:** Zero missing values (`0` NaNs across all 20,640 records and 9 columns).
* **Primary Price Driver:** Median Income (`MedInc`) exhibits the strongest positive linear correlation with house value ($r \approx +0.69$).
* **Geographic Impact:** `Latitude` and `Longitude` capture coastal vs. inland pricing gradients (higher values near the San Francisco Bay Area and Southern California coast).
* **Skewness & Outliers:** `AveRooms`, `AveBedrms`, and `Population` display strong right-skew due to sparse high-density or vacation-home districts.
* **Target Capping:** `MedHouseVal` is artificially capped at `5.00001` ($500,000) for 965 records, introducing boundary distortion at the upper end.

---

### 3. Model Architecture & Training Setup
* **Split Strategy:** 80% Training (`16,512` samples) / 20% Testing (`4,128` samples) with `random_state=42` for reproducibility.
* **Algorithm:** `sklearn.linear_model.LinearRegression`
* **Artifact Saved:** `california_housing_lr_model.pkl` via `joblib`

---

### 4. Evaluation Metrics (Test Set)

| Metric | Value | Practical Interpretation |
| :--- | :--- | :--- |
| **Mean Absolute Error (MAE)** | `0.5332` | Average prediction error of **~$53,320** |
| **Root Mean Squared Error (RMSE)** | `0.7456` | Penalizes large errors; **~$74,560** |
| **R-Squared ($R^2$)** | `0.5758` | Explains **57.58%** of variance in house prices |

---

### 5. Diagnostic Visuals & Key Observations
1. **Actual vs. Predicted Scatter Plot:** Predictions follow the ideal $y = x$ diagonal well in the `$100k–$350k` range, but flatten out near the `$500k` (`5.0`) ceiling due to target capping and non-linear geographic effects.
2. **Residuals vs. Predicted Plot:** Residuals cluster symmetrically around `0` for mid-range homes, while exhibiting mild heteroscedasticity (wider spread) and negative clipping at high predicted values.

---

### 6. Future Improvement Roadmap
* **Feature Engineering:** Create domain ratios such as `RoomsPerHousehold`, `BedroomsPerRoom`, and coastal proximity features, plus log-transforms (`np.log1p`) for right-skewed features.
* **Feature Scaling & Regularization:** Apply `StandardScaler` paired with `Ridge` or `Lasso` regression to stabilize weights across correlated features (`AveRooms` and `AveBedrms`).
* **Non-Linear Models:** Benchmark against ensemble tree models (`RandomForestRegressor`, `GradientBoostingRegressor`, or `XGBoost`), which naturally handle geographic interactions and typically raise $R^2$ above `0.80` on this dataset.

---

### 7. How to Run
```bash
# Install dependencies
pip install numpy pandas scikit-learn matplotlib seaborn joblib jupyter

# Launch the notebook
jupyter notebook task1_ml_linear_regression.ipynb
