# Freight Rate Prediction (ML Assessment)

This repository contains my solution for the Freight Rate Prediction Assessment.

## Approach
- **Data Cleaning:** Handled negative weights, median imputation for missing values, and IQR-based outlier removal.
- **Feature Engineering:** Created `weight_per_mile`, `log_distance`, and calendar features (month, day of week).
- **Model:** XGBoost Regressor with 5-Fold Cross-Validation and GridSearchCV.
- **December Forecast:** Trained a separate model since December data lacked `market_index` and `quote_signals`.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the training script: `python train_model.py --quick`
3. Generate predictions and the December chart: `python score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs.csv`
