# Retail Sales Forecasting

This project trains a retail sales forecasting pipeline on a synthetic multi-store dataset. The original notebook logic has been converted into a normal Python script so the project can be run locally without notebook-only paths.

## Files

- `retail_sales_forecasting.py` - end-to-end pipeline for data generation, feature engineering, training, evaluation, and plots
- `requirements.txt` - Python dependencies
- `outputs/` - generated predictions, metrics, and plots after running the script
- `retail_sales_forecasting.ipynb` - original notebook version kept for reference

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python3 retail_sales_forecasting.py
```

Optional arguments:

```bash
python3 retail_sales_forecasting.py --stores 15 --split-date 2023-09-01 --output-dir outputs
```

## Outputs

Running the script creates:

- `outputs/predictions.csv`
- `outputs/metrics.csv`
- `outputs/eda_plots.png`
- `outputs/actual_vs_predicted.png`
- `outputs/feature_importance.png`
- `outputs/residuals.png`

## Output Preview

### Exploratory Data Analysis

![EDA Plots](outputs/eda_plots.png)

### Actual vs Predicted

![Actual vs Predicted](outputs/actual_vs_predicted.png)

### Feature Importance

![Feature Importance](outputs/feature_importance.png)

### Residual Analysis

![Residuals](outputs/residuals.png)

## Notes

- The project currently uses synthetic data generation because no raw dataset file is included in the repository.
- The script sets up a local Matplotlib cache to avoid permission issues on restricted environments.
