from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MPL_CONFIG_DIR = PROJECT_ROOT / ".cache" / "matplotlib"
MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SEED = 42
FEATURES = [
    "store",
    "store_type_enc",
    "assortment_enc",
    "promo",
    "is_holiday",
    "competition_distance",
    "day_of_week",
    "month",
    "year",
    "day",
    "week_of_year",
    "quarter",
    "is_weekend",
    "sales_lag_1",
    "sales_lag_7",
    "sales_lag_14",
    "sales_lag_30",
    "sales_rolling_mean_7",
    "sales_rolling_mean_30",
    "sales_rolling_std_7",
    "sales_rolling_std_30",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
]
TARGET = "sales"


def configure_plotting() -> None:
    plt.rcParams["figure.figsize"] = (14, 5)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    sns.set_palette("husl")
    sns.set_style("whitegrid")


def generate_retail_data(
    n_stores: int = 10,
    start: str = "2021-01-01",
    end: str = "2023-12-31",
    seed: int = SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="D")
    store_types = ["A", "B", "C"]
    assortments = ["basic", "extra", "extended"]

    records: list[dict[str, int | float | str | pd.Timestamp]] = []

    for store_id in range(1, n_stores + 1):
        store_type = rng.choice(store_types).item()
        assortment = rng.choice(assortments).item()
        base_sales = {"A": 4000, "B": 7000, "C": 12000}[store_type]
        competition_dist = int(rng.integers(200, 10000))

        for date in dates:
            dow_effect = 1.3 if date.weekday() >= 5 else 1.0
            month_effect = 1 + 0.15 * np.sin(2 * np.pi * (date.month - 3) / 12)
            promo = int(rng.choice([0, 1], p=[0.8, 0.2]))
            promo_effect = 1.25 if promo else 1.0
            is_holiday = int(date.month == 12 and date.day >= 20)
            holiday_effect = 1.4 if is_holiday else 1.0
            noise = float(rng.normal(1.0, 0.08))

            sales = int(base_sales * dow_effect * month_effect * promo_effect * holiday_effect * noise)
            sales = max(0, sales)

            records.append(
                {
                    "date": date,
                    "store": store_id,
                    "store_type": store_type,
                    "assortment": assortment,
                    "sales": sales,
                    "promo": promo,
                    "is_holiday": is_holiday,
                    "competition_distance": competition_dist,
                    "day_of_week": date.weekday(),
                    "month": date.month,
                    "year": date.year,
                    "day": date.day,
                    "week_of_year": int(date.isocalendar().week),
                    "quarter": date.quarter,
                    "is_weekend": int(date.weekday() >= 5),
                }
            )

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["store", "date"])

    for lag in [1, 7, 14, 30]:
        df[f"sales_lag_{lag}"] = df.groupby("store")["sales"].shift(lag)

    for window in [7, 30]:
        df[f"sales_rolling_mean_{window}"] = (
            df.groupby("store")["sales"].transform(lambda x: x.shift(1).rolling(window).mean())
        )
        df[f"sales_rolling_std_{window}"] = (
            df.groupby("store")["sales"].transform(lambda x: x.shift(1).rolling(window).std())
        )

    store_type_map = {value: index for index, value in enumerate(sorted(df["store_type"].unique()))}
    assortment_map = {value: index for index, value in enumerate(sorted(df["assortment"].unique()))}
    df["store_type_enc"] = df["store_type"].map(store_type_map)
    df["assortment_enc"] = df["assortment"].map(assortment_map)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df.dropna().reset_index(drop=True)


def split_train_test(df: pd.DataFrame, split_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_point = pd.Timestamp(split_date)
    train = df[df["date"] < split_point].copy()
    test = df[df["date"] >= split_point].copy()
    if train.empty or test.empty:
        raise ValueError("Train/test split produced an empty dataset. Adjust the split date.")
    return train, test


def train_models(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[RandomForestRegressor, xgb.XGBRegressor, np.ndarray, np.ndarray]:
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=SEED,
    )
    rf_model.fit(x_train, y_train)
    rf_preds = rf_model.predict(x_test)

    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=SEED,
        verbosity=0,
    )
    xgb_model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=False)
    xgb_preds = xgb_model.predict(x_test)

    return rf_model, xgb_model, rf_preds, xgb_preds


def evaluate_predictions(name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float | str]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE_pct": mape}


def save_eda_plots(df: pd.DataFrame, output_dir: Path) -> None:
    daily_total = df.groupby("date", as_index=False)["sales"].sum()
    daily_total["rolling_30"] = daily_total["sales"].rolling(30).mean()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    axes[0, 0].plot(daily_total["date"], daily_total["sales"], lw=0.8, alpha=0.6, color="steelblue")
    axes[0, 0].plot(daily_total["date"], daily_total["rolling_30"], lw=2, color="navy", label="30-day MA")
    axes[0, 0].set_title("Total Daily Sales (All Stores)", fontsize=13, fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    type_sales = df.groupby("store_type")["sales"].mean().sort_values()
    axes[0, 1].barh(type_sales.index, type_sales.values, color=["#2196F3", "#4CAF50", "#FF5722"])
    axes[0, 1].set_title("Avg Daily Sales by Store Type", fontsize=13, fontweight="bold")
    axes[0, 1].set_xlabel("Average Sales")

    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_sales = df.groupby("day_of_week")["sales"].mean()
    axes[1, 0].bar(dow_labels, dow_sales.values, color=sns.color_palette("husl", 7))
    axes[1, 0].set_title("Avg Sales by Day of Week", fontsize=13, fontweight="bold")

    promo_sales = df.groupby("promo")["sales"].mean()
    bars = axes[1, 1].bar(["No Promo", "Promo"], promo_sales.values, color=["#90A4AE", "#EF5350"], width=0.5)
    for bar, value in zip(bars, promo_sales.values):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, f"{value:,.0f}", ha="center")
    axes[1, 1].set_title("Avg Sales: Promo vs No Promo", fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "eda_plots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_actual_vs_predicted_plot(
    test_df: pd.DataFrame,
    rf_model: RandomForestRegressor,
    xgb_model: xgb.XGBRegressor,
    output_dir: Path,
) -> None:
    store_test = test_df[test_df["store"] == 1].copy()
    if store_test.empty:
        return

    store_rf_preds = rf_model.predict(store_test[FEATURES])
    store_xgb_preds = xgb_model.predict(store_test[FEATURES])

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(store_test["date"], store_test["sales"], lw=1.5, label="Actual", color="black")
    ax.plot(store_test["date"], store_rf_preds, lw=1.5, label="Random Forest", color="#2196F3", alpha=0.8)
    ax.plot(store_test["date"], store_xgb_preds, lw=1.5, label="XGBoost", color="#FF5722", alpha=0.8)
    ax.set_title("Store 1 - Actual vs Predicted Sales (Test Period)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    rf_model: RandomForestRegressor,
    xgb_model: xgb.XGBRegressor,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, model, name, color in [
        (axes[0], rf_model, "Random Forest", "#2196F3"),
        (axes[1], xgb_model, "XGBoost", "#FF5722"),
    ]:
        importances = pd.Series(model.feature_importances_, index=FEATURES)
        top_15 = importances.nlargest(15).sort_values()
        ax.barh(top_15.index, top_15.values, color=color, alpha=0.85)
        ax.set_title(f"{name} - Top 15 Features", fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance")

    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_residual_plots(y_test: pd.Series, rf_preds: np.ndarray, xgb_preds: np.ndarray, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, preds, name, color in [
        (axes[0], rf_preds, "Random Forest", "#2196F3"),
        (axes[1], xgb_preds, "XGBoost", "#FF5722"),
    ]:
        residuals = y_test.to_numpy() - preds
        ax.scatter(preds, residuals, alpha=0.2, s=5, color=color)
        ax.axhline(0, color="black", lw=1.5, linestyle="--")
        ax.set_title(f"{name} - Residuals", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Residual")

    fig.tight_layout()
    fig.savefig(output_dir / "residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_predictions(test_df: pd.DataFrame, rf_preds: np.ndarray, xgb_preds: np.ndarray, output_dir: Path) -> pd.DataFrame:
    ensemble_preds = (rf_preds + xgb_preds) / 2
    output = test_df[["date", "store", "sales"]].copy()
    output["rf_predicted"] = rf_preds
    output["xgb_predicted"] = xgb_preds
    output["ensemble_predicted"] = ensemble_preds
    output.to_csv(output_dir / "predictions.csv", index=False)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a retail sales forecasting pipeline.")
    parser.add_argument("--stores", type=int, default=10, help="Number of synthetic stores to generate.")
    parser.add_argument("--start-date", default="2021-01-01", help="Synthetic data start date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default="2023-12-31", help="Synthetic data end date (YYYY-MM-DD).")
    parser.add_argument("--split-date", default="2023-10-01", help="Train/test split date (YYYY-MM-DD).")
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory where plots, metrics, and predictions will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    configure_plotting()

    df = generate_retail_data(
        n_stores=args.stores,
        start=args.start_date,
        end=args.end_date,
        seed=SEED,
    )
    df_feat = engineer_features(df)
    train, test = split_train_test(df_feat, args.split_date)

    x_train, y_train = train[FEATURES], train[TARGET]
    x_test, y_test = test[FEATURES], test[TARGET]

    rf_model, xgb_model, rf_preds, xgb_preds = train_models(x_train, y_train, x_test, y_test)
    ensemble_preds = (rf_preds + xgb_preds) / 2

    results = pd.DataFrame(
        [
            evaluate_predictions("Random Forest", y_test, rf_preds),
            evaluate_predictions("XGBoost", y_test, xgb_preds),
            evaluate_predictions("Ensemble (RF + XGB)", y_test, ensemble_preds),
        ]
    ).set_index("Model")
    results_rounded = results.round(2)
    results_rounded.to_csv(output_dir / "metrics.csv")

    save_eda_plots(df, output_dir)
    save_actual_vs_predicted_plot(test, rf_model, xgb_model, output_dir)
    save_feature_importance_plot(rf_model, xgb_model, output_dir)
    save_residual_plots(y_test, rf_preds, xgb_preds, output_dir)
    save_predictions(test, rf_preds, xgb_preds, output_dir)

    best_model = results["MAPE_pct"].idxmin()

    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Feature dataset shape: {df_feat.shape[0]:,} rows x {df_feat.shape[1]} columns")
    print(f"Train rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print("\nModel performance:")
    print(results_rounded.to_string())
    print(f"\nBest model by MAPE: {best_model}")
    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
