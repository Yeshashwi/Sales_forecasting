from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def generate_fallback_sales(days: int = 730, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    t = np.arange(days)

    trend = 85000 + 65 * t
    seasonality = 14000 * np.sin(2 * np.pi * t / 7.0) + 22000 * np.sin(2 * np.pi * (t - 240) / 365.25)
    promo = np.zeros(days, dtype=int)
    for start in range(25, days - 7, 45):
        promo[start : start + 4] = 1
    promo_lift = promo * 28000
    noise = rng.normal(0.0, 6500.0, size=days)

    sales = np.maximum(10000.0, trend + seasonality + promo_lift + noise)
    return pd.DataFrame({"ds": dates, "y": np.round(sales, 2), "promo": promo})


def load_sales_data() -> pd.DataFrame:
    csv_path = Path(__file__).parent / "data" / "train.csv"
    if csv_path.exists():
        raw = pd.read_csv(csv_path)
        raw["date"] = pd.to_datetime(raw["date"])
        promo_col = "onpromotion" if "onpromotion" in raw.columns else None
        agg_dict = {"sales": "sum"}
        if promo_col:
            agg_dict[promo_col] = "sum"
        daily = raw.groupby("date", as_index=False).agg(agg_dict).sort_values("date")
        df = pd.DataFrame({
            "ds": daily["date"],
            "y": daily["sales"].astype(float),
            "promo": (daily[promo_col] > 0).astype(int) if promo_col else 0,
        })
        print(f"Loaded dataset: {csv_path} ({len(df)} daily rows)")
        return df

    print("data/train.csv not found. Using generated sample dataset.")
    return generate_fallback_sales()


def main(horizon_days: int = 45):
    df = load_sales_data().reset_index(drop=True)
    train_df = df.iloc[:-horizon_days].copy()
    test_df = df.iloc[-horizon_days:].copy()

    used_prophet = False
    try:
        from prophet import Prophet

        model = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
        model.add_regressor("promo")
        model.fit(train_df[["ds", "y", "promo"]])

        forecast = model.predict(df[["ds", "promo"]])
        pred_test = forecast.iloc[-horizon_days:]["yhat"].values
        trend_comp = forecast["trend"].values
        seasonal_comp = forecast["weekly"].values + forecast["yearly"].values
        promo_comp = forecast["promo"].values if "promo" in forecast.columns else np.zeros(len(df))
        used_prophet = True
    except Exception:
        feat = df.copy()
        feat["dow"] = feat["ds"].dt.dayofweek
        feat["doy"] = feat["ds"].dt.dayofyear
        for lag in [1, 7, 14, 28]:
            feat[f"lag_{lag}"] = feat["y"].shift(lag)
        feat["roll_7"] = feat["y"].shift(1).rolling(7).mean()
        valid = feat.dropna().reset_index(drop=True)

        cols = ["promo", "dow", "doy", "lag_1", "lag_7", "lag_14", "lag_28", "roll_7"]
        tr = valid.iloc[:-horizon_days]
        te = valid.iloc[-horizon_days:]

        gbr = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
        gbr.fit(tr[cols], tr["y"])
        pred_test = gbr.predict(te[cols])

        df = valid
        test_df = te
        trend_comp = gbr.predict(df[cols])
        seasonal_comp = df["y"].values - trend_comp
        promo_comp = df["promo"].values

    actual_test = test_df["y"].values
    mae = mean_absolute_error(actual_test, pred_test)
    rmse = np.sqrt(mean_squared_error(actual_test, pred_test))
    mape = np.mean(np.abs((actual_test - pred_test) / np.maximum(actual_test, 1e-8))) * 100

    print(f"Model Used: {'Prophet' if used_prophet else 'GradientBoostingRegressor (Fallback)'}")
    print(f"Test MAE : ₹{mae:,.2f}")
    print(f"Test RMSE: ₹{rmse:,.2f}")
    print(f"Test MAPE: {mape:.2f}%")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    axes[0].plot(df["ds"], df["y"], label="Actual Sales", color="#1f77b4", alpha=0.75)
    axes[0].plot(test_df["ds"], pred_test, label="Forecasted Sales", color="#d62728", linewidth=2)
    axes[0].axvline(test_df["ds"].iloc[0], color="gray", linestyle="--", label="Forecast Start")
    axes[0].set_title("Actual vs. Forecasted Sales")
    axes[0].set_ylabel("Sales")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["ds"], trend_comp, label="Trend", linewidth=2)
    axes[1].plot(df["ds"], seasonal_comp, label="Seasonality", alpha=0.8)
    axes[1].plot(df["ds"], promo_comp, label="Promotions", alpha=0.85)
    axes[1].set_title("Time-Series Components (Trend, Seasonality & Promotions)")
    axes[1].set_xlabel("Date")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_file = Path(__file__).parent / "forecast_vs_actual.png"
    plt.savefig(out_file, dpi=150)
    print(f"Saved chart to {out_file}")
    plt.show()


if __name__ == "__main__":
    main(horizon_days=45)