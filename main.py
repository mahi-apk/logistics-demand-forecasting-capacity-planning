from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/raw/Daily_Demand_Forecasting_Orders.csv"
OUT = ROOT / "outputs"
CHARTS = ROOT / "charts"

OUT.mkdir(exist_ok=True)
CHARTS.mkdir(exist_ok=True)

WORKERS = 15
PRODUCTIVITY = 20
CAPACITY = WORKERS * PRODUCTIVITY
SEED = 42

# 1. Load and validate data

df = pd.read_csv(DATA, sep=";")
df.columns = df.columns.str.strip()
df = df.apply(pd.to_numeric, errors="raise")

target = next(c for c in df.columns if c.lower().startswith("target"))
day = next(c for c in df.columns if c.lower().startswith("day of the week"))
week = next(c for c in df.columns if c.lower().startswith("week of the month"))

quality = {
    "observations": len(df),
    "columns": len(df.columns),
    "missing_values": int(df.isna().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum())
}

assert quality["missing_values"] == 0, "Missing values detected"
assert (df[target] >= 0).all(), "Negative demand detected"
assert len(df) == 60, "Unexpected dataset size"

(OUT / "data_quality_report.json").write_text(
    json.dumps(quality, indent=4)
)

df.describe().T.to_csv(OUT / "descriptive_statistics.csv")
df["observation"] = np.arange(1, len(df) + 1)

# 2. Investigate target leakage

order_types = [
    c for c in df.columns
    if c.lower() in ["order type a", "order type b", "order type c"]
]

if len(order_types) == 3:
    leakage = pd.DataFrame({
        "observation": df["observation"],
        "actual": df[target],
        "reconstructed": df[order_types].sum(axis=1)
    })
    leakage["absolute_difference"] = (
        leakage["actual"] - leakage["reconstructed"]
    ).abs()
    leakage.to_csv(OUT / "leakage_analysis.csv", index=False)

correlations = df.drop(columns="observation").corr()[target].drop(target)
correlations.to_csv(OUT / "target_correlations.csv")

# 3. Historical feature engineering
# Only previous actual demand and calendar variables are used.

for lag in [1, 5, 10]:
    df[f"lag_{lag}"] = df[target].shift(lag)

for window in [5, 10]:
    df[f"rolling_mean_{window}"] = (
        df[target].shift(1).rolling(window).mean()
    )

df["rolling_std_5"] = df[target].shift(1).rolling(5).std()

features = [
    day, week, "lag_1", "lag_5", "lag_10",
    "rolling_mean_5", "rolling_mean_10", "rolling_std_5"
]

model_df = df.dropna(subset=features).copy()
model_df.to_csv(OUT / "modelling_data.csv", index=False)

# 4. Chronological split

train = model_df[model_df["observation"] <= 42]
val = model_df[model_df["observation"].between(43, 51)]
test = model_df[model_df["observation"] >= 52]

# 5. Evaluation metrics

def metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "WAPE": float(
            100 * np.abs(actual - predicted).sum()
            / np.abs(actual).sum()
        ),
        "Bias": float(np.mean(predicted - actual))
    }

# 6. Forecasting models and baselines

def models():
    return {
        "Linear Regression": make_pipeline(
            StandardScaler(), LinearRegression()
        ),
        "Ridge Regression": make_pipeline(
            StandardScaler(), Ridge(alpha=1.0)
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=2,
            random_state=SEED
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=SEED
        )
    }

def predict(name, training, evaluation):
    if name == "Historical Mean":
        return np.repeat(training[target].mean(), len(evaluation))

    if name == "Day-of-Week Baseline":
        means = training.groupby(day)[target].mean()
        return evaluation[day].map(means).fillna(
            training[target].mean()
        ).to_numpy()

    model = models()[name]
    model.fit(training[features], training[target])

    return np.maximum(model.predict(evaluation[features]), 0)

# 7. Validation and model selection

names = ["Historical Mean", "Day-of-Week Baseline"] + list(models())

results = []

for name in names:
    predictions = predict(name, train, val)
    results.append({
        "Model": name,
        **metrics(val[target], predictions)
    })

comparison = pd.DataFrame(results).sort_values("WAPE")
comparison.to_csv(OUT / "model_comparison.csv", index=False)

best = comparison.iloc[0]["Model"]

# 8. Independent test evaluation

combined = pd.concat([train, val])

forecast = predict(best, combined, test)
baseline = predict("Day-of-Week Baseline", combined, test)

test_metrics = metrics(test[target], forecast)

pd.DataFrame([
    {"Model": best, **test_metrics},
    {
        "Model": "Day-of-Week Baseline",
        **metrics(test[target], baseline)
    }
]).drop_duplicates(subset="Model").to_csv(
    OUT / "final_test_metrics.csv", index=False
)

pred = pd.DataFrame({
    "observation": test["observation"].to_numpy(),
    "actual_orders": test[target].to_numpy(),
    "predicted_orders": forecast,
    "baseline_orders": baseline
})

pred["error"] = pred["predicted_orders"] - pred["actual_orders"]
pred["absolute_error"] = pred["error"].abs()

pred.to_csv(OUT / "test_predictions.csv", index=False)

# 9. Capacity planning

capacity = pred.copy()

capacity["available_workers"] = WORKERS
capacity["available_capacity"] = CAPACITY

capacity["required_workers"] = np.ceil(
    capacity["predicted_orders"] / PRODUCTIVITY
).astype(int)

capacity["additional_workers"] = (
    capacity["required_workers"] - WORKERS
).clip(lower=0)

capacity["utilisation_pct"] = (
    capacity["predicted_orders"] / CAPACITY * 100
)

capacity["capacity_shortage"] = (
    capacity["predicted_orders"] - CAPACITY
).clip(lower=0)

capacity["overload_flag"] = (
    capacity["predicted_orders"] > CAPACITY
).astype(int)

capacity["actual_overload_flag"] = (
    capacity["actual_orders"] > CAPACITY
).astype(int)

capacity["missed_overload"] = (
    (capacity["actual_overload_flag"] == 1)
    & (capacity["overload_flag"] == 0)
).astype(int)

capacity["false_alert"] = (
    (capacity["actual_overload_flag"] == 0)
    & (capacity["overload_flag"] == 1)
).astype(int)

capacity.to_csv(OUT / "capacity_plan.csv", index=False)

# 10. Scenario analysis

scenarios = []
daily_scenarios = []

for increase in [0, 10, 20, 30]:
    demand = forecast * (1 + increase / 100)
    required = np.ceil(demand / PRODUCTIVITY).astype(int)

    scenarios.append({
        "scenario": f"+{increase}% Demand",
        "average_demand": float(demand.mean()),
        "peak_demand": float(demand.max()),
        "average_utilisation_pct": float(demand.mean() / CAPACITY * 100),
        "maximum_workers_required": int(required.max()),
        "additional_workers": int(max(0, required.max() - WORKERS)),
        "over_capacity_days": int((demand > CAPACITY).sum()),
        "total_capacity_shortage": float(
            np.maximum(demand - CAPACITY, 0).sum()
        )
    })

    daily_scenarios.append(pd.DataFrame({
        "scenario": f"+{increase}% Demand",
        "observation": pred["observation"],
        "scenario_demand": demand,
        "required_workers": required
    }))

scenario_df = pd.DataFrame(scenarios)
scenario_df.to_csv(OUT / "scenario_analysis.csv", index=False)

pd.concat(daily_scenarios).to_csv(
    OUT / "daily_scenario_analysis.csv", index=False
)

# 11. Visualisations

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

BLUE = "#2563EB"
ORANGE = "#F59E0B"
RED = "#DC2626"

def save(filename):
    plt.tight_layout()
    plt.savefig(CHARTS / filename, dpi=300, bbox_inches="tight")
    plt.close()

plt.figure()
plt.plot(df["observation"], df[target], color=BLUE, marker=".")
plt.title("Daily Logistics Demand")
plt.xlabel("Observation")
plt.ylabel("Total demand")
save("daily_demand_trend.png")

plt.figure()
plt.hist(df[target], bins=12, color=BLUE, edgecolor="white")
plt.title("Distribution of Logistics Demand")
plt.xlabel("Total demand")
plt.ylabel("Frequency")
save("demand_distribution.png")

plt.figure(figsize=(12, 8))
correlations.sort_values().plot(kind="barh", color=BLUE)
plt.title("Feature Correlations with Total Demand")
plt.xlabel("Pearson correlation")
save("feature_correlations.png")

plt.figure()
plt.plot(pred["observation"], pred["actual_orders"],
         marker="o", color=BLUE, label="Actual")
plt.plot(pred["observation"], pred["predicted_orders"],
         marker="s", linestyle="--", color=ORANGE, label="Forecast")
plt.title("Actual vs Forecast Demand")
plt.xlabel("Test observation")
plt.ylabel("Total demand")
plt.legend()
plt.grid(alpha=0.2)
save("actual_vs_forecast.png")

for metric in ["WAPE", "MAE"]:
    plt.figure()
    ranked = comparison.sort_values(metric, ascending=False)
    plt.barh(ranked["Model"], ranked[metric], color=BLUE)
    plt.title(f"Validation Model Comparison - {metric}")
    plt.xlabel(metric + " - Lower is better")
    save(f"model_{metric.lower()}_comparison.png")

plt.figure()
plt.plot(pred["observation"], forecast, marker="o",
         color=BLUE, label="Forecast demand")
plt.axhline(CAPACITY, color=RED, linestyle="--",
            label="Assumed capacity")
plt.title("Forecast Demand vs Available Capacity")
plt.xlabel("Observation")
plt.ylabel("Demand")
plt.legend()
save("forecast_vs_capacity.png")

plt.figure()
plt.bar(capacity["observation"], capacity["required_workers"],
        color=BLUE)
plt.axhline(WORKERS, color=RED, linestyle="--",
            label="Available workforce")
plt.title("Forecast-Driven Workforce Requirements")
plt.xlabel("Observation")
plt.ylabel("Workers")
plt.legend()
save("workforce_requirements.png")

plt.figure()
plt.bar(scenario_df["scenario"], scenario_df["over_capacity_days"],
        color=ORANGE)
plt.title("Capacity Risk Under Demand Scenarios")
plt.ylabel("Over-capacity observations")
save("scenario_capacity_risk.png")

plt.figure()
plt.bar(scenario_df["scenario"],
        scenario_df["maximum_workers_required"], color=BLUE)
plt.axhline(WORKERS, color=RED, linestyle="--",
            label="Available workforce")
plt.title("Peak Workforce Requirements by Scenario")
plt.ylabel("Workers")
plt.legend()
save("scenario_workforce_requirements.png")

plt.figure()
plt.bar(pred["observation"], pred["error"], color=BLUE)
plt.axhline(0, color="black")
plt.title("Forecast Error Analysis")
plt.xlabel("Observation")
plt.ylabel("Predicted minus actual demand")
save("forecast_error_analysis.png")

# 12. Business summary

baseline_wape = float(comparison.loc[
    comparison["Model"] == "Day-of-Week Baseline", "WAPE"
].iloc[0])

best_wape = float(comparison.iloc[0]["WAPE"])

summary = {
    "selected_model": best,
    "training_observations": len(train),
    "validation_observations": len(val),
    "test_observations": len(test),
    "validation_wape": best_wape,
    "baseline_validation_wape": baseline_wape,
    "relative_wape_improvement_pct": (
        100 * (baseline_wape - best_wape) / baseline_wape
    ),
    "test_metrics": test_metrics,
    "assumed_daily_capacity": CAPACITY,
    "assumed_available_workers": WORKERS,
    "assumed_worker_productivity": PRODUCTIVITY,
    "predicted_over_capacity_days": int(capacity["overload_flag"].sum()),
    "actual_over_capacity_days": int(capacity["actual_overload_flag"].sum()),
    "missed_overloads": int(capacity["missed_overload"].sum()),
    "false_overload_alerts": int(capacity["false_alert"].sum()),
    "peak_workers_required": int(capacity["required_workers"].max()),
    "peak_scenario_workers": int(
        scenario_df["maximum_workers_required"].max()
    )
}

(OUT / "business_summary.json").write_text(
    json.dumps(summary, indent=4)
)

print("\nMODEL COMPARISON")
print(comparison.round(2).to_string(index=False))

print("\nSCENARIO ANALYSIS")
print(scenario_df.round(2).to_string(index=False))

print("\nBUSINESS SUMMARY")
print(json.dumps(summary, indent=4))

print("\nPROJECT COMPLETED SUCCESSFULLY")
print("Results:", OUT)
print("Charts:", CHARTS)
