# Logistics Demand Forecasting & Capacity Planning

## Project Overview

An end-to-end logistics analytics project integrating machine learning,
demand forecasting, workforce capacity planning and operational risk analysis.

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Daily Demand Forecasting Orders
- Observations: 60
- Original variables: 13
- Target: Total Orders

https://archive.ics.uci.edu/dataset/409/daily+demand+forecasting+orders

## Project Architecture

Raw Data > Data Validation > Exploratory Analysis > Leakage Investigation >
Feature Engineering > Model Training > Evaluation > Capacity Planning >
Scenario Analysis > Business Insights

## Methodology

- Data quality validation
- Exploratory data analysis
- Target leakage investigation
- Historical lag and rolling statistical features
- Chronological training, validation and testing
- Forecast evaluation using MAE, RMSE, WAPE and bias
- Workforce estimation and operational scenario analysis

## Model Performance

| Model | MAE | RMSE | Validation WAPE |
|---|---:|---:|---:|
| Linear Regression | 59.85 | 76.32 | 21.04% |
| Ridge Regression | 63.66 | 72.18 | 22.38% |
| Day-of-Week Baseline | 66.16 | 72.39 | 23.25% |
| Historical Mean | 68.26 | 72.41 | 23.99% |
| Random Forest | 74.84 | 79.33 | 26.31% |
| Gradient Boosting | 105.57 | 112.75 | 37.11% |

Linear Regression achieved a 9.53% relative improvement
in validation WAPE against the day-of-week baseline.

![Model Comparison](charts/model_wape_comparison.png)

## Independent Test Results

| Metric | Result |
|---|---:|
| MAE | 74.56 |
| RMSE | 85.64 |
| WAPE | 27.77% |
| Bias | +50.73 |

![Actual vs Forecast](charts/actual_vs_forecast.png)

## Exploratory Data Analysis

![Demand Trend](charts/daily_demand_trend.png)

![Demand Distribution](charts/demand_distribution.png)

![Feature Correlations](charts/feature_correlations.png)

## Capacity Planning

Illustrative operational assumptions:

- Available workforce: 15 workers
- Worker productivity: 20 demand units per day
- Available capacity: 300 demand units per day

Required workers = Ceiling(Forecast Demand / Worker Productivity)

![Capacity Planning](charts/forecast_vs_capacity.png)

![Workforce Requirements](charts/workforce_requirements.png)

## Scenario Analysis

| Scenario | Peak Workers | Additional Workers | Capacity Breaches |
|---|---:|---:|---:|
| Base | 20 | 5 | 6 |
| +10% Demand | 22 | 7 | 7 |
| +20% Demand | 24 | 9 | 8 |
| +30% Demand | 26 | 11 | 9 |

![Scenario Risk](charts/scenario_capacity_risk.png)

![Scenario Workforce](charts/scenario_workforce_requirements.png)

## Business Insights

- Linear Regression achieved the lowest validation WAPE.
- Validation WAPE improved by 9.53% against the weekday baseline.
- Base demand forecasts indicated peak requirements of 20 workers.
- A 30% demand increase raised estimated peak requirements to 26 workers.
- Four false overload alerts and two missed overloads were identified.
- Forecast calibration is required before operational deployment.

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Git and GitHub.

## Repository Structure

    main.py
    README.md
    requirements.txt
    LICENSE
    .gitignore
    data/raw/
    docs/
    outputs/
    charts/

## Installation and Execution

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe main.py

## Limitations

- Small dataset with only 60 observations.
- Training: 32 observations.
- Validation: 9 observations.
- Testing: 9 observations.
- Actual calendar dates are unavailable.
- Chronological ordering is assumed.
- Evaluation represents one-observation-ahead forecasting.
- Staffing and productivity assumptions are illustrative.
- Positive forecast bias indicates systematic overestimation.
- This is a portfolio prototype, not a production system.

## Future Improvements

- Larger historical datasets
- Rolling-window cross-validation
- Forecast uncertainty intervals
- Forecast bias calibration
- Workforce cost optimisation
- Interactive Power BI dashboard

## Research Background

[Literature Review](docs/literature_review.md)

## Author

Maheswara Reddy Vallabha Reddy

MSc Data Science | Data Analytics | Applied AI | Business Intelligence

## License

Source code: MIT License.
Original dataset: CC BY 4.0.
See the original UCI dataset source for attribution and licensing.
