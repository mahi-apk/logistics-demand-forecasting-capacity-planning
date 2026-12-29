# Literature Review

## 1. Introduction

Demand forecasting plays an important role in logistics and supply
chain management. Accurate demand estimates can support resource
allocation, workforce scheduling and operational capacity planning.

This project investigates the relationship between predictive
analytics and operational decision-making.

## 2. Demand Forecasting in Logistics

Traditional forecasting approaches provide useful benchmarks for
evaluating more complex predictive models. Historical averages
and calendar-based forecasts are particularly valuable because
they are interpretable and computationally inexpensive.

Hyndman and Athanasopoulos (2021) explain the importance of
benchmark forecasting methods and out-of-sample evaluation.

## 3. Machine Learning Approaches

Linear Regression provides an interpretable approach to modelling
relationships between historical demand and future observations.

Ridge Regression introduces regularisation to reduce sensitivity
to correlated predictors.

Random Forest combines multiple decision trees to model nonlinear
relationships (Breiman, 2001).

Gradient Boosting sequentially improves predictive performance
by fitting models to previous errors (Friedman, 2001).

However, complex models do not necessarily outperform simpler
methods, particularly when training datasets are small.

## 4. Target Leakage and Historical Features

Target leakage occurs when predictive models use information
that would not be available at the intended prediction time.

This project excludes same-observation operational demand
variables and constructs lagged demand and rolling statistics
from previously observed target values.

This approach reduces direct leakage risk, although real-world
predictor availability and observation timing require verification.

## 5. Chronological Model Evaluation

Random data splitting can produce misleading performance
estimates when observations have temporal dependencies.

Chronological evaluation preserves observation order and
provides a more realistic assessment of forecasting performance.

The project separates training, validation and test observations
and selects its final model using validation WAPE.

## 6. Forecast Evaluation Metrics

Mean Absolute Error measures average absolute prediction error.

Root Mean Squared Error assigns greater weight to large errors.

Weighted Absolute Percentage Error measures aggregate absolute
error relative to aggregate actual demand.

Forecast bias identifies systematic overprediction or
underprediction.

Multiple metrics are necessary because no single measure
captures every operational consequence of forecasting errors.

## 7. Workforce and Capacity Planning

Demand predictions become operationally useful when translated
into resource requirements.

The project estimates staffing requirements by dividing
predicted demand by assumed worker productivity and rounding
up to the nearest whole worker.

Capacity utilisation and overload indicators provide additional
information about potential operational shortages.

These calculations are scenario-based and do not represent
an empirically validated workforce optimisation model.

## 8. Scenario Analysis

Demand uncertainty creates operational planning challenges.

Stress testing evaluates how increasing demand could affect
staffing requirements and available processing capacity.

This project considers demand increases of 10%, 20% and 30%
to illustrate potential capacity risks.

## 9. Research Limitations

The small dataset limits the reliability of model comparisons.
The absence of actual calendar dates restricts time-series
validation and seasonal analysis.

Future research should investigate larger datasets, rolling
validation, uncertainty intervals and empirically measured
operational productivity.

## 10. Conclusion

Integrating demand forecasting with capacity planning provides
a practical framework for operational analytics.

The project demonstrates how model predictions can inform
staffing scenarios while recognising the limitations of
forecast accuracy and illustrative business assumptions.

## References

1. Hyndman, R. J., and Athanasopoulos, G. (2021).
   Forecasting: Principles and Practice, 3rd edition.
   https://otexts.com/fpp3/

2. Breiman, L. (2001). Random Forests.
   Machine Learning, 45, 5-32.
   https://doi.org/10.1023/A:1010933404324

3. Friedman, J. H. (2001).
   Greedy Function Approximation: A Gradient Boosting Machine.
   The Annals of Statistics, 29(5), 1189-1232.
   https://doi.org/10.1214/aos/1013203451

4. Hyndman, R. J., and Koehler, A. B. (2006).
   Another Look at Measures of Forecast Accuracy.
   International Journal of Forecasting, 22(4), 679-688.
   https://doi.org/10.1016/j.ijforecast.2006.03.001

5. UCI Machine Learning Repository.
   Daily Demand Forecasting Orders.
   https://archive.ics.uci.edu/dataset/409/daily+demand+forecasting+orders
