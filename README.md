
<p align="center">
<img style="max-width:100%;" 
src="https://thieu1995.github.io/post/2023-08/permetrics-01.png" 
alt="PERMETRICS"/>
</p>


---

[![GitHub release](https://img.shields.io/badge/release-2.1.0-yellow.svg)](https://github.com/thieu1995/permetrics/releases)
[![PyPI version](https://badge.fury.io/py/permetrics.svg)](https://badge.fury.io/py/permetrics)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/permetrics.svg)
![PyPI - Status](https://img.shields.io/pypi/status/permetrics.svg)
![PyPI - Downloads](https://img.shields.io/pypi/dm/permetrics.svg)
[![Downloads](https://static.pepy.tech/badge/permetrics)](https://pepy.tech/project/permetrics)
[![Tests & Publishes to PyPI](https://github.com/thieu1995/permetrics/actions/workflows/publish-package.yml/badge.svg)](https://github.com/thieu1995/permetrics/actions/workflows/publish-package.yml)
![GitHub Release Date](https://img.shields.io/github/release-date/thieu1995/permetrics.svg)
[![Documentation Status](https://readthedocs.org/projects/permetrics/badge/?version=latest)](https://permetrics.readthedocs.io/en/latest/?badge=latest)
[![Chat](https://img.shields.io/badge/Chat-on%20Telegram-blue)](https://t.me/+fRVCJGuGJg1mNDg1)
[![DOI](https://zenodo.org/badge/280617738.svg)](https://zenodo.org/badge/latestdoi/280617738)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.06143/status.svg)](https://doi.org/10.21105/joss.06143)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)



PerMetrics is a Python library for evaluating machine learning models. It provides
**243 metrics** across regression (53), single-label classification (25), multi-label
classification (27), clustering (50), ranking (20), forecasting (30), and anomaly detection (38).

**Examples of metrics added for 2.2.0**

| Evaluation task | Metrics | Example |
| --- | --- | --- |
| Forecast errors, quantiles and agreement | RMSLE, WAPE, MPL, D2PS, CCC | [Regression](examples/regression/06_forecast_metrics.py) |
| Class imbalance, class scores and confidence calibration | BAS, TKAS, APS, ECE, MCE | [Classification](examples/classification/13_ranking_and_calibration.py) |
| Predicting multiple labels per sample | AS, HML, F1S, JSI, LRAP, LRL, CE, BCE and [19 more](docs/source/pages/multilabel.rst) | [Multi-label](examples/multilabel/) |
| Cluster separation and partition comparison | CI, MRI, GPI, VIS | [Clustering](examples/clustering/10_distance_and_information.py) |
| Retrieval, recommendations and learning to rank | P, R, HR, MAP, MRR, NDCG, ERR, BPREF and [12 more](docs/source/pages/ranking.rst) | [Ranking](examples/ranking/) |
| Time series, demand and probabilistic forecasts | MASE, RMSSE, WRMSSE, OWA, WIS, CRPS, ES, VS and [22 more](docs/source/pages/forecasting.rst) | [Forecasting](examples/forecasting/) |
| Outlier scores and time series alerts | APS, PAUC, PAK, ER, MTTD, RF1, PAF1, VUSPR and [30 more](docs/source/pages/anomaly_detection.rst) | [Anomaly detection](examples/anomaly_detection/) |

See the [metric references](.github/assets/metric-references.md) for formulas, papers and comparison implementations.


# Citation Request 

Please include these citations if you plan to use this library:

- LaTeX:

   ```bibtex
  @article{Thieu_PerMetrics_A_Framework_2024,
    author = {Thieu, Nguyen Van},
    doi = {10.21105/joss.06143},
    journal = {Journal of Open Source Software},
    month = mar,
    number = {95},
    pages = {6143},
    title = {{PerMetrics: A Framework of Performance Metrics for Machine Learning Models}},
    url = {https://joss.theoj.org/papers/10.21105/joss.06143},
    volume = {9},
    year = {2024}
  }
   ```

- APA:

  Thieu, N. V. (2024). PerMetrics: A Framework of Performance Metrics for Machine Learning Models. Journal of Open Source Software, 9(95), 6143. https://doi.org/10.21105/joss.06143


# Installation

Install the [current PyPI release](https://pypi.python.org/pypi/permetrics):
```sh 
$ pip install permetrics
```

After installation, you can import Permetrics as any other Python module:

```sh
$ python
>>> import permetrics
>>> permetrics.__version__
```

# Example

Below is the most efficient and effective way to use this library compared to other libraries. 
The example below returns the values of metrics such as root mean squared error, mean absolute error...

```python
from permetrics import RegressionMetric

y_true = [3, -0.5, 2, 7]
y_pred = [2.5, 0.0, 2, 8]

evaluator = RegressionMetric(y_true, y_pred)
results = evaluator.get_metrics_by_list_names(["RMSE", "MAE", "MAPE", "R2", "NSE", "KGE"])
print(results["RMSE"])
print(results["KGE"])
```

In case your y_true and y_pred data have multiple columns, and you want to return multiple outputs, something that other libraries cannot do, you can do it in Permetrics as follows:


```python
import numpy as np
from permetrics import RegressionMetric

y_true = np.array([[0.5, 1], [-1, 1], [7, -6]])
y_pred = np.array([[0, 2], [-1, 2], [8, -5]])

evaluator = RegressionMetric(y_true, y_pred)

## The 1st way
results = evaluator.get_metrics_by_dict({
  "RMSE": {"multi_output": "raw_values"},
  "MAE": {"multi_output": "raw_values"},
  "MAPE": {"multi_output": "raw_values"},
})

## The 2nd way
results = evaluator.get_metrics_by_list_names(
  list_metric_names=["RMSE", "MAE", "MAPE", "R2", "NSE", "KGE"],
  list_paras=[{"multi_output": "raw_values"},] * 6
)

## The 3rd way
result01 = evaluator.RMSE(multi_output="raw_values")
result02 = evaluator.MAE(multi_output="raw_values")
```

## Evaluate multiple labels per sample (2.2.0 development branch)

Use `ClassificationMetric` when each sample has one correct class. Use
`MultiLabelMetric` when a sample can have several labels or none. Each
column represents a separate label.

```python
from permetrics import MultiLabelMetric

metric = MultiLabelMetric(
    y_true=[[1, 1, 0], [0, 0, 1]],
    y_pred=[[0.9, 0.4, 0.1], [0.2, 0.1, 0.8]],
    labels=["rain", "wind", "sun"],
)
print(metric.AS())  # 0.5
print(metric.F1S(average="micro"))  # 0.8
print(metric.AS(threshold=[0.5, 0.4, 0.5]))  # 1.0
print(metric.LRAP())  # 1.0
```

The [multi-label guide](docs/source/pages/multilabel.rst) covers label sets,
sparse indicators, averaging, ties and independent probabilities.

## Evaluate a search ranking (2.2.0 development branch)

Each row represents one query. Supply a relevance grade and a model score for each
candidate in the same order. Larger scores rank first.

```python
from permetrics import RankingMetric

metric = RankingMetric(y_true=[[1, 0, 1], [0, 1]], y_pred=[[0.9, 0.6, 0.2], [0.8, 0.4]])
print(metric.MRR())  # 0.75
print(metric.get_metrics_by_dict({"P": {"k": 1}, "R": {"k": 2}}))  # {'P': 0.5, 'R': 0.75}
```

For already ranked item IDs, use `input_format="items"`. See the [ranking guide](docs/source/pages/ranking.rst)
for graded judgments, missing results, tied scores and the two MAP@k conventions.

## Evaluate a forecast (2.2.0 development branch)

Pass the history available at the forecast origin as `y_train`. Each row of
`y_true` and `y_pred` is a future time step. Here the historical one-step
changes have magnitude 2 and the forecast misses by 1.5 units on average.

```python
from permetrics import ForecastingMetric

metric = ForecastingMetric(y_true=[2, 6], y_pred=[3, 4], y_train=[0, 2, 4], m=1)
print(metric.get_metrics_by_list_names(["MAE", "MASE"]))  # {'MAE': 1.5, 'MASE': 0.75}
print(metric.CRPS(y_pred=[[1, 3], [3, 5]]))  # 1.0
```

The [forecasting guide](docs/source/pages/forecasting.rst) explains seasonal
scaling, benchmark forecasts, quantile grids, prediction intervals and ensemble members.

## Evaluate anomaly detection (2.2.0 development branch)

Use 1 for an anomaly and 0 for a normal observation. A detector can find
every incident while missing many anomalous samples. Here it catches both
incidents and only half of the affected samples.

```python
from permetrics import AnomalyDetectionMetric

metric = AnomalyDetectionMetric(
    y_true=[0, 1, 1, 1, 0, 1, 0, 0],
    y_pred=[0.1, 0.4, 0.8, 0.2, 0.3, 0.9, 0.7, 0.1],
    threshold=0.5,
)
print(metric.get_metrics_by_list_names(["RS", "ER", "MTTD"]))  # {'RS': 0.5, 'ER': 1.0, 'MTTD': 0.5}
print(metric.precision_at_k(k=2))  # 1.0
```

See the [anomaly detection guide](docs/source/pages/anomaly_detection.rst)
for score direction, alert budgets, event boundaries and time tolerances.

The more complicated cases in the folder: [examples](/examples). You can also read the [documentation](https://permetrics.readthedocs.io/) 
for more detailed installation instructions, explanations, and examples.


# Contributing

There are lots of ways how you can contribute to Permetrics's development, and you are welcome to join in! For example, 
you can report problems or make feature requests on the [issues](/issues) pages. To facilitate contributions, 
please check for the guidelines in the [CONTRIBUTING.md](/CONTRIBUTING.md) file.


# Official channels 

* [Official source code repository](https://github.com/thieu1995/permetrics)
* [Official document](https://permetrics.readthedocs.io/)
* [Download releases](https://pypi.org/project/permetrics/) 
* [Issue tracker](https://github.com/thieu1995/permetrics/issues) 
* [Notable changes log](/ChangeLog.md)
* [Official discussion group](https://t.me/+fRVCJGuGJg1mNDg1) 


# Note

* **Currently, there is a huge misunderstanding among frameworks around the world about the notation of R, R2, and R^2.** 
* Please read the file [R-R2-Rsquared.docx](.github/assets/R-R2-Rsquared.docx) to understand the differences between them and why there is such confusion.

* **My recommendation is to denote the Coefficient of Determination as COD or R2, while the squared Pearson's 
  Correlation Coefficient should be denoted as R^2 or RSQ (as in Excel software).**


---

Developed by: [Thieu](mailto:nguyenthieu2102@gmail.com?Subject=Permetrics_QUESTIONS) @ 2023
