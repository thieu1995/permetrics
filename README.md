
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
**485 documented metric entries across 21 tasks**, including regression (53), single-label classification (25), multi-label
classification (27), clustering (50), ranking (20), forecasting (30), anomaly detection (38),
dimensionality reduction (16), association rules (21), segmentation (19),
distributions (21), feature selection (21), recommendation (17), object detection (15),
survival analysis (10), fairness (18), calibration (13), image quality (14), text generation (14),
signal reconstruction (21), and reinforcement learning (22).
The count includes metrics shared by multiple tasks, such as precision at k in ranking and recommendation.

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
| Dimensionality reduction | TW, CT, QNX, RNX, NS, SE and [10 more](docs/source/pages/dimensionality_reduction.rst) | [Dimensionality Reduction](examples/dimensionality_reduction/) |
| Association rules | SUP, CONF, LIFT, CONV, LEV, ZHANG and [15 more](docs/source/pages/association_rule.rst) | [Association Rule](examples/association_rule/) |
| Image and volume segmentation | DICE, IOU, GDS, HD95, ASSD, NSD and [13 more](docs/source/pages/segmentation.rst) | [Segmentation](examples/segmentation/) |
| Distributions and samples | KLD, JSD, TVD, HD, WD, KS and [15 more](docs/source/pages/distribution.rst) | [Distribution](examples/distribution/) |
| Feature selection | EMR, FDR, NS, KI, LS, JS and [15 more](docs/source/pages/feature_selection.rst) | [Feature Selection](examples/feature_selection/) |
| Recommendation | P, NDCG, CC, GINI, NOV, ILD and [11 more](docs/source/pages/recommendation.rst) | [Recommendation](examples/recommendation/) |
| Object Detection | AP50, AP75, VOCAP, MAP, AR1, AR10 and [9 more](docs/source/pages/object_detection.rst) | [Object Detection](examples/object_detection/) |
| Survival Analysis | CI, IPCW, NPLL, AUC, IAUC, IBS and [4 more](docs/source/pages/survival_analysis.rst) | [Survival Analysis](examples/survival_analysis/) |
| Fairness | DPD, DPR, EOD, EODDS, AAOD, TI and [12 more](docs/source/pages/fairness.rst) | [Fairness](examples/fairness/) |
| Calibration | ECE, RMSCE, ACE, BSS, REL, RES and [7 more](docs/source/pages/calibration.rst) | [Calibration](examples/calibration/) |
| Image Quality | PSNR, SSIM, UQI, NCC, SAM, ERGAS and [8 more](docs/source/pages/image_quality.rst) | [Image Quality](examples/image_quality/) |
| Text Generation | BLEU, ROUGE1, ROUGEL, CHRF, WER, CER and [8 more](docs/source/pages/text_generation.rst) | [Text Generation](examples/text_generation/) |
| Signal reconstruction | SNR, SISDR, PRDN, LAG, LSD, MSC and [15 more](docs/source/pages/signal.rst) | [Signal](examples/signal/) |
| Reinforcement learning | ER, DR, CVAR, IQM, POI, WPDIS and [16 more](docs/source/pages/reinforcement.rst) | [Reinforcement Learning](examples/reinforcement/) |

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

Install the 2.2.0 development branch to run the new examples.

```sh
$ pip install git+https://github.com/thieu1995/permetrics.git@dev/2.2.0
```

Check the installed PerMetrics version.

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

## Dimensionality reduction (2.2.0 development branch)

Compare matching rows of original and embedded coordinates. Doubling every distance preserves the neighbors and changes the distance scale.

```python
from permetrics import DimensionalityReductionMetric

metric = DimensionalityReductionMetric([[0, 0], [1, 0], [3, 0]], [[0], [2], [6]])
print(metric.TW(k=1))  # 1.0
print(metric.NS())  # 1.0
```

## Association rules (2.2.0 development branch)

Evaluate a rule from the counts of transactions containing both items, only the antecedent, only the consequent or neither.

```python
from permetrics import AssociationRuleMetric

metric = AssociationRuleMetric.from_counts(n11=3, n10=1, n01=2, n00=4)
print(round(metric.CONF(), 4))  # 0.75
print(round(metric.LIFT(), 4))  # 1.5
```

## Image and volume segmentation (2.2.0 development branch)

Evaluate integer label maps. Overlap scores focus on foreground by default. A probability map needs an explicit threshold.

```python
from permetrics import SegmentationMetric

metric = SegmentationMetric([[0, 1], [1, 0]], [[0.1, 0.8], [0.4, 0.2]], threshold=0.5)
print(metric.IOU())  # 0.5
print(metric.DICE(threshold=0.4))  # 1.0
```

## Distributions and samples (2.2.0 development branch)

Compare aligned histograms directly or use two independent samples. Moving a unit point mass by three units costs three in Wasserstein distance.

```python
from permetrics import DistributionMetric

metric = DistributionMetric.from_samples([1, 1, 1], [4, 4])
print(metric.WD())  # 3.0
print(metric.JSD(base=2))  # 1.0
```

## Feature selection (2.2.0 development branch)

Measure stability between runs even without a reference subset. Each column represents the same candidate feature in every run.

```python
from permetrics import FeatureSelectionMetric

metric = FeatureSelectionMetric(y_pred=[[1, 1, 0, 0], [1, 0, 1, 0]])
print(metric.selection_frequency().tolist())  # [1.0, 0.5, 0.5, 0.0]
print(metric.KI())  # 0.0
```

## Recommendation (2.2.0 development branch)

Compare ranked item IDs and the fraction of a catalog shown to users.

```python
from permetrics import RecommendationMetric

metric = RecommendationMetric([["a", "c"], ["b"]], [["a", "b"], ["b", "c"]], catalog=["a", "b", "c", "d"])
print(metric.P())  # 0.5
print(metric.CC())  # 0.75
```

## Object Detection (2.2.0 development branch)

Compare continuous boxes with a single prediction covering half the target.

```python
from permetrics import ObjectDetectionMetric

metric = ObjectDetectionMetric({"boxes": [[0, 0, 2, 2]]}, {"boxes": [[0, 0, 2, 1]], "scores": [0.8]})
print(metric.AP50())  # 1.0
print(metric.AP75())  # 0.0
```

## Survival Analysis (2.2.0 development branch)

Rank observed events while accounting for a subject censored at time two.

```python
from permetrics import SurvivalAnalysisMetric

metric = SurvivalAnalysisMetric([1, 2, 3, 4], [4, 1, 2, 3], [1, 0, 1, 1])
print(metric.CI())  # 0.75
print(metric.AUC(times=3))  # 0.4
```

## Fairness (2.2.0 development branch)

Compare positive decision rates between two groups without outcome labels.

```python
from permetrics import FairnessMetric

metric = FairnessMetric(y_pred=[0, 1, 1, 1], sensitive_features=["a", "a", "b", "b"])
print(metric.DPD())  # 0.5
print(metric.DPR())  # 0.5
```

## Calibration (2.2.0 development branch)

Inspect confidence errors separately from mean squared probability error.

```python
from permetrics import CalibrationMetric

metric = CalibrationMetric([0, 1, 1, 1], [0.1, 0.3, 0.7, 0.9], n_bins=2)
print(round(metric.ECE(), 4))  # 0.25
print(round(metric.BS(), 4))  # 0.15
```

## Image Quality (2.2.0 development branch)

Measure the effect of changing one pixel in a unit-scale image.

```python
from permetrics import ImageQualityMetric

metric = ImageQualityMetric([[0, 0], [1, 1]], [[0, 1], [1, 1]], data_range=1)
print(metric.RMSE())  # 0.5
print(round(metric.PSNR(), 3))  # 6.021
```

## Text Generation (2.2.0 development branch)

Compare whitespace tokens with one substitution.

```python
from permetrics import TextGenerationMetric

metric = TextGenerationMetric("one red bird", "one blue bird")
print(round(metric.WER(), 3))  # 0.333
print(round(metric.ROUGE1(), 3))  # 0.667
```

## Signal (2.2.0 development branch)

Measure reconstruction noise and the improvement over the original noisy input.

```python
from permetrics import SignalMetric

reference = [1, -1, 0, 0]
estimate = [1, -1, 0.5, -0.5]
metric = SignalMetric(reference, estimate, baseline=[1, -1, 1, -1])
print(round(metric.SNR(), 3))  # 6.021
print(round(metric.SNRI(), 3))  # 6.021
```

## Reinforcement Learning (2.2.0 development branch)

Compare average return with discounted return on two episodes of different lengths.

```python
from permetrics import ReinforcementMetric

metric = ReinforcementMetric([[1, 2], [4]], gamma=0.5, successes=[0, 1])
print(metric.ER())  # 3.5
print(metric.DR())  # 3.0
print(metric.SR())  # 0.5
```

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
