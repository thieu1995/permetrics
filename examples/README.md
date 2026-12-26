# Learn PerMetrics by example

Each script runs independently. Choose a question below, inspect the input arrays,
then compare the printed values with the comments next to the calculation.

## Run an example

From the repository root, use a Python 3.8 or newer virtual environment.

```sh
python -m pip install -e ".[dev]"
python examples/segmentation/01_binary_masks.py
```

This example starts with three foreground pixels. At the default threshold, the
model finds two, misses one and adds a false positive. Intersection over union
is 2/4. Dice counts each hit twice, giving 4/6. Change the threshold to 0.4
to see which error disappears.

The library itself needs only NumPy and SciPy. The development extra adds
scikit-learn for reference calculations and synthetic datasets. The
[DBCV comparison](clustering/09_check_dbcvi.py) can optionally use
`hdbscan` and `matplotlib`. The [classification notebook](classification/Classification.ipynb)
also works in a Jupyter kernel with PerMetrics installed.

## Find a starting point

| Task | Worked example |
| --- | --- |
| [Regression](regression/) | [How large is a demand forecast error when some days have zero sales?](regression/06_forecast_metrics.py) |
| [Classification](classification/) | [How does a probability error contribute to the Brier score?](classification/12_brier_score_loss.py) |
| [Clustering](clustering/) | [Do cluster assignments preserve the two nearest pairs of points?](clustering/10_distance_and_information.py) |
| [Multi-label](multilabel/) | [How can the ranking be perfect when one weather tag is missed?](multilabel/01_independent_thresholds.py) |
| [Ranking](ranking/) | [Does reranking bring the first relevant search result closer to the top?](ranking/01_search_results.py) |
| [Forecasting](forecasting/) | [Does the forecast improve on repeating the previous season?](forecasting/01_seasonal_forecasts.py) |
| [Anomaly detection](anomaly_detection/) | [What does point F1 miss about late and fragmented alarms?](anomaly_detection/03_events_and_ranges.py) |
| [Dimensionality reduction](dimensionality_reduction/) | [Which neighbors change when a projection swaps two points?](dimensionality_reduction/01_neighborhoods.py) |
| [Association rules](association_rule/) | [Are buyers of tea and milk more likely to buy bread?](association_rule/01_baskets.py) |
| [Segmentation](segmentation/) | [Why do Dice and IoU differ for the same mask?](segmentation/01_binary_masks.py) |
| [Distributions](distribution/) | [How far apart are two samples of delivery times?](distribution/02_empirical_samples.py) |
| [Feature selection](feature_selection/) | [Do repeated fits select the same variables?](feature_selection/02_stability.py) |
| [Recommendation](recommendation/) | [How much of the catalog do users actually see?](recommendation/02_list_exposure.py) |
| [Object detection](object_detection/) | [How does a duplicate detection affect precision?](object_detection/01_duplicate_boxes.py) |
| [Survival analysis](survival_analysis/) | [How does loss to follow-up affect risk evaluation?](survival_analysis/01_right_censoring.py) |
| [Fairness](fairness/) | [How do acceptance rates differ across groups?](fairness/01_group_rates.py) |
| [Calibration](calibration/) | [How often do orders in each probability bin get returned?](calibration/01_reliability.py) |
| [Image quality](image_quality/) | [How much do four darkened pixels affect reconstruction quality?](image_quality/01_reconstruction.py) |
| [Text generation](text_generation/) | [What happens to ROUGE when two words change places?](text_generation/02_tokenized.py) |
| [Signal processing](signal/) | [Can we recover a delay from an inverted pulse?](signal/02_multichannel_delay.py) |
| [Reinforcement learning](reinforcement/) | [How do discounting and episode length change measured return?](reinforcement/01_rollouts.py) |

## Read the results

- A short name such as `RMSE` calls the same method as `root_mean_squared_error`.
  Use `RegressionMetric.get_support("RMSE", verbose=False)` for the range and preferred direction.
- Check what a row represents before comparing scores. A row can be a sample,
  a query, a user or an episode, depending on the evaluator.
- When a method supports `multi_output="raw_values"`, examine individual results
  before choosing weights. A mean can hide one poorly performing output.
- The clustering scripts with `speed_up` in their names use 500 synthetic observations
  for a quick run. Timings are in seconds. Increase `num_samples` gradually for
  performance experiments, especially when computing pairwise distances.

For the formulas and conventions, see the [documentation](https://permetrics.readthedocs.io/).
