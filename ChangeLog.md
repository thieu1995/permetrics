# PerMetrics changelog

[Latest release](https://github.com/thieu1995/permetrics/releases/latest) · [PyPI](https://pypi.org/project/permetrics/) · [Documentation](https://permetrics.readthedocs.io/) · [Examples](examples/README.md)

## 🚀 2.2.0 · 2026-12-26

PerMetrics now covers **21 evaluation tasks** with **485 documented metric entries**.
This release adds 18 evaluators and extends the three original families. Counts include
measures that apply to more than one task.

### 🐍 Python and installation

- Python **3.8–3.14** is tested in CI. The runtime dependencies are NumPy ≥ 1.24.4 and SciPy ≥ 1.10.1.
- Install or upgrade with `python -m pip install --upgrade permetrics`.
- For a source checkout, use `python -m pip install -e ".[dev]"` to run the tests and comparison examples.

### 🧩 New evaluators

| Evaluator | Metrics | Try it |
| --- | ---: | --- |
| [`MultiLabelMetric`](docs/source/pages/multilabel.rst) | 27 | [How can the ranking be perfect when one weather tag is missed?](examples/multilabel/01_independent_thresholds.py) |
| [`RankingMetric`](docs/source/pages/ranking.rst) | 20 | [Does reranking bring the first relevant search result closer to the top?](examples/ranking/01_search_results.py) |
| [`ForecastingMetric`](docs/source/pages/forecasting.rst) | 30 | [Does the forecast improve on repeating the previous season?](examples/forecasting/01_seasonal_forecasts.py) |
| [`AnomalyDetectionMetric`](docs/source/pages/anomaly_detection.rst) | 38 | [What does point F1 miss about late and fragmented alarms?](examples/anomaly_detection/03_events_and_ranges.py) |
| [`DimensionalityReductionMetric`](docs/source/pages/dimensionality_reduction.rst) | 16 | [Which neighbors change when a projection swaps two points?](examples/dimensionality_reduction/01_neighborhoods.py) |
| [`AssociationRuleMetric`](docs/source/pages/association_rule.rst) | 21 | [Are buyers of tea and milk more likely to buy bread?](examples/association_rule/01_baskets.py) |
| [`SegmentationMetric`](docs/source/pages/segmentation.rst) | 19 | [Why do Dice and IoU differ for the same mask?](examples/segmentation/01_binary_masks.py) |
| [`DistributionMetric`](docs/source/pages/distribution.rst) | 21 | [How far apart are two samples of delivery times?](examples/distribution/02_empirical_samples.py) |
| [`FeatureSelectionMetric`](docs/source/pages/feature_selection.rst) | 21 | [Do repeated fits select the same variables?](examples/feature_selection/02_stability.py) |
| [`RecommendationMetric`](docs/source/pages/recommendation.rst) | 17 | [How much of the catalog do users actually see?](examples/recommendation/02_list_exposure.py) |
| [`ObjectDetectionMetric`](docs/source/pages/object_detection.rst) | 15 | [How does a duplicate detection affect precision?](examples/object_detection/01_duplicate_boxes.py) |
| [`SurvivalAnalysisMetric`](docs/source/pages/survival_analysis.rst) | 10 | [How does loss to follow-up affect risk evaluation?](examples/survival_analysis/01_right_censoring.py) |
| [`FairnessMetric`](docs/source/pages/fairness.rst) | 18 | [How do acceptance rates differ across groups?](examples/fairness/01_group_rates.py) |
| [`CalibrationMetric`](docs/source/pages/calibration.rst) | 13 | [How often do orders in each probability bin get returned?](examples/calibration/01_reliability.py) |
| [`ImageQualityMetric`](docs/source/pages/image_quality.rst) | 14 | [How much do four darkened pixels affect reconstruction quality?](examples/image_quality/01_reconstruction.py) |
| [`TextGenerationMetric`](docs/source/pages/text_generation.rst) | 14 | [What happens to ROUGE when two words change places?](examples/text_generation/02_tokenized.py) |
| [`SignalMetric`](docs/source/pages/signal.rst) | 21 | [Can we recover a delay from an inverted pulse?](examples/signal/02_multichannel_delay.py) |
| [`ReinforcementMetric`](docs/source/pages/reinforcement.rst) | 22 | [How do discounting and episode length change measured return?](examples/reinforcement/01_rollouts.py) |

### 📈 More metrics for existing tasks

- **Regression** adds RMSLE, WAPE, mean pinball loss (`MPL`), D² pinball score (`D2PS`) and Lin’s concordance correlation coefficient (`CCC`).
- **Classification** adds balanced accuracy (`BAS`), top-k accuracy (`TKAS`), average precision (`APS`) and calibration errors (`ECE`, `MCE`).
- **Clustering** adds C (`CI`), McClain–Rao (`MRI`), G-plus (`GPI`), Baker–Hubert Gamma (`GAI`) and Tau (`TauI`) indices, plus variation of information (`VIS`) in bits. The internal Gamma and Tau indices use features and cluster assignments. The external scores still compare two label vectors ([#18](https://github.com/thieu1995/permetrics/issues/18)).

### ⚠️ Changes that can affect existing scores

If you compare results with 2.1.0, recalculate saved baselines for the affected metrics.

| Area | What changed |
| --- | --- |
| Classification | Binary `BSL` uses the positive-class squared error for both vector and two-column inputs. Previous results counted both complementary errors. Multiclass Brier loss still sums class errors. |
| Probability losses | `CEL` and `KLDL` preserve soft targets. Numeric class indices stay aligned with the probability columns when a class is missing from a batch. |
| Regression | `SLE` uses the squared difference of `log1p` values, matching `MSLE`. Zero is valid. Empty inputs raise `ValueError`. |
| Probability mass | Regression `CE`, `KLD` and `JSD` treat zero mass as a zero contribution. Negative probabilities invalidate only the affected output. |
| Density-based clustering | `DBCVI` uses inverse-distance core distances. Noise and singletons affect only the overall sample count. Per-cluster scores keep the original labels. |
| Partition agreement | Matching single-cluster partitions score 1 by default for `HS`, `CS`, `VMS` and `NMIS`. Zero mutual information with a positive normalizer gives 0. Empty external labels raise `ValueError`. |

### 🐛 Fixes and contributions

Thanks to Sumit Chaturvedi for five corrections.

- Homogeneity, completeness and V-measure include every predicted cluster ([#23](https://github.com/thieu1995/permetrics/pull/23)).
- Entropy weights each cluster by its size ([#24](https://github.com/thieu1995/permetrics/pull/24)).
- Hinge loss excludes the true class even when every competing score is negative ([#25](https://github.com/thieu1995/permetrics/pull/25)).
- Absolute error uses the absolute residual. Sample correlation and per-output NRMSE now handle normalization correctly ([#26](https://github.com/thieu1995/permetrics/pull/26)).
- Modified Dunn scores are invariant to cluster label order ([#27](https://github.com/thieu1995/permetrics/pull/27)).

Other fixes include the following.

- Correct negative-only binary specificity ([#22](https://github.com/thieu1995/permetrics/pull/22)) and restore `ROC-AUC` in name-based lookups.
- Honor instance and method fallback settings for Calinski–Harabasz ([#20](https://github.com/thieu1995/permetrics/issues/20), [#21](https://github.com/thieu1995/permetrics/pull/21)). Explicit method settings take precedence.
- Handle zero denominators in regression, zero dispersion for Banfeld–Raftery and insufficient clusters for DBCV. Silhouette distinguishes singletons from coincident points.

### 🧪 Testing and packaging

- Run tests and executable examples on seven Python versions with warnings treated as errors.
- Build the HTML documentation, check both distribution formats and install the wheel in a clean environment before publishing.
- Include tests in the source distribution, declare the GPL-3.0-only license and remove the obsolete requirements file entry.

### 📚 Documentation

- The [example directory](examples/README.md) links each task to a worked question. Scripts explain the inputs, expected scores and edge cases.
- Restore the archived Neptune.ai reference in the precision and specificity guides ([#17](https://github.com/thieu1995/permetrics/pull/17)).

[Compare 2.1.0 and 2.2.0](https://github.com/thieu1995/permetrics/compare/v2.1.0...v2.2.0)

---

## 📦 2.1.0

### 🚀 Added & Updated
* Refactored `evaluator` class to handle edge cases (e.g., 1-sample calculations for `y_true` and `y_pred`).
* Expanded `SMAPE` to include multiple variants: 
  * `SMAPE` (original, range [0, 200%]) and `SMAPE_NP` (no percentage, range [0, 2]).
  * `SMAPE_S` (simplified, range [0, 1]) and `SMAPE_S_P` (simplified percentage, range [0, 100%]).
* Added `RRSE` metric and updated `RAE` metric.
* Updated input parameter `X_shape` for `RSE` metric.
* Refactored input parameters and core calculations across all classification metrics.
* Accelerated calculation speed for clustering metrics: `BGSS`, `CM`, `DHI`, `SI`, `tau`, `gamma`, and `gplus`.
* Updated `docs` and `tests` for all metrics in the library.

### 🔄 Changed (Renames & Replacements)
* Replaced `GINI` and `GINI_WIKI` with `NGINI` (normalized) and `RGINI` (residual) in `RegressionMetric`.
* Classification metrics renamed: `Hamming Score (HS)` to `Hamming Loss (HML)`, and `Hinge Loss (HL)` to `Hinge Loss (HGL)`.
* Clustering metrics renamed: `F-Measure Score (FmS)` to `FS`, `Entropy Score (ES)` to `EnS`, and `Tau Score (TS)` to `TauS`.

### 🐛 Fixed
* Fixed normalization factor bug in `NRMSE`.
* Fixed calculation bug in `DBCVI` clustering metric.

---

## 📦 2.0.0

+ Resolve problems pointed out by reviewers for JOSS journal
+ Update documents, examples, and README
+ Update pre-condition check for all metrics
+ Remove `decimal` parameter in all metrics
+ Replace `non_zero`, `positive` parameters by `force_finite`, `finite_value` in many metrics.
+ Add features tests and comparisons tests

---

## 📦 1.5.0

+ Add metrics to ClusteringMetric class:
  + Mean Squared Error Index (MSEI)
  + Adjusted Rand Score (ARS)
  + Gamma Score (GAS)
  + Gplus Score (GPS)
+ Speed up all metrics in ClusteringMetric by transferring the computation to cluster_util module.
+ Add speed up examples for clustering metrics (10x-100x faster than previous version) 
+ Update documents, ChangeLog, Readme

---

## 📦 1.4.3

+ Reformat ClassificationMetric, RegressionMetric, and ClusteringMetric
+ Fix bugs in metrics:
  + ROC-AUC score
  + F2 score, FBeta score
  + Hamming Score, Accuracy Score
+ Add metrics to ClassificationMetric:
  + Brier Score Loss (BSL)
  + Kullback-Leibler Divergence Loss (KLDL)
  + Cross-Entropy Loss (CEL)
  + Hinge Loss (HL)
+ Update docs, examples

---

## 📦 1.4.2

+ Fix bug in get_support() function
+ Fix bug rounding number in ClassificationMetric 
+ Update logo and docs

---

## 📦 1.4.1

+ Remove all lowercase shortname of all metrics
+ Fix bugs in GINI function belongs to ClassificationMetric
+ Fix bugs in some functions belong to ClusteringMetric
+ Update characteristics of most of the functions (valid ranges and best value)
+ Add metrics to ClusteringMetrics
  + Entropy Score (ES)
  + Purity Score (PuS)
  + Tau Score (TS)
  + Duda-Hart Index (DHI)
  + Sum of Squared Error Index (SSEI)
  + Beale Index (BI)
  + R-Squared Index (RSI)
  + Density-Based Clustering Validation Index (DBCVI)
  + Hartigan Index (HI)
+ Add get_support() method in RegressionMetric, ClassificationMetric, and ClusteringMetric
+ Update and add more examples to all classes.
+ Update documents for all metrics.

---

## 📦 1.4.0

+ Add ClusteringMetric:
  + Add internal metrics (Need X features and y_pred)
    + ball_hall_index (BHI)
    + calinski_harabasz_index (CHI)
    + xie_beni_index (XBI)
    + banfeld_raftery_index (BRI)
    + davies_bouldin_index (DBI)
    + det_ratio_index (DRI)
    + dunn_index (DI)
    + ksq_detw_index (KDI)
    + log_det_ratio_index (LDRI)
    + log_ss_ratio_index (LSRI)
    + silhouette_index (SI)
  + Add external metrics (Need y_true and y_pred)
    + mutual_info_score (MIS)
    + normalized_mutual_info_score (NMIS)
    + rand_score (RaS)
    + fowlkes_mallows_score (FMS)
    + homogeneity_score (HS)
    + completeness_score (CS)
    + v_measure_score (VMS)
    + precision_score (PrS)
    + recall_score (ReS)
    + f_measure_score (FmS)
    + czekanowski_dice_score (CDS)
    + hubert_gamma_score (HGS)
    + jaccard_score (JS)
    + kulczynski_score (KS)
    + mc_nemar_score (MNS)
    + phi_score (PhS)
    + rogers_tanimoto_score (RTS)
    + russel_rao_score (RRS)
    + sokal_sneath1_score (SS1S)
    + sokal_sneath2_score (SS2S)
+ Add examples for ClusteringMetric
+ Add LabelEncoder class 

---

## 📦 1.3.3

### 🔄 Updates

Update ClassificationMetric:
+ Rename confusion_matrix() in util file
+ Support binary and multi-class classification with one-hot-encoder format
+ Add Cohen's Kappa score 
+ Add Jaccard Similarity Index (Jaccard similarity coefficient)
+ Add G-mean score 
+ Add GINI index 
+ Add ROC-AUC metric 

---

## 📦 1.3.2

### 🔄 Updates

Add regression metrics:
+ covariance (COV): https://corporatefinanceinstitute.com/resources/data-science/covariance/
+ correlation (COR): https://corporatefinanceinstitute.com/resources/data-science/covariance/
+ efficiency coefficient (EC): https://doi.org/10.1016/j.solener.2019.01.037
+ overall index (OI): https://doi.org/10.1016/j.solener.2019.01.037
+ coefficient of residual mass (CRM): https://doi.org/10.1016/j.solener.2019.01.037

---

## 📦 1.3.1

### 🔄 Updates

Add classification metrics: 
+ Fix bug in MCC metric
+ Fix bug exit() program
+ Update documents
+ Update examples

---

## 📦 1.3.0

### 🔄 Updates

Add classification metrics: 
+ Add Precision Score (PS)
+ Add Negative Predictive Value (NPV)
+ Add Recall Score (RS)
+ Add Accuracy Score (AS)
+ Add F1 Score (F1S)
+ Add F2 Score (F2S)
+ Add F Beta Score (FBS)
+ Add Specificity Score (SS)
+ Add Matthews Correlation Coefficient (MCC)
+ Add Hamming Loss (HL)
+ Add Lift Score (LS)

+ Update reference documents
+ Update examples

---

## 📦 1.2.2

### 🔄 Updates

+ Add Absolute R metric (AR) 
+ Add A30 metric (A30)
+ Add Mean Bias Error (MBE)
+ Add Mean Percentage Error (MPE)
+ Add Adjusted R2 (AR2)
+ Update reference documents
+ Update examples

---

## 📦 1.2.1

### 🔄 Updates

+ Fix bugs copy original data from Evaluator class 
+ Fix bugs of some methods in Regression class 
+ Add utils module
+ Update reference documents
+ Update examples

---

## 📦 1.2.0

### 🧩 Model changes

+ Add Evaluator class, the base class for all metrics
+ Rename class Metrics in regression to RegressionMetric
+ Rename class Metrics in classification to ClassificationMetric
+ Update input parameters in both RegressionMetric and ClassificationMetric
+ Update input parameters in all metric functions
+ Add docstring for all methods
+ Merge all singleloss metrics to RegressionMetric
+ Update examples
+ Add new documents and website

---

## 📦 1.1.1 / 1.1.2 / 1.1.3

### 🐛 Bug fixes

+ Fix bugs of R2S, MAPE and some other functions

---

## 📦 1.1.0

### 🧩 Model changes

+ Change class Metrics in regression.py to take both OOP style and Functional style. 
+ Add some new metrics including
23. PCD: Prediction of Change in Direction
24. E: Entropy
25. CE: Cross Entropy
26. KLD: Kullback Leibler Divergence
27. JSD: Jensen Shannon Divergence
28. VAF: Variance Accounted For
29. RAE: Relative Absolute Error
30. A10: A10 Index
31. A20: A20 Index
32. NRMSE: Normalized root Mean Square Error
33. RSE: Residual Standard Error

### 🛠️ Other changes

+ Examples:
  + Update examples of old metrics
  + Add examples for new metrics

---

## 📦 1.0.4

### 🧩 Model changes
+ Add some new methods to regression.py
21. Gini coefficient
    + Based on other code (Mathlab code)
    + Based on wiki version
22. Mean Log Likelihood
    
+ Add new class SingleLoss for numbers-verse-numbers, the output is numbers (not single number as regression.py)
1. Relative error
2. Absolute error
3. Squared error
4. Squared log error
5. Log likelihood
    
+ Add new class for classification metrics
1. Mean Log Likelihood
    
    
### 🛠️ Other changes
+ Examples: 
    + Add examples
    + Add documents

---

## 📦 1.0.2

### 🧩 Model changes
+ Add some new methods:
18. Kling-Gupta Efficiency (KGE)
19. Deviation of Runoff Volume (DRV)
20. (Pearson’s Correlation Index)**2 or R2s (or R2)
    
### 🛠️ Other changes
+ Examples: 
    + Add examples
    + Add documents

---

## 📦 1.0.1

### 🧩 Model changes
+ Add method for multiple metrics called at the same time
    + Call by list of function names (default function parameters)
    + Call by list of function names and parameters (can change function parameters)
### 🛠️ Other changes
+ Examples: 
    + Add all examples for all metrics
    + Add example for multiple metrics called at the same time
+ Documents: Add all documents for all metrics
    
---
## 📦 1.0.0 (First version)

### 🧩 Models

#### Regression metrics (17)

1. Explained Variance Score
2. Max Error
3. Mean Absolute Error
4. Mean Squared Error
5. Root Mean Squared Error
6. Mean Squared Log Error
7. Median Absolute Error
8. Mean Relative Error
9. Mean Absolute Percentage Error
10. Symmetric Mean Absolute Percentage Error
11. Mean Arctangent Absolute Percentage Error
12. Mean Absolute Scaled Error
13. Nash-Sutcliffe Efficiency Coefficient
14. Willmott Index
15. Pearson’s Correlation Index
16. Confidence Index 
17. Coefficient of Determination
