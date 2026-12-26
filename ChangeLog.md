
# Version 2.2.0 (unreleased)

### Added
* Added [`SignalMetric`](docs/source/pages/signal.rst) with 21 measures for waveform fidelity, noise reduction, delay and spectral agreement across one or more channels.
* Added [`ReinforcementMetric`](docs/source/pages/reinforcement.rst) with 22 measures for episode returns, rollout reliability, benchmark comparisons and off-policy evaluation from logged actions.
* Added [`RecommendationMetric`](docs/source/pages/recommendation.rst) with 17 measures for ranked relevance, personalization, exposure and novelty.
* Added [`ObjectDetectionMetric`](docs/source/pages/object_detection.rst) with 15 measures for scored bounding boxes, per-class precision and recall curves.
* Added [`SurvivalAnalysisMetric`](docs/source/pages/survival_analysis.rst) with 10 measures for right-censored outcomes, risk rankings and survival probabilities.
* Added [`FairnessMetric`](docs/source/pages/fairness.rst) with 18 measures for weighted binary decision rates, intersectional group disparities and individual benefit inequality.
* Added [`CalibrationMetric`](docs/source/pages/calibration.rst) with 13 measures for binary and multiclass calibration errors, reliability diagrams and probabilistic scores.
* Added [`ImageQualityMetric`](docs/source/pages/image_quality.rst) with 14 measures for full-reference spatial, intensity and spectral fidelity.
* Added [`TextGenerationMetric`](docs/source/pages/text_generation.rst) with 14 measures for token and character comparisons with support for multiple references.
* Added [`DimensionalityReductionMetric`](docs/source/pages/dimensionality_reduction.rst) with 16 measures for neighborhood preservation and distance distortion in embeddings.
* Added [`AssociationRuleMetric`](docs/source/pages/association_rule.rst) with 21 measures for association rules from item baskets, occurrence vectors and contingency tables.
* Added [`SegmentationMetric`](docs/source/pages/segmentation.rst) with 19 measures for semantic mask overlap, volume agreement and physical boundary distances.
* Added [`DistributionMetric`](docs/source/pages/distribution.rst) with 21 measures for discrete distributions, histograms and one-dimensional empirical samples.
* Added [`FeatureSelectionMetric`](docs/source/pages/feature_selection.rst) with 21 measures for feature recovery, subset size and selection stability across runs.
* Added `AnomalyDetectionMetric` with 38 measures for outlier ranking, point decisions, event detection, range overlap, point adjustment and buffered curves. See the [anomaly detection guide](docs/source/pages/anomaly_detection.rst) for threshold selection, score direction and time series examples.
* Added `ForecastingMetric` with 30 measures for point, quantile, interval, Gaussian and ensemble forecasts. It supports multiple series, horizon weights, training-only seasonal scales and benchmark comparisons. See the [forecasting guide](docs/source/pages/forecasting.rst) for input shapes and examples.
* Added `MultiLabelMetric` with 27 measures and per-label or per-sample confusion matrices. It accepts multi-hot indicators, label collections and independent prediction scores. See the [multi-label guide](docs/source/pages/multilabel.rst) for sparse inputs, thresholds, sample weights and averaging.
* Added `RankingMetric` with 20 measures for retrieval, recommendations and learning to rank. It supports scored candidates, ranked item IDs, graded judgments, variable-length queries and query weights. See the [ranking guide](docs/source/pages/ranking.rst) for cutoff and tie conventions.
* Added root mean squared logarithmic error (`RMSLE`), weighted absolute percentage error (`WAPE`), mean pinball loss (`MPL`), D² pinball score (`D2PS`) and Lin's concordance correlation coefficient (`CCC`).
* Added balanced accuracy (`BAS`), top-k accuracy (`TKAS`), average precision (`APS`), expected calibration error (`ECE`) and maximum calibration error (`MCE`).
* Added the internal C (`CI`), McClain–Rao (`MRI`) and G-plus (`GPI`) indices and the external variation of information score (`VIS`) in bits.
* Added internal Baker–Hubert Gamma (`GAI`) and Tau (`TauI`) indices using Euclidean distances and predicted labels. The existing external scores (`GAS`, `HGS`, `TauS`) still compare two label vectors ([#18](https://github.com/thieu1995/permetrics/issues/18)).

### 🐛 Fixed
* Thanks to Sumit Chaturvedi for the following fixes.
  * Homogeneity, completeness and V-measure now account for differing numbers of true and predicted groups ([#23](https://github.com/thieu1995/permetrics/pull/23)).
  * Entropy now weights each cluster by its size ([#24](https://github.com/thieu1995/permetrics/pull/24)).
  * Multiclass hinge loss now excludes the true class even when all other scores are negative ([#25](https://github.com/thieu1995/permetrics/pull/25)).
  * Absolute error now uses the absolute residual. Sample correlation and normalization of constant outputs in NRMSE were corrected ([#26](https://github.com/thieu1995/permetrics/pull/26)).
  * The modified Dunn index now compares each centroid with points in every other cluster regardless of label order ([#27](https://github.com/thieu1995/permetrics/pull/27)).
* Single-cluster partitions that agree now score 1 by default for `HS`, `CS`, `VMS` and `NMIS`. Zero mutual information with a positive normalizer yields 0 even when a custom fallback is set. Empty external clustering labels raise `ValueError`.
* Restored name-based lookup of the `ROC-AUC` key advertised by `ClassificationMetric.get_support()`.
* Corrected the inverse-distance core formula in `ClusteringMetric.DBCVI`. Noise and singleton clusters now affect only the overall sample count. Per-cluster scores retain the input labels, and insufficient clusters respect the configured fallback.
* Updated the packaging metadata to use the GPL-3.0-only SPDX expression and removed a reference to a nonexistent requirements file. The source distribution now includes the tests.
* Empty regression inputs now raise `ValueError` before numerical aggregation.
* `SLE` now uses the documented squared difference of `log1p` values, matching `MSLE`. This changes results for positive inputs and makes zero a valid input.
* `CE`, `KLD` and `JSD` now treat zero probability mass as a zero contribution. Negative probabilities invalidate only the affected output.
* Regression metrics handle zero denominators without numerical warnings and retain the configured fallback for non-finite results.
* Banfeld–Raftery now applies the configured fallback to clusters with zero dispersion. Silhouette distinguishes singleton clusters from repeated samples at the same location.
* The Calinski–Harabasz index now honors `force_finite` and `finite_value` on both the instance and the method. Method arguments take precedence ([#20](https://github.com/thieu1995/permetrics/issues/20), [#21](https://github.com/thieu1995/permetrics/pull/21)).
* Binary specificity now returns `1.0` when all samples are negative and correctly classified ([#22](https://github.com/thieu1995/permetrics/pull/22)).

### Documentation
* Restored the Neptune.ai reference in the precision and specificity guides using an archived copy ([#17](https://github.com/thieu1995/permetrics/pull/17)).

---------------------------------------------------------------------

# Version 2.1.0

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


---------------------------------------------------------------------

# Version 2.0.0

+ Resolve problems pointed out by reviewers for JOSS journal
+ Update documents, examples, and README
+ Update pre-condition check for all metrics
+ Remove `decimal` parameter in all metrics
+ Replace `non_zero`, `positive` parameters by `force_finite`, `finite_value` in many metrics.
+ Add features tests and comparisons tests

---------------------------------------------------------------------

# Version 1.5.0

+ Add metrics to ClusteringMetric class:
  + Mean Squared Error Index (MSEI)
  + Adjusted Rand Score (ARS)
  + Gamma Score (GAS)
  + Gplus Score (GPS)
+ Speed up all metrics in ClusteringMetric by transferring the computation to cluster_util module.
+ Add speed up examples for clustering metrics (10x-100x faster than previous version) 
+ Update documents, ChangeLog, Readme

---------------------------------------------------------------------

# Version 1.4.3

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

---------------------------------------------------------------------

# Version 1.4.2

+ Fix bug in get_support() function
+ Fix bug rounding number in ClassificationMetric 
+ Update logo and docs

---------------------------------------------------------------------

# Version 1.4.1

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

---------------------------------------------------------------------

# Version 1.4.0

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

---------------------------------------------------------------------

# Version 1.3.3

### Update

Update ClassificationMetric:
+ Rename confusion_matrix() in util file
+ Support binary and multi-class classification with one-hot-encoder format
+ Add Cohen's Kappa score 
+ Add Jaccard Similarity Index (Jaccard similarity coefficient)
+ Add G-mean score 
+ Add GINI index 
+ Add ROC-AUC metric 


---------------------------------------------------------------------


# Version 1.3.2

### Update

Add regression metrics:
+ covariance (COV): https://corporatefinanceinstitute.com/resources/data-science/covariance/
+ correlation (COR): https://corporatefinanceinstitute.com/resources/data-science/covariance/
+ efficiency coefficient (EC): https://doi.org/10.1016/j.solener.2019.01.037
+ overall index (OI): https://doi.org/10.1016/j.solener.2019.01.037
+ coefficient of residual mass (CRM): https://doi.org/10.1016/j.solener.2019.01.037


---------------------------------------------------------------------


# Version 1.3.1

### Update

Add classification metrics: 
+ Fix bug in MCC metric
+ Fix bug exit() program
+ Update documents
+ Update examples

---------------------------------------------------------------------


# Version 1.3.0

### Update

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

---------------------------------------------------------------------

# Version 1.2.2

### Update

+ Add Absolute R metric (AR) 
+ Add A30 metric (A30)
+ Add Mean Bias Error (MBE)
+ Add Mean Percentage Error (MPE)
+ Add Adjusted R2 (AR2)
+ Update reference documents
+ Update examples

---------------------------------------------------------------------


# Version 1.2.1

### Update

+ Fix bugs copy original data from Evaluator class 
+ Fix bugs of some methods in Regression class 
+ Add utils module
+ Update reference documents
+ Update examples

---------------------------------------------------------------------

# Version 1.2.0

### Change models

+ Add Evaluator class, the base class for all metrics
+ Rename class Metrics in regression to RegressionMetric
+ Rename class Metrics in classification to ClassificationMetric
+ Update input parameters in both RegressionMetric and ClassificationMetric
+ Update input parameters in all metric functions
+ Add docstring for all methods
+ Merge all singleloss metrics to RegressionMetric
+ Update examples
+ Add new documents and website

---------------------------------------------------------------------

# Version 1.1.1 / 1.1.2 / 1.1.3 

### Fix bugs

+ Fix bugs of R2S, MAPE and some other functions

---------------------------------------------------------------------

# Version 1.1.0

### Change models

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

### Change others

+ Examples:
  + Update examples of old metrics
  + Add examples for new metrics

---------------------------------------------------------------------

# Version 1.0.4

### Change models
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
    
    
### Change others
+ Examples: 
    + Add examples
    + Add documents

---------------------------------------------------------------------

# Version 1.0.2

### Change models
+ Add some new methods:
18. Kling-Gupta Efficiency (KGE)
19. Deviation of Runoff Volume (DRV)
20. (Pearson’s Correlation Index)**2 or R2s (or R2)
    
### Change others
+ Examples: 
    + Add examples
    + Add documents

---------------------------------------------------------------------

# Version 1.0.1 

### Change models
+ Add method for multiple metrics called at the same time
    + Call by list of function names (default function parameters)
    + Call by list of function names and parameters (can change function parameters)
### Change others
+ Examples: 
    + Add all examples for all metrics
    + Add example for multiple metrics called at the same time
+ Documents: Add all documents for all metrics
    
---------------------------------------------------------------------
# Version 1.0.0 (First version)

## Models

### Regression models, we have 17 metrics 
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
