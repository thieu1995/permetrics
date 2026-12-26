# Metric references for PerMetrics 2.2.0

## Papers stored here

The two papers below are unmodified copies distributed under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
Their authors retain copyright. The licenses of the papers are separate from the software license.

- [Evaluating epidemic forecasts in an interval format](bracher-2021-interval-forecasts.pdf).
  Johannes Bracher, Evan L. Ray, Tilmann Gneiting and Nicholas G. Reich.
  *PLOS Computational Biology* 17(2), e1008618 (2021).
  [Original article and license](https://doi.org/10.1371/journal.pcbi.1008618).
  The discussion of quantile scores and pinball losses provides context for MPL.
  PerMetrics uses the single-quantile pinball loss without the factor of two used in some quantile scores.
- [Classifier Calibration: A survey on how to assess and improve predicted class probabilities](silva-filho-2023-classifier-calibration.pdf).
  Telmo Silva Filho, Hao Song, Miquel Perello-Nieto, Raul Santos-Rodriguez, Meelis Kull and Peter Flach.
  [arXiv:2112.10327v2 and license](https://arxiv.org/abs/2112.10327v2), 16 February 2023.
  [Journal publication](https://doi.org/10.1007/s10994-023-06336-7).
  See the discussion of confidence calibration and the ECE and MCE binning schemes.

The existing [Clustering Indices](clusterCrit.pdf) by Bernard Desgraupes
describes the C, G-plus and McClain–Rao indices in sections 1.2.3, 1.2.10 and 1.2.14.
See the [clusterCrit vignette](https://cran.r-project.org/web/packages/clusterCrit/vignettes/clusterCrit.pdf).

## Definitions and comparison implementations

| Metric | Reference | Convention used here |
| --- | --- | --- |
| RMSLE | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_log_error.html) | Take a square root per output before aggregating. |
| WAPE | [Hyndman, 2025](https://robjhyndman.com/hyndsight/wape.html) | Return a ratio using the sum of absolute targets. |
| MPL, D2PS | [Pinball loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html) and [D² score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.d2_pinball_score.html) | Compare with an empirical quantile at the requested level. |
| CCC | [Lin, 1989](https://pubmed.ncbi.nlm.nih.gov/2720055/) and [yardstick](https://yardstick.tidymodels.org/reference/ccc.html) | Use population moments, corresponding to `bias=TRUE` in yardstick. |
| BAS | [Brodersen et al., 2010](https://doi.org/10.1109/ICPR.2010.764) and [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html) | Include only classes observed in the ground truth. |
| APS | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) | Compute non-interpolated precision at distinct thresholds. |
| TKAS | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.top_k_accuracy_score.html) | For matrices, break ties in favor of higher column indices. |
| ECE, MCE | [Guo et al., ICML 2017, section 2](https://proceedings.mlr.press/v70/guo17a.html) | Pool predicted classes and group maximum probabilities in right-closed bins. |
| VIS | [Meilă, 2007](https://doi.org/10.1016/j.jmva.2006.11.013) and [mcclust](https://search.r-project.org/CRAN/refmans/mcclust/html/vi.dist.html) | Sum the two conditional entropies in bits. |

## Ranking

The [ranking guide](../../docs/source/pages/ranking.rst) describes each input format,
cutoff and aggregation rule. The references below define the per-query measures.
PerMetrics gives queries equal weight by default.

| Metric | Reference | Convention used here |
| --- | --- | --- |
| P, R, F1, HR, RP, MRR | [Introduction to Information Retrieval, §8.4](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html) and [ir-measures](https://ir-measur.es/en/latest/measures.html) | Use one-based ranks and stable order within ties. HR is Success@k. |
| MAP | [trec_eval map_cut](https://github.com/usnistgov/trec_eval/blob/main/m_map_cut.c) and [RecBole](https://recbole.io/docs/recbole/recbole.evaluator.metrics.html) | Divide by all relevant items by default, or by min(k, relevant items) with `denominator="min"`. |
| IP, IAP | [Manning, Raghavan and Schütze, 2008](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html) | Interpolate at one specified recall level or average across eleven levels. |
| BPREF | [Buckley and Voorhees, 2004](https://www.nist.gov/publications/retrieval-evaluation-incomplete-information) and [trec_eval bpref](https://github.com/usnistgov/trec_eval/blob/main/m_bpref.c) | Skip unjudged results when explicit judgments are supplied. |
| RBP | [Moffat and Zobel, 2008](https://doi.org/10.1145/1416950.1416952) | Use binary relevance, persistence 0.8 by default and zero credit beyond the cutoff. |
| CG, DCG, NDCG | [Järvelin and Kekäläinen, 2002](https://doi.org/10.1145/582415.582418), [McSherry and Najork, 2008](https://www.microsoft.com/en-us/research/publication/computing-information-retrieval-performance-measures-efficiently-in-the-presence-of-tied-scores/) and [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) | Average tied gains before truncation. For DCG and NDCG discount by log2(rank + 1). |
| ERR | [Chapelle et al., 2009](https://doi.org/10.1145/1645953.1646033) | Use a single grade scale across queries. |
| ARP, OPA | [TensorFlow Ranking ARP](https://www.tensorflow.org/ranking/api_docs/python/tfr/keras/metrics/ARPMetric) and [OPA](https://www.tensorflow.org/ranking/api_docs/python/tfr/keras/metrics/OPAMetric) | ARP assigns tied scores their average position. OPA gives tied scores no credit on unequal grades. |
| AUC | [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) | Compare positive and negative items within each query, with half credit for ties. |
| KTAU, SCC | [SciPy kendalltau](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html) and [spearmanr](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html) | Use Kendall’s tau-b and Spearman’s rho with average ranks. |

## Multi-label classification

The [multi-label guide](../../docs/source/pages/multilabel.rst) explains the
averaging axes and the treatment of empty label sets. [Zhang and Zhou, 2014](https://doi.org/10.1109/TKDE.2013.39)
review set, label and ranking measures. [Wu and Zhou, 2017](https://proceedings.mlr.press/v70/wu17a.html)
discuss why different measures can favor different models.

| Metric | Reference | Convention used here |
| --- | --- | --- |
| Input and CM | [MultiLabelBinarizer](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MultiLabelBinarizer.html) and [multilabel confusion matrices](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.multilabel_confusion_matrix.html) | One binary outcome per label, with matrices ordered by label or by sample. |
| AS, ZOL | [TorchMetrics exact match](https://lightning.ai/docs/torchmetrics/latest/classification/exact_match) and [scikit-learn zero-one loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.zero_one_loss.html) | Count entire matching or mismatching label sets. |
| HML, HAS | [Hamming loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.hamming_loss.html) and [TorchMetrics accuracy](https://lightning.ai/docs/torchmetrics/stable/classification/accuracy) | Count errors or correct decisions across all sample-label pairs. |
| PS, RS, F1S, F2S, FBS, JSI | [Precision, recall and F-scores](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_fscore_support.html) and [Jaccard](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.jaccard_score.html) | Default to macro averaging. For example-based scores select `average="samples"`. |
| SS, NPV, BAS, GMS | [Specificity](https://lightning.ai/docs/torchmetrics/stable/classification/specificity.html), [binary counts](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.multilabel_confusion_matrix.html) and [geometric mean](https://imbalanced-learn.org/stable/references/generated/imblearn.metrics.geometric_mean_score.html) | Evaluate each binary contingency table. BAS and GMS use the arithmetic and geometric means of sensitivity and specificity. |
| MCC, CKS | [Chicco and Jurman, 2020](https://doi.org/10.1186/s12864-019-6413-7) and [Cohen’s kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html) | Compute binary agreement before averaging label or sample scores. |
| LRAP, LRL, CE, OE | [LRAP](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.label_ranking_average_precision_score.html), [ranking loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.label_ranking_loss.html), [coverage error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.coverage_error.html) and [Zhang and Zhou](https://doi.org/10.1109/TKDE.2013.39) | LRAP groups ties, LRL counts tied opposite labels as errors, CE uses one-based maximal rank and OE uses the first maximum. |
| P, R, NDCG | [Extreme Classification Repository](https://manikvarma.org/downloads/XC/XMLRepository.html) and [PerMetrics ranking](../../docs/source/pages/ranking.rst) | Each sample defines one ranking of the labels. |
| APS, AUC | [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) and [ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) | Use grouped ties. Undefined groups use `zero_division`, including AUC with only one outcome. |
| BCE, BSL | [Bernoulli loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) and [binary Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html) | Pass probabilities directly. Average the binary losses over labels and then samples. |

## Forecasting

The [forecasting guide](../../docs/source/pages/forecasting.rst) describes horizon
weights, training windows and the distinction between marginal and joint forecasts.
The [examples](../../examples/forecasting/) use only PerMetrics and NumPy.

| Metrics | References | Convention used here |
| --- | --- | --- |
| MAE, RMSE, SMAPE, WAPE | [Forecasting: Principles and Practice](https://otexts.com/fpp3/toolbox.html), [M4 evaluation code](https://github.com/Mcompetitions/M4-methods/blob/master/Benchmarks%20and%20Evaluation.R) and [Hyndman on WAPE](https://robjhyndman.com/hyndsight/wape.html) | SMAPE is a percentage on a 0–200 scale with zero loss for two zeros. WAPE is a ratio. |
| MDA | [mlr3forecast](https://mlr3forecast.mlr-org.com/reference/mlr_measures_fcst.mda.html) | Compare both directions with the previous observation. A training history enables scoring the first step. |
| MASE, MSSE, RMSSE | [Hyndman and Koehler, 2006](https://robjhyndman.com/papers/mase.pdf) and [M5 accuracy competition](https://doi.org/10.1016/j.ijforecast.2021.11.013) | Use lagged training differences. MSSE is the squared ratio of forecast and naive RMSE. |
| WRMSSE | [M5 methodology, section 3.4](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf#page=11) | Pass the series and weights for the desired aggregation levels. Optional trimming starts at each series' first nonzero observation. |
| RMAE, RRMSE, MSESS | [sktime relative loss](https://www.sktime.net/docs/api-reference/sktimeperformance-metricsforecastingrelative-loss/) and [climpred skill scores](https://climpred.readthedocs.io/en/latest/api/climpred.metrics._msess.html) | Compare losses over a common horizon against an explicit reference forecast. MSESS uses one minus the MSE ratio. |
| OWA | [M4 competition](https://doi.org/10.1016/j.ijforecast.2019.04.014) and [official implementation](https://github.com/Mcompetitions/M4-methods/blob/master/Benchmarks%20and%20Evaluation.R#L151-L155) | Calculate panel means of SMAPE and MASE before dividing by their respective benchmark means. |
| MPL, MQL, MWQL, QCE | [scikit-learn pinball loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html) and [GluonTS evaluation](https://ts.gluon.ai/dev/_modules/gluonts/evaluation/_base.html) | MQL averages pinball losses. MWQL normalizes twice this mean by absolute demand. QCE averages absolute deviations of inclusive quantile coverage. |
| PICP, MPIW, PINAW, ACE | [Review of probabilistic forecasting measures](https://www.mdpi.com/1996-1073/19/15/3552) | Bounds are inclusive. Widths use the observed range for normalization. ACE is empirical minus nominal coverage. |
| IS, MSIS, WIS | [Bracher et al., 2021](bracher-2021-interval-forecasts.pdf) and [GluonTS MSIS](https://ts.gluon.ai/stable/_modules/gluonts/evaluation/metrics.html) | MSIS uses the MASE scale. WIS uses the absolute median error and central intervals weighted by half their tail probability. |
| CRPS, CRPSS | [Empirical CRPS](https://scoringrules.readthedocs.io/en/latest/generated/scoringrules.crps_ensemble.html), [Ferro, 2014](https://doi.org/10.1002/qj.2270) and [ECMWF forecast verification](https://confluence.ecmwf.int/spaces/FUG/pages/673551875/Section%2B12.B%2BStatistical%2BConcepts%2B-%2BProbabilistic%2BData) | Use equally weighted members with an optional fair correction for independent draws. CRPSS compares mean scores. |
| GCRPS, NLL | [Gaussian CRPS](https://scoringrules.readthedocs.io/en/latest/generated/scoringrules.crps_normal.html) and [Gaussian NLL](https://docs.pytorch.org/docs/stable/generated/torch.nn.modules.loss.GaussianNLLLoss.html) | Supply standard deviations. The log score includes the density normalization constant. |
| ES, VS | [Gneiting and Raftery, 2007](https://doi.org/10.1198/016214506000001437) and [Scheuerer and Hamill, 2015](https://doi.org/10.1175/MWR-D-14-00269.1) | ES uses Euclidean distances. VS sums over all ordered series pairs with unit weights. Both preserve member correspondence across series. |

## Anomaly detection

The [anomaly detection guide](../../docs/source/pages/anomaly_detection.rst) and
[examples](../../examples/anomaly_detection/) distinguish individual records,
alert runs and true incidents. Unless specified, an anomaly has label 1 and
larger scores indicate stronger evidence of an anomaly.

| Metrics | References | Convention used here |
| --- | --- | --- |
| AS, PS, RS, F1S, FBS, SS, FPR, FNR, BAS, GMS, MCC, JSI | [Binary classification measures](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics) and [geometric mean](https://imbalanced-learn.org/stable/references/generated/imblearn.metrics.geometric_mean_score.html) | Threshold decisions inclusively. Compute the confusion matrix and scores separately for each stream. |
| AUC, PAUC | [scikit-learn ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) | Tie groups enter together. Interpolate at the false positive rate limit and apply the McClish standardization for partial area. |
| APS, PRAUC, BF1 | [Average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html), [precision-recall curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html) and [Garg et al., 2022](https://arxiv.org/abs/2109.11428) | Report stepwise average precision separately from trapezoidal PR area. Select the strictest best-F1 cutoff on validation data. |
| PAK, RAK, F1K, LIFT | [PyOD precision at rank n](https://pyod.readthedocs.io/en/latest/pyod.utils.html) and [PerMetrics ranking](../../docs/source/pages/ranking.rst) | Default to the observed anomaly count. Choose exactly k records, breaking ties in input order. Lift divides precision at k by prevalence. |
| EP, ER, EF1, CF1 | [Anomaly detection metric taxonomy](https://doi.org/10.1007/s10618-023-00988-8) and [Garg et al., 2022](https://doi.org/10.1109/TNNLS.2021.3105827) | Event matches need at least one shared sample. Composite F1 uses point precision and event recall. |
| MTTD | [Event-level evaluation and first-hit delay](https://www.mdpi.com/2076-3417/16/11/5450) | Average the first detection delay over detected events in samples. No detections give positive infinity. Report event recall alongside delay. |
| RP, RR, RF1, RFBS | [Tatbul et al., 2018](https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html) and [PRTS](https://github.com/CompML/PRTS) | Default to uniform position weights, no existence bonus and a reciprocal penalty for fragmentation or merging. |
| PAP, PAR, PAF1, AUPAF1 | [Kim et al., 2022](https://doi.org/10.1609/aaai.v36i7.20680) and [open manuscript](https://arxiv.org/abs/2109.05257) | Fill an event only above the specified percentage of hits. Integrate exactly over all percentage cutoffs for the normalized area under adjusted F1. |
| RAUCROC, RAUCPR, VUSROC, VUSPR | [Paparrizos et al., 2022](https://doi.org/10.14778/3551793.3551830), [VUS](https://github.com/TheDatumOrg/VUS) and [TimeEval](https://timeeval.readthedocs.io/en/stable/api/timeeval.metrics.html) | Use symmetric linear buffers with separate event identities. Evaluate all distinct thresholds. For VUS average over all integer widths from zero through the maximum. |

## Dimensionality reduction

[Guide](../../docs/source/pages/dimensionality_reduction.rst) and [runnable examples](../../examples/dimensionality_reduction/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| TW, CT | [scikit-learn trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html) and [quadra](https://jlmelville.github.io/quadra/reference/trustworthiness.html) | Penalize intrusions or omissions, using one-based ranks and excluding the sample itself. |
| QNX, LCMC, NJS, RNX, AUC_RNX | [Lee and Verleysen, 2009](https://doi.org/10.1016/j.neucom.2008.12.017) and [neighborhood preservation and RNX](https://jlmelville.github.io/sneer/analysis.html) | Compute neighbor intersection, Jaccard or chance-corrected overlap. AUC_RNX weights each size k by 1/k. |
| RS, NS, SE, DMAE, DRMSE | [Sammon, 1969](https://doi.org/10.1109/T-C.1969.222678) and [proximity scaling](https://cran.r-project.org/web/packages/stops/vignettes/stops.html) | Use unordered pairs. Normalize the residual norm by the original distance norm for NS. Omit zero original distances for Sammon error. |
| PCC, SCC, KTAU, RV | [SciPy pairwise distances](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.pdist.html) and [Kendall tau](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html) | Compare condensed distance vectors. Residual variance is one minus squared Pearson correlation. |

## Association rules

[Guide](../../docs/source/pages/association_rule.rst) and [runnable examples](../../examples/association_rule/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| SUP, COV, CS, CONF, RC, LIFT, LEV, CONV, AV | [Hahsler, 2015](https://michael.hahsler.net/arules/docs/measures) and [mlxtend association rules](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/) | Counts refer to both itemsets, antecedent only, consequent only and neither. Confidence and added value depend on the rule direction. |
| CF, ZHANG, COS, JAC, KULC, ALLCONF, MAXCONF, IR | [mlxtend formulas](https://github.com/rasbt/mlxtend/blob/master/mlxtend/frequent_patterns/association_rules.py) and [arules interest measures](https://michael.hahsler.net/arules/docs/measures.pdf) | Certainty uses the remaining possible increase in confidence. Kulczynski averages forward and reverse confidence. |
| OR, YQ, PHI, CHI2 | [Contingency measures](https://michael.hahsler.net/arules/docs/measures) and [SciPy chi-square](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html) | Use presence before absence for both items. Report Pearson's statistic without continuity correction. |

## Image and volume segmentation

[Guide](../../docs/source/pages/segmentation.rst) and [runnable examples](../../examples/segmentation/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| PA, FWIOU, IOU, DICE, VOE, PS, RS, SS, FBS | [Fully Convolutional Networks](https://www.micc.unifi.it/bagdanov/pdfs/FCN.pdf#page=8) and [MMSegmentation](https://mmsegmentation.readthedocs.io/en/latest/advanced_guides/evaluation.html) | Pixel accuracy and frequency-weighted IoU include background. Class-wise measures use one-versus-rest counts. |
| TI, GDS, VS, RVD | [Tversky loss](https://arxiv.org/abs/1706.05721), [generalized Dice](https://lightning.ai/docs/torchmetrics/stable/segmentation/generalized_dice) and [Taha and Hanbury, 2015](https://doi.org/10.1186/s12880-015-0068-x) | Alpha weights extra pixels and beta weights missed pixels. RVD is positive for excess predicted volume. |
| HD, HD95, ASD, ASSD, NSD, BF1 | [MedPy surface distances](https://loli.github.io/medpy/reference/generated/medpy.metric.binary.assd.html) and [MONAI metrics](https://monai.readthedocs.io/en/latest/metrics.html) | Measure face-connected surface sites in physical units. Pool both directed lists for HD95 and ASSD. NSD weights sites equally. BF1 uses the harmonic mean of directional hit rates. |

## Distributions and samples

[Guide](../../docs/source/pages/distribution.rst) and [runnable examples](../../examples/distribution/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| KLD, RKLD, JD, JSD, JSDIST, CE | [SciPy entropy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) and [Jensen-Shannon distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.jensenshannon.html) | Normalize rows by default. Keep the divergence and its square-root distance separate. Logarithms default to base e. |
| TVD, HI, BC, BD, HD, TD, CHI2, L1, L2, LINF, CAN, COS | [Cha, 2007](https://www.naun.org/main/NAUN/ijmmas/mmmas-49.pdf) and [Bhattacharyya distance](https://encyclopediaofmath.org/wiki/Bhattacharyya_distance) | Use aligned probabilities and normalized Hellinger distance. The Pearson divergence divides by the second distribution. |
| WD, KS, ED | [Wasserstein distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wasserstein_distance.html), [two-sample KS](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) and [energy distance](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.energy_distance.html) | Compare CDFs on a shared ordered support. Empirical samples may differ in length. |

## Feature selection

[Guide](../../docs/source/pages/feature_selection.rst) and [runnable examples](../../examples/feature_selection/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| PS, RS, F1S, FBS, JSI, FDR, FPR, FNR, HML, EMR, MCC, NFS, SR | [Feature extraction and evaluation](https://www.causality.inf.ethz.ch/ciml/FeatureExtractionManuscript.pdf#page=90) and [scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics) | A decision denotes membership of a candidate feature. Compute recovery and size per run before averaging. |
| NS, KI, LS | [Nogueira et al., 2018](https://www.jmlr.org/papers/v18/17-514.html), [Kuncheva, 2007](https://research.bangor.ac.uk/en/publications/a-stability-index-for-feature-selection/) and [Lustgarten formula](https://rdrr.io/cran/stabm/man/stabilityLustgarten.html) | Use sample variance for Nogueira, equal subset sizes for Kuncheva and the feasible overlap range for Lustgarten. |
| JS, DS, OS, HS, PSS | [Stability measures in stabm](https://cran.rstudio.com/web/packages/stabm/stabm.pdf) and [stability review](https://doi.org/10.1016/j.jksuci.2019.06.012) | Average pairwise similarities over unordered pairs of runs on the same feature universe. |

## Recommendation

[Guide](../../docs/source/pages/recommendation.rst) and [runnable examples](../../examples/recommendation/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| P, R, F1, HR, MAP, MRR, NDCG | [RecBole](https://recbole.io/docs/v1.0.1/recbole/recbole.evaluator.metrics.html) and [PerMetrics ranking](../../docs/source/pages/ranking.rst) | Evaluate ranked item IDs and binary held-out relevance with the same cutoffs as RankingMetric. |
| CC, UC, ENT, GINI, POP, NOV | [Recommenders](https://recommenders-team.github.io/recommenders/evaluation.html) and [Kaminskas and Bridge, 2016](https://doi.org/10.1145/2926720) | Include unused catalog items in coverage and Gini. NOV uses historical self-information in bits. |
| PER, ILD, UNEXP, SER | [Survey of recommendation objectives](https://doi.org/10.1145/2926720) and [RecMetrics](https://github.com/statisticianinstilettos/recmetrics/blob/master/recmetrics/metrics.py) | Use Jaccard distance between lists, cosine distance within lists and a supplied baseline for unexpected items. SER also requires a relevance hit. |

## Object Detection

[Guide](../../docs/source/pages/object_detection.rst) and [runnable examples](../../examples/object_detection/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| PS, RS, F1S, FBS, MR, FPPI, MIOU, VOCAP | [Padilla et al., 2021](https://doi.org/10.3390/electronics10030279) and [Object Detection Metrics](https://github.com/rafaelpadilla/Object-Detection-Metrics) | Use continuous coordinates, greedy matching and the VOC all-points precision envelope. MIOU averages over matched pairs only. |
| AP, AP50, AP75, MAP, AR, AR1, AR10 | [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) | Use 101 recall levels and ten IoU cutoffs for MAP and AR. Compare ordinary ground truth across all areas, excluding classes without annotations. |

## Survival Analysis

[Guide](../../docs/source/pages/survival_analysis.rst) and [runnable examples](../../examples/survival_analysis/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| CI, DXY, IPCW | [Uno et al., 2011](https://doi.org/10.1002/sim.4154) and [scikit-survival](https://scikit-survival.readthedocs.io/en/stable/api/metrics.html) | Half credit for tied risks. IPCW uses reverse Kaplan-Meier weights and an optional upper event-time limit. |
| AUC, IAUC, BS, IBS, NBLL, INBLL | [Dynamic AUC](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.cumulative_dynamic_auc.html), [Brier score](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.brier_score.html) and [IPCW log scores](https://pyhealth.readthedocs.io/en/latest/_modules/pyhealth/metrics/survival_curve.html) | Use censoring weights for observed cases and controls. Integrate AUC by survival drops and losses by normalized trapezoids. |
| NPLL | [Cox partial likelihood](https://opensource.nibr.com/torchsurv/_autosummary/torchsurv.loss.cox.html) | Breslow ties and a mean per observed event. |

## Fairness

[Guide](../../docs/source/pages/fairness.rst) and [runnable examples](../../examples/fairness/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| DPD, DPR, EOD, EOR, EODDS, EORATIO, AAOD | [Hardt et al., 2016](https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html) and [Fairlearn](https://fairlearn.org/main/user_guide/assessment/common_fairness_metrics.html) | Compare group extrema. Equal opportunity uses TPR. Equalized odds uses both TPR and FPR. AAOD averages the two unsigned gaps. |
| FPRD, FPRR, PPD, PPR, ACCD, ACCR, ERRD, ERRR, NPVD, NPVR, TI | [AI Fairness 360](https://aif360.readthedocs.io/en/latest/modules/generated/aif360.metrics.ClassificationMetric.html) and [generalized entropy](https://aif360.readthedocs.io/en/latest/modules/generated/aif360.sklearn.metrics.generalized_entropy_error.html) | Group ratios divide the smallest rate by the largest. TI uses individual benefit and the entropy index with alpha one. |

## Calibration

[Guide](../../docs/source/pages/calibration.rst) and [runnable examples](../../examples/calibration/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| ECE, MCE, RMSCE, BIAS, SCE, ACE | [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html), [Nixon et al., 2019](https://arxiv.org/abs/1904.01685) and [calibration curves](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html) | Use positive-event or top-label reliability diagrams. SCE and ACE average over all classes. |
| BS, BSS, NLL, REL, RES, UNC, BBS | [Murphy, 1973](https://journals.ametsoc.org/view/journals/apme/12/4/1520-0450_1973_012_0595_anvpot_2_0_co_2.xml) and [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html) | Decompose the score of bin means. Evaluate unbinned probabilities separately for BS, BSS and NLL. |

## Image Quality

[Guide](../../docs/source/pages/image_quality.rst) and [runnable examples](../../examples/image_quality/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| MAE, MSE, RMSE, MAXE, NAE, NRMSE, PSNR, SNR, NCC | [scikit-image metrics](https://scikit-image.org/docs/stable/api/skimage.metrics.html) | Use aligned floating-point intensities. NRMSE uses the Euclidean convention. |
| SSIM, DSSIM, UQI | [Wang et al., 2004](https://ece.uwaterloo.ca/~z70wang/publications/ssim.html) and [Wang and Bovik, 2002](https://www.ece.uwaterloo.ca/~z70wang/publications/uqi.html) | SSIM averages valid local windows. UQI uses one global window per channel. |
| SAM, ERGAS | [Spectral angle](https://lightning.ai/docs/torchmetrics/1.6.2/image/spectral_angle_mapper) and [ERGAS](https://lightning.ai/docs/torchmetrics/stable/image/error_relative_global_dimensionless_synthesis) | SAM returns radians. ERGAS uses the ratio of pixel sizes. |

## Text Generation

[Guide](../../docs/source/pages/text_generation.rst) and [runnable examples](../../examples/text_generation/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| BLEU, BP, LR | [Papineni et al., 2002](https://aclanthology.org/P02-1040/) and [SacreBLEU](https://github.com/mjpost/sacrebleu) | Pool clipped counts with closest reference lengths. Use whitespace tokens, exponential smoothing and effective order by default. |
| ROUGE1, ROUGE2, ROUGEN, ROUGEL, CHRF | [Lin, 2004](https://aclanthology.org/W04-1013/), [Popović, 2015](https://aclanthology.org/W15-3049/) and [SacreBLEU chrF](https://github.com/mjpost/sacrebleu/blob/master/sacrebleu/metrics/chrf.py) | Use the best reference for each example. Pool counts for chrF. Return fractions throughout. |
| WER, CER, EM, D1, D2, DN | [JiWER](https://github.com/jitsi/jiwer) and [Li et al., 2016](https://aclanthology.org/N16-1014/) | Use edit counts for word and character errors, token identity for exact match and corpus-level distinct n-gram fractions. |

## Signal

[Guide](../../docs/source/pages/signal.rst) and [runnable examples](../../examples/signal/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| MAE, MSE, RMSE, ESR, PRD, PRDN | [Waveform errors in auraloss](https://github.com/csteinmetz1/auraloss) and [PRD and PRDN definitions](https://www.mdpi.com/1424-8220/18/11/4024) | Calculate each channel separately. PRDN centers the reference only in the denominator. |
| SNR, PSNR, SISDR, SISNR, SDSDR, SNRI, SISDRI | [Le Roux et al., 2019](https://arxiv.org/abs/1811.02508), [TorchMetrics SI-SNR](https://lightning.ai/docs/torchmetrics/1.7.1/audio/scale_invariant_signal_noise_ratio) and [PSNR](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.peak_signal_noise_ratio) | Use the projected target for SI-SDR and SD-SDR. SI-SNR also removes both means. Improvements subtract the baseline in dB. The default PSNR peak is the maximum absolute reference sample. |
| SSNR | [Time and frequency signal-to-noise ratio measures](https://ecs.utdallas.edu/loizou/cimplants/quality_assessment_chapter.pdf) | Average complete frame scores clipped to −10 through 35 dB by default. |
| NCC, PNCC, LAG | [SciPy correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate.html) and [lag convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlation_lags.html) | Normalize by full waveform norms. Correlate prediction against reference to make positive lag indicate a delayed prediction. |
| SC, LSD, LMD, MSC | [Spectral convergence and log magnitudes](https://github.com/csteinmetz1/auraloss/blob/main/auraloss/freq.py), [log spectral distance](https://search.r-project.org/CRAN/refmans/seewave/html/logspec.dist.html), [Welch, 1967](https://doi.org/10.1109/TAU.1967.1161901) and [SciPy coherence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html) | Compare one-sided spectra without padding or detrending. LSD averages frame RMS distances in dB. MSC averages over bins with power in both traces. |

## Reinforcement learning

[Guide](../../docs/source/pages/reinforcement.rst) and [runnable examples](../../examples/reinforcement/)

| Metrics | References | Convention used here |
| --- | --- | --- |
| ER, DR, RPS, EL, SR | [Returns in Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [Gymnasium episode statistics](https://gymnasium.farama.org/v0.29.0/_modules/gymnasium/wrappers/record_episode_statistics/) and [Stable Baselines3 logger](https://stable-baselines3.readthedocs.io/en/master/common/logger.html) | Restart discounting at each episode. RPS weights steps equally. SR uses explicit outcomes or an inclusive return threshold. |
| MEDR, RSTD, IQR, MAD, QR, CVAR | [Chan et al., 2020](https://arxiv.org/abs/1912.05663), [RL Reliability Metrics](https://github.com/google-research/rl-reliability-metrics) and [empirical expected shortfall](https://faculty.washington.edu/ezivot/econ589/acertasc.pdf) | Use undiscounted rollout totals. Lower-tail CVAR includes exactly the requested fraction, splitting the boundary observation if necessary. |
| MEAN, MEDIAN, IQM, POI, PROFILE, NS | [Agarwal et al., 2021](https://arxiv.org/abs/2108.13264), [rliable](https://github.com/google-research/rliable) and [D4RL normalization](https://github.com/Farama-Foundation/D4RL/blob/master/d4rl/offline_env.py) | Aggregate one column per task. IQM trims pooled scores. POI compares independent runs for each task. NS uses task-specific anchors on a unit scale without clipping. |
| TIS, WIS, PDIS, WPDIS, ESS | [Thomas and Brunskill, 2016](https://proceedings.mlr.press/v48/thomasa16.html), [SCOPE-RL](https://scope-rl.readthedocs.io/en/latest/documentation/evaluation_implementation.html) and [effective sample size](https://arxiv.org/abs/1602.03572) | Use probabilities of observed discrete actions. Self-normalize final or prefix weights as appropriate. For unequal lengths, retain terminal weights with zero subsequent reward. |
