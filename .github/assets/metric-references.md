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
