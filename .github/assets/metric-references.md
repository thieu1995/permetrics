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
