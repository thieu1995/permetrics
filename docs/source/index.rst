.. Permetrics documentation master file, created by
   sphinx-quickstart on Fri Mar 18 21:57:00 2022.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

PerMetrics documentation
=========================

.. image:: https://img.shields.io/github/v/release/thieu1995/permetrics
   :target: https://github.com/thieu1995/permetrics/releases

.. image:: https://badge.fury.io/py/permetrics.svg
   :target: https://pypi.python.org/pypi/permetrics

.. image:: https://img.shields.io/pypi/pyversions/permetrics.svg
   :target: https://www.python.org/

.. image:: https://img.shields.io/pypi/status/permetrics.svg
   :target: https://img.shields.io/pypi/status/permetrics.svg

.. image:: https://img.shields.io/pypi/dm/permetrics.svg
   :target: https://img.shields.io/pypi/dm/permetrics.svg

.. image:: https://github.com/thieu1995/permetrics/actions/workflows/publish-package.yml/badge.svg
   :target: https://github.com/thieu1995/permetrics/actions/workflows/publish-package.yml

.. image:: https://static.pepy.tech/badge/permetrics
   :target: https://pepy.tech/project/permetrics

.. image:: https://img.shields.io/github/release-date/thieu1995/permetrics.svg
   :target: https://img.shields.io/github/release-date/thieu1995/permetrics.svg

.. image:: https://readthedocs.org/projects/permetrics/badge/?version=latest
   :target: https://permetrics.readthedocs.io/en/latest/?badge=latest

.. image:: https://img.shields.io/badge/Chat-on%20Telegram-blue
   :target: https://t.me/+fRVCJGuGJg1mNDg1

.. image:: https://img.shields.io/github/contributors/thieu1995/permetrics.svg
   :target: https://img.shields.io/github/contributors/thieu1995/permetrics.svg

.. image:: https://img.shields.io/badge/PR-Welcome-%23FF8300.svg?
   :target: https://git-scm.com/book/en/v2/GitHub-Contributing-to-a-Project

.. image:: https://zenodo.org/badge/280617738.svg
   :target: https://zenodo.org/badge/latestdoi/280617738

.. image:: https://joss.theoj.org/papers/10.21105/joss.06143/status.svg
   :target: https://doi.org/10.21105/joss.06143

.. image:: https://img.shields.io/badge/License-GPLv3-blue.svg
   :target: https://www.gnu.org/licenses/gpl-3.0


PerMetrics evaluates predictions, rankings, clusters, forecasts, anomaly
scores, embeddings, association rules, segmentation masks, distributions,
selected features, recommendations, object detections, survival predictions,
group disparities, probability calibration, image quality, generated text,
signal reconstructions and reinforcement learning policies.

* **Free software:** GNU General Public License (GPL) V3 license
* **Documented metrics by task**: 485 (53 regression, 25 single-label classification, 27 multi-label classification,
  50 clustering, 20 ranking, 30 forecasting, 38 anomaly detection, 16 dimensionality reduction,
  21 association rules, 19 segmentation, 21 distribution, 21 feature selection,
  17 recommendation, 15 object detection, 10 survival analysis, 18 fairness,
  13 calibration, 14 image quality, 14 text generation, 21 signal and 22 reinforcement learning)
* **Documentation:** https://permetrics.readthedocs.io/en/latest/
* **Python versions:** 3.8 or later
* **Dependencies:** NumPy 1.24.4 or later and SciPy 1.10.1 or later


.. toctree::
   :maxdepth: 3
   :caption: Quick Start

   pages/quick_start.rst


.. toctree::
   :maxdepth: 2
   :caption: Models Document

   pages/regression.rst
   pages/classification.rst
   pages/multilabel.rst
   pages/clustering.rst
   pages/ranking.rst
   pages/forecasting.rst
   pages/anomaly_detection.rst
   pages/dimensionality_reduction.rst
   pages/association_rule.rst
   pages/segmentation.rst
   pages/distribution.rst
   pages/feature_selection.rst
   pages/recommendation.rst
   pages/object_detection.rst
   pages/survival_analysis.rst
   pages/fairness.rst
   pages/calibration.rst
   pages/image_quality.rst
   pages/text_generation.rst
   pages/signal.rst
   pages/reinforcement.rst


.. toctree::
   :maxdepth: 3
   :caption: Models API:

   pages/permetrics.rst
   pages/version.rst


.. toctree::
   :maxdepth: 3
   :caption: Support:

   pages/support.rst


.. bibliography:: mybibfile.bib
