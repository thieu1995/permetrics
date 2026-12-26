
============
Installation
============

PerMetrics requires Python 3.8 or newer. Pip installs compatible versions of
NumPy (at least 1.24.4) and SciPy (at least 1.10.1). For new projects, choose
a Python version that still receives security updates.

Install from `PyPI <https://pypi.org/project/permetrics/>`_::

   $ python -m pip install --upgrade permetrics

To run the `annotated examples <https://github.com/thieu1995/permetrics/tree/v2.2.0/examples>`_
from a checkout, install the development dependencies as well::

   $ git clone --branch v2.2.0 https://github.com/thieu1995/permetrics.git
   $ cd permetrics
   $ python -m pip install -e ".[dev]"
   $ python examples/segmentation/01_binary_masks.py

Check the installed version::

   $ python
   >>> import permetrics
   >>> permetrics.__version__


Let's go through some examples.


========
Examples
========

Pass data to the evaluator once or supply it to individual metric methods.
The examples below cover each task family and its expected input format.


.. include:: examples/regression.rst
.. include:: examples/classification.rst
.. include:: examples/multilabel.rst
.. include:: examples/clustering.rst
.. include:: examples/ranking.rst
.. include:: examples/forecasting.rst
.. include:: examples/anomaly_detection.rst
.. include:: examples/dimensionality_reduction.rst
.. include:: examples/association_rule.rst
.. include:: examples/segmentation.rst
.. include:: examples/distribution.rst
.. include:: examples/feature_selection.rst
.. include:: examples/recommendation.rst
.. include:: examples/object_detection.rst
.. include:: examples/survival_analysis.rst
.. include:: examples/fairness.rst
.. include:: examples/calibration.rst
.. include:: examples/image_quality.rst
.. include:: examples/text_generation.rst
.. include:: examples/signal.rst
.. include:: examples/reinforcement.rst


.. toctree::
   :maxdepth: 3
