
============
Installation
============

* Install the `current PyPI release <https://pypi.org/project/permetrics/>`_::

   $ python -m pip install permetrics


* Install directly from source code::

   $ git clone https://github.com/thieu1995/permetrics.git
   $ cd permetrics
   $ python -m pip install .

* To try the 2.2.0 examples before the release, install the development branch::

   $ python -m pip install git+https://github.com/thieu1995/permetrics.git@dev/2.2.0


After installation, you can import Permetrics as any other Python module::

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
