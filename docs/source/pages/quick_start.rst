
============
Installation
============

* Install the `current PyPI release <https://pypi.python.org/pypi/permetrics />`_::

   $ pip install permetrics


* Install directly from source code::

   $ git clone https://github.com/thieu1995/permetrics.git
   $ cd permetrics
   $ python setup.py install

* In case, you want to install the development version from Github::

   $ pip install git+https://github.com/thieu1995/permetrics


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


.. toctree::
   :maxdepth: 3
