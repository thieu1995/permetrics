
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
The examples cover regression, single-label and multi-label classification, clustering, ranking, forecasting and anomaly detection.


.. include:: examples/regression.rst
.. include:: examples/classification.rst
.. include:: examples/multilabel.rst
.. include:: examples/clustering.rst
.. include:: examples/ranking.rst
.. include:: examples/forecasting.rst
.. include:: examples/anomaly_detection.rst


.. toctree::
   :maxdepth: 3
