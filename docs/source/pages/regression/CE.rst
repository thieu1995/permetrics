CE - Cross Entropy
==================

``RegressionMetric.CE()`` measures cross entropy in bits between two
probability distributions. Each column represents one distribution.
The method sums over rows without normalizing the inputs.

.. math::

    \mathrm{CE}(y, \hat y) = -\sum_i y_i \log_2(\hat y_i)

A term with zero target mass contributes zero, even when the predicted
mass is also zero. A zero prediction for a positive target produces
positive infinity. Negative inputs produce NaN for the affected column.
By default, the method replaces non-finite results with ``finite_value``
(default ``-1.0``). Set ``force_finite=False`` to keep the raw results.

Example Usage
-------------

.. code-block:: python

    from permetrics import RegressionMetric

    metric = RegressionMetric([0, 1, 0], [0, 0.5, 0.5])
    print(metric.CE())  # 1.0 bit

    metric = RegressionMetric([[0, 1], [1, 0]], [[0, 0.5], [1, 0.5]])
    print(metric.CE(multi_output="raw_values"))  # [0. 1.]
