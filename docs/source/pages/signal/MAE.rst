MAE - Mean absolute error
=========================

Mean absolute error in sample amplitude.
Use ``mean_absolute_error()`` or ``MAE()``.

.. math::

    \frac{1}{N}\sum_n |e_n|

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.MAE(), 5))  # 0.2375

See :doc:`../signal` for notation, input formats and edge cases.
