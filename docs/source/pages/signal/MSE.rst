MSE - Mean squared error
========================

Mean squared error in sample amplitude.
Use ``mean_squared_error()`` or ``MSE()``.

.. math::

    \|e\|_2^2/N

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.MSE(), 5))  # 0.16625

See :doc:`../signal` for notation, input formats and edge cases.
