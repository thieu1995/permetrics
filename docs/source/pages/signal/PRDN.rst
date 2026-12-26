PRDN - Normalized percent root difference
=========================================

Percent root difference after removing the reference mean from the denominator.
Use ``normalized_percent_root_difference()`` or ``PRDN()``.

.. math::

    100\|e\|_2/\|x-\bar x\|_2

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.PRDN(), 5))  # 29.29274

See :doc:`../signal` for notation, input formats and edge cases.
