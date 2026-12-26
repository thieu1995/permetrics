PRD - Percent root difference
=============================

Root squared difference as a percentage of the reference norm.
Use ``percent_root_difference()`` or ``PRD()``.

.. math::

    100\|e\|_2/\|x\|_2

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.PRD(), 5))  # 28.83141

See :doc:`../signal` for notation, input formats and edge cases.
