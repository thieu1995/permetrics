ESR - Error to signal ratio
===========================

Error energy relative to reference energy.
Use ``error_to_signal_ratio()`` or ``ESR()``.

.. math::

    \|e\|_2^2/\|x\|_2^2

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.ESR(), 5))  # 0.08313

See :doc:`../signal` for notation, input formats and edge cases.
