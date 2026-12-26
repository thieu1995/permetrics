GAS - Gamma Score
=================

For the internal Baker-Hubert Gamma index based on distances, use :doc:`GAI`.

The external ``gamma_score()`` compares ``y_true`` and ``y_pred`` using a
rescaled :doc:`RaS`. For each pair of samples, the two partitions agree if
both group the samples together or both separate them.

.. math::

    \mathrm{GAS} = 2\,\mathrm{RaS} - 1

The score ranges from -1 to 1. Identical partitions score 1. With fewer
than two samples, the method returns ``finite_value`` (default ``0.0``) or
raises ``ValueError`` when ``force_finite=False``.

.. code-block:: python

    from permetrics import ClusteringMetric

    cm = ClusteringMetric(y_true=[0, 0, 1, 1], y_pred=[1, 1, 0, 0])
    print(cm.GAS())  # 1.0
