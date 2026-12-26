TauS - Tau Score
================

For the internal Tau index based on distances, use :doc:`TauI`.

The legacy external ``tau_score()`` compares ``y_true`` and ``y_pred``.
Of the :math:`N` unordered sample pairs, let :math:`A` count agreements
(both partitions group or both separate the pair), :math:`D` count
disagreements, and :math:`t` count pairs grouped together in both partitions.

.. math::

    \mathrm{TauS} = \frac{A - D}{\sqrt{N(N-t)}}

This formula can exceed 1, even for identical partitions. It is retained
for compatibility. If there are no pairs or every pair is grouped together
in both partitions, the method returns ``finite_value`` (default ``0.0``)
or raises ``ValueError`` when ``force_finite=False``.

.. code-block:: python

    from permetrics import ClusteringMetric

    cm = ClusteringMetric(y_true=[0, 0, 1, 1], y_pred=[1, 1, 0, 0])
    print(round(cm.TauS(), 4))  # 1.2247
