MCE - Maximum Calibration Error
===============================

``maximum_calibration_error()`` reports the largest gap between observed
accuracy and mean confidence in any occupied bin
:cite:`guo2017calibration,silvafilho2023calibration`.

.. math::

    \mathrm{MCE} = \max_{j:\,|B_j|>0} |a_j-c_j|.

Like :doc:`ECE`, this metric uses the most probable class and its
confidence, pooled across classes. Pass a binary probability vector or
a probability matrix in ``labels`` order. The default ``n_bins=15`` creates
15 equal-width intervals closed on the right. Empty bins are ignored.

A value of zero means every occupied bin has matching confidence and
accuracy. The maximum is 1. A bin with only a few samples can determine
the result, so inspect its size before drawing conclusions.

.. code-block:: python

    from permetrics import ClassificationMetric

    metric = ClassificationMetric([0, 1, 0], [0.25, 0.75, 1.0])
    print(metric.MCE(n_bins=4))  # 1.0
    print(metric.ECE(n_bins=4))  # 0.5
