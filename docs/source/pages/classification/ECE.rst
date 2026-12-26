ECE - Expected Calibration Error
================================

``expected_calibration_error()`` compares a classifier's confidence with
its observed accuracy :cite:`guo2017calibration,silvafilho2023calibration`.
Each sample contributes its highest predicted probability and an indicator
of whether that class was correct. Samples are pooled across predicted classes.

For an occupied confidence bin :math:`B_j`, let :math:`a_j` be its fraction
of correct predictions and :math:`c_j` its mean confidence.

.. math::

    \mathrm{ECE} = \sum_j \frac{|B_j|}{n}\,|a_j-c_j|.

Use ``n_bins`` equal-width intervals (default 15), each closed on the right.
Supply a vector of binary probabilities for the second class or a matrix
of probabilities in [0, 1] whose rows sum to 1. Columns follow ``labels``
or sorted label order. Ties use the first maximum. Both ECE and :doc:`MCE`
are in [0, 1]. Smaller values indicate closer agreement within the chosen
bins. Compare models with the same binning scheme.

.. code-block:: python

    from permetrics import ClassificationMetric

    metric = ClassificationMetric([0, 1, 0], [0.25, 0.75, 1.0])
    print(metric.ECE(n_bins=4))  # 0.5

The two predictions at 75% confidence were correct. The prediction at
100% confidence was wrong. Their gaps contribute
:math:`(2/3)\,0.25+(1/3)\,1=0.5`.
