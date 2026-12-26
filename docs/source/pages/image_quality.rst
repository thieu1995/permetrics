Image Quality Metrics
=====================

Use ``ImageQualityMetric`` to compare aligned reference and reconstructed images
without learned features. The evaluator preserves the original intensity scale
and computes differences in floating point to prevent integer wraparound.

Shapes and scale
----------------

Use one image pair of shape (height, width) or (height, width, channels).
For channel-first images pass ``channel_axis=0``. There is no batch dimension.
Each :math:`x_i` is one of :math:`N` reference intensities and :math:`y_i` is
the corresponding reconstruction. For PSNR and SSIM, ``data_range`` is the
intensity span :math:`L`, for example 255 for eight-bit data. The default uses
the unsigned reference dtype range or one for values in [0, 1]. Set it explicitly
for other scales. There is no automatic color conversion.

Local and global measures
--------------------------

SSIM uses local means, variances and covariance with :math:`C_1=(0.01L)^2`
and :math:`C_2=(0.03L)^2` :cite:`wang2004ssim`. By default it uses a uniform
7 by 7 window and sample covariance. To use the Gaussian convention, set
``gaussian_weights=True`` and ``use_sample_covariance=False``. The default
sigma is 1.5. The automatic size shrinks to the largest fitting odd size for
small images. An explicit ``win_size`` must be odd, at least three, and fit both
spatial axes. Borders without a full neighborhood are omitted. UQI uses one
global window per channel and treats a zero-over-zero factor as one.

PSNR and SNR return positive infinity on exact reconstruction. A zero-power
reference with nonzero error gives negative infinite SNR. Relative errors are
zero at exact agreement and infinite for nonzero error on a zero scale. NCC
returns one on identical inputs and zero for other constant-image comparisons.

SAM compares the channel vectors at each pixel. Two zero vectors contribute zero,
one zero vector contributes a right angle. ERGAS uses per-channel mean reference
intensity and ``ratio`` of low-resolution to high-resolution pixel size (default 4).

Worked example
--------------

Compare a reconstructed grayscale patch to the reference on a unit intensity scale.

.. code-block:: python

    from permetrics import ImageQualityMetric

    reference = [[0.2, 0.4, 0.6], [0.4, 0.6, 0.8], [0.6, 0.8, 1.0]]
    reconstructed = [[0.2, 0.4, 0.5], [0.3, 0.6, 0.8], [0.5, 0.8, 0.9]]
    metric = ImageQualityMetric(reference, reconstructed, data_range=1)
    print(round(metric.MSE(), 5))  # 0.00444
    print(round(metric.PSNR(), 5))  # 23.52183
    print(round(metric.SSIM(), 5))  # 0.97371
    print(round(metric.DSSIM(), 5))  # 0.01315

Metric reference
----------------

Use ``ImageQualityMetric.get_support("all", verbose=False)`` for ranges and names.

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MAE <image_quality/MAE>`
     - Mean absolute error
     - Lower is better
   * - :doc:`MSE <image_quality/MSE>`
     - Mean squared error
     - Lower is better
   * - :doc:`RMSE <image_quality/RMSE>`
     - Root mean squared error
     - Lower is better
   * - :doc:`MAXE <image_quality/MAXE>`
     - Maximum absolute error
     - Lower is better
   * - :doc:`NAE <image_quality/NAE>`
     - Normalized absolute error
     - Lower is better
   * - :doc:`NRMSE <image_quality/NRMSE>`
     - Normalized root mean squared error
     - Lower is better
   * - :doc:`PSNR <image_quality/PSNR>`
     - Peak signal-to-noise ratio
     - Higher is better
   * - :doc:`SNR <image_quality/SNR>`
     - Signal-to-noise ratio
     - Higher is better
   * - :doc:`NCC <image_quality/NCC>`
     - Normalized cross correlation
     - Higher is better
   * - :doc:`UQI <image_quality/UQI>`
     - Universal quality index
     - Higher is better
   * - :doc:`SSIM <image_quality/SSIM>`
     - Structural similarity index
     - Higher is better
   * - :doc:`DSSIM <image_quality/DSSIM>`
     - Structural dissimilarity
     - Lower is better
   * - :doc:`SAM <image_quality/SAM>`
     - Spectral angle mapper
     - Lower is better
   * - :doc:`ERGAS <image_quality/ERGAS>`
     - Relative global synthesis error
     - Lower is better

.. toctree::
   :hidden:

   image_quality/MAE
   image_quality/MSE
   image_quality/RMSE
   image_quality/MAXE
   image_quality/NAE
   image_quality/NRMSE
   image_quality/PSNR
   image_quality/SNR
   image_quality/NCC
   image_quality/UQI
   image_quality/SSIM
   image_quality/DSSIM
   image_quality/SAM
   image_quality/ERGAS
