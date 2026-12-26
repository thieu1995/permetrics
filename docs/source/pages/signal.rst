Signal Metrics
==============

Use ``SignalMetric`` to compare time-aligned waveforms, including sensor data and
reconstructed audio. Provide sampled values directly. No resampling, automatic
alignment or perceptual model is applied.

Channels and reference level
-----------------------------

Pass a real reference :math:`x` and estimate :math:`y`, each of length :math:`N`
or shape (samples, channels). Use ``axis=-1`` for panels with samples last.
Each channel is evaluated separately. A single channel returns a float. Use
``multi_output="uniform_average"`` or a vector of relative channel weights for
one combined score. The average of dB values differs from a ratio of pooled powers.

Let :math:`e=y-x`. ESR compares squared norms. PRD and PRDN are percentages.
PRDN removes the reference mean in the denominator only. PSNR uses
:math:`A=\max_n |x_n|` by default. Set ``peak`` to compare recordings on a common scale.

Gain, offsets and noise
-----------------------

SI-SDR projects the estimate onto the reference with
:math:`\alpha=\langle y,x\rangle/\|x\|_2^2` :cite:`leroux2019sdr`. Scaling
the estimate alone leaves this score unchanged. SI-SNR also removes both means.
SD-SDR uses the original reconstruction error to retain gain penalties.
Supply a noisy input :math:`b` as ``baseline`` for the two improvement scores.
Positive improvement indicates a higher dB score than the input.

Exact reconstruction gives positive infinite SNR. Nonzero error against a silent
reference gives negative infinite SNR. A relative error on a zero scale is zero
for an exact match and infinite otherwise. A zero reference makes the projection
undefined. SI-SDR and SI-SNR also return NaN for zero estimate energy on the
chosen scale. Undefined differences of equal infinities give NaN.

Timing
------

NCC uses the waveform energies without mean subtraction. For each integer lag
:math:`\ell`, compute :math:`R(\ell)=\sum_n y_{n+\ell}x_n/(\|x\|_2\|y\|_2)`
with zero extension and full-signal normalization. PNCC and LAG search absolute
correlation, so a polarity reversal still has a peak. The limit :math:`D` is
``max_lag`` in samples and defaults to all possible lags. Ties prefer the smallest
absolute lag and then the negative lag. A positive delay means the estimate
arrives later. The sample rate :math:`f_s` converts lags to seconds. If omitted,
LAG gives samples. A zero-energy channel gives zero correlation and undefined
delay. LAG also returns NaN when no correlation occurs in the searched interval.

Frames and spectra
------------------

``frame_length`` defaults to half the channel length rounded down, between 1 and
256 samples. ``hop_length`` defaults to half a frame rounded down, at least one.
Only complete frames are used. SSNR clips each unwindowed frame to ``lower`` and
``upper`` dB before averaging. A silent matched frame contributes the upper limit.

For spectral scores use the periodic SciPy ``window``, Hann by default. For
:math:`M` frames, let :math:`F,G` denote the unscaled one-sided FFTs with
:math:`K` bins. Their magnitudes are :math:`X,Y`. SC and LMD compare magnitude
matrices :cite:`steinmetz2020auraloss`. Both log distances use an absolute
magnitude ``floor`` of :math:`10^{-10}` by default. LSD uses
:math:`D(X)=20\log_{10}\max(X,\epsilon)`. MSC follows Welch averaging with
no detrending :cite:`welch1967power`. It requires two or more frames and averages
over bins :math:`B` with positive power in both signals. With no such bins it
returns NaN. Use the same sampling rate, window and framing for comparisons.

Worked example
--------------

The reference and reconstruction contain eight aligned samples.

.. code-block:: python

    from permetrics import SignalMetric

    reference = [1, 0, 2, 1, -1, 2, -1, -2]
    estimate = [0.8, 0.2, 2, 1, -0.5, 2, -1, -1]
    metric = SignalMetric(reference, estimate)
    print(round(metric.PRD(), 5))  # 28.83141
    print(round(metric.SNR(), 5))  # 10.80268
    print(round(metric.SISDR(), 5))  # 11.01886
    print(round(metric.SISNR(), 5))  # 13.56084

Metric reference
----------------

Use ``SignalMetric.get_support("all", verbose=False)`` for ranges and names.


Waveform errors
^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`MAE <signal/MAE>`
     - Mean absolute error
     - Lower is better
   * - :doc:`MSE <signal/MSE>`
     - Mean squared error
     - Lower is better
   * - :doc:`RMSE <signal/RMSE>`
     - Root mean squared error
     - Lower is better
   * - :doc:`ESR <signal/ESR>`
     - Error to signal ratio
     - Lower is better
   * - :doc:`PRD <signal/PRD>`
     - Percent root difference
     - Lower is better
   * - :doc:`PRDN <signal/PRDN>`
     - Normalized percent root difference
     - Lower is better

Power and distortion
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`SNR <signal/SNR>`
     - Signal-to-noise ratio
     - Higher is better
   * - :doc:`PSNR <signal/PSNR>`
     - Peak signal-to-noise ratio
     - Higher is better
   * - :doc:`SISDR <signal/SISDR>`
     - Scale-invariant signal-to-distortion ratio
     - Higher is better
   * - :doc:`SISNR <signal/SISNR>`
     - Scale-invariant signal-to-noise ratio
     - Higher is better
   * - :doc:`SDSDR <signal/SDSDR>`
     - Scale-dependent signal-to-distortion ratio
     - Higher is better
   * - :doc:`SNRI <signal/SNRI>`
     - SNR improvement
     - Higher is better
   * - :doc:`SISDRI <signal/SISDRI>`
     - SI-SDR improvement
     - Higher is better
   * - :doc:`SSNR <signal/SSNR>`
     - Segmental signal-to-noise ratio
     - Higher is better

Correlation and delay
^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`NCC <signal/NCC>`
     - Normalized cross-correlation
     - Higher is better
   * - :doc:`PNCC <signal/PNCC>`
     - Peak normalized cross-correlation
     - Higher is better
   * - :doc:`LAG <signal/LAG>`
     - Time delay
     - Closest to zero for alignment

Spectra
^^^^^^^

.. list-table::
   :header-rows: 1

   * - Metric
     - Name
     - Interpretation
   * - :doc:`SC <signal/SC>`
     - Spectral convergence
     - Lower is better
   * - :doc:`LSD <signal/LSD>`
     - Log-spectral distance
     - Lower is better
   * - :doc:`LMD <signal/LMD>`
     - Log magnitude distance
     - Lower is better
   * - :doc:`MSC <signal/MSC>`
     - Magnitude-squared coherence
     - Higher is better

.. toctree::
   :hidden:

   signal/MAE
   signal/MSE
   signal/RMSE
   signal/ESR
   signal/PRD
   signal/PRDN
   signal/SNR
   signal/PSNR
   signal/SISDR
   signal/SISNR
   signal/SDSDR
   signal/SNRI
   signal/SISDRI
   signal/SSNR
   signal/NCC
   signal/PNCC
   signal/LAG
   signal/SC
   signal/LSD
   signal/LMD
   signal/MSC
