# Basic Demonstration Presentation

## 1. Problem

NavIC L5 is weak while DME-like pulses are short and high power. A detector should suppress only contaminated samples rather than erase a broad interval.

## 2. Proposed method

Generate a simplified spread-spectrum IF, add noise and DME pulse pairs, compute amplitude and stationary-wavelet detail-energy masks, then apply binary selective blanking before acquisition.

## 3. Experimental comparison

Compare amplitude, db2, and db4 using the same deterministic trials and SNR points. Show `outputs/overview.png`, `outputs/detector_comparison.png`, and `outputs/acquisition_comparison.png`.

## 4. Metrics

Report detection probability, false-alarm rate, blanking ratio, signal-preservation ratio, C/N0 proxy, acquisition success, and lock-loss rate. Position error is marked as a future receiver-level metric because this basic model has no satellite geometry.

## 5. Result to present

The demonstrator confirms that localized masks can be generated and evaluated reproducibly. The current run also shows that wavelet settings and thresholds must be tuned experimentally; db2/db4 are not claimed to be optimal before that tuning.

## 6. Next work

Add delay diversity and multiple satellite channels, code/carrier tracking, pseudorange formation, a position solver, and calibrated NavIC/DME signal models or recordings.
