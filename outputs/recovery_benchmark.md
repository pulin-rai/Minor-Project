# Recovery Benchmark

Matched simulation sweep: 12 trials per SNR/DME condition, 6480 evaluated cases.

The score is a ranking aid, not a universal metric: `full recovery MSE + 8*(1-acquisition success) + 2*false alarm rate`. Lower is better. Acquisition is deliberately weighted because the receiver's useful information is more important than waveform cosmetics.

| Rank | Detector | Method | Full MSE | Clean-region MSE | Pd | Pfa | Acquisition |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | haar | shrink | 4.720 | 2.829 | 0.552 | 0.029 | 0.630 |
| 2 | amplitude | shrink | 4.753 | 2.841 | 0.555 | 0.008 | 0.574 |
| 3 | coif2 | shrink | 4.795 | 2.878 | 0.374 | 0.027 | 0.583 |
| 4 | db4 | shrink | 4.753 | 2.841 | 0.379 | 0.027 | 0.574 |
| 5 | sym4 | shrink | 4.800 | 2.872 | 0.381 | 0.027 | 0.565 |
| 6 | sym6 | shrink | 4.813 | 2.856 | 0.359 | 0.027 | 0.565 |
| 7 | db6 | shrink | 4.805 | 2.859 | 0.311 | 0.028 | 0.556 |
| 8 | coif1 | shrink | 4.749 | 2.907 | 0.422 | 0.027 | 0.546 |
| 9 | sym2 | shrink | 4.717 | 2.883 | 0.426 | 0.028 | 0.537 |
| 10 | db2 | shrink | 4.717 | 2.883 | 0.426 | 0.028 | 0.537 |
| 11 | amplitude | soft | 7.139 | 7.034 | 0.555 | 0.008 | 0.667 |
| 12 | haar | soft | 12.934 | 11.645 | 0.552 | 0.029 | 0.731 |
| 13 | sym4 | soft | 13.052 | 11.797 | 0.381 | 0.027 | 0.722 |
| 14 | sym6 | soft | 13.105 | 11.867 | 0.359 | 0.027 | 0.722 |
| 15 | coif1 | soft | 14.094 | 12.900 | 0.422 | 0.027 | 0.731 |
| 16 | db2 | soft | 14.965 | 13.834 | 0.426 | 0.028 | 0.694 |
| 17 | sym2 | soft | 14.965 | 13.834 | 0.426 | 0.028 | 0.694 |
| 18 | db6 | soft | 15.054 | 13.796 | 0.311 | 0.028 | 0.685 |
| 19 | coif2 | soft | 14.912 | 13.685 | 0.374 | 0.027 | 0.667 |
| 20 | db4 | soft | 15.117 | 13.835 | 0.379 | 0.027 | 0.685 |
| 21 | haar | reconstruct | 19.574 | 19.094 | 0.552 | 0.029 | 0.713 |
| 22 | haar | blank | 19.594 | 19.109 | 0.552 | 0.029 | 0.694 |
| 23 | sym4 | reconstruct | 19.896 | 19.031 | 0.381 | 0.027 | 0.713 |
| 24 | coif1 | reconstruct | 19.847 | 19.072 | 0.422 | 0.027 | 0.704 |
| 25 | db2 | reconstruct | 19.908 | 19.131 | 0.426 | 0.028 | 0.694 |
| 26 | sym2 | reconstruct | 19.908 | 19.131 | 0.426 | 0.028 | 0.694 |
| 27 | sym4 | blank | 19.913 | 19.045 | 0.381 | 0.027 | 0.694 |
| 28 | coif2 | reconstruct | 19.993 | 19.085 | 0.374 | 0.027 | 0.704 |
| 29 | coif1 | blank | 19.865 | 19.086 | 0.422 | 0.027 | 0.685 |
| 30 | db2 | blank | 19.926 | 19.145 | 0.426 | 0.028 | 0.685 |
| 31 | sym2 | blank | 19.926 | 19.145 | 0.426 | 0.028 | 0.685 |
| 32 | sym6 | reconstruct | 20.006 | 19.061 | 0.359 | 0.027 | 0.694 |
| 33 | coif2 | blank | 20.010 | 19.098 | 0.374 | 0.027 | 0.694 |
| 34 | sym6 | blank | 20.022 | 19.075 | 0.359 | 0.027 | 0.694 |
| 35 | db4 | reconstruct | 20.035 | 19.133 | 0.379 | 0.027 | 0.694 |
| 36 | db4 | blank | 20.052 | 19.147 | 0.379 | 0.027 | 0.694 |
| 37 | amplitude | reconstruct | 20.207 | 19.784 | 0.555 | 0.008 | 0.694 |
| 38 | amplitude | blank | 20.216 | 19.788 | 0.555 | 0.008 | 0.685 |
| 39 | haar | interpolate | 20.261 | 19.585 | 0.552 | 0.029 | 0.694 |
| 40 | db6 | reconstruct | 20.311 | 19.232 | 0.311 | 0.028 | 0.694 |
| 41 | db6 | blank | 20.328 | 19.246 | 0.311 | 0.028 | 0.694 |
| 42 | db2 | interpolate | 20.360 | 19.463 | 0.426 | 0.028 | 0.685 |
| 43 | sym2 | interpolate | 20.360 | 19.463 | 0.426 | 0.028 | 0.685 |
| 44 | amplitude | interpolate | 20.442 | 19.855 | 0.555 | 0.008 | 0.685 |
| 45 | coif1 | interpolate | 20.299 | 19.374 | 0.422 | 0.027 | 0.667 |
| 46 | coif2 | interpolate | 20.572 | 19.485 | 0.374 | 0.027 | 0.694 |
| 47 | sym4 | interpolate | 20.454 | 19.391 | 0.381 | 0.027 | 0.667 |
| 48 | db4 | interpolate | 20.778 | 19.644 | 0.379 | 0.027 | 0.694 |
| 49 | sym6 | interpolate | 20.607 | 19.450 | 0.359 | 0.027 | 0.667 |
| 50 | db6 | interpolate | 20.956 | 19.677 | 0.311 | 0.028 | 0.685 |
| 51 | amplitude | none | 22.151 | 19.882 | 0.555 | 0.008 | 0.685 |
| 52 | coif2 | none | 22.151 | 19.882 | 0.374 | 0.027 | 0.685 |
| 53 | sym6 | none | 22.151 | 19.882 | 0.359 | 0.027 | 0.685 |
| 54 | db4 | none | 22.151 | 19.882 | 0.379 | 0.027 | 0.685 |
| 55 | coif1 | none | 22.151 | 19.882 | 0.422 | 0.027 | 0.685 |
| 56 | sym4 | none | 22.151 | 19.882 | 0.381 | 0.027 | 0.685 |
| 57 | db6 | none | 22.151 | 19.882 | 0.311 | 0.028 | 0.685 |
| 58 | db2 | none | 22.151 | 19.882 | 0.426 | 0.028 | 0.685 |
| 59 | sym2 | none | 22.151 | 19.882 | 0.426 | 0.028 | 0.685 |
| 60 | haar | none | 22.151 | 19.882 | 0.552 | 0.029 | 0.685 |

## Recommendation from this sweep

The lowest composite score is **haar + shrink**. Use this as the current default for the simulated conditions, not as a universal claim. The recommended project path remains to compare this result against a held-out parameter set before changing the default.

## Method meanings

- `none`: no mitigation baseline.
- `blank`: detected samples replaced by zero.
- `interpolate`: neighboring samples linearly fill the detected interval; included as a deliberately simple baseline.
- `reconstruct`: fit the known NavIC-like code/carrier model on retained samples and estimate the contaminated samples.
- `soft`: continuously attenuate samples according to detector score.
- `shrink`: wavelet-domain soft-thresholding without a binary mask.
