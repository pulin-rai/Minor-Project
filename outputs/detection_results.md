# Detection and NavIC Recovery Results

Configuration: 24 trials per SNR point, seed 20260930.
Signal model: 4.092 MHz samples; 1176.0 MHz DME reply relative to NavIC L5 at 1176.45 MHz.
DME/N X pulses: 3.5 μs nominal half-amplitude duration, 12 μs pair spacing, 18 dB received DME-to-clean-signal power.

| Method | Pd | Pfa | Blanking | Event Pd | False events | Residual power | Gap Match | Post-corr SNR (dB) | Recovery (dB) | C/N0 (dB-Hz) | Acq rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| amplitude | 0.617 | 0.0019 | 0.016 | 0.716 | 1.31 | 0.194 | 0.474 | 26.71 | +0.77 | 50.69 | 1.000 |
| db2 | 0.897 | 0.1357 | 0.153 | 1.000 | 88.76 | 0.032 | 0.695 | 26.04 | +0.10 | 50.02 | 1.000 |
| db4 | 0.864 | 0.0611 | 0.080 | 0.955 | 39.65 | 0.052 | 0.663 | 26.46 | +0.52 | 50.44 | 1.000 |
| learned | 0.977 | 0.0036 | 0.026 | 1.000 | 0.69 | 0.007 | 0.871 | 26.73 | +0.79 | 50.71 | 1.000 |
