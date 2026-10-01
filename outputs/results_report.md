# Simulation Results

Run configuration: `24` trials per SNR point, seed `20260930`.

This report evaluates a simplified NavIC-like BPSK IF signal with additive DME pulse pairs and AWGN. It is intended for a basic demonstrator, not as a calibrated NavIC receiver result.

| Method | Pd | Pfa | Blanking ratio | SPR | C/N0 proxy (dB) | Acquisition | Lock loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| amplitude | 0.791 | 0.0105 | 0.019 | 0.981 | -9.95 | 1.000 | 0.000 |
| db2 | 0.546 | 0.0242 | 0.030 | 0.970 | -9.84 | 1.000 | 0.000 |
| db4 | 0.442 | 0.0242 | 0.028 | 0.972 | -9.86 | 1.000 | 0.000 |

## Interpretation

The wavelet methods use stationary-wavelet detail energy and a robust median/MAD threshold. Binary blanking is applied only to detected local regions with a small guard interval. The signal-preservation ratio is defined here as the fraction of output samples that remain nonzero; it is a project metric, not a universal GNSS standard.

Position error is not estimated in this first demonstrator because no satellite geometry or navigation solution is modeled. The next receiver-level extension should add multiple satellite channels, code/carrier tracking, and a pseudorange-based position solution.
