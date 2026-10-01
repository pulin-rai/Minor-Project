# System Architecture

```mermaid
flowchart TD
    A[Simulated NavIC-like BPSK IF] --> B[Add AWGN]
    B --> C[Add DME pulse pairs]
    C --> D[Received samples x n]
    D --> E{Detector comparison}
    E --> F[Amplitude energy detector]
    E --> G[db2 stationary wavelet]
    E --> H[db4 stationary wavelet]
    F --> I[Candidate contamination mask]
    G --> I
    H --> I
    I --> J[Guard and localize event]
    J --> K[Binary selective blanking]
    K --> L[FFT correlation acquisition]
    L --> M[Detection and preservation metrics]
    M --> N[Plots and Markdown report]
```

## Current boundary

The current receiver stage proves acquisition robustness using a known local reference. It does not yet model satellite geometry, pseudoranges, navigation-message decoding, or a position solution. Those are the next-stage additions required before reporting real positioning error.
