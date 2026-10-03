# Detection Architecture

```text
SimulationConfig
    -> generate_trial()
    -> received signal + truth_mask
    -> stationary-wavelet feature bank
    -> temporal detection model
    -> Boolean DME mask
    -> sample and event metrics
    -> CSV and Markdown report
```

The learned detector uses Haar and Daubechies-4 stationary-wavelet features. The raw waveform is not supplied to the learned model. The simulator's `truth_mask` is used only as a training/evaluation label.

The project currently stops at DME detection. Signal recovery, acquisition, code/carrier tracking, navigation messages, satellite geometry, and position estimation are future work.
