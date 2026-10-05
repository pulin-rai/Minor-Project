# Detection Architecture

```text
SimulationConfig
    -> generate_trial()
    -> dedicated DME pulse-pair generator
    -> received signal + truth_mask
    -> DWT feature bank
    -> temporal detection model
    -> Boolean DME mask
    -> blanking command + zeroed IF preview
    -> sample, event, and residual-power metrics
    -> CSV and Markdown report
```

The learned detector uses Haar and Daubechies-4 DWT detail reconstructions. The raw waveform is not supplied to the learned model. The dedicated DME generator produces Gaussian-shaped, IF-modulated pulse pairs with stochastic bounded-Poisson traffic, random non-overlapping arrivals, timing/width jitter, and event-power variation. It returns the exact `truth_mask` and `truth_events`; these labels are used only for training/evaluation.

The project currently stops at DME detection and blanking. A detected Boolean mask is the blanking command, and `apply_blanking()` creates a zeroed IF preview for a downstream receiver. Signal recovery, acquisition, code/carrier tracking, C/N₀ estimation, navigation messages, satellite geometry, and position estimation are future work.
