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

The learned detector uses Haar and Daubechies-4 DWT detail reconstructions. The raw waveform is not supplied to the learned model. The DME generator represents a 1176.0 MHz reply channel relative to the NavIC L5 center at 1176.45 MHz in real-valued equivalent baseband. It produces flat-topped, cosine-edged pulse pairs with nominal 3.5 μs half-amplitude duration and 12 μs X-channel spacing; discretized jitter is kept inside the standard DME/N tolerances. Random ground-reply traffic averages 2,000 pairs per second and is capped at 2,850 pairs per second. The emitted `truth_mask` and `truth_events` are used only for training/evaluation. DME power is a received interference-to-signal scenario ratio, not transmitter output power.

The project currently stops at DME detection and blanking. A detected Boolean mask is the blanking command, and `apply_blanking()` creates a zeroed IF preview for a downstream receiver. Signal recovery, acquisition, code/carrier tracking, C/N₀ estimation, navigation messages, satellite geometry, and position estimation are future work.
