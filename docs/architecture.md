# Detection & NavIC Recovery Architecture

```text
SimulationConfig
    -> generate_trial()
    -> dedicated DME pulse-pair generator
    -> received signal + truth_mask + PRN code
    -> DWT feature bank
    -> temporal detection model / classical detector
    -> Boolean DME mask
    -> apply_blanking() -> temporary zeroed IF
    -> blind_acquire_navic() (2D PRN × Doppler FFT correlation)
    -> reconstruct_navic_in_place() (fill blanked gaps with recovered NavIC chips)
    -> sample, event, residual-power, gap-match, post-correlation SNR & C/N0 metrics
    -> CSV, Markdown, FastAPI, Streamlit, and Web UI
```

The learned detector uses Haar and Daubechies-4 DWT detail reconstructions plus matched pulse-pair features. The raw waveform is not supplied to the learned model. The DME generator represents a 1176.0 MHz reply channel relative to the NavIC L5 center at 1176.45 MHz in real-valued equivalent baseband. It produces flat-topped, cosine-edged pulse pairs with nominal 3.5 μs half-amplitude duration and 12 μs X-channel spacing; discretized jitter is kept inside the standard DME/N tolerances. Random ground-reply traffic averages 2,000 pairs per second and is capped at 2,850 pairs per second. The emitted `truth_mask` and `truth_events` are used only for training/evaluation. DME power is a received interference-to-signal scenario ratio, not transmitter output power.

After `apply_blanking()` zeroes detected DME samples, `dme_sim/receiver.py` correlates the blanked IF stream against the expanded PRN spreading replica (`Trial.code`) using coherent FFT circular correlation (`correlate_prn`), recovers the code phase, post-correlation SNR, effective $C/N_0$, and despread prompt symbols (`despread_prompt`). Multi-satellite navigation messages, satellite geometry, and position estimation remain future work.
