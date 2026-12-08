# Detection Parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `sample_rate` | 4.092 MHz | Simulated ADC sample rate |
| `chip_rate` | 1.023 MHz | Simplified spreading-code chip rate |
| `code_length` | 1023 | Spreading-code length |
| `samples` | 8192 | Samples per trial |
| `if_frequency` | 0 Hz | NavIC L5 reference centered at real-valued baseband |
| `navic_l5_rf_frequency` | 1176.45 MHz | NavIC L5 RF reference for the equivalent-baseband offset |
| `dme_rf_frequency` | 1176.0 MHz | Modeled DME reply-channel RF frequency |
| `snr_db` | varied | Desired-signal-to-noise ratio |
| `dme_snr_db` | varied | DME power relative to desired signal |
| `dme_width` | 14 samples | Nominal pulse duration measured between half-amplitude points (3.42 μs) |
| `dme_spacing` | 49 samples | X-channel spacing between half-amplitude leading edges (11.98 μs) |
| `dme_events` | random | Explicit pair count; otherwise random ground replies are generated |
| `dme_if_frequency` | 450 kHz | Absolute equivalent-baseband offset between the modeled DME and L5 RF centers |

The DME generator uses smooth flat-topped pulses with cosine-shaped edges, X-channel pair spacing, and a DME/N-compatible duration and spacing tolerance. Random ground reply traffic averages 2,000 pairs per second, remains within the 700–2,850 pairs-per-second range, and enforces the upper-rate interval between starts. Both pulses in each pair share the same amplitude; per-pair received power varies to create scenarios. The `dme_snr_db` value is a received interference-to-clean-signal ratio, not the DME transmitter output power. The classical detector uses DWT detail-reconstruction energy and a robust median/MAD threshold. The learned detector uses Haar and `db4` DWT feature channels, temporal context, and a validation-selected probability threshold. The predicted mask is also emitted as a blanking command; detected samples are zeroed in the blanked IF preview.

Metrics are:

- `detection_probability`: contaminated samples detected
- `false_alarm_rate`: clean samples incorrectly detected
- `blanking_ratio`: fraction of all samples marked
- `event_detection_rate`: complete DME-pair events detected
- `false_event_count`: predicted event runs with no overlap with injected events
- `blanked_sample_count`: number of samples selected by the blanking command
- `residual_interference_power_ratio`: contaminated-sample interference power after reconstruction divided by the original contaminated-sample interference power
- `gap_waveform_match`: cosine similarity between the in-place reconstructed waveform and `clean` inside the DME-contaminated gaps
- `post_corr_snr_db`: post-correlation NavIC PRN peak power divided by out-of-phase correlation noise variance (in dB)
- `snr_recovery_db`: improvement in `post_corr_snr_db` relative to the unmitigated received signal
- `effective_cn0_dbhz`: post-correlation effective carrier-to-noise density ratio $C/N_0$ in dB-Hz
- `acquisition_success`: whether the acquired PRN code phase is within $\pm 0.5$ chip of the true offset
- `peak_to_next_ratio`: PRN correlation peak amplitude divided by maximum out-of-phase sidelobe amplitude
- `prompt_amplitude_ratio`: prompt correlation amplitude at the true code phase relative to the ideal clean signal correlation peak

The compact learned-detector operating point selects the lowest probability threshold that remains at or below a 1.5% validation false-alarm budget. This spends available false-alarm headroom on better detection sensitivity. DME power is expressed in dB relative to clean-signal power, not in dBm.
