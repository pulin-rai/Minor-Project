# Detection Parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `sample_rate` | 4.092 MHz | Simulated ADC sample rate |
| `chip_rate` | 1.023 MHz | Simplified spreading-code chip rate |
| `code_length` | 1023 | Spreading-code length |
| `samples` | 8192 | Samples per trial |
| `if_frequency` | 250 kHz | Simplified digital IF |
| `snr_db` | varied | Desired-signal-to-noise ratio |
| `dme_snr_db` | varied | DME power relative to desired signal |
| `dme_width` | 14 samples | Width of each pulse |
| `dme_spacing` | 49 samples | Separation between pulses in one pair |
| `dme_events` | 3 | Number of injected pulse pairs |

The classical detector uses stationary-wavelet detail energy and a robust median/MAD threshold. The learned detector uses Haar and `db4` feature channels, temporal context, and a validation-selected probability threshold.

Metrics are:

- `detection_probability`: contaminated samples detected
- `false_alarm_rate`: clean samples incorrectly detected
- `blanking_ratio`: fraction of all samples marked
- `event_detection_rate`: complete DME-pair events detected
- `false_event_count`: predicted event runs with no overlap with injected events
