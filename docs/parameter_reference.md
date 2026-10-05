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
| `dme_width` | 14 samples | Supported duration of each Gaussian-shaped pulse |
| `dme_spacing` | 49 samples | Separation between pulse starts in one pair |
| `dme_events` | random | Explicit number of pulse pairs; when unset, bounded-Poisson random traffic is used |
| `dme_if_frequency` | 250 kHz | Equivalent digital IF carrier used by the DME waveform |

The DME generator uses a Gaussian pulse envelope modulated at the configured digital IF and scales each event to the requested DME power with randomized timing, width, and power. The classical detector uses DWT detail-reconstruction energy and a robust median/MAD threshold. The learned detector uses Haar and `db4` DWT feature channels, temporal context, and a validation-selected probability threshold. The predicted mask is also emitted as a blanking command; detected samples are zeroed in the blanked IF preview.

Metrics are:

- `detection_probability`: contaminated samples detected
- `false_alarm_rate`: clean samples incorrectly detected
- `blanking_ratio`: fraction of all samples marked
- `event_detection_rate`: complete DME-pair events detected
- `false_event_count`: predicted event runs with no overlap with injected events
- `blanked_sample_count`: number of samples selected by the blanking command
- `residual_interference_power_ratio`: contaminated-sample interference power after blanking divided by the original contaminated-sample interference power

The compact learned-detector operating point selects the lowest probability threshold that remains at or below a 1.5% validation false-alarm budget. This spends available false-alarm headroom on better detection sensitivity. DME power is expressed in dB relative to clean-signal power, not in dBm.
