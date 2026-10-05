# Learned DME Detector Evaluation

## Signal configuration

- NavIC L5 reference: 1176.45 MHz, represented at zero-centered real-valued baseband.
- DME reply channel: 1176.0 MHz, represented as a 450 kHz equivalent-baseband offset.
- Sample rate: 4.092 MHz.
- Pulse duration: 14 samples nominal at half amplitude (3.421 μs). Training variation: 13–16 samples (3.177–3.910 μs).
- Pair spacing: 49 samples nominal (11.975 μs); emitted sample spacings are restricted to 49 or 50 (11.975 or 12.220 μs), both within 12 ± 0.25 μs.
- Ground reply-pair rate model: 700–2,850 pairs/s, with a 2,000 pairs/s mean.
- Received DME-to-clean-signal power ratio: 18–30 dB. This is a simulation ratio, not transmitter output power in dBm.

## Training and evaluation

The checkpoint was trained with 200 simulated trials, calibrated on 40 separate validation trials, and evaluated on 40 held-out trials. All trials contain 4,096 samples. The SNR range is −15 to −5 dB. The selected sample-probability threshold is 0.10 under a 1.5% validation false-alarm budget.

| Split | Sample detection probability | False-alarm rate |
|---|---:|---:|
| Validation | 99.84% | 0.52% |
| Held-out test | 99.64% | 0.60% |

These are results on generated data from this simulator. They do not establish performance on recorded DME or NavIC signals.

## Physical scope

The pulse timing, duration, selected L5-adjacent DME frequency, and ground-pair-rate bounds reflect DME/N characteristics. The simulator does not derive received power from station wattage, distance, antenna patterns, or propagation, and models one DME source rather than the full multi-station RF environment.
