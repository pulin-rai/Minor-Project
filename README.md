# Wavelet DME Detector for NavIC-Like Signals

This project simulates short DME-like pulse-pair interference in a simplified, downconverted NavIC L5-style spread-spectrum IF signal, detects it with classical or learned discrete wavelet transform (DWT) detectors, removes DME spikes, acquires the satellite via 2D PRN × Doppler search, and reconstructs the missing NavIC chips **in-place** inside the blanked gaps.

Navigation message decoding, multi-satellite geometry, and positioning fixes remain outside this version.

## Workflow

```text
Generate BPSK IF signal
    -> add AWGN
    -> inject DME pulse pairs
    -> calculate DWT features
    -> detect contaminated samples
    -> generate blanking command
    -> correlate against Gold PRN codes (2D PRN × Doppler acquisition & C/N0)
    -> reconstruct NavIC waveform in-place inside blanked gaps
    -> compare prediction with truth_mask, clean waveform, and unmitigated correlation
```

The simulator creates a random BPSK spreading code at 4.092 MHz and represents NavIC L5 at baseband. Its DME source represents the 1176.0 MHz reply frequency relative to the 1176.45 MHz L5 center (a 450 kHz offset). X-channel pairs use 49 samples between half-amplitude leading edges, or 11.98 microseconds; allowed timing variation is filtered to the 12 ± 0.25 microsecond tolerance. Pulses use a smooth, flat-topped envelope with a 14-sample nominal half-amplitude duration (3.42 microseconds), and generated width variation stays within 3.0–4.0 microseconds. Random ground replies average 2,000 pulse pairs per second and stay within the 700–2,850 pairs-per-second range. The exact injected locations are retained as `truth_mask` and `truth_events` for supervised training and evaluation.

The DME power control is the **received interference-to-clean-signal power ratio** in dB. It is a simulation scenario setting, not transmitter output power and not dBm. Real received power depends on the DME transmitter, distance, antenna gains, and propagation; the simulator does not model those link-budget factors.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Run classical detection benchmark

```powershell
python run_simulation.py
```

This compares the amplitude detector, stationary-wavelet `db2` and `db4` detectors, and the learned wavelet detector (when trained) on both DME detection and post-blanking NavIC PRN recovery. Results are written to:

- `outputs/detection_metrics.csv`
- `outputs/detection_results.md`

Use fewer trials for a quick run:

```powershell
python run_simulation.py --trials 6
```

## Open the visualization workbench

```powershell
streamlit run app.py
```

The workbench lets you regenerate a matched trial, change SNR and DME parameters, choose amplitude, `db2`, `db4`, or the learned wavelet detector, and inspect:

- Interactive received-signal, blanked-IF, and clean-reference waveform
- NavIC PRN correlation peak recovery (`unmitigated` vs. `blanked` vs. `oracle`)
- DME truth regions and detector mask overlays
- Time-frequency spectrogram
- Multiscale `db4` feature channels
- Detector evidence and mask timeline
- Same-trial comparison table and detection/recovery charts

## Train the wavelet detector

The primary learned detector is a temporal model whose inputs are DWT-derived channels from Haar and `db4` transforms. It never receives the raw waveform directly. The model learns how DME energy develops across neighboring samples and predicts a contamination probability for every sample.

```powershell
python train_wavelet_sequence.py
```

The trained checkpoint is saved to `outputs/wavelet_sequence_detector.pt`. The default run uses randomized SNR, DME power, pulse width, pulse spacing, IF frequency, event count, arrival locations, and noise realizations. Validation selects the lowest probability threshold that stays within a 1.5% false-alarm budget, prioritizing detection sensitivity while retaining false-alarm headroom. This is a compact simulation demonstrator, not a production receiver certification; larger trial counts and longer training can be requested when a statistically stronger result is needed.

For a quick training check:

```powershell
python train_wavelet_sequence.py --train-trials 20 --validation-trials 4 --test-trials 4 --samples 512 --epochs 2 --batch-size 4
```

The current compact checkpoint uses randomized DME traffic and a focused received interference-to-signal power range of 18–30 dB. Its probability threshold is calibrated to favor detection while holding validation false alarms below 1.5%. In the 40-trial held-out simulation evaluation it reached 99.64% sample detection probability with a 0.60% false-alarm rate; see [the evaluation report](outputs/wavelet_sequence_evaluation.md) for conditions and limits. The model is fully convolutional, so the same checkpoint can process 2,048, 4,096, or 8,192 samples without changing its weights. The web/API operating range is constrained to the trained SNR interval of −15 to −5 dB and received DME-to-signal ratio of 18–30 dB. The simulator models pulse timing, duration, and one L5-adjacent DME channel; it does not model a transmitter link budget, multiple DME stations, or measured RF recordings. These are simulated results, not a guarantee for real receivers.

## Open the detection workbench

Start the detection API from the project root:

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
Set-Location web
npm install
npm run dev -- --port 5173
```

Open `http://localhost:5173`. The guided page presents both detection and NavIC PRN recovery summaries first, then lets you inspect the signal, compare detector evidence with injected DME truth, view the zeroed IF output, and inspect the recovered PRN correlation triangle. The interference-power control is relative to clean-signal power. Multi-satellite navigation messages and positioning remain outside this stage.

## Key calculations

Signal power:

$$
P_s=\operatorname{mean}(x_{clean}^2)
$$

AWGN power for a requested SNR:

$$
P_n=\frac{P_s}{10^{SNR_{dB}/10}}
$$

DME power:

$$
P_{DME}=P_s10^{DME_{dB}/10}
$$

Wavelet detail energy at sample $n$:

$$
E[n]=\max_j d_j[n]^2
$$

The feature extractor uses robust median/MAD scaling, log detail energy, smoothed multiscale energy, and pulse-pair support. Detection probability is the fraction of injected contaminated samples detected. False-alarm rate is the fraction of clean samples incorrectly marked. Blanking replaces detected samples with zero and reports the residual interference-power ratio on contaminated samples.

## Scope limitation

The simulator is intentionally simplified. The pipeline stops after DME blanking, single-channel PRN code acquisition, prompt despreading, and $C/N_0$ / post-correlation SNR recovery; it does not implement multi-satellite navigation messages, satellite geometry, or positioning. Real performance requires recorded DME/NavIC-like data and testing on conditions excluded from training.
