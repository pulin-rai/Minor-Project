# Wavelet DME Detector for NavIC-Like Signals

This project simulates short DME-like pulse-pair interference in a simplified, downconverted NavIC L5-style spread-spectrum IF signal and detects it with a discrete wavelet transform (DWT).

The current scope ends at DME detection and blanking-command generation. Acquisition, tracking, positioning, and receiver reconstruction are outside this version.

## Workflow

```text
Generate BPSK IF signal
    -> add AWGN
    -> inject DME pulse pairs
    -> calculate DWT features
    -> detect contaminated samples
    -> generate blanking command
    -> zero detected IF samples for downstream processing
    -> compare prediction with truth_mask
```

The simulator creates a random BPSK spreading code, expands it at the sample rate, and modulates it onto a simplified digital IF equivalent of the 1176.45 MHz NavIC L5 RF signal. A dedicated DME generator creates Gaussian-shaped, IF-modulated pulse pairs with configurable width, pair spacing, event count, power, phase, arrival locations, timing jitter, width jitter, and per-event power variation. In random-traffic mode, the number of pulse-pair events is sampled from a bounded Poisson model and events are placed with a refractory interval rather than at fixed sample positions. The default training distribution uses approximately 14-sample pulses and 49-sample spacing, corresponding to the 12 microsecond DME X-mode separation at the 4.092 MHz sample rate. The exact injected locations are retained as `truth_mask` and `truth_events` for supervised training and evaluation.

## Install

```powershell
python -m pip install -r requirements.txt
```

## Run classical detection benchmark

```powershell
python run_simulation.py
```

This compares the amplitude detector with stationary-wavelet `db2` and `db4` detectors. Results are written to:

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

The workbench is detection-only. It lets you regenerate a matched trial, change SNR and DME parameters, choose amplitude, `db2`, `db4`, or the learned wavelet detector, and inspect:

- Interactive received-signal and clean-reference waveform
- DME truth regions and detector mask overlays
- Time-frequency spectrogram
- Multiscale `db4` feature channels
- Detector evidence and mask timeline
- Same-trial comparison table and rate chart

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

The current compact checkpoint uses randomized DME traffic and a focused high-power DME range of 18–30 dB relative to clean-signal power (not dBm). Its probability threshold is calibrated to favor detection while holding validation false alarms below 1.5%. The model is fully convolutional, so the same checkpoint can process 2,048, 4,096, or 8,192 samples without changing its weights. The web/API operating range is constrained to the trained SNR interval of −15 to −5 dB and DME power interval of 18–30 dB. This focused range represents the high-power DME scenario in the problem statement and avoids claiming weak-interference performance. This is a simulation result, not a guarantee for real RF recordings.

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

Open `http://localhost:5173`. The guided page presents the detection summary first, then lets you inspect the signal, compare detector evidence with injected DME truth, and view the zeroed IF preview after blanking. The interference-power control is relative to clean-signal power. Acquisition, tracking, and recovery remain outside this stage.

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

The simulator is intentionally simplified. The project stops after detection and blanking-command generation; it does not implement acquisition, code/carrier tracking, C/N₀ estimation, navigation messages, satellite geometry, or positioning. Real performance requires recorded DME/NavIC-like data and testing on conditions excluded from training.
