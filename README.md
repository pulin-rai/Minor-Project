# Wavelet DME Detector for NavIC-Like Signals

This project simulates short DME-like pulse-pair interference in a simplified NavIC-style spread-spectrum IF signal and detects it with stationary-wavelet analysis.

The current scope is detection only. Recovery, blanking, acquisition, positioning, web dashboards, and receiver reconstruction are intentionally outside this version.

## Workflow

```text
Generate BPSK IF signal
    -> add AWGN
    -> inject DME pulse pairs
    -> calculate wavelet features
    -> detect contaminated samples
    -> compare prediction with truth_mask
```

The simulator creates a random BPSK spreading code, expands it at the sample rate, and modulates it onto a simplified IF carrier. DME is represented by two rectangular pulses separated by a configurable number of samples. The exact injected locations are retained as `truth_mask` and `truth_events` for supervised training and evaluation.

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

The primary learned detector is a temporal model whose inputs are wavelet-derived channels from Haar and `db4` transforms. It never receives the raw waveform directly. The model learns how DME energy develops across neighboring samples and predicts a contamination probability for every sample.

```powershell
python train_wavelet_sequence.py
```

The trained checkpoint is saved to `outputs/wavelet_sequence_detector.pt`. The default run uses randomized SNR, DME power, pulse width, pulse spacing, IF frequency, event count, and noise realizations. Validation selects the highest-detection threshold under a 2% false-alarm budget.

For a quick training check:

```powershell
python train_wavelet_sequence.py --train-trials 20 --validation-trials 4 --test-trials 4 --samples 512 --epochs 2 --batch-size 4
```

The current cleaned checkpoint achieves approximately 94.0% held-out sample detection with 1.81% false alarms. This is a simulation result, not a guarantee for real RF recordings.

## Open the 3D detection page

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

Open `http://localhost:5173`. The 3D page visualizes the received waveform, clean reference, wavelet evidence, injected DME truth, and predicted mask. It contains detection controls and comparison metrics only; recovery is intentionally not included.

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

The feature extractor uses robust median/MAD scaling, log detail energy, smoothed multiscale energy, and pulse-pair support. Detection probability is the fraction of injected contaminated samples detected. False-alarm rate is the fraction of clean samples incorrectly marked.

## Important limitation

The simulator is intentionally simplified. Real performance requires recorded DME/NavIC-like data and testing on conditions excluded from training. No claim of real receiver or positioning performance should be made from this repository alone.
