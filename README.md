# Minor: Wavelet-Based DME Detector for NavIC L5

This project is a reproducible simulation of selective DME interference mitigation for a simplified NavIC-like spread-spectrum IF signal.

## Scope of this first implementation

- Generate a deterministic BPSK spreading-code signal at a simplified IF.
- Add AWGN and standard-shaped DME pulse pairs.
- Compare amplitude blanking with db2 and db4 stationary-wavelet detection.
- Localize events, tighten the contamination window, and apply binary selective blanking.
- Evaluate acquisition, detection probability, false-alarm rate, blanking ratio, signal-preservation ratio, C/N0 proxy, lock loss, and position-error proxy.
- Save plots and a Markdown results report under `outputs/`.

This is a simulation model, not an implementation of the NavIC ICD or a hardware receiver. The signal and receiver are intentionally simplified so the core detector can be demonstrated and extended.

## Run

```powershell
python -m pip install -r requirements.txt
python run_simulation.py
```

## Interactive 3D workbench

Start the parameterized visualization dashboard:

```powershell
streamlit run app.py
```

The dashboard lets you change IF frequency, SNR, DME power, pulse width, pulse spacing, event count, wavelet family, decomposition level, threshold, guard interval, sample count, and random seed. Press **Run simulation** to update the same trial across the input and output views. The 3D surfaces show time-frequency magnitude before and after mitigation; the lower panels show the actual waveform, DME truth, detector score, and blanking mask used for the output.

## Three.js recovery lab

The full recovery workbench uses a Python API and a Three.js client:

```powershell
# Terminal 1, from the project root
python -m uvicorn api:app --host 127.0.0.1 --port 8000

# Terminal 2, from the project root
Set-Location web
npm install
npm run dev -- --port 5173
```

Open `http://localhost:5173`. The client supports Haar, Daubechies, Symlet, and Coiflet choices, plus hard blanking, soft weighting, wavelet shrinkage, and NavIC-aware reconstruction. Reconstruction fits the expected spreading-code/IF model using retained samples and estimates the removed NavIC contribution inside the detected interval. The dashboard reports blanking, recovery, soft-weighting, and shrinkage MSE so the recovery claim can be checked rather than assumed.

The default run uses a fixed seed and writes:

- `outputs/metrics.csv`
- `outputs/results_report.md`
- `outputs/overview.png`
- `outputs/detector_comparison.png`
- `outputs/acquisition_comparison.png`

For a faster smoke run:

```powershell
python run_simulation.py --trials 6
```

## Suggested presentation claim

The defensible claim is: *the wavelet detector can localize short, high-power DME-like events and reduce unnecessary blanking compared with a broad amplitude detector in this simplified simulation.* Results must be regenerated if parameters are changed.
