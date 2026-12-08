# Wavelet DME Interference Mitigation & NavIC PRN Signal Recovery — Complete Project Guide

> **One-line summary:** This project simulates **NavIC L5-like spread-spectrum signals** buried under noise and high-power **DME/N aviation pulse-pair interference**, detects the contaminated samples using a **Haar + `db4` Discrete Wavelet Transform (DWT) 1D CNN**, acquires the **NavIC satellite PRN ID, code delay, Doppler offset, $C/N_0$, and navigation data bit** via **2D PRN × Doppler correlation**, and **reconstructs the missing NavIC chips in-place inside the blanked DME gaps** instead of leaving zeros.

---

## Table of Contents
1. [The Real-World Problem & System Overview](#1-the-real-world-problem--system-overview)
2. [End-to-End Pipeline & Architecture](#2-end-to-end-pipeline--architecture)
3. [Signal & DME Interference Modeling](#3-signal--dme-interference-modeling)
4. [Wavelet Feature Bank & Learned CNN Detector](#4-wavelet-feature-bank--learned-cnn-detector)
5. [Temporary Blanking & In-Place NavIC Gap Reconstruction](#5-temporary-blanking--in-place-navic-gap-reconstruction)
6. [How PRN Works & What the 4 PRNs Are](#6-how-prn-works--what-the-4-prns-are)
7. [What Every Graph & UI View Shows (With Visuals)](#7-what-every-graph--ui-view-shows-with-visuals)
8. [Metrics, Benchmarks & 200-Signal Evaluation](#8-metrics-benchmarks--200-signal-evaluation)
9. [Viva / Review Q&A — Everything That Could Be Asked](#9-viva--review-qa--everything-that-could-be-asked)
10. [How to Run & Verify Everything](#10-how-to-run--verify-everything)

---

## 1. The Real-World Problem & System Overview

Both **NavIC L5** (India's regional satellite navigation system) and **GPS L5** operate at **$1176.45\text{ MHz}$**, which lies directly inside the **Aeronautical Radionavigation Services (ARNS)** band ($960\text{–}1215\text{ MHz}$). Ground and airborne **Distance Measuring Equipment (DME)** beacons transmit high-power pulse pairs in the same band—including the **$1176.0\text{ MHz}$** reply channel, only **$450\text{ kHz}$** away from the NavIC L5 center frequency.

Because NavIC signals arrive from ~36,000 km away in space, they reach the receiver **below the thermal noise floor** ($-15\text{ dB}$ to $-5\text{ dB}$ in this simulator; even lower in real RF). In contrast, nearby DME pulses can arrive **18 to 30 dB stronger** than the NavIC signal ($63\times$ to $1000\times$ more power). Without mitigation, DME bursts raise the receiver's noise floor, distort correlator peaks, degrade $C/N_0$, and cause code/carrier lock failure.

### Project Scope
- **Included:** Baseband IF simulation (`4.092 MHz`), DME/N X-channel pulse-pair injection, classical detectors (`amplitude`, `db2`, `db4`), learned wavelet CNN (`WaveletSequenceDetector`), sample blanking (`apply_blanking`), 2D PRN × Doppler NavIC acquisition, $C/N_0$ estimation, prompt bit despreading, Monte Carlo benchmarking, FastAPI + Vite Web UI, and Streamlit workbench.
- **Outside current scope (future work):** Multi-satellite position fix, navigation message frame decoding, full `10.23 MHz` L5 bandwidth, and hardware recordings from live RF front-ends.

---

## 2. End-to-End Pipeline & Architecture

```mermaid
flowchart LR
    A["1. Simulate Trial\nGold PRN (1-4) + Delay + Doppler + Bit\n+ AWGN (-15..-5 dB) + DME (18..30 dB)"] --> B["2. Extract Features\nHaar + db4 DWT (level 3)\n+ I/Q Matched Filter (14 ch)"]
    B --> C["3. Detect Interference\n5-Layer Dilated 1D CNN\n(or Amplitude / db2 / db4)"]
    C --> D["4. Acquire NavIC\n2D PRN x Doppler FFT Correlation\n-> PRN ID, Delay, Doppler, C/N0, Bit"]
    D --> E["5. Reconstruct In-Place\nreconstruct_navic_in_place()\n-> Fill DME gaps with NavIC chips"]
```

### Repository Module Map

| File | Purpose |
|---|---|
| [`dme_sim/core.py`](../dme_sim/core.py) | `SimulationConfig`, `gold_code()`, `generate_trial()`, `amplitude_detector()`, `wavelet_detector()`, `apply_blanking()` |
| [`dme_sim/dme.py`](../dme_sim/dme.py) | `DMEConfig`, `dme_pulse_envelope()` (raised-cosine flat-top), `generate_dme_interference()` |
| [`dme_sim/wavelet_model.py`](../dme_sim/wavelet_model.py) | `make_wavelet_features()`, `make_wavelet_feature_bank()` (14 channels), `expand_mask()`, `event_metrics()` |
| [`dme_sim/wavelet_sequence.py`](../dme_sim/wavelet_sequence.py) | `WaveletSequenceDetector` (fully convolutional 5-layer 1D dilated CNN, `69,793` parameters) |
| [`dme_sim/receiver.py`](../dme_sim/receiver.py) | `correlate_prn()`, `blind_acquire_navic()`, `reconstruct_navic_in_place()`, `gap_waveform_similarity()`, `despread_prompt()` |
| [`dme_sim/simulation.py`](../dme_sim/simulation.py) | Monte Carlo `evaluate_detector()` and `run_experiment()` producing CSV/Markdown reports |
| [`train_wavelet_sequence.py`](../train_wavelet_sequence.py) | Synthetic training pipeline, BCE + Dice loss, validation threshold calibration |
| [`run_simulation.py`](../run_simulation.py) | CLI entry point for running the 4-method benchmark |
| [`api.py`](../api.py) | FastAPI `/health` and `/simulate` server powering the Web UI |
| [`app.py`](../app.py) | Interactive Streamlit + Plotly visualization workbench |
| [`web/`](../web/index.html) | Guided Vite frontend (`index.html`, `src/main.js`, `src/style.css`) |
| [`tests/`](../tests/test_core.py) | 14 unit tests across `test_core.py`, `test_receiver.py`, and `test_wavelet_model.py` |

---

## 3. Signal & DME Interference Modeling

### A. NavIC-Like Baseband Signal (`dme_sim/core.py`)
- **Sampling rate ($f_s$):** `4.092 MHz` ($244.4\text{ ns}$ per sample).
- **Chip rate ($f_c$):** `1.023 MHz` $\rightarrow$ **`4` samples per chip**.
- **Code length:** `1023` chips $\rightarrow$ **`4092` samples = `1.000 ms`** per full PRN code period.
- **Carrier & Doppler:** Centered at real-valued equivalent baseband (`if_frequency = 0 Hz`), modulated by:
  $$x_{\text{clean}}[n] = b \cdot c[(n - \tau_0) \bmod 4092] \cdot \cos\!\left(2\pi (f_{\text{IF}} + f_d)\frac{n}{f_s}\right)$$
  where $b \in \{-1, +1\}$ is the navigation data bit, $\tau_0 \in [0, 4091]$ is the random code arrival delay in samples, and $f_d \in [0, 4000]\text{ Hz}$ is the Doppler frequency offset.
- **AWGN Scaling:** Signal power $P_s = \operatorname{mean}(x_{\text{clean}}^2)$, noise power $P_n = P_s / 10^{\text{SNR}_{\text{dB}}/10}$ with $\text{SNR}_{\text{dB}} \in [-15, -5]\text{ dB}$.

### B. DME/N X-Channel Pulse-Pair Interference (`dme_sim/dme.py`)
- **DME IF Offset:** `1176.0 MHz` DME reply relative to `1176.45 MHz` NavIC L5 $\rightarrow$ **`450 kHz`** carrier offset (`dme_if_frequency`).
- **Pulse Shape (`dme_pulse_envelope`):** Smooth flat-topped envelope with raised-cosine edges ($0.9 \times W$ edge transition, $0.1 \times W$ flat top).
  - Nominal width $W = 14$ samples (**$3.421\ \mu\text{s}$** half-amplitude duration, `27` samples total support).
  - Generated width jitter (`±1` sample) stays strictly within **$3.0\text{–}4.0\ \mu\text{s}$** DME/N limits (`13–16` samples).
- **X-Channel Pair Spacing:** Nominal `49` samples (**$11.975\ \mu\text{s}$**) between half-amplitude leading edges; jittered values (`49` or `50` samples = `11.975` or `12.220 μs`) stay within **$12 \pm 0.25\ \mu\text{s}$**.
- **Ground-Reply Traffic Rate:** Poisson random arrival averaging **`2,000` pairs/s**, bounded within **`700–2,850` pairs/s** with minimum inter-event separation enforced.
- **Interference Power:** $P_{\text{DME}} = P_s \cdot 10^{\text{DME}_{\text{dB}}/10}$ with $\text{DME}_{\text{dB}} \in [18, 30]\text{ dB}$ and per-pair $\pm 2\text{ dB}$ jitter. *(Note: this represents received interference-to-clean-signal power ratio, not transmitter output wattage in dBm.)*

---

## 4. Wavelet Feature Bank & Learned CNN Detector

### Why Wavelets?
Background noise and BPSK chips spread across all frequencies steadily in time, whereas DME pulses are **short, localized transients** concentrated around `450 kHz`. The Discrete Wavelet Transform (DWT) decomposes the signal in **both time and scale (frequency)** simultaneously, isolating sharp DME bursts cleanly from Gaussian noise.

### A. Classical Detectors (`dme_sim/core.py`)
Both classical baselines use a **robust Median / MAD threshold**:
$$T = \operatorname{median}(v) + k \cdot 1.4826 \cdot \operatorname{median}(|v - \operatorname{median}(v)|)$$
followed by expanding flagged runs by a `guard` margin (`5` samples):
1. **`amplitude_detector`:** Thresholds $|x[n]|$ with $k = 5.0$. Simple, low false alarm, but misses weak pulses buried in `-15 dB` noise.
2. **`wavelet_detector` (`db2`, `db4`):** Computes 3-level DWT detail reconstructions $d_1[n], d_2[n], d_3[n]$, takes peak detail energy $E[n] = \max_j d_j[n]^2$, and thresholds at $k = 7.0$. High detection, but tends to trigger many false-alarm spikes (`6%–14%` $P_{fa}$) on noisy clean samples.

### B. Learned Wavelet Detector (`wavelet_model.py` & `wavelet_sequence.py`)
The neural network **never sees raw waveform samples directly**. Instead, `make_wavelet_feature_bank()` computes **14 normalized time-series channels**:
- **6 channels from `haar` DWT (`level=3`)** + **6 channels from `db4` DWT (`level=3`)**:
  1. Robust-scaled envelope $|x - \operatorname{median}(x)|$
  2–4. Robust-scaled log detail energies $\log(1 + d_j^2)$ for levels $j = 1, 2, 3$
  5. 7-sample smoothed maximum energy across levels
  6. **Pulse-pair support**: $\max_{\delta \in [46, 52]} \min(M[n], M[n-\delta])$ — explicitly rewards energy repeating ~`49` samples apart (the `12 μs` X-channel signature!)
- **2 I/Q Matched-Filter Channels:** Complex correlation magnitude against `dme_pulse_envelope` modulated at `450 kHz`, plus its `49`-sample pair support.

#### Model Architecture & Calibration
- **Network (`WaveletSequenceDetector`):** 5-layer 1D dilated CNN (`Conv1d` with ReLU):
  `14 → 32 (k=9) → 64 (k=9, dilation=2) → 64 (k=9, dilation=4) → 32 (k=5) → 1 (k=1)`
  Total parameters: **`69,793`**. Because it is purely convolutional, the exact same checkpoint runs on `2,048`, `4,096`, `8,192`, or any sequence length.
- **Training (`train_wavelet_sequence.py`):** 200 training trials, 40 validation trials, 40 test trials (`4,096` samples, `SNR ∈ [-15, -5] dB`, `DME ∈ [18, 30] dB`), 4 epochs, Adam (`lr=1e-3`), loss = `BCEWithLogitsLoss(pos_weight=8.0) + 0.5 * dice_loss`.
- **Threshold Calibration:** Sweeps `0.10–0.90` on validation trials and picks the **lowest** probability threshold that keeps validation false-alarm rate $\le 1.5\%$ (`threshold = 0.10`, `guard = 1`).
- **Not Overtrained:** Training loss (`0.0592`) and fresh 200-trial unseen loss (`0.0537`) match closely (`99.63%` vs. `99.80%` $P_d$ and `0.526%` vs. `0.504%` $P_{fa}$).

---

## 5. Temporary Blanking & In-Place NavIC Gap Reconstruction

Instead of leaving zeros (`0.0`) inside the DME-contaminated slots, `reconstruct_navic_in_place()` restores the actual NavIC BPSK waveform inside `mask == True`:

1. **Temporary Blanking:** Sets `blanked[mask] = 0` so `+18 to +30 dB` DME spikes do not blind PRN acquisition.
2. **Parameter & Amplitude Estimation:** Runs `blind_acquire_navic()` on the unblanked ~97% of samples to recover `(PRN_id, code_offset, doppler_hz, data_bit)` and unbiased NavIC amplitude $\hat{A}$ (scaling the prompt sum by $N_{\text{usable}} / N_{\text{unblanked}}$).
3. **In-Place Gap Synthesis:** Reconstructs the missing NavIC chips **only inside `mask == True`**, leaving `received[~mask]` intact:
   $$\hat{x}[n] = \hat{A} \cdot \hat{b} \cdot c_{\widehat{\text{PRN}}}[(n - \hat{\tau}) \bmod 4092] \cdot \cos\!\left(2\pi (f_{\text{IF}} + \hat{f}_d)\frac{n}{f_s}\right) \quad \text{for } n \in \text{mask}$$

This eliminates the $-10\log_{10}(1 - D)$ blanking energy hole and achieves **`87.1%`–`98.8%` waveform cosine similarity** (`gap_waveform_similarity`) against the true clean NavIC signal inside the DME gaps without ever touching `clean`.

---

## 6. How PRN Works & What the 4 PRNs Are

### A. Intuition: How PRN Recovers a Buried Signal From Blanked Samples
In the raw (or blanked) signal, the `±1` NavIC chips are buried under noise 3× to 6× taller than the signal. You cannot look at individual samples and read the NavIC bits.

Instead, every NavIC/GPS satellite transmits a **unique, public 1,023-chip `+1 / -1` pattern** called a **PRN (Pseudo-Random Noise) Gold code**, stretched to `4,092` samples (`4` samples/chip). The receiver stores these public satellite codes and slides each code across the blanked signal, multiplying sample-by-sample and summing:

1. **Where the code matches the satellite (`NavIC × PRN`):**
   - `(+1) × (+1) = +1` and `(-1) × (-1) = +1`
   - All ~`3,950` unblanked samples flip to the **same sign** (`+1` if bit = `+1`, or `-1` if bit = `-1`) and stack up into a tall peak ($\propto N$).
2. **Noise (`AWGN × PRN`):**
   - Multiplying random noise by `+1 / -1` keeps it random (half positive, half negative), so it largely cancels out ($\propto \sqrt{N}$).
3. **Blanked zeros (`0 × PRN`):**
   - `0 × (±1) = 0`. Zeroed DME spikes contribute nothing, while the remaining ~97% of samples still stack up cleanly.

Across `4,092` samples (`1 ms`), this coherent correlation produces **`+36.1 dB` of processing gain**, lifting a `-15 dB` buried signal up to **`+20 dB` to `+28 dB` post-correlation SNR**.

### B. What Are the 4 PRNs Used Here? (`gold_code()` in `dme_sim/core.py`)
In real GPS and NavIC L5, satellites are separated via **CDMA** using **Gold codes**—pairs of 10-stage Linear Feedback Shift Registers (`G1` and `G2`) whose modulo-2 XOR sequences have:
- **Strong auto-correlation** at zero lag (`+1023`), and
- **Near-zero cross-correlation** with every other satellite's PRN code (max sidelobes `≤ 65/1023`), so PRN 1 does not trigger PRN 2, 3, or 4.

The simulator implements standard 10-bit Gold polynomials:
- **G1 polynomial:** $1 + x^3 + x^{10}$
- **G2 polynomial:** $1 + x^2 + x^3 + x^6 + x^8 + x^9 + x^{10}$

And searches the first **4 Gold PRN satellites**:

| Satellite ID | G2 Phase Tap Pair | Code Length | Expanded Samples (1 ms) | Role in Simulator |
|---|---|---:|---:|---|
| **PRN 1** | `(2, 6)` | 1,023 chips | 4,092 samples | Candidate Satellite 1 |
| **PRN 2** | `(3, 7)` | 1,023 chips | 4,092 samples | Candidate Satellite 2 |
| **PRN 3** | `(4, 8)` | 1,023 chips | 4,092 samples | Candidate Satellite 3 |
| **PRN 4** | `(5, 9)` | 1,023 chips | 4,092 samples | Candidate Satellite 4 |

*(Up to 32 standard tap pairs are defined in `_GOLD_TAPS` in `dme_sim/core.py`, and the 4-satellite search in `api.py`/`app.py` can be expanded to any subset of `1..32`.)*

### C. 2D Acquisition (`blind_acquire_navic` in `dme_sim/receiver.py`)
Because the receiver does not know which satellite was sent, when it arrived, or its Doppler shift, `blind_acquire_navic()` performs a **2D search** without using `clean`:
1. **Complex I/Q Carrier Wipe-Off:** Multiplies the blanked signal by $e^{-j 2\pi (f_{\text{IF}} + f_d) t}$ across Doppler bins (`0–5000 Hz` in `250 Hz` steps at DC baseband, or `±5000 Hz` for non-zero IF).
2. **FFT Circular Correlation:** Correlates against each candidate PRN (`1–4`) across all `4,092` possible code offsets at once. *(Short snapshots like `2,048` samples are zero-padded to `4,092` so any code offset `0–4091` still correlates cleanly.)*
3. **Fine Doppler Refinement & Outputs:** Refines around the winning `(PRN, offset, Doppler)` in `50 Hz` steps and outputs:
   - **Detected PRN ID**, **Code Delay (`samples`)**, **Doppler (`Hz`)**, and **Data Bit (`+1` / `-1`)**
   - **Post-Correlation SNR:** $10\log_{10}(\text{Peak}^2 / \text{NoiseVar})$
   - **Effective $C/N_0$ (dB-Hz):** $10\log_{10}\!\left(\frac{\text{SNR}_{\text{post}}}{2 \cdot T_{\text{coh}} \cdot \alpha}\right)$ where $T_{\text{coh}} = N_{\text{usable}} / f_s$ and $\alpha = 1.0$ at $f=0$ or $0.5$ for carrier wipe-off.

---

## 7. What Every Graph & UI View Shows (With Visuals)

All plots below were generated from an actual simulator run (`samples=4096`, `SNR=-10 dB`, `DME=24 dB`, `PRN 1`, `delay=2567`, `Doppler=3708.5 Hz`, `bit=-1`).

### View 1: Raw Input (`1. Raw Input`)
![Raw Input and Zoomed DME Pulse Pair](images/01_raw_and_dme_pulse.png)
- **Left (`Full signal`):** Shows the entire `1 ms` window. Background AWGN (`±6`) completely hides the `±1` NavIC wave (gray), while DME bursts shoot up to `±25` inside the coral bands.
- **Right (`Zoom to DME pulse`):** Zooms into ~140 samples around the first DME event. You can clearly see the **twin smooth raised-cosine pulses** (`3.5 μs` wide, separated by `49` samples = `12 μs`).

### View 2: Wavelet Decision (`2. Wavelet Decision`)
![Wavelet CNN Probability and Blanking Mask](images/02_wavelet_decision.png)
- **Amber line:** The CNN's sample-by-sample probability (`0.0` to `1.0`) computed from the 14 Haar + `db4` + matched-filter channels.
- **Dashed black line:** The calibrated **`0.10` threshold**. Any sample exceeding `0.10` (plus `±1` guard sample) triggers the **green blanking mask**.
- **Coral shaded regions:** True injected DME pulse locations. Overlap between green and coral is **True Detection**; green outside coral is a **False Alarm**.

### View 3: In-Place Recovery (`3. In-Place Recovery`)
![Before and In-Place Reconstructed NavIC](images/03_blanking.png)
- **Light Gray line (`Before (with DME)`):** The original noisy waveform with giant `±25` DME spikes.
- **Dark Gray line (`Clean NavIC reference`):** The underlying `±1` NavIC Gold-code signal.
- **Green line (`In-place recovered NavIC`):** Replaces the DME spikes inside `mask` with the **reconstructed NavIC BPSK chips** (instead of leaving flat zeros!), closely tracking the clean reference inside the coral DME region.

### View 4: NavIC Recovery (`4. NavIC Recovery`)
![NavIC PRN Correlation, Satellite Search, and Doppler Lock](images/04_navic_recovery.png)
- **Top (`4A. PRN Correlation Peak`):**
  - **X-axis (`-6` to `+6` chips):** Timing alignment offset relative to true code delay (`0`).
  - **Y-axis (`Correlation / Noise RMS`):** Peak strength relative to the **`1×` dashed noise floor**.
  - **Why it is a triangle:** Sliding the PRN code by `±1 chip` breaks alignment, dropping the sum straight back to noise.
  - **Coral (`Unmitigated DME`) vs. Green (`Recovered after blanking`) vs. Gray (`Oracle truth blanking`):** Without blanking, DME degrades the peak (`20.6 dB`). After wavelet blanking, the green triangle shoots up (`21.7 dB`), matching the `21.8 dB` ideal oracle ceiling.
- **Bottom Left (`4B. Satellite PRN Search`):** Correlates all 4 satellite codes against the blanked signal. **PRN 1** towers over PRNs 2, 3, and 4 (~`12×` vs. `~3.8×`), proving the receiver identified the right satellite.
- **Bottom Right (`4C. Doppler Offset Search`):** Sweeps `0–5 kHz` for PRN 1 and locks at `3700 Hz` (true `3708.5 Hz`).

### Benchmark Comparison Plot (from `outputs/detection_metrics.csv`)
![Detector Benchmark Comparison](images/05_benchmark_comparison.png)
- Compares `Amplitude`, `db2`, `db4`, and `Learned CNN` across 24 Monte Carlo trials per SNR (`-15, -10, -5 dB` at `18 dB` DME).

### Additional Streamlit-Only Views (`app.py`)
- **Input time-frequency energy (STFT Spectrogram):** Heatmap of time (ms) vs. frequency (kHz) showing bright horizontal bursts at `450 kHz` during DME events.
- **`db4` wavelet feature channels:** Interactive plot of the 6 multiscale `db4` channels (`Envelope`, `Detail 1–3`, `Smoothed energy`, `Pair support`).

---

## 8. Metrics, Benchmarks & 200-Signal Evaluation

### A. 24-Trial Monte Carlo Benchmark (`run_simulation.py`, `18 dB` DME)

| Method | $P_d$ | $P_{fa}$ | Blanking | Event $P_d$ | False Events | Residual DME | Gap Match | Post-Corr SNR | Recovery Gain | $C/N_0$ (dB-Hz) | Acq Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `amplitude` | 0.617 | 0.0019 | 0.016 | 0.716 | 1.31 | 0.194 | 0.474 | 26.71 dB | +0.77 dB | 50.69 | 1.000 |
| `db2` | 0.897 | 0.1357 | 0.153 | 1.000 | 88.76 | 0.032 | 0.695 | 26.04 dB | +0.10 dB | 50.02 | 1.000 |
| `db4` | 0.864 | 0.0611 | 0.080 | 0.955 | 39.65 | 0.052 | 0.663 | 26.46 dB | +0.52 dB | 50.44 | 1.000 |
| **`learned`** | **0.977** | **0.0036** | **0.026** | **1.000** | **0.69** | **0.007** | **0.871** | **26.73 dB** | **+0.79 dB** | **50.71** | **1.000** |

### B. 200-Signal Realistic Stress Evaluation (Mixed Lengths, Random Delay, With & Without DME)

| Regime (Count) | `Learned` $P_d$ | `Learned` $P_{fa}$ | `Learned` Event $P_d$ | `Learned` Residual DME | NavIC Lock (`Acq`) | Post-Corr SNR (Gain) |
|---|---:|---:|---:|---:|---:|---:|
| **Clean / No DME (40)** | — | **0.130%** | — | — | **100.0%** | 24.35 dB (-0.01 dB) |
| **Standard DME/N (80)** | **99.84%** | **0.528%** | **100.0%** | **0.52%** | **100.0%** | 24.58 dB (+3.63 dB) |
| **Multi-Station Heavy DME (40)** | **99.19%** | **0.956%** | **100.0%** | **0.65%** | **100.0%** | 24.45 dB (+5.60 dB) |
| **Hard OOD Edge (-18 dB SNR, 14–20 dB DME, 400–500 kHz) (40)** | **74.89%** | **0.410%** | **79.6%** | **18.00%** | **100.0%** | 19.76 dB (+0.14 dB) |
| **ALL 200 SIGNALS COMBINED** | **94.45%** | **0.504%** | **94.9%** | **4.92%** | **100.0%** | **23.55 dB (+2.60 dB)** |

*(At `30 dB` DME, single-trial recovery gains reach `+7.8 dB` to `+9.3 dB`.)*

---

## 9. Viva / Review Q&A — Everything That Could Be Asked

1. **Why did you use wavelets (DWT) instead of just an amplitude threshold?**
   An amplitude threshold only works when DME pulses tower far above noise. At `-15 dB` SNR and `18 dB` DME, pulse peaks are only ~`2×` the noise standard deviation, so `amplitude` misses ~70% of DME samples ($P_d = 0.308$ at `-15 dB`). DWT concentrates the `450 kHz` pulse energy into specific detail subbands, separating it from broadband noise.
2. **Why combine `haar` and `db4` instead of just one wavelet?**
   `haar` has sharp, 2-tap time localization (ideal for catching sudden pulse leading/falling edges), while `db4` has smoother 8-tap frequency selectivity (ideal for isolating the `450 kHz` modulated carrier energy). Together with the 2 I/Q pulse matched-filter channels, the CNN sees both sharp edges and spectral shape.
3. **Why not feed the raw waveform directly into the neural network?**
   Raw waveforms vary wildly with overall gain, carrier phase, and arbitrary BPSK chip patterns. Robust median/MAD-scaled DWT features make the model **scale-invariant**, **phase-robust**, and prevent it from memorizing BPSK patterns—requiring only `69,793` parameters and 4 epochs to generalize cleanly.
4. **Why is the probability threshold `0.10` instead of `0.50`?**
   `train_wavelet_sequence.py` uses `pos_weight=8.0` + Dice loss and selects the **lowest** threshold on validation data that stays below a `1.5%` false-alarm budget (`threshold = 0.10`). This maximizes recall on faint pulse edges (`90.9%` vs. `85.1%` at `-15 dB`) while keeping actual false alarms around `0.5%`.
5. **Why does classical `db2` / `db4` sometimes get *worse* NavIC SNR than unmitigated DME at `-15 dB` SNR?**
   Because `db2` (`13.6%` $P_{fa}$) and `db4` (`6.1%` $P_{fa}$) falsely blank many clean samples, throwing away useful NavIC energy (`-0.3` to `-0.6 dB` blanking loss) for little gain when DME is moderate (`18 dB`). The learned CNN only blanks `~0.4%` of clean samples.
6. **Is the trained model overtrained?**
   No. Training loss (`0.0592`) and fresh 200-trial unseen test loss (`0.0537`) match closely, and performance holds across unseen sequence lengths (`2,048` and `8,192`), unseen pulse widths (`13` and `16`), multi-station DME (`99.19%` $P_d$), and DME-free signals (`0.130%` $P_{fa}$).
7. **Why use PRN correlation instead of interpolating across the blanked samples?**
   Inside a `27`-sample (`~6.75`-chip) blanked gap, the underlying NavIC chips are pseudorandom `±1` bits buried `-15 dB` below noise. Neighbors cannot predict independent random PRN chips, so interpolation invents distortion. PRN correlation uses the known satellite code over all `~3,950` remaining samples to achieve `+36.1 dB` gain.
8. **How can the receiver already know the 4 PRN codes in advance?**
   Every real GPS/NavIC receiver stores all public satellite Gold codes in firmware. What the receiver does **not** know beforehand are which satellite is present, its arrival delay, its Doppler shift, and its data bit—all of which `blind_acquire_navic()` finds from the blanked signal alone without ever touching `clean`.
9. **Why does the Doppler search use `0–5 kHz` at baseband (`if_frequency = 0`)?**
   On a real-valued `0 Hz`-centered cosine, $\cos(+2\pi f_d t) \equiv \cos(-2\pi f_d t)$, so positive and negative frequencies are folded together. When a non-zero IF is configured (`if_frequency != 0`), `blind_acquire_navic()` automatically switches to a signed `±5 kHz` search.
10. **What happens if there is NO DME interference at all?**
    On 40 clean-only trials, the learned CNN had only `0.130%` false alarms and `-0.01 dB` SNR change (virtually zero penalty) with `100%` PRN lock.
11. **What would be needed to deploy this on real-world NavIC/GPS L5 RF hardware?**
    (1) Complex I/Q front-end sampling at `≥ 20.46 MHz` for the full `10.23 MHz` L5 chip rate; (2) retraining on `-20 to -30 dB` pre-correlation SNR and multi-channel DME (multiple frequencies + Y-mode `36 μs` pairs + ADC saturation); (3) adding closed-loop DLL/PLL tracking and multi-satellite navigation message decoding for a full PNT position fix.

---

## 10. How to Run & Verify Everything

```powershell
# 1. Run all 14 unit tests
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run the 4-detector Monte Carlo benchmark (writes outputs/detection_metrics.csv & detection_results.md)
.\.venv\Scripts\python.exe run_simulation.py

# 3. Launch the FastAPI backend + Web UI (2 terminals)
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
Set-Location web; npm run dev -- --port 5173

# 4. Launch the Streamlit workbench
.\.venv\Scripts\python.exe -m streamlit run app.py

# 5. (Optional) Re-train the wavelet CNN checkpoint
.\.venv\Scripts\python.exe train_wavelet_sequence.py
```

