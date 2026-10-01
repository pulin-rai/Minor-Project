# NavIC DME Recovery Lab: Parameter Reference

This document is the project contract for what each parameter means, what it changes, and how to choose it. It describes the current Python implementation, not a generic wavelet textbook.

## 1. Signal and interference parameters

| Parameter | Current default | What it represents | What increasing it does | Practical effect |
|---|---:|---|---|---|
| `sample_rate` | 4.092 MHz | ADC sampling rate in the simplified IF model | Gives finer time resolution and more samples per pulse | Must be high enough to resolve the DME pulse; changing it also changes samples-to-microseconds conversion |
| `chip_rate` | 1.023 MHz | Simplified spreading-code chip rate | Makes code transitions faster | Controls the simulated NavIC structure used by reconstruction |
| `code_length` | 1023 chips | Length of the pseudorandom spreading code | Increases code-search period | Larger codes are more realistic but cost more computation |
| `samples` | 8192 | Number of ADC samples in one trial | Makes the observation longer | Improves statistics but increases runtime and memory |
| `if_frequency` | 250 kHz | Downconverted intermediate-frequency carrier | Moves the simulated carrier in frequency | This is not 1176.45 MHz directly; it represents a digital IF after downconversion |
| `snr_db` | -10 dB | Desired NavIC-like signal power relative to AWGN | Makes the desired signal easier to see | Higher values make detection and acquisition easier |
| `dme_snr_db` | 18 dB | DME pulse power relative to desired signal power | Makes DME more dominant | Higher values should make pulse detection easier, but can make corrupted samples more extreme |
| `dme_width` | 14 samples | Duration of each DME pulse | Makes each contaminated interval longer | More samples are affected; blanking/recovery has a larger cost |
| `dme_spacing` | 49 samples | Separation between the two pulses in one DME pair | Changes the pulse-pair signature | Should be comparable to the DME mode being modeled |
| `dme_events` | 3 | Number of pulse pairs in the trial | Adds more interference events | Tests repeated-interference robustness |
| `seed` | 20260930 | Random-number seed | Selects a different noise/code realization | Keep fixed when comparing methods; change it for robustness testing |

### Important units

For the current default sample rate:

$$
T_s=\frac{1}{4.092\times10^6}=244.6\text{ ns}
$$

Therefore, a 14-sample pulse is approximately 3.42 microseconds long and a 49-sample separation is approximately 11.97 microseconds.

## 2. Discrete wavelet catalogue

The detector uses `pywt.swt`, and the shrinkage method uses `pywt.wavedec`. These are discrete wavelet operations. A wavelet name has the form `family + order`.

| Family | Complete installed names | Main parameter | Structure and tradeoff | Best use in this project |
|---|---|---|---|---|
| Haar | `haar` and equivalent `db1` | No order beyond 1 | One vanishing moment, shortest support, sharp discontinuity response | First choice for very short impulsive DME; least smooth |
| Daubechies | `db1` through `db38` | Order 1 to 38 | Orthogonal, compact support; increasing order increases smoothness and filter length | Start with `db2`, `db4`, `db6`; higher orders need validation |
| Symlet | `sym2` through `sym20` | Order 2 to 20 | Near-symmetric orthogonal Daubechies-like filters | Useful when phase symmetry and reduced edge distortion matter |
| Coiflet | `coif1` through `coif17` | Order 1 to 17 | More balanced vanishing moments for wavelet and scaling functions; longer filters | Useful for smoother transient/noise separation |
| Biorthogonal | `bior1.1`, `bior1.3`, `bior1.5`, `bior2.2`, `bior2.4`, `bior2.6`, `bior2.8`, `bior3.1`, `bior3.3`, `bior3.5`, `bior3.7`, `bior3.9`, `bior4.4`, `bior5.5`, `bior6.8` | Two-part order, e.g. 3.5 | Linear phase; analysis and reconstruction filters are different; not orthogonal | Candidate for boundary/phase-sensitive recovery; add explicitly to benchmark |
| Reverse biorthogonal | Same order pattern as `bior`: `rbio1.1` through `rbio6.8` | Two-part order | Reversed biorthogonal analysis/reconstruction behavior | Candidate when the reverse filter orientation matches the transient better |
| Discrete Meyer | `dmey` | No numeric order | Smooth, long-support approximation to Meyer wavelet | Candidate for smooth broadband interference, less localized than Haar |

### Wavelet order: what it changes

For `dbN`, `symN`, and `coifN`, increasing `N` generally means:

- Longer analysis filters.
- More vanishing moments.
- Smoother wavelet shapes.
- Better selectivity for smooth structures.
- More boundary effects and less precise localization of a very short pulse.
- More computation.

For this project, a high order is not automatically better. DME is short and impulsive, so localization is usually more valuable than maximum smoothness.

### Exact family properties

Use this table when explaining why two wavelets behave differently.

| Property | Haar/db1 | dbN | symN | coifN | bior/rbio | dmey |
|---|---:|---:|---:|---:|---:|---:|
| Orthogonal | Yes | Yes | Yes | Yes | No, biorthogonal | Approximately orthogonal in implementation |
| Compact support | Yes | Yes | Yes | Yes | Yes | Long support |
| Linear phase | No | No | Approximately near-symmetric | No | Yes | No |
| Sharp-edge localization | Excellent | High for low N | High for low N | Moderate | Moderate | Lower |
| Smoothness | Low | Increases with N | Increases with N | High | Depends on order | High |
| DME starting recommendation | Excellent | db2/db4 | sym2/sym4 | coif1/coif2 | Later extension | Later extension |

### Maximum decomposition level

The allowed DWT/SWT level depends on signal length and wavelet filter length. A longer wavelet reduces the maximum usable level. In general:

$$
J_{max}\approx\left\lfloor\log_2\left(\frac{N}{L-1}\right)\right\rfloor
$$

where $N$ is the sample count and $L$ is the filter length. The current UI exposes levels 1 through 5. A level is valid only if the chosen wavelet and sample length support it.

### Continuous wavelets

The installed library also contains `gaus1`-`gaus8`, `mexh`, `morl`, `cgau1`-`cgau8`, `shan`, `fbsp`, and `cmor`. These are valid continuous-wavelet families for CWT analysis, but they are **not currently compatible with this project's `swt`/`wavedec` detector path**. They should be added as a separate CWT experiment, not silently passed into the current DWT detector.

## 3. Detector parameters

| Parameter | Current default | What it controls | Increase means | Main tradeoff |
|---|---:|---|---|---|
| `wavelet` | `haar` in the workbench | Shape used to analyze transients | Selects a different filter family/order | Changes localization, smoothness, edge response, and detection probability |
| `level` | 3 | Number of multiscale decomposition levels | Examines coarser time scales | Too low may miss broad structure; too high may smear short pulses and increase edge artifacts |
| `threshold_scale` | 7 | Robust threshold multiplier for wavelet detail energy | Requires stronger evidence before declaring DME | Higher reduces false alarms but can miss pulses; lower raises detection and false alarms |
| `guard` | 5 samples | Extra samples added around each detected run | Expands the suppression/recovery region | Protects pulse edges but increases unnecessary modification |
| Amplitude threshold scale | 5 internally | Robust threshold multiplier for amplitude baseline | Requires larger envelope excursions | Baseline only; sensitive to noise and signal amplitude changes |

The wavelet threshold is based on a robust median/MAD estimate:

$$
T=\operatorname{median}(E)+k(1.4826)\operatorname{MAD}(E)
$$

where $E$ is detail energy and $k$ is `threshold_scale`.

### How to tune detector parameters

1. Start with `haar`, `db2`, `db4`, `sym4`, and `coif2`.
2. Hold the signal, DME, seed, and output method constant.
3. Sweep `threshold_scale` from 3 to 12.
4. Prefer the smallest false alarm rate that preserves acceptable $P_D$.
5. Tune `guard` only after the detector threshold is stable.
6. Validate on a different seed and a different SNR/DME-power condition.

Do not select a wavelet only because its plot looks cleaner. Select it using $P_D$, $P_{FA}$, recovery error, and acquisition.

## 4. Output and recovery methods

The output selector determines what happens after detection. The detector mask and score are the same for the method comparison on a matched trial.

| Method name | Formula/operation | Information treatment | Parameters | Advantages | Weaknesses |
|---|---|---|---|---|---|
| `none` | $y[n]=x[n]$ | Keeps everything, including DME | None | Baseline; shows unmitigated damage | DME remains in acquisition/tracking |
| `blank` | $y[n]=0$ when mask is true | Deletes contaminated samples | `guard` | Very simple and interpretable | Deletes useful NavIC contribution too |
| `interpolate` | Linear interpolation across mask | Estimates from neighboring samples | Mask only | Easy baseline | NavIC spread-spectrum samples are not generally smooth |
| `reconstruct` | Fit $a c[n]\cos(2\pi f t)+b c[n]\sin(2\pi f t)$ on retained samples | Replaces DME samples with a NavIC-model estimate | Code, IF, mask | Directly addresses lost NavIC information | Depends on correct code and IF model; simplified here |
| `soft` | $y[n]=w[n]x[n]$, $0\leq w[n]\leq1$ | Attenuates rather than deletes | `strength=0.85` internally, detector score | Preserves some information at every sample | DME may remain; strength needs tuning |
| `shrink` | Wavelet-decompose, soft-threshold detail coefficients, reconstruct | Reduces impulsive coefficients without a binary deletion interval | `wavelet`, `level`, universal threshold | Strong waveform denoising and no zero gaps | Can suppress legitimate high-frequency NavIC detail; not explicitly pulse-localized |

### Which output method is better?

There is no universal winner. The answer depends on the objective:

- If the objective is **lowest waveform error in the current simplified simulation**, the completed benchmark selected `haar + shrink`.
- If the objective is **explicitly estimating the NavIC contribution inside detected corrupted samples**, use `reconstruct`.
- If the objective is **maximum interpretability**, use `blank` as the baseline.
- If the objective is **preserving continuous samples while reducing interference**, test `soft`.
- If the objective is **a simple comparison baseline**, use `interpolate`, but do not claim it is physically accurate for spread-spectrum recovery.

The project should report at least `blank`, `reconstruct`, `soft`, and `shrink` rather than hiding the tradeoff behind one score.

## 5. Evaluation parameters and outputs

| Metric/output | Meaning | Better direction | What it can hide |
|---|---|---|---|
| $P_D$ / detection probability | Fraction of injected contaminated samples detected | Higher | Can be increased by blanking too much |
| $P_{FA}$ / false alarm rate | Fraction of clean samples marked as DME | Lower | Does not show how badly corrupted samples were treated |
| Blanking ratio | Fraction of all samples in the detector mask | Lower, provided $P_D$ remains acceptable | A low value can mean missed DME |
| Signal-preservation ratio | Fraction of nonzero output samples | Higher | Nonzero does not guarantee useful NavIC information |
| Full recovery MSE | Mean squared error against the clean simulation reference over all samples | Lower | Rewards waveform similarity, not necessarily acquisition |
| Clean-region MSE | MSE only outside injected DME | Lower | Does not measure recovery inside the lost interval |
| Acquisition success | Whether correlation peak exceeds the configured threshold | Higher | Current receiver model is simplified |
| Acquisition peak | Normalized correlation maximum | Higher | A single peak does not represent tracking stability |
| C/N0 proxy | Simplified signal/noise ratio estimate | Higher | Current value is not calibrated dB-Hz |
| Lock loss | Failure of the simplified acquisition decision | Lower | Full code/carrier tracking is not yet modeled |
| Position error | Navigation position difference | Lower | Not available until multiple satellites and geometry are added |

## 6. Current benchmark recommendation

The completed benchmark used:

- 9 detector wavelets: Haar, db2, db4, db6, sym2, sym4, sym6, coif1, coif2.
- SNR values: -20, -12, and -5 dB.
- DME power values: 12, 18, and 24 dB above the desired signal.
- 12 matched trials per condition.
- Six output modes: none, blank, interpolate, reconstruct, soft, shrink.

The lowest declared composite score was **Haar + wavelet shrinkage**. This means it is the current default for this simulated parameter region, not proof that Haar is best for real NavIC recordings.

The clean project conclusion is:

> Wavelet shrinkage currently gives the best overall simulated waveform-recovery result, while NavIC-aware reconstruction is the most direct method for estimating the useful NavIC contribution inside samples identified as contaminated. Both should be reported, with hard blanking retained as the baseline.

## 7. Recommended next experiment

To make the result stronger, add a held-out benchmark that the parameter tuner never sees:

- Randomize the seed.
- Test SNR values between the trained points.
- Test DME widths and spacings not used in tuning.
- Compare all output methods using acquisition and recovery metrics.
- Add a CWT branch for continuous wavelets separately.
- Add multiple satellite channels before making claims about tracking or position error.
