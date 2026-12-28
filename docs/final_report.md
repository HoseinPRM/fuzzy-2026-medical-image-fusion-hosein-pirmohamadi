# Final Technical Report: Noise-Adaptive Interval Type-2 Fuzzy Multi-Focus Image Fusion (`NA-IT2-FIS`)

**Author:** Hosein Pirmohamadi (`404123100`, `@HoseinPRM`)  
**Repository:** `fuzzy-2026-medical-image-fusion-hosein-pirmohamadi`

---

## 1. Project Summary

Bright-field optical microscopy suffers from shallow depth-of-field, preventing 3D cellular specimens from appearing sharp in a single focal plane. This project presents **`NA-IT2-FIS` (`V5-Final`)**, a training-free, Noise-Adaptive Interval Type-2 Fuzzy Inference System that fuses multi-focus Z-stacks (`N = 11` slices in `CCCID`) into sharp, noise-robust All-in-Focus (`AiF`) images. On the locked `CCCID test85` benchmark, `NA-IT2-FIS` matches Guided Filter Fusion (`GFF`) on clean stacks (`56.50 dB` vs. `56.53 dB`, leading SSIM at `0.9994`), roughly halves squared error under `Gauss10` (`+2.87 dB`) and `Poisson–Gaussian` (`+3.16 dB`) noise, gains `+28.53 dB` under `S&P 1%`, and recovers `+5.63 dB` under `1-px` lateral drift with DFT alignment. Downstream 17-class pathology evaluation across all `1,159` stacks (`611` independent slides) and zero-shot testing on natural `Lytro` images confirm both clinical usefulness and cross-domain generalization.

## 2. Original Objective

As recorded in [docs/proposal.md](proposal.md), the initial objective was to reproduce a hybrid fuzzy baseline (`FBHFM`), benchmark non-fuzzy methods (`Averaging`, `DWT`, `GFF`), and design an improved edge-preserving fuzzy fusion method (`V1`) evaluated primarily with no-reference metrics (`EN`, `SF`, `AG`, `SD`, $Q_{\mathrm{ABF}}$) on clean `CCCID` samples.

## 3. Final Method

The finalized **`NA-IT2-FIS`** algorithm (`fuse_v5_final` in `src/v5_it2_fis.py`) replaces fixed Type-1 fuzzification with an adaptive Interval Type-2 pipeline featuring six core mechanisms (explained intuitively in [docs/methodology.md](methodology.md)):
1. **Impulse Guard (`_detect_impulses_mask`):** Detects extreme salt-and-pepper spikes (`<= 2` or `>= 253` differing from `3x3` median by `> 25`), shields estimation stages via median proxies, and masks corrupted pixels during RGB blending.
2. **Luminance-Adaptive 8-Bin MAD Noise Estimation (`_estimate_local_sigma_map_v3`):** Applies the Immerkaer `3x3` Laplacian mask on flat pixels across up to 5 slices, groups responses into 8 brightness bins, and fits a variance-vs-luminance model when signal-dependent noise is detected—returning both a global clean/noisy switch ($\hat{\sigma}_Y$, threshold `0.5`) and a local noise map $\hat{\sigma}_Y(x,y)$.
3. **Multi-Scale Focus & SNR-Gated Opponent Chroma Cues:** Computes Modified Laplacian and Sobel gradient cues across `(3, 7, 11)` box-filter scales with noise-gated Gaussian pre-smoothing (`eff_pre <= 0.8`), augmented by opponent chroma channels (`R-G`, `R+G-2B`) that smoothly fade out under noise (`eff_cw = 0.5 * clip((2.0 - sigma_y)/1.5, 0, 1)`).
4. **Adaptive FOU & Exact Karnik–Mendel (`KM`) Type-Reduction:** Sets FOU half-width $\delta(x,y) = \mathrm{clip}(0.008\,\hat{\sigma}_Y(x,y),\, 0,\, 0.14)$ when $\hat{\sigma}_Y \ge 0.5$ (and $\delta = 0$ on clean stacks). Exact KM reduction over 6 consequent levels `[0.00, 0.05, 0.25, 0.45, 0.80, 1.00]` outputs slice score intervals $[s_{l,i}, s_{r,i}]$, the winner-vs-runner-up **KM margin** $m(x,y)$, and a parallel **epistemic uncertainty map** $u_{\mathrm{epi}}(x,y)$.
5. **4-Rule Fuzzy Supervisor & Noise-Scaled Guided Filtering:** Softly blends Winner-Take-All (`w_wta`), Top-2 Average (`w_top2`), and All-Slice Average (`w_all`) according to local SNR (`ml_max / noise_q95`) and KM margin, followed by guided weight filtering (`radius = 7`, `eps = max(1e-5, 2.5 * (sigma_y/255)^2)`).
6. **Optional Sub-Pixel DFT Drift Alignment (`align_stack_mode`):** Uses Hanning-windowed `cv2.phaseCorrelate` and Fourier phase shifting (`16-px` reflection padding) when lateral specimen drift is present.

## 4. Architecture

The two-stage architecture separates sensing from fuzzy reasoning:
- **Stage 1 (Sensing & Pre-Screening):** Raw Z-stack $\rightarrow$ Impulse Guard (emitting impulse mask bypass + cleaned proxy) $\rightarrow$ 8-bin MAD noise estimation ($\hat{\sigma}_Y$, $\hat{\sigma}_Y(x,y)$) + multi-scale focus/chroma cues & guide images.
- **Stage 2 (Noise-Adaptive IT2-FIS Core):** Adaptive IT2 inference & exact KM reduction (emitting parallel $u_{\mathrm{epi}}$ diagnostic map) $\rightarrow$ 4-rule fuzzy supervisor $\rightarrow$ noise-scaled guided weight filtering $\rightarrow$ impulse-masked RGB AiF reconstruction.

See `results/paper_assets/figures/fig1_architecture.png` for the full schematic diagram.

## 5. Implementation

- **Core module:** `src/v5_it2_fis.py` (clean, self-contained, no hard-coded paths).
- **Dataset & Legacy Phases:** `src/dataset.py`, `src/metrics.py`, `src/fuzzy_baseline.py`, `src/non_fuzzy_baselines.py`, `src/proposed_fuzzy_guided.py`.
- **Execution pipeline:**
  - `scripts/verify_dataset.py` — builds/verifies `CCCID` index (`1,159` stacks, `17` classes).
  - `scripts/export_cccid_aif.py` — runs bit-exact `--selftest`, builds `manifest.csv` (`5-fold StratifiedGroupKFold` grouped on `slide_prefix`), and exports `1,159 x 3 x 5` lossless PNGs with atomic writes.
  - `scripts/stage5_full_stats.py` — audits PNG integrity, slide-level separation (`0` leaks detected), and runs paired `Wilcoxon + Holm` tests (`N = 1,159`).
  - `scripts/stage5_classify_classical.py` & `scripts/stage5a_nolbp_full.py` — 5-classifier + `ensemble5` downstream evaluation (`274` full features vs. `166` No-LBP ablation).
  - `scripts/stage5b_dl_cccid.py` & `scripts/stage5b_colab.py` — 75 fine-tuned `ResNet18` models (`384x384`, D4 dihedral augmentation, cosine warmup, final-epoch eval to avoid validation cherry-picking).
  - `scripts/stage5c_lytro_eval.py` — zero-shot `Lytro` evaluation (20 pairs, 4 triples) with diagnostics.
  - `scripts/stage6_paper_assets.py` & `scripts/update_fig2a_fig4.py` — generates all 7 vector/raster figures and 4 CSV/LaTeX tables.

## 6. Experiments

- **`dev` (17 stacks) & Locked `test85` (85 stacks):** Full-reference benchmarks across 5 conditions (`Clean`, `Gauss10`, `Poisson–Gauss`, `S&P 1%`, `Drift 1px`) against `PCA`, `Haar DWT`, `LP`, `MSMG-CV`, and `GFF` (`Table I`), plus module-wise ablations (`Table II`).
- **Full `CCCID` (`N = 1,159`, `611` slides):** No-reference evaluation (`EN`, `SF`, `AG`, `SD`, `Q_ABF_11`, `Q_ABF_pair`, `MI_pair`) and 17-class pathology classification under both **Matched** (train/test same noise) and **Clean $\to$ Noisy** domain shift (`Table III`), reporting out-of-fold **Macro-F1**, Accuracy, Macro ROC-AUC, Top-3 Accuracy, and `1,000`-iteration slide-cluster bootstrap 95% CIs.
- **Zero-Shot `Lytro` (`20` pairs + `4` triples):** Evaluated under `Clean`, `Gauss10`, `Poisson–Gauss`, and `S&P 1%` without changing any hyperparameter (`Table IV`).

## 7. Results

### Table I Summary — `CCCID test85` (Mean PSNR [dB] / SSIM)
- **Clean:** `GFF` `56.53 / 0.9992` vs. **`NA-IT2-FIS` `56.50 / 0.9994`** (`-0.03 dB`, best SSIM).
- **Gauss10:** `GFF` `33.00 / 0.7785` vs. **`NA-IT2-FIS` `35.88 / 0.8703`** (`+2.87 dB`).
- **Poisson–Gauss:** `GFF` `30.65 / 0.6638` vs. **`NA-IT2-FIS` `33.81 / 0.7921`** (`+3.16 dB`).
- **S&P 1%:** `GFF` `22.81 / 0.3829` vs. **`NA-IT2-FIS` `51.34 / 0.9904`** (`+28.53 dB`).
- **Drift 1px:** Unaligned `40.21 / 0.9821` vs. **`NA-IT2-FIS+Align` `45.85 / 0.9920`** (`+5.63 dB`).

### Table II Summary — Component-Wise Ablation
- **Chroma-SNR (`Clean dev`):** `56.81 -> 57.06 dB` (`+0.25 dB`).
- **Exact KM vs. Crisp T1 / Nie–Tan (`dev`):** Higher SSIM under `Gauss10` (`0.8702` vs. `0.8649 / 0.8649`) and `Poisson–Gauss` (`0.7976` vs. `0.7906 / 0.7914`), plus epistemic uncertainty map $u_{\mathrm{epi}}$.
- **Impulse Guard (`S&P 1% test85`):** `21.83 -> 51.34 dB` (`+29.51 dB`).
- **DFT Alignment (`Drift 1px test85`):** `40.21 -> 45.85 dB` (`+5.63 dB`).

### Table III Summary — Downstream 17-Class Classification (Out-of-Fold Macro-F1)
- **Classical Ensemble (`274 w/ LBP`):** `NA-IT2-FIS` ranked #1 on `Matched: Gauss10` (`0.7869`), `Matched: Poisson-G.` (`0.7741`), and `Clean -> Poisson-G.` (`0.4976`).
- **Classical Ensemble (`166 No-LBP`):** Removing noise-sensitive `LBP` features boosted `NA-IT2-FIS` by `+0.1482` (`Gauss10`) and `+0.1450` (`Poisson-G.`) under `Clean -> Noisy`, leading **both** domain-shift benchmarks (`0.7028` vs. `GFF` `0.6257`; `0.6426` vs. `GFF` `0.5481`).
- **`ResNet18` (`384x384`, 75 models):** Under `Clean -> Poisson-G.`, `GFF` dropped `-0.2511` (`0.9162 -> 0.6651`), whereas `NA-IT2-FIS` dropped `-0.0686` (`0.9075 -> 0.8389`)—**3.66× smaller drop than `GFF`**, retaining `96.3%` of `Averaging`'s Macro-F1 (`0.8714`) and `98.0%` under `Clean -> Gauss10` (`0.8733` vs. `0.8911`).

### Table IV Summary — Zero-Shot `Lytro`
- Clean & `S&P 1%`: global $\hat{\sigma}_Y$ stays below `0.5` (`0.31–0.37`), keeping `w_wta ≈ 1.0` and $u_{\mathrm{epi}} \approx 0.0$. Under `S&P 1%`, `NA-IT2-FIS` beats `GFF` by `+0.0808` (`pairs`) and `+0.0934` (`triples`) in $Q_{\mathrm{ABF}}$.
- `Gauss10` & `Poisson–Gauss`: `FOU` activates automatically ($u_{\mathrm{epi}} = 0.095\text{–}0.182$), outperforming both `PCA` and `GFF` in $Q_{\mathrm{ABF}}$ across pairs and triples.

Full CSV/LaTeX tables reside in `results/paper_assets/tables/`.

## 8. Comparison with Baselines and Related Work

Sharpness-seeking methods (`LP`, `Haar DWT`, `MSMG-CV`, `GFF`) amplify high-frequency noise, collapsing to `15–23 dB` on `S&P 1%` and `22–31 dB` on `Poisson–Gauss`. Fixed-weight `PCA` suppresses noise better than `GFF` but blurs clean images (`36.28 dB`, `-20.22 dB` below `NA-IT2-FIS`). In downstream `ResNet18`, `Averaging` and `PCA` edge out `NA-IT2-FIS` slightly under domain shift likely because they blur clean training images—encouraging the network to ignore crisp edges essential to clinical microscopy inspection. On the $Q_{\mathrm{ABF}}$ vs. Macro-F1 **Pareto frontier**, `NA-IT2-FIS` offers the strongest balance between sharp clinical fidelity and AI robustness.

## 9. Problems Encountered

1. **No-reference metric inflation under noise:** Early tests (`v2_research_lab.ipynb`) showed that `EN`, `SF`, and `AG` actually *increase* when Gaussian noise is added, falsely rewarding noisy outputs. We addressed this by adding full-reference synthetic Z-stack benchmarks (`dev`/`test85`), `Q_ABF`/`MI` evaluated against *clean* sources, and downstream pathology classification.
2. **`LBP` fragility under `Clean -> Noisy` shift:** Classical models suffered severe collapse (~`0.50–0.55` Macro-F1) when trained on clean `274`-dim features and tested on noisy images. Diagnosing per-feature z-shifts pinpointed the 108 `LBP` histogram features, leading to the `166`-dim No-LBP ablation (`+0.1450` to `+0.1482` gain for `NA-IT2-FIS`).
3. **Hard-coded local paths & GPU environment:** Training 75 `384x384` `ResNet18` models required isolated CUDA/AMP execution (`stage5b_colab.py` and `stage5b_dl_cccid.py`) with atomic checkpoints for resumability, followed by cleanup of local `E:\` paths before final submission.
4. **Slide-level data leakage risk:** Multiple Z-stacks share the same glass slide in `CCCID`; grouping strictly by `slide_prefix` in `StratifiedGroupKFold` kept slides completely separated across all 5 folds (verified programmatically).

## 10. Changes from Original Proposal

- Upgraded the core algorithm from Type-1 `FBHFM` / `Proposed V1` to **`NA-IT2-FIS` (`V5-Final`)** with noise-adaptive `FOU`, exact `KM` reduction, 8-bin luminance-adaptive `MAD`, `Impulse Guard`, and optional DFT alignment.
- Expanded evaluation beyond the initial 17-class clean sample (`EN`, `SF`, `AG`, `SD`, $Q_{\mathrm{ABF}}$) to include locked `test85` full-reference testing, module-wise ablation, full `N = 1,159` paired statistics, classical ML (`274` & `166` No-LBP), `75` fine-tuned `ResNet18` models, and zero-shot `Lytro` testing.
- Preserved [docs/proposal.md](proposal.md) and Phases 1–4 scripts unchanged to maintain a clear development audit trail.

## 11. Limitations

- **Runtime:** Exact `KM` reduction and per-slice guided filtering take `~1.69 s` per 11-slice stack on CPU (`gauss10`, `Table I`), slower than `GFF` (`~0.40 s`) or `PCA` (`~0.03 s`). *(Note: `NA-IT2-FIS+Align` shows `1.19 s` in `Table I` because its timing reflects only `drift_1px`, where noise-adaptive `FOU`/`KM` paths stay collapsed.)*
- **Single deep architecture:** Stage 5B currently reports `ResNet18` (though `DenseNet121` and `ConvNeXt-Tiny` hooks are implemented in `stage5b_colab.py`).
- **Synthetic perturbations:** Noise and `1-px` drift scenarios are synthetically applied to real clean `CCCID`/`Lytro` stacks; acquiring natively noisy/low-exposure paired cytology Z-stacks remains future validation.
- **Lytro sample size:** The external `Lytro` triple series contains only 4 groups (`N = 3`), so paired Wilcoxon tests were restricted to the 20 two-image pairs.

## 12. Future Work

- Vectorize/GPU-accelerate exact `KM` type-reduction (e.g., PyTorch/CuPy or Numba) for real-time whole-slide scanner throughput.
- Complete multi-architecture Stage 5B evaluation using `DenseNet121` and `ConvNeXt-Tiny`.
- Validate the epistemic uncertainty map $u_{\mathrm{epi}}$ directly with pathologists for automated slide quality triage and out-of-focus failure alerting.
- Extend `NA-IT2-FIS` to multi-modal microscopy (e.g., fluorescence + bright-field) and natively low-light Z-stacks.

## 13. Personal Contribution Summary

See [CONTRIBUTIONS.md](../CONTRIBUTIONS.md) for the complete ownership summary and [docs/ai-usage.md](ai-usage.md) for transparent AI-assisted work disclosure.

## 14. Reproducibility Instructions

Full step-by-step installation, dataset setup, and exact execution commands are documented in [README.md](../README.md), [data/README.md](../data/README.md), and [results/README.md](../results/README.md).

## 15. References

See [REFERENCES.md](../REFERENCES.md) for the complete bibliography and attribution breakdown.
