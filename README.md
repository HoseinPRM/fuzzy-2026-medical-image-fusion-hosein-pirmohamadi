# Noise-Adaptive Interval Type-2 Fuzzy Multi-Focus Image Fusion (NA-IT2-FIS) for Medical Cytology

## Student Information

| Name | Student ID | GitHub Username |
|---|---|---|
| Hosein Pirmohamadi | 404123100 | [@HoseinPRM](https://github.com/HoseinPRM) |

---

## Project Summary

**What problem are we solving?**  
In digital optical microscopy, the lens has a very shallow depth-of-field. Because a single biological cell is 3D, one photograph cannot keep both the cell nucleus and the outer membrane in sharp focus at the same time. Instead, microscopes capture a **Z-stack** of 11 partially blurred images at different depths, and a **Multi-Focus Image Fusion (MFIF)** algorithm must merge them into one clean, **All-in-Focus (AiF)** image.

**Why is this important?**  
Existing training-free fusion methods face a painful trade-off:
- **Sharpness-seeking methods** (like Guided Filter Fusion, `GFF`) produce razor-sharp results on clean images, but under real camera noise they mistake noisy grains for sharp edges and break down.
- **Averaging-based methods** (like `PCA` and `Averaging`) suppress noise well, but blur important cellular boundaries even on clean slides.

**What is our proposed solution (`NA-IT2-FIS`)?**  
We designed a **training-free, Noise-Adaptive Interval Type-2 Fuzzy Inference System** that automatically measures how noisy each image stack is (using an 8-bin luminance-adaptive Median Absolute Deviation estimator) and adapts its behavior pixel by pixel:
- On **clean images**, it collapses its uncertainty band to zero, behaving like a crisp Type-1 fuzzy system to match the sharpness of `GFF`.
- On **noisy images**, it expands its **Footprint of Uncertainty (FOU)** and uses exact **Karnik–Mendel (KM)** type-reduction to separate confident sharp cellular edges (winner-take-all) from ambiguous noisy backgrounds (11-slice averaging), while an **Impulse Guard** suppresses salt-and-pepper spikes and optional **DFT Phase Correlation** corrects lateral microscope drift.

**What did we achieve?**  
Evaluated on **1,159 real cervical cytology Z-stacks (CCCID)** across 17 pathology classes and zero-shot on **natural Lytro images** (no retuning), `NA-IT2-FIS` matches `GFF` on clean stacks (`56.50 dB` vs. `56.53 dB`), roughly halves squared error under Gaussian (`+2.87 dB`) and Poisson–Gaussian (`+3.16 dB`) noise, gains `+28.53 dB` under 1% salt-and-pepper noise, and achieves a Pareto-optimal balance between visual edge sharpness and downstream AI diagnostic robustness (both classical ML ensembles and 75 fine-tuned `ResNet18` models).

---

## Project Objectives

- Review classical and fuzzy multi-focus image fusion baselines (`FBHFM`, `PCA`, `Haar DWT`, `LP`, `MSMG-CV`, `GFF`).
- Prepare and audit the full **CCCID** multi-focus cytology Z-stack dataset (`1,159` stacks, `611` independent slides, `17` classes) with zero slide-level data leakage.
- Develop a noise-adaptive Interval Type-2 fuzzy fusion architecture (`NA-IT2-FIS`) with exact Karnik–Mendel reduction, luminance-adaptive noise sensing, impulse protection, and epistemic uncertainty mapping.
- Validate every architectural component via full-reference benchmarks (`test85`), component-wise ablations, and paired statistical tests (`Wilcoxon`, `McNemar`, `Holm–Bonferroni`, and `1,000`-iteration slide-cluster bootstrap).
- Evaluate downstream 17-class pathology classification (both handcrafted ML ensembles and fine-tuned `ResNet18`) under matched and `Clean → Noisy` domain shift, and test zero-shot generalization on the **Lytro** dataset.

---

## Project Status

| Component | Status |
| :--- | :--- |
| Literature Review | ✅ Complete |
| Dataset Preparation (`CCCID` & `Lytro`) | ✅ Complete |
| Baselines (`FBHFM`, `PCA`, `DWT`, `LP`, `MSMG-CV`, `GFF`) | ✅ Complete |
| Proposed Method (`NA-IT2-FIS`) | ✅ Complete |
| Experiments (Full-Ref, Ablation, Downstream ML/DL, Zero-Shot) | ✅ Complete |
| Final Technical Report & IEEE Paper | ✅ Complete |

---

## Project Roadmap & Timeline

![Project Roadmap and Development Timeline](docs/assets/project_timeline.svg)

> Click any phase below to see the details of each step.

<details>
<summary><b>Phase 1: Literature & Baselines</b> (8 steps)</summary>

Reviewing prior multi-focus fusion methods, implementing reference baselines, and running initial prototypes:

- **Literature Review:** Surveyed classical and fuzzy multi-focus image fusion methods to compare how edge-focused and smoothing approaches behave under noise.
- **FBHFM:** Implemented a fuzzy fusion baseline for comparison against a related fuzzy approach (earlier baseline stage).
- **PCA & Averaging:** Added two statistical baselines, simple Averaging (equal weights across all slices) and PCA (variance-based weighting), which suppress noise at the cost of softer edges.
- **Haar DWT:** Implemented a wavelet-based fusion baseline using the Haar Discrete Wavelet Transform.
- **LP:** Implemented Laplacian Pyramid fusion to merge image layers from coarse background structure to fine detail.
- **MSMG-CV:** Added a multi-scale gradient baseline that selects sharper regions based on local edge strength across scales.
- **GFF:** Implemented Guided Filter Fusion, a strong sharpness benchmark among training-free methods on clean stacks.
- **Early Prototypes:** Built initial scripts (run_baseline.py, run_benchmark.py, run_proposed_v1.py) and the exploratory notebook v2_research_lab.ipynb before finalizing the architecture.

</details>

<details>
<summary><b>Phase 2: Dataset Preparation</b> (5 steps)</summary>

Organizing and auditing both datasets with slide-level separation to prevent data leakage:

- **CCCID Cytology:** Organized 1,159 cervical cytology Z-stacks (11 focal slices per stack) collected from 611 unique slides.
- **Slide-Group Split:** Grouped all stacks from the same glass slide across 17 pathology classes so no slide appears in both training and test splits.
- **Index Audit:** Added scripts/verify_dataset.py to verify file paths, stack completeness, and dataset indexing prior to running experiments.
- **test85 Subset:** Reserved the test85 subset for full-reference benchmarking against reference All-in-Focus images.
- **Lytro Natural:** Prepared the natural Lytro multi-focus camera dataset as Pairs (N = 2) and Triples (N = 3) for out-of-domain testing.

</details>

<details>
<summary><b>Phase 3: NA-IT2-FIS Method</b> (8 steps)</summary>

Components of the proposed training-free, noise-adaptive Interval Type-2 fuzzy fusion pipeline:

- **Impulse Guard:** Flags extreme salt-and-pepper noise pixels early and passes an Impulse Mask bypass to zero out their weight during final blending.
- **8-Bin MAD Noise:** Estimates noise across 8 luminance bins using Median Absolute Deviation to handle brightness-dependent camera noise.
- **Focus & Chroma:** Extracts multi-scale local sharpness and chroma (color) cues for each slice to separate real cell boundaries from flat backgrounds.
- **IT2-FIS + Exact KM:** Scores slices using an Interval Type-2 Fuzzy Inference System with exact Karnik-Mendel type-reduction; on clean stacks the uncertainty band collapses to zero (Type-1 behavior), while on noisy stacks it widens to resist noise.
- **4-Rule Supervisor:** Applies four fuzzy rules to blend between the sharpest slice, top-2 average, and all-slice average at each pixel.
- **Guided Filter:** Smooths fuzzy weight maps along cell edges, scaled by the estimated noise level, to reduce halo artifacts.
- **DFT Drift Align:** Optional Discrete Fourier Transform phase-correlation step to compensate for lateral microscope drift before fusion.
- **Epistemic Map:** Optional diagnostic uncertainty map highlighting ambiguous regions where slice selection confidence is low.

</details>

<details>
<summary><b>Phase 4: Benchmarks & Statistics</b> (6 steps)</summary>

Evaluating fusion quality across degradations with component ablations and paired statistical tests:

- **5 Test Scenarios:** Tested Clean, Gaussian noise (Gauss10), Poisson-Gaussian noise (PG), 1% salt-and-pepper noise (S&P 1%), and 1-pixel lateral drift (Drift 1px).
- **Full-Ref (test85):** Computed full-reference PSNR (dB) and SSIM on the test85 subset across all test scenarios.
- **Full N=1,159 Run:** Exported lossless PNG All-in-Focus outputs for all 1,159 stacks and computed edge-transfer sharpness (Q_ABF) and mutual information (MI).
- **Ablation Studies:** Disabled individual components to verify their contribution to the final performance.
- **Wilcoxon & Holm:** Ran paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across all 1,159 stacks (scripts/stage5_full_stats.py).
- **Cluster Bootstrap:** Applied 1,000-iteration slide-cluster bootstrapping for 95% confidence intervals accounting for stacks from the same slide.

</details>

<details>
<summary><b>Phase 5: AI & Zero-Shot Testing</b> (7 steps)</summary>

Measuring downstream 17-class classification robustness and zero-shot performance on natural images:

- **ML: 274 Full:** Trained a classical machine-learning ensemble on 274 handcrafted features for 17-class cytology classification (scripts/stage5_classify_classical.py).
- **ML: 166 No-LBP:** Repeated the classical pipeline after removing noise-sensitive Local Binary Pattern (LBP) features, leaving 166 features (scripts/stage5a_nolbp_full.py).
- **75 ResNet18 Models:** Fine-tuned 75 ResNet18 models at 384x384 resolution using scripts supporting both local CUDA GPUs and Google Colab.
- **Domain Shift:** Evaluated classifiers under both matched conditions and Clean to Noisy domain shift (trained on clean images and tested on noisy ones).
- **McNemar & OOF:** Checked classification differences with paired McNemar tests and saved out-of-fold probability checkpoints (.npz) for verification.
- **Pareto Frontier:** Compared edge transfer sharpness (Q_ABF) against Macro-F1 to show NA-IT2-FIS preserves sharp boundaries while maintaining robustness under noise.
- **Zero-Shot Lytro Transfer:** Applied the exact same parameters with no retuning on Lytro natural images, comparing the gain over GFF across stack depths from N = 2 and N = 3 (Lytro) to N = 11 (CCCID).

</details>

<details>
<summary><b>Phase 6: Paper & Final Delivery</b> (8 steps)</summary>

Preparing publication assets, documentation, reports, and a reproducible repository:

- **300-DPI Assets:** Generated 300-DPI figures (SVG, PDF, PNG) and LaTeX tables via scripts/stage6_paper_assets.py.
- **IEEE-Format Paper:** Finalized the paper in IEEE format (paper/paper.pdf) along with its editable LaTeX source (main.tex).
- **Proposal & Final:** Archived the project proposal and final technical report in docs/.
- **Weekly Reports:** Organized weekly progress reports in docs/ to record development over the project timeline.
- **Dataset & Method:** Added dataset setup instructions (data/README.md) and a plain-language methodology guide.
- **Refs & Disclosures:** Included the reference list (REFERENCES.md), personal contribution report (CONTRIBUTIONS.md), and an AI-assisted work disclosure.
- **Reproducibility:** Provided experiment config (configs/baseline.yaml), the tests/ folder structure, and --selftest checks in key execution scripts.
- **GitHub & PR Flow:** Maintained a branch-and-pull-request workflow and added custom SVG diagrams (pipeline_overview.svg and project_timeline.svg) to the homepage.

</details>

---

## Repository Navigation

- [Project Proposal](docs/proposal.md)
- [Plain-Language Methodology Guide](docs/methodology.md)
- [Final Technical Report](docs/final_report.md)
- [Weekly Progress Reports](docs/progress/)
- [Dataset Instructions (`CCCID` & `Lytro`)](data/README.md)
- [Results & Experiment Traceability](results/README.md)
- [References](REFERENCES.md)
- [Personal Contribution Report](CONTRIBUTIONS.md)
- [AI-Assisted Work Disclosure](docs/ai-usage.md)
- [Final Paper (PDF & Source)](paper/paper.pdf)

---

## End-to-End Pipeline

![NA-IT2-FIS Pipeline Overview](docs/assets/pipeline_overview.svg)

> **How the pipeline works:** A stack of partially blurred microscope images **(1)** first goes through preprocessing **(2)** to flag salt-and-pepper noise spikes, estimate image noise, and extract sharpness and color cues for each slice. The two-stage fuzzy core **(3)** then scores each slice using noise-adaptive uncertainty bands and chooses the best per-pixel blending strategy—sharpest slice, top-2 average, or all-slice average (while also optionally producing an epistemic uncertainty map for quality inspection). Finally, output generation **(4)** smooths the weights along cell edges, zeroes out flagged noise spikes using the Impulse Mask, and blends the slices into one crisp, clean **All-in-Focus** image **(5)**.

### Stage 3a: Fuzzy Scoring (IT2-FIS & Exact KM)

![NA-IT2-FIS Stage 3a: Fuzzy Scoring](docs/assets/stage3a_fuzzy_scoring.svg)

> **How Stage 3a works:** Multi-scale Modified Laplacian ($e_{\mathrm{rel},i}$) and Sobel gradient ($s_{\mathrm{rel},i}$) focus cues computed at window scales (3, 7, 11) px (with opponent chroma added when $\hat{\sigma}_Y < 2.0$ and Gaussian pre-smoothing up to $\sigma = 0.8$ for $\hat{\sigma}_Y > 0.5$) feed into the Interval Type-2 fuzzy scorer alongside the 8-bin MAD noise estimate. The Footprint of Uncertainty half-width is $\delta = 0$ for clean stacks ($\hat{\sigma}_Y < 0.5$, collapsing to exact Type-1 fuzzy sets) and $\delta = \mathrm{clip}(0.008\,\hat{\sigma}_Y(x,y), 0, 0.14)$ otherwise, allowing pixel-wise adaptation under Poisson-Gaussian noise. All noisy panels illustrate the **Gauss10** benchmark scenario ($\sigma_{\mathrm{RGB}} = 10$ on the 5-slice CCCID stack, giving $\hat{\sigma}_Y \approx 6.7$ and $\delta = 0.053$). Base trapezoidal knots are Low $[-0.1, 0, 0.55, 0.75]$ (pinned left), Med $[0.60, 0.75, 0.85, 0.94]$, and High $[0.86, 0.95, 1, 1.1]$ (pinned right), with unpinned slopes shifted horizontally by $\pm\delta$ (Med LMF peak $= 0.97$ at $\delta = 0.053$). Nine min t-norm rules map to six singleton consequent bins $y_c = [0, 0.05, 0.25, 0.45, 0.80, 1.0]$ (rules sharing the same bin sum their firing bounds), and exact Karnik-Mendel reduction yields $[y_L, y_R]$ (illustrated at $(e_{\mathrm{rel}}, s_{\mathrm{rel}}) = (0.86, 0.78)$: $[0.32, 0.68]$, midpoint $0.50$). After $11 \times 11$ Gaussian smoothing ($\sigma = 3$), the smoothed bounds $[s_{L,i}, s_{R,i}]$ produce the winning index $i^*$ via $s_{\mathrm{mid},i} = \frac{1}{2}(s_{L,i} + s_{R,i})$, the KM margin $M = s_{L,i^*} - \max_{j \neq i^*} s_{R,j}$ (passed together with $s_{\mathrm{mid}}$ to Stage 3b), and the optional epistemic uncertainty map $u_{\mathrm{epi}} = \frac{1}{N}\sum_i (s_{R,i} - s_{L,i})$ (mean $0.26$, range $0.03$ to $0.33$ on Gauss10).

### Stage 3b: Fuzzy Supervisor (4-Rule Strategy Selection)

![NA-IT2-FIS Stage 3b: Fuzzy Supervisor](docs/assets/stage3b_fuzzy_supervisor.svg)

> **How Stage 3b works:** Per-pixel strategy selection combines two linear fuzzy inputs alongside $s_{\mathrm{mid}}$ and $\hat{\sigma}_Y$: the local SNR ratio $r = \max_i \mathrm{ML}_i / q_{95}^{\mathrm{noise}}$ ($\mu_{\mathrm{Low}} = \mathrm{clip}((1.8 - r)/0.8, 0, 1)$ for $\hat{\sigma}_Y \ge 0.5$, and $\mu_{\mathrm{Low}} = 0, \mu_{\mathrm{High}} = 1$ on clean stacks) and the KM margin $M$ from Stage 3a ($\mu_{\mathrm{Conf}} = \mathrm{clip}((M - m_{\mathrm{lo}})/(m_{\mathrm{hi}} - m_{\mathrm{lo}}), 0, 1)$, shifting from $[-0.05, 0.00]$ on clean stacks to $[-0.15, 0.35]$ for $\hat{\sigma}_Y \ge 2.0$, including Gauss10 where $\hat{\sigma}_Y \approx 6.7$ and $\delta = 0.053$). Four product t-norm rules blend All-Slice Average (R1), 50% All + 50% Top-2 (R2), Top-2 Average (R3), and Winner-Take-All (R4), yielding normalized pixel weights $w_{\mathrm{all}} = \mu_{\mathrm{Low}}(\mu_{\mathrm{Amb}} + 0.5\,\mu_{\mathrm{Conf}})$, $w_{\mathrm{top2}} = 0.5\,\mu_{\mathrm{Low}}\mu_{\mathrm{Conf}} + \mu_{\mathrm{High}}\mu_{\mathrm{Amb}}$, and $w_{\mathrm{wta}} = \mu_{\mathrm{High}}\mu_{\mathrm{Conf}}$ (summing to 1). These weights form the per-slice raw decision map $D_i = w_{\mathrm{all}}/N + w_{\mathrm{top2}}\,\mathrm{Top2}_i + w_{\mathrm{wta}}\,\mathbf{1}[i = i^*]$ passed to Guided Weight Filtering (Stage 4a). The micro bars illustrate sorted-slice weights for $N = 5$ (on full $N = 11$ CCCID stacks, R1 assigns $1/11 \approx 9.1\%$ per slice and R2 assigns $13/44 \approx 29.5\%$ to the top two slices and $1/22 \approx 4.5\%$ to the remaining nine). The example bar evaluates $r = 1.5, M = 0.15$ under $\hat{\sigma}_Y \ge 2.0$ (26% All, 36% Top-2, 38% WTA). The bottom strip shows the actual Stage 3b strategy maps computed by v5_it2_fis.py on a 5-slice CCCID cell under Gauss10 (means $w_{\mathrm{wta}} = 3.0\%$, $w_{\mathrm{top2}} = 13.1\%$, $w_{\mathrm{all}} = 83.9\%$) alongside the clean full-stack AiF cell image for visual reference.

---

## Key Results at a Glance

### 1. Full-Reference Benchmark on `CCCID test85` (Mean PSNR [dB] / SSIM, `N = 11`)

| Method | Clean | Gauss10 | Poisson–Gauss | S&P 1% | Drift 1px |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PCA (11)` | 36.28 / 0.9540 | 34.09 / 0.8572 | 32.76 / 0.7813 | 32.11 / 0.7692 | 35.61 / 0.9456 |
| `Haar DWT (11)` | 38.72 / 0.9738 | 24.35 / 0.3033 | 21.94 / 0.2239 | 15.08 / 0.1096 | 36.47 / 0.9529 |
| `LP (11)` | 54.44 / 0.9991 | 27.44 / 0.4501 | 24.71 / 0.3301 | 15.35 / 0.1298 | 40.55 / 0.9816 |
| `MSMG-CV (11)` | 43.81 / 0.9920 | 29.20 / 0.5529 | 26.53 / 0.4191 | 17.04 / 0.1549 | 36.71 / 0.9685 |
| `GFF (11)` | **56.53** / 0.9992 | 33.00 / 0.7785 | 30.65 / 0.6638 | 22.81 / 0.3829 | 40.41 / 0.9823 |
| **`NA-IT2-FIS` (Proposed)** | 56.50 / **0.9994** | **35.88** / **0.8703** | **33.81** / **0.7921** | **51.34** / **0.9904** | 40.21 / 0.9821 |
| **`NA-IT2-FIS + Align`** | — | — | — | — | **45.85** / **0.9920** |

### 2. Downstream 17-Class Cytology Classification (`Clean → Noisy` Domain Shift, `N = 1,159`, Macro-F1)

| Pipeline | Test Noise | Center `z5` | Averaging | PCA | GFF | **NA-IT2-FIS** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Classical Ensemble (166 No-LBP) | `Gauss10` | 0.3759 | 0.6527 | 0.6515 | 0.6257 | **0.7028** |
| Classical Ensemble (166 No-LBP) | `Poisson–Gauss` | 0.3003 | 0.5637 | 0.5800 | 0.5481 | **0.6426** |
| `ResNet18` (`384×384`) | `Gauss10` | 0.7253 | **0.8911** | 0.8791 | 0.7855 | 0.8733 |
| `ResNet18` (`384×384`) | `Poisson–Gauss` | 0.6296 | **0.8714** | 0.8638 | 0.6651 | 0.8389 |

> **Why `NA-IT2-FIS` is Pareto-optimal:** In `ResNet18`, `Averaging` blurs clean training images so the network ignores fine edges (destroying clinical sharpness `Q_ABF`). `NA-IT2-FIS` keeps sharp cellular edges for pathologists while retaining 96–98% of `Averaging`'s cross-domain robustness (`+0.1738` Macro-F1 over `GFF` under Poisson–Gaussian noise).


### 3. Seeing the Results in Action

#### How Well Does It Clean Real Cell Images?
Each row shows the same microscope sample under a different condition (clean, grainy Gaussian noise, camera Poisson–Gaussian noise, and black-and-white salt-and-pepper specks). The red square zooms into fine cell details: **Center Slice** leaves parts blurry, **PCA** smooths out noise by blurring cell edges, and **GFF** keeps noise specks right on top of the cells—while **NA-IT2-FIS** keeps cellular boundaries sharp and clean across all four conditions.

![Cell Image Comparison Under Different Noise Types](results/paper_assets/figures/fig3_cccid_qualitative.png)

#### Balancing Sharpness for Doctors and Reliability for AI
- **Left:** Ideally, a fusion method should sit in the **top-right corner**—sharp edges for human inspection (horizontal axis) *and* reliable pathology classification under noise (vertical axis). **Averaging** and **PCA** survive noise mostly by blurring everything, while **GFF** drops sharply when noise appears; **NA-IT2-FIS** stays clearly on the Pareto-optimal edge with sharp cells and high AI accuracy.
- **Right:** Accuracy across different classifiers (traditional ML and deep learning `ResNet18`) when trained on clean images and tested on noisy ones. **NA-IT2-FIS** stays strong everywhere and leads all methods once noise-sensitive `LBP` texture features are removed.

![Sharpness vs AI Robustness Comparison](results/paper_assets/figures/fig4_pareto_and_domain_shift.png)

#### Does It Work on Everyday Photos Too? (Without Any Retuning)
- **Left:** Tested directly on standard **Lytro** camera photos (two focal planes merged without changing a single parameter). Under clean lighting and salt-and-pepper specks, **NA-IT2-FIS** keeps the image crisp and speckle-free compared to **PCA** (blurry) and **GFF** (noisy).
- **Right:** Every bar shows how much sharper **NA-IT2-FIS** is than **GFF** under noise (`Gaussian` and `Poisson–Gaussian`). As more focal slices are available (`2 → 3 → 11`), our method gets even more room to cancel random noise on flat backgrounds while protecting real edges—widening its lead automatically.

![Generalization to Everyday Multi-Focus Photos and More Slices](results/paper_assets/figures/fig5_lytro_and_scaling.png)

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/HoseinPRM/fuzzy-2026-medical-image-fusion-hosein-pirmohamadi.git
   cd fuzzy-2026-medical-image-fusion-hosein-pirmohamadi
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Prepare the datasets (`CCCID` and optionally `Lytro`) following [data/README.md](data/README.md).

---

## How to Run

### Step 0: Verify Dataset Index
```bash
python scripts/verify_dataset.py
```

### Step 1: Export All-in-Focus Images & Full `N = 1,159` Metrics
```bash
python scripts/export_cccid_aif.py --selftest
python scripts/export_cccid_aif.py --workers 6
```

### Step 2: Run Full-Dataset Paired Statistics (`Wilcoxon + Holm`)
```bash
python scripts/stage5_full_stats.py
```

### Step 3: Downstream Classical Classification (274 Full & 166 No-LBP Ablation)
```bash
python scripts/stage5_classify_classical.py --workers 6
python scripts/stage5a_nolbp_full.py --workers 6
```

### Step 4: Downstream Deep Learning (`ResNet18`, 75 Models)
- **Local CUDA GPU:**
  ```bash
  python scripts/stage5b_dl_cccid.py --arch resnet18 --selftest
  python scripts/stage5b_dl_cccid.py --arch resnet18
  ```
- **Google Colab GPU:** Pack ZIPs with `python scripts/pack_stage5b_colab.py` and run `scripts/stage5b_colab.py --data-root <unzipped_dir> --out-dir <drive_out_dir> --arch resnet18`.

### Step 5: Zero-Shot Generalization on Natural `Lytro` Images
```bash
python scripts/stage5c_lytro_eval.py --save-images
```

### Step 6: Generate All Publication Figures & LaTeX Tables
```bash
python scripts/stage6_paper_assets.py
```

*(Earlier Phase 1–4 baseline scripts remain available in `scripts/run_baseline.py`, `scripts/run_benchmark.py`, and `scripts/run_proposed_v1.py`.)*

---

## Expected Output

- **Fused AiF Images & Manifest:** `data/processed/cccid_aif/` (`manifest.csv`, `cccid_full_metrics.csv`, and lossless PNGs per scenario/method).
- **Statistical & Classification Tables:** `results/` (`cccid_full_n1159_stats.csv`, `stage5_classical_summary.csv`, `stage5a_nolbp_summary.csv`, `stage5b_resnet18_summary.csv`, `stage5c_lytro_results.csv`, plus `.npz` out-of-fold probability checkpoints).
- **Paper Figures (300 DPI SVG/PDF/PNG) & LaTeX Tables:** `results/paper_assets/figures/` and `results/paper_assets/tables/`.

---

## Repository Structure

```text
fuzzy-2026-medical-image-fusion-hosein-pirmohamadi/
├── README.md
├── CONTRIBUTIONS.md
├── REFERENCES.md
├── requirements.txt
├── configs/                 # Experiment configs (baseline.yaml)
├── data/                    # Dataset download & structure guide (data/README.md)
├── docs/                    # Proposal, plain-language methodology, final report, AI usage, weekly progress
├── notebooks/               # Exploratory lab notebooks (v2_research_lab.ipynb)
├── paper/                   # Final IEEE paper PDF (paper/paper.pdf) & LaTeX source
├── results/                 # Quantitative CSV tables, stats, & publication figures
├── scripts/                 # Reproducible end-to-end execution scripts
└── src/                     # Core fusion & evaluation modules (v5_it2_fis.py, dataset.py, metrics.py, ...)
```
