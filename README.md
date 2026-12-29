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

> **Click any phase below** to read a plain-language explanation of what each block in the roadmap does—no prior background in fuzzy logic or medical imaging required.

<details>
<summary><b>Phase 1 — Literature & Baselines</b> (8 steps: understanding the field & building fair comparisons)</summary>

Before inventing a new method, we studied how existing algorithms combine partially blurred photos and built standard baselines so every improvement could be measured fairly:

- **Literature Review:** Surveyed classical and fuzzy multi-focus image fusion methods to see why sharpness-focused methods break under noise while smoothing methods blur cell edges.
- **FBHFM:** Implemented an existing fuzzy fusion baseline to compare our proposed fuzzy design against a closely related fuzzy reference.
- **PCA & Averaging:** Added two statistical references—simple **Averaging** (blends all slices equally, calm against noise but blurry) and **PCA** (weights slices by overall brightness variance).
- **Haar DWT:** Implemented a wavelet-based baseline that separates coarse shapes from fine details using the Haar Discrete Wavelet Transform before combining them.
- **LP:** Implemented Laplacian Pyramid fusion, which merges images layer by layer from broad background shapes down to fine edges.
- **MSMG-CV:** Added a multi-scale gradient baseline that measures local edge strength across multiple scales to pick the sharpest regions.
- **GFF:** Implemented Guided Filter Fusion—one of the sharpest training-free methods on clean microscope images, serving as our main sharpness benchmark.
- **Early Prototypes:** Built initial exploration scripts (`run_baseline.py`, `run_benchmark.py`, `run_proposed_v1.py`) and the `v2_research_lab.ipynb` notebook before finalizing the architecture.

</details>

<details>
<summary><b>Phase 2 — Dataset Preparation</b> (5 steps: organizing real data without hidden leakage)</summary>

Reliable results start with clean, properly split data so models are never accidentally tested on images they already saw during training:

- **CCCID Cytology:** Organized the main medical dataset of **1,159** cervical cytology Z-stacks (**11** depth slices each) taken from **611** unique glass slides.
- **Slide-Group Split:** Grouped all stacks from the same glass slide together across **17** pathology classes to ensure zero slide-level data leakage during evaluation.
- **Index Audit:** Created `scripts/verify_dataset.py` to check file paths, stack integrity, and dataset indexing automatically before running experiments.
- **test85 Subset:** Set aside the `test85` benchmark subset for full-reference testing, where every fusion method is scored directly against clean reference targets.
- **Lytro Natural:** Prepared the standard everyday **Lytro** camera dataset (multi-focus **Pairs** with `N = 2` and **Triples** with `N = 3`) to test generalization outside microscopy.

</details>

<details>
<summary><b>Phase 3 — NA-IT2-FIS Method</b> (8 steps: designing the noise-adaptive fuzzy core)</summary>

This is the core algorithm developed in this project—a training-free system that senses how noisy a stack is and adapts pixel by pixel:

- **Impulse Guard:** Flags extreme black-and-white salt-and-pepper noise spikes early and sends an **Impulse Mask** bypass path to zero out their weight during final blending.
- **8-Bin MAD Noise:** Measures image noise across **8** brightness bins using a Median Absolute Deviation estimator, allowing it to handle camera noise whose strength changes from dark to bright areas.
- **Focus & Chroma:** Extracts multi-scale local sharpness cues and color (`Chroma`) information for every slice so real cell boundaries stand out from flat backgrounds.
- **IT2-FIS + Exact KM:** Scores each slice using an Interval Type-2 Fuzzy Inference System with exact Karnik–Mendel type-reduction; on clean stacks its uncertainty band collapses to zero (behaving like a crisp Type-1 fuzzy system), while on noisy stacks the band widens to avoid mistaking noise for focus.
- **4-Rule Supervisor:** Uses four simple fuzzy rules to decide per pixel whether to trust the **sharpest** slice, average the **top-2** slices, or **average all** slices together.
- **Guided Filter:** Smooths the fuzzy weight maps along real cellular edges (scaled automatically by noise level) to prevent glowing halos around cells.
- **DFT Drift Align:** Provides an optional phase-correlation step using the Discrete Fourier Transform to align slightly shifted microscope slices before fusion.
- **Epistemic Map:** Optionally generates a diagnostic uncertainty map highlighting ambiguous regions where the algorithm was less confident, useful for quality inspection.

</details>

<details>
<summary><b>Phase 4 — Benchmarks & Statistics</b> (6 steps: proving improvements are real, not luck)</summary>

Instead of trusting visual impressions alone, we tested every method under realistic degradations and checked whether differences were statistically reliable:

- **5 Test Scenarios:** Evaluated fusion under **Clean**, Gaussian noise (**G10**), camera Poisson–Gaussian noise (**PG**), 1% salt-and-pepper noise (**S&P**), and 1-pixel lateral microscope drift (**Drift**).
- **Full-Ref (test85):** Measured pixel accuracy (**PSNR**, in dB) and structural fidelity (**SSIM**) on the `test85` benchmark subset.
- **Full N=1,159 Run:** Exported lossless PNG All-in-Focus images for all **1,159** stacks and computed edge-transfer sharpness (**Q_ABF**) and mutual information (**MI**).
- **Ablation Studies:** Tested disabling individual pieces of the pipeline to confirm that each component genuinely improves performance.
- **Wilcoxon & Holm:** Ran paired non-parametric Wilcoxon signed-rank tests with Holm–Bonferroni correction across all **1,159** stacks (`scripts/stage5_full_stats.py`) to guard against false positives.
- **Cluster Bootstrap:** Applied **1,000** iterations of slide-cluster bootstrapping to build 95% confidence intervals that properly account for stacks sharing the same glass slide.

</details>

<details>
<summary><b>Phase 5 — AI & Zero-Shot Testing</b> (7 steps: real diagnostic value & everyday photos)</summary>

A sharp picture is only half the story—we checked whether our fused images actually help AI systems diagnose disease accurately, and whether the method works on ordinary photos:

- **ML: 274 Full:** Trained a classical machine-learning ensemble on **274** handcrafted image features for 17-class cytology classification (`scripts/stage5_classify_classical.py`).
- **ML: 166 No-LBP:** Repeated the classical experiment after removing noise-sensitive Local Binary Pattern (`LBP`) texture features, leaving **166** features (`scripts/stage5a_nolbp_full.py`).
- **75 ResNet18 Models:** Fine-tuned **75** `ResNet18` deep learning models on `384×384` images (with scripts supporting both local CUDA GPUs and Google Colab).
- **Domain Shift:** Tested classifiers both on matching image conditions and under **Clean → Noisy** domain shift (trained on clean slides, then suddenly tested on noisy ones).
- **McNemar & OOF:** Checked classification differences with paired McNemar tests and saved out-of-fold probability checkpoints (`.npz`) so every result can be re-checked later.
- **Pareto Frontier:** Plotted visual edge sharpness (`Q_ABF`) against AI accuracy (`Macro-F1`) to show **NA-IT2-FIS** achieves the best balance rather than blurring cells just to resist noise.
- **Zero-Shot Lytro Transfer:** Ran the exact same settings with **zero retuning** on natural **Lytro** camera photos, showing how the sharpness advantage over GFF grows as more focal slices become available (`N = 2, 3` on Lytro vs. `N = 11` on CCCID).

</details>

<details>
<summary><b>Phase 6 — Paper & Final Delivery</b> (8 steps: packaging everything clearly & reproducibly)</summary>

Finally, we turned the code, results, and visual explanations into a clean, well-documented repository that anyone can explore or re-run:

- **300-DPI Assets:** Automated generation of publication-ready figures (`SVG`, `PDF`, `PNG` at 300 DPI) and `LaTeX` tables via `scripts/stage6_paper_assets.py`.
- **IEEE-Format Paper:** Compiled the final paper in IEEE format (`paper/paper.pdf`) together with its editable source (`paper/source/main.tex`).
- **Proposal & Final:** Wrote and archived the initial project proposal and the final technical report inside `docs/`.
- **Weekly Reports:** Organized weekly progress reports in `docs/` to document steady project development over time.
- **Dataset & Method:** Provided step-by-step dataset setup instructions (`data/README.md`) and a plain-language methodology guide for non-specialists.
- **Refs & Disclosures:** Included the full reference list (`REFERENCES.md`), personal contribution report (`CONTRIBUTIONS.md`), and an AI-assisted work disclosure.
- **Reproducibility:** Added configuration files (`configs/baseline.yaml`), a `tests/` directory, and built-in `--selftest` sanity checks across key scripts.
- **GitHub & PR Flow:** Maintained clean branch-and-pull-request version control and created custom vector SVG diagrams (`pipeline_overview.svg` and `project_timeline.svg`) for the homepage.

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
