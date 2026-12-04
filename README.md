# Fuzzy Logic-Based Multi-Focus Image Fusion for Microscopic Cellular Stacks (CCCID)

A modular, reproducible research pipeline for **All-in-Focus (AiF)** reconstruction of multi-focus microscopic Z-stacks using Fuzzy Inference Systems (FIS) and edge-preserving weight refinement.

---

## 1. Problem Overview & Dataset
In bright-field optical microscopy, limited depth-of-field prevents capturing both the **cell nucleus** and **outer membrane/cytoplasm** sharply in a single focal plane. Using the **Cervical Cell Classification Image Dataset (CCCID)**—comprising 1,159 multi-focus Z-stacks across 17 pathology classes (11 focal planes per stack, `Z = 0..10`)—this repository benchmarks classical non-fuzzy methods, fuzzy baseline fusion (`FBHFM`), and an iterative **Proposed Fuzzy-Guided (`V1`)** enhancement.

![Z-Stack Focus Profile](results/figures/visualization_suite/01_zstack_focus_profile.png)

---

## 2. Repository Architecture

```text
fuzzy-2026-medical-image-fusion-hosein-pirmohamadi/
├── configs/
│   └── baseline.yaml               # Hyperparameters for FBHFM & evaluation
├── data/
│   ├── raw/                        # CCCID Z-stack folders (ignored in Git)
│   └── processed/                  # Cached dataset index & local feature maps
├── docs/                           # Literature review & dataset documentation
├── results/
│   ├── figures/
│   │   ├── baseline_fbhfm/         # Qualitative outputs for FBHFM baseline
│   │   ├── visualization_suite/    # Z-stack profiles, fuzzy weight maps & ROIs
│   │   ├── phase3_benchmark/       # Non-fuzzy vs. fuzzy comparative plots
│   │   └── phase4_proposed_v1/     # Experimental V1 visual & metric comparisons
│   └── tables/                     # CSV metric logs across all 17 pathology classes
├── scripts/
│   ├── run_baseline.py             # Phase 2: FBHFM fuzzy baseline evaluation
│   ├── visualize_baseline.py       # Scientific visualization suite generator
│   ├── run_benchmark.py            # Phase 3: Non-fuzzy vs. fuzzy benchmarking
│   └── run_proposed_v1.py          # Phase 4: Experimental Proposed V1 evaluation
└── src/
    ├── dataset.py                  # CCCID Z-stack loader & complementary plane selector
    ├── metrics.py                  # No-reference fusion metrics (EN, SF, AG, SD, Q_ABF)
    ├── fuzzy_baseline.py           # Mamdani/Sugeno-style FBHFM implementation
    ├── non_fuzzy_baselines.py      # Pixel Averaging, Haar DWT, and Guided Filter (GFF)
    ├── proposed_fuzzy_guided.py    # Experimental V1 (Sparsity-aware FIS + Guided Filter)
    └── visualization.py            # High-DPI plotting & 3x zoomed ROI comparison tools