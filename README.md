# Fuzzy Logic-Based Multi-Focus Image Fusion for Medical Imaging Applications

## Student Information

| Name | Student ID | GitHub Username |
|---|---|---|
| Hosein Pirmohamadi | 404123100 | [@HoseinPRM](https://github.com/HoseinPRM) |

## Project Summary

Multi-focus image fusion combines multiple images of the same scene taken with different focal settings into a single, fully focused image. In medical microscopy (such as liquid-based cytology), depth-of-field limitations cause parts of a cell specimen to appear blurred across individual focal planes. This project proposes a fuzzy logic-based multi-focus image fusion framework implemented in Python and evaluated on the real microscopic Z-stack dataset **CCCID**.

## Project Objectives

- Complete literature review on fuzzy logic-based multi-focus medical image fusion (FBHFM, IFS, MFusionJ).
- Prepare and structure the CCCID multi-focus cytology Z-stack dataset.
- Implement the baseline fuzzy image fusion method (FBHFM) and classical baselines in Python.
- Develop the proposed enhanced fuzzy logic fusion method with edge-preserving refinement.
- Evaluate and compare results using quantitative metrics (EN, SF, AG, SD, $Q^{AB/F}$) and visual inspection.

## Project Status

| Component | Status |
|---|---|
| Literature Review | Completed |
| Dataset Preparation | Completed |
| Baseline | Completed |
| Proposed Method | Not Started |
| Experiments | Not Started |
| Final Paper | Not Started |

## Repository Navigation

- [Project Proposal](docs/proposal.md)
- [Progress Reports](docs/progress/)
- [References](REFERENCES.md)
- [Results](results/)
- [Contribution Report](CONTRIBUTIONS.md)
- [Final Paper](paper/paper.pdf)

## Installation

1. Clone the repository: `git clone [https://github.com/HoseinPRM/fuzzy-2026-medical-image-fusion-hosein-pirmohamadi.git](https://github.com/HoseinPRM/fuzzy-2026-medical-image-fusion-hosein-pirmohamadi.git)`
2. Create virtual environment: `python -m venv .venv` and activate `.venv\Scripts\activate`
3. Install dependencies: `pip install -r requirements.txt`

## How to Run

1. Run fusion: `python scripts/run_fusion.py --config configs/baseline.yaml`
2. Run evaluation: `python scripts/evaluate.py --config configs/baseline.yaml`

## Expected Output

- Fused cellular images saved in `results/figures/`
- Quantitative evaluation metrics exported to `results/tables/`
- Execution logs saved in `results/logs/`

---

## Problem Overview & Focal Profile

In bright-field optical microscopy, limited depth-of-field prevents capturing both the **cell nucleus** and **outer membrane/cytoplasm** sharply in a single focal plane. Using the **Cervical Cell Classification Image Dataset (CCCID)**—comprising 1,159 multi-focus Z-stacks across 17 pathology classes (11 focal planes per stack, `Z = 0..10`)—this repository benchmarks classical non-fuzzy methods, fuzzy baseline fusion (`FBHFM`), and an iterative **Proposed Fuzzy-Guided (`V1`)** enhancement.

![Z-Stack Focus Profile](results/figures/visualization_suite/01_zstack_focus_profile.png)

---

## Pipeline & Repository Architecture

```mermaid
flowchart LR
    A[("CCCID Z-Stacks<br/>(17 Classes × 11 Planes)")] --> B["src/dataset.py<br/>Stack Loader & Plane Selector"]
    B --> C1["src/fuzzy_baseline.py<br/>FBHFM Baseline"]
    B --> C2["src/non_fuzzy_baselines.py<br/>Avg / DWT / Guided Filter"]
    B --> C3["src/proposed_fuzzy_guided.py<br/>Proposed Fuzzy-Guided V1"]
    C1 & C2 & C3 --> D["src/metrics.py<br/>EN, SF, AG, SD, Q_ABF"]
    D --> E["src/visualization.py<br/>Focus Curves & 3x ROI Plots"]
```

| Directory / Module | Role in Pipeline |
| :--- | :--- |
| **`configs/baseline.yaml`** | Hyperparameters for fuzzy membership functions, window sizes, and evaluation settings. |
| **`src/dataset.py`** | Indexed Z-stack loader for CCCID (`11 × 384 × 384`) and complementary focal plane selector. |
| **`src/fuzzy_baseline.py`** | Baseline Fuzzy-Based Hybrid Focus Value Estimation (`FBHFM`) using local `EOL` and `SF`. |
| **`src/non_fuzzy_baselines.py`** | Classical and edge-preserving non-fuzzy benchmarks (`Averaging`, `Haar DWT`, `Guided Filter`). |
| **`src/proposed_fuzzy_guided.py`** | Experimental `V1` combining sparsity-aware fuzzy rules with guided filter weight refinement. |
| **`src/metrics.py` & `visualization.py`** | No-reference fusion quality metrics (`EN`, `SF`, `AG`, `SD`, `Q_ABF`) and 300-DPI diagnostic plots. |
| **`scripts/`** | Reproducible experiment runners (`run_baseline.py`, `visualize_baseline.py`, `run_benchmark.py`, `run_proposed_v1.py`). |
| **`results/`** | Exported CSV metric tables and high-resolution visual comparison figures across all phases. |

---


