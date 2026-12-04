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
| :--- | :--- |
| Literature Review | In Progress |
| Dataset Preparation | In Progress |
| Baseline | In Progress |
| Proposed Method | In Progress (V1) |
| Experiments | In Progress |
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

## Scientific Pipeline & Repository Structure

### End-to-End Processing Pipeline
```mermaid
flowchart LR
    A[("CCCID Z-Stacks<br/>(11 Focal Planes)")] --> B["Focal Plane<br/>Selection"]
    B --> C1["Fuzzy Baseline<br/>(FBHFM)"]
    B --> C2["Non-Fuzzy<br/>(Avg / DWT / GFF)"]
    B --> C3["Proposed V1<br/>(Sparsity + Guided)"]
    C1 & C2 & C3 --> D["No-Reference Metrics<br/>(EN, SF, AG, SD, Q_ABF)"]
    D --> E(["All-in-Focus Image<br/>& ROI Analysis"])
    style A fill:#f3e8ff,stroke:#7e22ce,stroke-width:1.5px
    style C3 fill:#dbeafe,stroke:#1d4ed8,stroke-width:2px
    style E fill:#dcfce7,stroke:#15803d,stroke-width:1.5px
```

### Repository Structure
```text
fuzzy-2026-medical-image-fusion-hosein-pirmohamadi/
├── configs/          # Hyperparameters & experiment settings (baseline.yaml)
├── data/             # CCCID dataset & cached local focus features
├── docs/             # Literature review & dataset documentation
├── results/          # Exported CSV tables & 300-DPI comparison figures
├── scripts/          # Reproducible runners (baseline, benchmark, proposed_v1, visualize)
└── src/              # Core modules (dataset, metrics, fuzzy_baseline, non_fuzzy, proposed_v1)
```

---


