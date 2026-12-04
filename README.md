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
| Literature Review | In Progress |
| Dataset Preparation | In Progress |
| Baseline | In Progress |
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
