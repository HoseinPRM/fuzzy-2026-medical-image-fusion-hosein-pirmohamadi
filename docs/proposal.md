# Project Proposal

## 5.1 Problem

Optical microscopy of cytological specimens suffers from a narrow depth-of-field (DoF), capturing only a subset of cellular structures in sharp focus per focal plane.

## 5.2 Motivation

Multi-focus image fusion (MFIF) synthesizes a single all-in-focus image from a Z-stack of partially focused microscopic slices using an interpretable fuzzy logic framework.

## 5.3 Research Question

Can an enhanced fuzzy logic-based multi-focus image fusion framework—combining hybrid local focus measures (Energy of Laplacian and Spatial Frequency) with edge-preserving weight refinement—outperform standard fuzzy (FBHFM) and spatial/transform baselines on real multi-focus cervical cytology Z-stacks (CCCID)?

## 5.4 Proposed Method

1. **Feature Extraction:** Compute local Energy of Laplacian (EOL) and Spatial Frequency (SF) across focal slices.
2. **Fuzzy Inference System:** Fuzzify local focus features using tailored membership functions and apply a fuzzy rule base to estimate focus weights.
3. **Weight Refinement:** Apply edge-preserving filtering (Guided Filter) to eliminate halo artifacts around cell boundaries.

## 5.5 Dataset

- **Name:** Cervical Cancer Cell Image Database: Multi-focus Cytology Dataset (CCCID)
- **Source:** Zenodo (`10.5281/zenodo.18904734`), Onishi et al. (2026)
- **Size & Format:** 17 cell categories, JPEG Z-stacks with 11 focal slices (`Z = 0..10`) per specimen.

## 5.6 Evaluation

Reference-free and input-to-output metrics: Entropy (EN), Spatial Frequency (SF), Average Gradient (AG), Standard Deviation (SD), and Edge Preservation Index ($Q^{AB/F}$).

## 5.7 Initial References

See [REFERENCES.md](../REFERENCES.md) for full bibliographic details.
