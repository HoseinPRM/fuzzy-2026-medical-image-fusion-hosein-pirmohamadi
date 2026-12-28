# Personal Contribution Summary

**Student:** Hosein Pirmohamadi (404123100)  
**GitHub:** [@HoseinPRM](https://github.com/HoseinPRM)

This is an **individual course project**. All research design, code implementation, experimental execution, statistical auditing, visualizations, and documentation were performed by Hosein Pirmohamadi (with AI-assisted work disclosed transparently in [docs/ai-usage.md](docs/ai-usage.md)).

## Main Responsibilities

- Literature review and dataset indexing/auditing (`CCCID`, `1,159` stacks / `611` slides; `Lytro`, `20` pairs + `4` triples).
- Implementation of Phase 1–4 baselines (`FBHFM`, `Averaging`, `DWT`, `GFF`, `Proposed V1`) and Phase 5 competitors (`PCA`, `Haar DWT`, `LP`, `MSMG-CV`, `GFF`).
- Design, implementation, and locking of the proposed **`NA-IT2-FIS` (`V5-Final`)** algorithm in `src/v5_it2_fis.py` (`Impulse Guard`, 8-bin luminance-adaptive `MAD`, adaptive `FOU`, exact `KM` reduction, 4-rule fuzzy supervisor, noise-scaled guided filtering, and optional DFT alignment).
- Full-dataset AiF export (`1,159 x 3 x 5` lossless PNGs) with bit-exact `--selftest` verification and atomic resume checkpoints.
- Downstream 17-class classification (`5-fold StratifiedGroupKFold` on `slide_prefix`): classical 5-model ensembles (`274`-dim full & `166`-dim No-LBP ablation) and `75` fine-tuned `ResNet18` models.
- Zero-shot `Lytro` generalization evaluation and paired statistical validation (`Wilcoxon`, `McNemar`, `Holm–Bonferroni`, `1,000`-iteration slide-cluster bootstrap).
- Automated generation of publication-ready figures (`SVG/PDF/PNG` at 300 DPI) and LaTeX tables, plus final technical report, IEEE paper, and plain-language repository documentation.

## Important Issues

*(Update with real GitHub Issue numbers if created on the repository.)*
- `[Optional]` Issue #1: Clean hard-coded local paths and update `requirements.txt`
- `[Optional]` Issue #2: Complete final documentation (`README.md`, `methodology.md`, `final_report.md`, `ai-usage.md`, weekly logs)

## Important Pull Requests

*(Update with real GitHub PR numbers if submitting final branches via PRs.)*
- `[Optional]` PR #1: Add `NA-IT2-FIS` core, full CCCID/Lytro pipelines, and clean local paths
- `[Optional]` PR #2: Add complete documentation, experiment traceability, and paper assets

## Important Commits

- `f8cf1e1`: `feat: add NA-IT2-FIS core, full CCCID/Lytro pipelines, and clean local paths`
- `8934fca`: `exp: add CCCID full metrics, ML/DL/Lytro results, and publication assets`
- `(final docs commit)`: `docs: finalize README, methodology, report, guides, and weekly logs`
- `33c03d1`: `paper: add final IEEE paper PDF and LaTeX source files`

## Contribution Description

Over the course of the semester, I built a complete, reproducible multi-focus medical image fusion pipeline from an initial `FBHFM` baseline up to the finalized `NA-IT2-FIS` architecture. By diagnosing why sharpness-seeking methods collapse under camera noise (high-frequency noise amplification) while averaging methods blur diagnostic cell boundaries, I formulated a training-free noise-adaptive Interval Type-2 fuzzy system that operates cleanly on uncorrupted stacks and smoothly adapts per pixel under Gaussian, Poisson–Gaussian, impulse, and lateral-drift perturbations. I verified every module via ablation, validated statistical significance across 1,159 CCCID stacks (grouped strictly by slide prefix, plus zero-shot Lytro testing), uncovered the noise fragility of `LBP` texture descriptors in downstream classical ML classification, and authored the publication figures, final technical report, and plain-language guides.
