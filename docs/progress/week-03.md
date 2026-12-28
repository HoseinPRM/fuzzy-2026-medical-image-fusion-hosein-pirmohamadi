# Week 03

*(Adjust week number/dates and commit/PR references to match your repository log.)*

## Goals for This Week

- Benchmark `FBHFM` against non-fuzzy methods (`Averaging`, `DWT`, `GFF`).
- Build and test the first edge-preserving improvement (`Proposed V1`).
- Diagnose failure modes under synthetic camera noise.

## Work Completed

- Implemented `Averaging`, `DWT`, and `GFF` baselines (`src/non_fuzzy_baselines.py`, `scripts/run_benchmark.py`).
- Implemented `ProposedFuzzyGuidedV1` (`src/proposed_fuzzy_guided.py`, `scripts/run_proposed_v1.py`).
- Started systematic noise/sharpness experiments in `notebooks/v2_research_lab.ipynb` comparing `sigma = 0` vs. `sigma = 10`.

## Technical Changes

- Added `Mutual Information (MI)` and Gaussian noise injection helpers in the research notebook.
- Reserved non-overlapping `dev` (`17` stacks, 1/class) and locked `test85` (`85` stacks, 5/class) splits.

## Experiments

| Experiment | Configuration | Result | Status |
| :--- | :--- | :--- | :--- |
| `EXP-002` | Phase 3 non-fuzzy vs. `FBHFM` (17 classes) | `results/tables/phase3_non_fuzzy_benchmark.csv` | Complete |
| `EXP-003` | Phase 4 `Proposed V1` (Pair & 11-Stack) | `results/tables/phase4_proposed_v1_metrics.csv` | Complete |

## Problems / Challenges

- Discovered that `EN`, `SF`, and `AG` artificially *rise* under Gaussian noise (e.g., `SF` on `Guided Filter` rose from `5.46` to `10.85` at `sigma=10`), making raw sharpness metrics misleading for noisy fusion.

## Decisions

- Shift algorithm design to full-reference synthetic evaluation (`PSNR`, `ROI-PSNR`, `SSIM`) on `dev` (`17`) with `test85` locked until final evaluation.

## Work Planned for Next Week

- Design a noise-adaptive Interval Type-2 fuzzy system (`NA-IT2-FIS`) with luminance-adaptive noise estimation, impulse protection, and exact KM type-reduction.

## Related GitHub Activity

- Commit: ``1d4ac20`` — Phase 3–4 benchmarks and `v2_research_lab.ipynb`.

## Individual Contributions

| Work Completed | Related PR / Commit |
| :--- | :--- |
| Benchmarks, `Proposed V1`, and noise metric audit | ``1d4ac20`` |
