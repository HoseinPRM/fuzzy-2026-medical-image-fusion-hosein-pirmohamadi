# Week 02

*(Adjust week number/dates and commit/PR references to match your repository log.)*

## Goals for This Week

- Index and verify the full `CCCID` Z-stack dataset (`1,159` stacks, `17` classes).
- Implement and evaluate the primary fuzzy baseline (`FBHFM`).
- Build visual inspection tools (focus profiles, fuzzy weight maps, zoomed ROIs).

## Work Completed

- Implemented dataset indexing/caching (`src/dataset.py`, `scripts/verify_dataset.py`).
- Implemented the hybrid fuzzy baseline `FBHFM` (`src/fuzzy_baseline.py`, `scripts/run_baseline.py`, `configs/baseline.yaml`).
- Created visualization suite (`scripts/visualize_baseline.py`) covering focal profile and cell boundary inspection.

## Technical Changes

- Added JSON index caching (`data/processed/cccid_index.json`) for fast repeated loading.
- Added reference-free fusion metrics (`EN`, `SF`, `AG`, `SD`, `Q_ABF`) in `src/metrics.py`.

## Experiments

| Experiment | Configuration | Result | Status |
| :--- | :--- | :--- | :--- |
| `EXP-001` | `FBHFM` baseline (17-class sample, Pair & 11-Stack) | Saved in `results/tables/baseline_fbhfm_metrics.csv` | Complete |

## Problems / Challenges

- Initial evaluation relied on small 17-stack clean samples without slide-level grouping or noisy test conditions.

## Decisions

- Preserve `EXP-001` and `docs/proposal.md` as the baseline audit trail before exploring improved fuzzy architectures.

## Work Planned for Next Week

- Implement classical non-fuzzy baselines (`Averaging`, `DWT`, `GFF`) and initial edge-preserving fuzzy model (`Proposed V1`).

## Related GitHub Activity

- Commit: ``ba5513a`` — Phase 1–2 dataset & `FBHFM` baseline setup.

## Individual Contributions

| Work Completed | Related PR / Commit |
| :--- | :--- |
| `CCCID` indexing & `FBHFM` baseline implementation | ``ba5513a`` |
