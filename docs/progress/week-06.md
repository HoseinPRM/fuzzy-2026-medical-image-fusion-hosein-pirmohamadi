# Week 06

*(Adjust week number/dates and commit/PR references to match your repository log.)*

## Goals for This Week

- Evaluate zero-shot cross-domain generalization on natural `Lytro` images (no retuning).
- Generate publication-ready vector/raster figures and LaTeX tables.
- Clean repository paths and finalize all required documentation per course guidelines.

## Work Completed

- Executed `scripts/stage5c_lytro_eval.py` across `20` focal pairs (`N = 2`) and `4` triple series (`N = 3`) under 4 noise scenarios.
- Generated 7 final figures (`SVG/PDF/PNG` at 300 DPI) and 4 CSV/LaTeX tables (`scripts/stage6_paper_assets.py`, `scripts/update_fig2a_fig4.py`).
- Cleaned hard-coded local paths (`E:\`, `C:\`), removed `.bak` backup files, and updated `requirements.txt`.
- Finalized `README.md`, `docs/methodology.md`, `data/README.md`, `results/README.md`, `REFERENCES.md`, `CONTRIBUTIONS.md`, `docs/ai-usage.md`, `docs/final_report.md`, and weekly progress logs.

## Technical Changes

- Added `lightgbm`, `xgboost`, `scikit-learn`, `threadpoolctl`, `torch`, and `torchvision` to `requirements.txt`.
- Standardized naming across README, methodology, figures, and tables (`NA-IT2-FIS`).

## Experiments

| Experiment | Configuration | Result | Status |
| :--- | :--- | :--- | :--- |
| `EXP-010` | Zero-shot `Lytro` (`20` pairs, `4` triples) | Clean/S&P $\hat{\sigma}_Y < 0.5$; S&P `+0.0808` / `+0.0934` $Q_{\mathrm{ABF}}$ vs. `GFF` | Complete |
| `EXP-011` | Publication assets generation | 7 figures (`SVG/PDF/PNG`) & 4 tables (`CSV/TEX`) | Complete |

## Problems / Challenges

- Initial scripts contained local Windows paths (`E:\...`) and draft backup files (`.bak`); cleaned for cross-platform reproducibility.

## Decisions

- Keep legacy Phase 1–4 scripts and `docs/proposal.md` intact to document the complete iterative engineering history.

## Work Planned for Next Week

- Verify `paper/paper.pdf` + LaTeX source upload, confirm TA access (`@aalotfi2001`), and complete final submission checklist.

## Related GitHub Activity

- Commit: ``33c03d1`` — Zero-shot `Lytro`, paper assets, path cleanup, and final documentation.

## Individual Contributions

| Work Completed | Related PR / Commit |
| :--- | :--- |
| Zero-shot `Lytro`, paper figures/tables, repository cleanup & full docs | ``33c03d1`` |
