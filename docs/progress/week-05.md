# Week 05

*(Adjust week number/dates and commit/PR references to match your repository log.)*

## Goals for This Week

- Export the entire `CCCID` dataset (`N = 1,159` stacks, `611` independent slides) grouped cleanly by slide prefix.
- Run paired `Wilcoxon + Holm` statistics and downstream 17-class classification (classical ML + `ResNet18`).

## Work Completed

- Built and ran `scripts/export_cccid_aif.py` with bit-exact `--selftest`, atomic writes, and 5-fold `StratifiedGroupKFold` (`slide_prefix`).
- Completed PNG integrity and slide-leakage audit (`0` leaks detected) via `scripts/stage5_full_stats.py`.
- Trained 5 classical classifiers + `ensemble5` on `274`-dim features (`scripts/stage5_classify_classical.py`).
- Diagnosed `LBP` noise fragility and executed full `166`-dim No-LBP ablation (`scripts/stage5a_nolbp_full.py`).
- Fine-tuned `75` `ResNet18` models (`384x384`, 5 methods × 3 scenarios × 5 folds) via `scripts/stage5b_dl_cccid.py` / `scripts/stage5b_colab.py`.

## Technical Changes

- Added `pack_stage5b_colab.py` for portable GPU training on Colab.
- Saved out-of-fold predictions, probabilities, and `1,000`-iteration slide-cluster bootstrap 95% CIs across all pipelines.

## Experiments

| Experiment | Configuration | Result | Status |
| :--- | :--- | :--- | :--- |
| `EXP-005` | Full `CCCID` AiF export (`1,159 x 3 x 5`) | `17,385` lossless PNGs verified | Complete |
| `EXP-006` | Paired `Wilcoxon + Holm` (`N=1,159`) | `results/cccid_full_n1159_stats.csv` | Complete |
| `EXP-007` | Classical `ensemble5` (`274 w/ LBP`) | C2P: `V5` `0.4976` vs. `GFF` `0.3964` Macro-F1 | Complete |
| `EXP-008` | Classical `ensemble5` (`166 No-LBP`) | C2G: **`0.7028`**, C2P: **`0.6426`** (ranks #1) | Complete |
| `EXP-009` | `ResNet18` (`384x384`, 75 models) | C2P: `0.8389` vs. `GFF` `0.6651` (`+0.1738`) | Complete |

## Problems / Challenges

- `LBP` histograms flipped erratically on flat noisy backgrounds, depressing `Clean -> Noisy` classical Macro-F1; removing 108 `LBP` dims recovered `+0.1450` to `+0.1482` Macro-F1 for `NA-IT2-FIS`.

## Decisions

- Report both `274`-dim full and `166`-dim No-LBP classical results transparently alongside `ResNet18` Pareto trade-offs in `Table III`.

## Work Planned for Next Week

- Run zero-shot `Lytro` generalization, generate all final paper figures/tables, clean local paths, and finalize repository documentation.

## Related GitHub Activity

- Commit: ``8934fca`` — Stage 5 export, stats, classical ML, No-LBP ablation, and `ResNet18`.

## Individual Contributions

| Work Completed | Related PR / Commit |
| :--- | :--- |
| Full `CCCID` export, statistical audit, ML/DL downstream evaluation | ``8934fca`` |
