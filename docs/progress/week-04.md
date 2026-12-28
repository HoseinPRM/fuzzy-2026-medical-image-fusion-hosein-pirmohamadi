# Week 04

*(Adjust week number/dates and commit/PR references to match your repository log.)*

## Goals for This Week

- Develop, ablate, and lock the final **`NA-IT2-FIS` (`V5-Final`)** module.
- Benchmark against 5 training-free competitors on the locked `test85` split across 5 perturbation scenarios.

## Work Completed

- Implemented and locked `src/v5_it2_fis.py` (`Impulse Guard`, 8-bin luminance-adaptive `MAD`, SNR-gated opponent chroma cues, adaptive `FOU`, exact `KM` type-reduction, 4-rule fuzzy supervisor, noise-scaled guided filter, and optional DFT phase-correlation alignment).
- Evaluated `PCA`, `Haar DWT`, `LP`, `MSMG-CV`, `GFF`, `V5-Final`, and `V5-Final+Align` on locked `test85`.
- Completed module-wise ablation across `Chroma-SNR`, Type-1 vs. `Nie–Tan` vs. exact `KM`, `Impulse Guard`, and `DFT Alignment`.

## Technical Changes

- Saved locked reference splits and checksums in `notebooks/_tmp_outputs/locked_splits_and_ref.json`.
- Exported `test85` and `dev` ablation CSVs (`Table I` & `Table II` inputs).

## Experiments

| Experiment | Configuration | Result | Status |
| :--- | :--- | :--- | :--- |
| `EXP-004` | `test85` benchmark (`Clean`, `G10`, `PG`, `S&P 1%`, `Drift 1px`) | Clean `56.50` / G10 `35.88` / PG `33.81` / S&P `51.34` / Drift+Align `45.85` dB | Complete |
| `EXP-004` | Ablation: `Impulse Guard` on `S&P 1%` (`test85`) | `21.83 -> 51.34 dB` (`+29.51 dB`) | Complete |
| `EXP-004` | Ablation: Exact `KM` vs. T1 / Nie–Tan (`dev`) | Higher SSIM (`0.8702` G10, `0.7976` PG) + $u_{\mathrm{epi}}$ map | Complete |

## Problems / Challenges

- Fixed global noise estimation under-estimated noise in bright cell regions under Poisson–Gaussian noise; replaced with 8-bin luminance-adaptive linear variance estimation.

## Decisions

- Freeze all `NA-IT2-FIS` hyperparameters before scaling to full `CCCID` (`N=1,159`) and external `Lytro` testing.

## Work Planned for Next Week

- Export all `1,159 x 3 x 5` All-in-Focus PNGs, run full paired statistics, and execute downstream 17-class ML & `ResNet18` evaluations.

## Related GitHub Activity

- Commit: ``f8cf1e1`` — `src/v5_it2_fis.py` and `test85` benchmarks.

## Individual Contributions

| Work Completed | Related PR / Commit |
| :--- | :--- |
| `NA-IT2-FIS` architecture, `test85` benchmark & ablations | ``f8cf1e1`` |
