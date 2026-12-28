# Results & Experiment Traceability

This file maps every major experiment ID, generated CSV table, statistical audit, and publication figure in `results/` directly to the script and configuration that produced it.

*(Note: In earlier CSV files and logs, `NA-IT2-FIS` is labeled `v5_final` / `V5-Final`—these refer to the exact same locked algorithm in `src/v5_it2_fis.py`.)*

---

## 1. Experiment Tracking Table

| Exp ID | Stage / Description | Script / Notebook | Dataset / Split | Seed | Key Result / Output |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `EXP-001` | Fuzzy baseline (`FBHFM`, pair & 11-stack) | `scripts/run_baseline.py` (`configs/baseline.yaml`) | `CCCID` 17-class sample | 42 | `results/tables/baseline_fbhfm_metrics.csv` |
| `EXP-002` | Phase 3 benchmark (Avg, DWT, GFF vs. FBHFM) | `scripts/run_benchmark.py` | `CCCID` 17-class sample | 42 | `results/tables/phase3_non_fuzzy_benchmark.csv` |
| `EXP-003` | Phase 4 Proposed Fuzzy-Guided (`V1`) | `scripts/run_proposed_v1.py` | `CCCID` 17-class sample | 42 | `results/tables/phase4_proposed_v1_metrics.csv` |
| `EXP-004` | Noise/sharpness research & `dev17` ablations | `notebooks/v2_research_lab.ipynb` | `CCCID dev` (17) & `test85` (85) | 42 | `notebooks/_tmp_outputs/*.csv` (`Table I` & `II`) |
| `EXP-005` | Full `CCCID` AiF export & no-ref metrics | `scripts/export_cccid_aif.py` | `CCCID` full (`N=1,159`) | 60000+/70000+ | `data/processed/cccid_aif/cccid_full_metrics.csv` |
| `EXP-006` | Paired `Wilcoxon + Holm` stats & PNG audit | `scripts/stage5_full_stats.py` | `CCCID` full (`N=1,159`) | 42 | `results/cccid_full_n1159_stats.csv` |
| `EXP-007` | Classical ML (274 features w/ LBP, 5 models + `ensemble5`) | `scripts/stage5_classify_classical.py` | `CCCID` (`611` slides, 5-fold) | 42 | `results/stage5_classical_summary.csv`, `*_stats.csv` |
| `EXP-008` | Classical ML ablation (166 No-LBP features) | `scripts/stage5a_nolbp_full.py` | `CCCID` (`611` slides, 5-fold) | 42 | `results/stage5a_nolbp_summary.csv`, `*_stats.csv` |
| `EXP-009` | Deep learning downstream (75 `ResNet18` models, `384x384`) | `scripts/stage5b_dl_cccid.py` / `stage5b_colab.py` | `CCCID` (`611` slides, 5-fold) | 42+ | `results/stage5b_resnet18_summary.csv`, `*_stats.csv` |
| `EXP-010` | Zero-shot cross-domain evaluation (no retuning) | `scripts/stage5c_lytro_eval.py` | `Lytro` (20 pairs, 4 triples) | 80000+/90000+/95000+ | `results/stage5c_lytro_results.csv`, `*_v5_diag.csv`, `*_pair2_stats.csv` |
| `EXP-011` | Publication figures & LaTeX tables generator | `scripts/stage6_paper_assets.py` | Outputs of `EXP-004..010` | 42 | `results/paper_assets/figures/*`, `tables/*` |

*(For exact commit SHAs linked to each milestone, inspect `git log --oneline`.)*

---

## 2. Highlights of Reported Numbers (Verified from `results/paper_assets/tables/`)

### Table I — `CCCID test85` Full-Reference Benchmark (`EXP-004`)
- **Clean:** `NA-IT2-FIS` (`56.50 dB` / `0.9994` SSIM) matches `GFF` (`56.53 dB` / `0.9992`).
- **Gauss10:** `NA-IT2-FIS` (`35.88 dB` / `0.8703`) beats `GFF` (`33.00 dB` / `0.7785`) by **`+2.87 dB`**.
- **Poisson–Gauss:** `NA-IT2-FIS` (`33.81 dB` / `0.7921`) beats `GFF` (`30.65 dB` / `0.6638`) by **`+3.16 dB`**.
- **S&P 1%:** `NA-IT2-FIS` (`51.34 dB` / `0.9904`) beats `GFF` (`22.81 dB` / `0.3829`) by **`+28.53 dB`**.
- **Drift 1px:** `NA-IT2-FIS+Align` (`45.85 dB` / `0.9920`) gains **`+5.63 dB`** over unaligned (`40.21 dB`).

### Table II — Component-Wise Ablation (`EXP-004`)
- **Chroma-SNR (`Clean dev`):** `+0.25 dB` PSNR (`56.81 -> 57.06 dB`).
- **Exact KM vs. Crisp Type-1 / Nie–Tan (`dev`):** Higher SSIM under both `Gauss10` (`0.8702` vs. `0.8649` / `0.8649`) and `Poisson–Gauss` (`0.7976` vs. `0.7906` / `0.7914`), plus produces epistemic uncertainty maps $u_{\mathrm{epi}}$.
- **Impulse Guard (`S&P 1% test85`):** `+29.51 dB` PSNR (`21.83 -> 51.34 dB`).
- **DFT Alignment (`Drift 1px test85`):** `+5.63 dB` PSNR (`40.21 -> 45.85 dB`).

### Table III — Downstream 17-Class Classification (`EXP-007`, `EXP-008`, `EXP-009`)
- **Classical Ensemble (`274 w/ LBP`):** `NA-IT2-FIS` leads `Matched: Gauss10` (`0.7869`) and `Matched: Poisson-G.` (`0.7741`), as well as `Clean -> Poisson-G.` (`0.4976`).
- **Classical Ensemble (`166 No-LBP`):** Dropping noisy `LBP` features lifts `NA-IT2-FIS` to **`0.7028`** (`Clean -> Gauss10`, `+0.0771` vs. `GFF`) and **`0.6426`** (`Clean -> Poisson-G.`, `+0.0945` vs. `GFF`), leading all methods across both domain shifts.
- **`ResNet18` (`384x384`):** Under `Clean -> Noisy`, `NA-IT2-FIS` retains **98.0%** (`Gauss10`: `0.8733` vs. `0.8911`) and **96.3%** (`Poisson-G.`: `0.8389` vs. `0.8714`) of `Averaging`'s Macro-F1 while outperforming `GFF` by **`+0.0879`** and **`+0.1738`**, respectively.

### Table IV — Zero-Shot `Lytro` Generalization (`EXP-010`)
- On `Clean` and `S&P 1%`, `NA-IT2-FIS` automatically keeps `sigma_y < 0.5` (`0.31–0.37`), `w_wta ≈ 1.0`, and `u_epi ≈ 0.0`, preserving `GFF`-level sharpness on clean images and outperforming `GFF` under `S&P 1%` (`+0.0808` $Q_{\mathrm{ABF}}$ on pairs, `+0.0934` on triples).
- Under `Gauss10` and `Poisson–Gauss`, `NA-IT2-FIS` activates its FOU (`u_epi = 0.095–0.182`), beating both `GFF` and `PCA` on $Q_{\mathrm{ABF}}$ across pairs and triples.

---

## 3. Paper Assets Directory Map (`results/paper_assets/`)

### Figures (`results/paper_assets/figures/` — SVG, PDF, PNG at 300 DPI)
| File Stem | Description | Source Experiments |
| :--- | :--- | :--- |
| `fig1_architecture` | Two-stage `NA-IT2-FIS` architecture diagram | System diagram (`src/v5_it2_fis.py`) |
| `fig2a_it2_mfs` | Clean Type-1 vs. noisy IT2 membership functions & FOU | `src/v5_it2_fis.py` (`_it2_trapmf`) |
| `fig2b_supervisor_surface` | 3D fuzzy supervisor control surface (`w_wta`) | `src/v5_it2_fis.py` |
| `fig2c_diagnostic_maps` | Real `CCCID` output, $u_{\mathrm{epi}}$, `w_wta`, `w_all` maps | Representative `test85` stack |
| `fig3_cccid_qualitative` | Qualitative comparison across 4 scenarios w/ zoom inset | Representative `test85` stack |
| `fig4_pareto_and_domain_shift` | ResNet18 Pareto frontier & cross-domain bars (95% CI) | `EXP-006`, `EXP-007`, `EXP-008`, `EXP-009` |
| `fig5_lytro_and_scaling` | Zero-shot `Lytro` visuals & multi-source gain vs. $N$ | `EXP-006`, `EXP-010` |

*(Note: `scripts/update_fig2a_fig4.py` applies final layout polish to `fig2a_it2_mfs` and `fig4_pareto_and_domain_shift`.)*

### Tables (`results/paper_assets/tables/` — CSV & LaTeX `.tex`)
- `table1_test85_benchmark.{csv,tex}` $\leftarrow$ `EXP-004`
- `table2_ablation.{csv,tex}` $\leftarrow$ `EXP-004`
- `table3_downstream_classification.{csv,tex}` $\leftarrow$ `EXP-007`, `EXP-008`, `EXP-009`
- `table4_lytro_zeroshot.{csv,tex}` $\leftarrow$ `EXP-010`
