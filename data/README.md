# Dataset Documentation & Setup

Large raw datasets and exported image caches are excluded from Git tracking via `.gitignore`. Follow the instructions below to download and organize both datasets used in this project.

---

## 1. Primary Dataset: CCCID (Cervical Cytology Multi-Focus Z-Stacks)

- **Name:** Dataset of multi-focus (Z-stack) images derived from liquid-based cervical cancer cytology specimens (**CCCID**)
- **Authors / Source:** Onishi et al. (2026), *F1000Research* 15:502
- **Download (Zenodo):** https://doi.org/10.5281/zenodo.18904734
- **License:** See the official Zenodo record above for current license and usage terms.
- **Size & Contents:**
  - **1,159** multi-focus Z-stacks across **17** pathology classes
  - **611** independent glass slides (grouped by `slide_prefix` to prevent data leakage)
  - **11** focal planes per stack (`Z = 0..10`), RGB microscopy images

### Preprocessing & Splits
1. Indexing is performed and cached automatically by `scripts/verify_dataset.py` into `data/processed/cccid_index.json`.
2. **Development & Locked Benchmark Splits** (stored in `notebooks/_tmp_outputs/locked_splits_and_ref.json`):
   - `dev`: 17 stacks (1 per class) used during algorithm design and ablation tuning.
   - `test85`: 85 held-out stacks (5 per class) reserved for final full-reference benchmarking (`Table I`).
3. **Full-Dataset Downstream Classification Splits** (generated deterministically by `scripts/export_cccid_aif.py` into `data/processed/cccid_aif/manifest.csv`):
   - **5-fold `StratifiedGroupKFold`** (`random_state=42`) grouped strictly by `slide_prefix` (**0** slide leakage across folds).
   - Exported All-in-Focus (`AiF`) lossless PNGs are `384x384` RGB under `clean`, `gauss10` ($\sigma=10$), and `poisson_gauss` (`gain=1.0`, `read_sigma=3.0`) noise scenarios across 5 methods (`center_z5`, `averaging`, `pca`, `gff`, `v5_final`).
   - *(For Google Colab GPU training, `scripts/pack_stage5b_colab.py` packs lossless per-scenario ZIPs with optional downsampling; the final reported `ResNet18` results use full `384x384` PNGs.)*

---

## 2. External Generalization Dataset: Lytro (Natural Multi-Focus Images)

- **Name:** Lytro Multi-Focus Image Fusion Benchmark Dataset (natural scenes)
- **Usage:** Zero-shot cross-domain evaluation (`scripts/stage5c_lytro_eval.py`) using locked `NA-IT2-FIS` parameters with **no retuning**.
- **License:** Refer to the original Lytro dataset distribution terms (see [REFERENCES.md](../REFERENCES.md)).
- **Contents:**
  - **20** two-image focal pairs (`lytro-01..20-A/B.jpg`)
  - **4** three-image focal series (`Triple Series/lytro-01..04-A/B/C.jpg`)
- **Placement:** Place `archive.zip` (or the extracted `.jpg` folders) inside `data/external/lytro/`. `stage5c_lytro_eval.py` reads directly from `archive.zip` if present.

---

## 3. Expected Directory Structure

```text
data/
├── README.md
├── raw/                             # Extracted CCCID class folders (17 pathology classes)
├── external/
│   └── lytro/
│       └── archive.zip              # Lytro pairs & triple series (or extracted JPGs)
├── processed/
│   ├── cccid_index.json             # Built by scripts/verify_dataset.py
│   ├── feature_cache/               # Optional Phase 1-4 FBHFM feature cache
│   ├── cccid_aif/                   # Built by scripts/export_cccid_aif.py
│   │   ├── manifest.csv             # 1,159 stacks, slide_prefix, 5-fold assignments
│   │   ├── cccid_full_metrics.csv   # No-reference metrics (1,159 x 3 x 5)
│   │   ├── _features/               # Cached 274-dim classical feature matrices (.npy)
│   │   ├── clean/
│   │   ├── gauss10/
│   │   └── poisson_gauss/
│   └── lytro_fused/                 # Built by scripts/stage5c_lytro_eval.py --save-images
└── splits/                          # (Splits are recorded in manifest.csv & locked_splits_and_ref.json)
```
