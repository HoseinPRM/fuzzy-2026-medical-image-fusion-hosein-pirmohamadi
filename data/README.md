# Dataset Documentation

Large raw datasets are excluded from Git tracking via `.gitignore`.

## Dataset Details

- **Dataset Name:** Cervical Cancer Cell Image Database: Multi-focus Cytology Dataset (CCCID)
- **Original Source:** Zenodo (https://doi.org/10.5281/zenodo.18904734) / F1000Research (Onishi et al., 2026)
- **License:** CC BY 4.0
- **Structure & Content:**
  - Contains **17 cellular pathology classes** (`1.Superficial-Intermediate_Cells` through `17.AC_Adenocarcinoma`).
  - Each specimen consists of an **11-slice focal Z-stack** (`SlideID_(X,Y,0).jpeg` to `SlideID_(X,Y,10).jpeg`) captured across different focal planes.

## Setup Instructions

1. Download the dataset archives from Zenodo (`DOI: 10.5281/zenodo.18904734`).
2. Extract all 17 class folders into `data/raw/`.
