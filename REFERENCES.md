# References

All academic papers, datasets, and software libraries used in this project are documented below.

## 1. Baseline & Related Research Papers

### Paper 1 (Primary Fuzzy Baseline)
- **Title:** Fuzzy Based Hybrid Focus Value Estimation for Multi Focus Image Fusion (FBHFM)
- **Year:** 2022
- **Venue:** Computers, Materials & Continua (CMC), Vol. 71, No. 1
- **URL:** https://www.techscience.com/cmc/v71n1/45373/html
- **How this reference was used:** Primary baseline method. Used for hybrid local focus measurement (Energy of Laplacian + Spatial Frequency) and trapezoidal fuzzy membership rule-based inference.

### Paper 2 (Intuitionistic Fuzzy Medical Reference)
- **Title:** An Improved Multimodal Medical Image Fusion Approach Using Intuitionistic Fuzzy Set (IFS)
- **Year:** 2023
- **Venue:** PubMed Central (PMC)
- **URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC10378297/
- **How this reference was used:** Reference for handling boundary uncertainty in medical images and non-reference evaluation metrics (AG, SF, SD, EN).

### Paper 3 (Non-Fuzzy Cytology Comparison & Edge-Preserving Reference)
- **Title:** MFusionJ: Microscopic Image Fusion of Multi-Focus and Multi-Exposure Data for Enhanced Detail Preservation
- **Authors:** Harbinder Singh, Jesus Ruiz-Santaquiteria, Gabriel Cristobal, Kamalpreet Singh, Oscar Deniz, Gloria Bueno
- **Year:** 2026
- **Venue:** Applied Sciences (MDPI), 16(11), 5448
- **URL:** https://www.mdpi.com/2076-3417/16/11/5448
- **How this reference was used:** Reference for microscopic cytology benchmarking and Edge-Preserving Filtering (EPF) used to refine fuzzy weight maps.

## 2. Benchmark Dataset

- **Title:** Dataset of multi-focus (Z-stack) images derived from liquid-based cervical cancer cytology specimens (CCCID)
- **Authors:** Takafumi Onishi, Tomoyuki Miyamoto, Yukihiko Osawa, Eiji Ohno, et al.
- **Year:** 2026
- **Venue:** F1000Research, 15:502
- **DOI / URL:** https://doi.org/10.5281/zenodo.18904734
- **How this reference was used:** Primary medical multi-focus image stack dataset (17 cellular classes, 11 focal Z-slices per specimen).

## 3. Software Libraries

- **scikit-fuzzy:** Fuzzy logic toolkit for Python.
- **OpenCV & scikit-image:** Image processing, guided edge-preserving filtering, and quantitative metric calculation.
