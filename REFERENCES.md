# References

All academic papers, datasets, and software libraries used in this project are documented below.

---

## 1. Attribution: Prior Work vs. Student Contribution

1. **Ideas & Baselines Taken from Prior Work:**
   - Hybrid local focus measures (EOL + SF) and trapezoidal fuzzy inference from **FBHFM** (2022).
   - Boundary-uncertainty framing and no-reference image fusion metrics (`AG`, `SF`, `SD`, `EN`) from **IFS** (2023) and cytology benchmarking context from **MFusionJ** (2026).
   - Classical comparison baselines: `PCA`, `Haar DWT`, Laplacian Pyramid (`LP`), `MSMG-CV`, and Guided Filter Fusion (`GFF`).
   - Core mathematical building blocks: Immerkaer's Laplacian noise-estimation mask (`MAD`), exact Karnik–Mendel (`KM`) centroid type-reduction, Guided Image Filtering, Local Binary Patterns (`LBP`), and `ResNet18`.
2. **Code Implemented / Adapted from Standard Specifications:**
   - Standard textbook/paper implementations of `PCA`, `Haar DWT`, `LP`, `MSMG-CV`, `GFF`, Guided Filter (`_gf_gray`), and Immerkaer `MAD` noise estimation written from scratch in Python/OpenCV/NumPy.
   - Pretrained `ResNet18` backbone loaded via `torchvision.models` and fine-tuned on CCCID AiF exports.
3. **Original Student Contributions (`NA-IT2-FIS`):**
   - Full **Noise-Adaptive Interval Type-2 Fuzzy Inference System (`NA-IT2-FIS` / `fuse_v5_final`)** combining `Impulse Guard`, 8-bin luminance-adaptive `MAD` variance modeling, noise-gated `FOU` width ($\delta(x,y)$), SNR-gated opponent chroma cues, exact `KM` margin & epistemic uncertainty map ($u_{\mathrm{epi}}$), 4-rule fuzzy supervisor (`w_wta`, `w_top2`, `w_all`), noise-scaled guided weight filtering, and optional sub-pixel DFT phase-correlation alignment.
   - Leak-free `5-fold StratifiedGroupKFold` (`slide_prefix`) evaluation harness across all `1,159` CCCID stacks (`611` slides), statistical audit suite (`Wilcoxon`, `McNemar`, `Holm–Bonferroni`, `1,000`-iteration slide-cluster bootstrap), the `LBP` domain-shift ablation (`274 -> 166` features), and zero-shot `Lytro` validation.

---

## 2. Primary Baseline & Related Research Papers

### Paper 1 (Primary Fuzzy Baseline)
- **Title:** Fuzzy Based Hybrid Focus Value Estimation for Multi Focus Image Fusion (FBHFM)
- **Year:** 2022
- **Venue:** Computers, Materials & Continua (CMC), Vol. 71, No. 1
- **DOI / URL:** [https://www.techscience.com/cmc/v71n1/45373/html](https://www.techscience.com/cmc/v71n1/45373/html)
- **How this reference was used:** Phase 1–4 primary fuzzy baseline (`src/fuzzy_baseline.py`). Provided the hybrid local focus measurement (Energy of Laplacian + Spatial Frequency) and trapezoidal fuzzy inference inspiration.

### Paper 2 (Intuitionistic Fuzzy Medical Reference)
- **Title:** An Improved Multimodal Medical Image Fusion Approach Using Intuitionistic Fuzzy Set (IFS)
- **Year:** 2023
- **Venue:** PubMed Central (PMC)
- **DOI / URL:** [https://pmc.ncbi.nlm.nih.gov/articles/PMC10378297/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378297/)
- **How this reference was used:** Reference for modeling boundary uncertainty in medical fusion and non-reference evaluation metrics (`AG`, `SF`, `SD`, `EN`).

### Paper 3 (Cytology Fusion & Edge-Preserving Reference)
- **Title:** MFusionJ: Microscopic Image Fusion of Multi-Focus and Multi-Exposure Data for Enhanced Detail Preservation
- **Authors:** Harbinder Singh, Jesus Ruiz-Santaquiteria, Gabriel Cristobal, Kamalpreet Singh, Oscar Deniz, Gloria Bueno
- **Year:** 2026
- **Venue:** Applied Sciences (MDPI), 16(11), 5448
- **DOI / URL:** [https://www.mdpi.com/2076-3417/16/11/5448](https://www.mdpi.com/2076-3417/16/11/5448)
- **How this reference was used:** Reference for microscopic cytology fusion benchmarking and edge-preserving weight refinement.

---

## 3. Foundational Algorithmic & Evaluation References

*(Verify exact DOI/URL links in the final LaTeX bibliography if required for submission.)*

- **Title:** Fast Noise Variance Estimation
- **Authors:** John Immerkaer
- **Year:** 1996
- **Venue:** Computer Vision and Image Understanding, 64(2), 300–302
- **How this reference was used:** Basis for the `3x3` high-pass Laplacian mask used in `estimate_noise_sigma` and the 8-bin luminance-adaptive `MAD` estimator (`src/v5_it2_fis.py`).

- **Title:** Centroid of a Type-2 Fuzzy Set
- **Authors:** Nilesh N. Karnik, Jerry M. Mendel
- **Year:** 2001
- **Venue:** Information Sciences, 132(1–4), 195–220
- **How this reference was used:** Mathematical basis for exact Karnik–Mendel (`KM`) type-reduction producing slice score intervals $[s_{l,i}, s_{r,i}]$, margin $m$, and epistemic uncertainty map $u_{\mathrm{epi}}$.

- **Title:** Guided Image Filtering
- **Authors:** Kaiming He, Jian Sun, Xiaoou Tang
- **Year:** 2013
- **Venue:** IEEE Transactions on Pattern Analysis and Machine Intelligence, 35(6), 1397–1409
- **How this reference was used:** Edge-preserving weight refinement (`_gf_gray`) to prevent halo artifacts around cell boundaries.

- **Title:** Image Fusion With Guided Filtering
- **Authors:** Shutao Li, Xudong Kang, Jianwen Hu
- **Year:** 2013
- **Venue:** IEEE Transactions on Image Processing, 22(7), 2864–2875
- **How this reference was used:** Primary non-fuzzy competitor baseline (`GFF`, `fuse_gff_multistack`).

- **Title:** The Laplacian Pyramid as a Compact Image Code
- **Authors:** Peter J. Burt, Edward H. Adelson
- **Year:** 1983
- **Venue:** IEEE Transactions on Communications, 31(4), 532–540
- **How this reference was used:** Basis for the Laplacian Pyramid (`LP`) comparison baseline in `Table I`.

- **Title:** Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns
- **Authors:** Timo Ojala, Matti Pietikäinen, Topi Mäenpää
- **Year:** 2002
- **Venue:** IEEE Transactions on Pattern Analysis and Machine Intelligence, 24(7), 971–987
- **How this reference was used:** Texture descriptors in Stage 5A (`274`-dim feature set) whose noise fragility motivated the `166`-dim No-LBP ablation (`scripts/stage5a_nolbp_full.py`).

- **Title:** Deep Residual Learning for Image Recognition
- **Authors:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **Year:** 2016
- **Venue:** IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778
- **How this reference was used:** `ResNet18` architecture fine-tuned across 75 models in Stage 5B (`scripts/stage5b_dl_cccid.py`, `scripts/stage5b_colab.py`).

---

## 4. Benchmark Datasets

- **CCCID (Primary Medical Dataset):**  
  - **Title:** Dataset of multi-focus (Z-stack) images derived from liquid-based cervical cancer cytology specimens (CCCID)  
  - **Authors:** Takafumi Onishi, Tomoyuki Miyamoto, Yukihiko Osawa, Eiji Ohno, et al.  
  - **Year:** 2026 | **Venue:** F1000Research, 15:502  
  - **DOI / URL:** https://doi.org/10.5281/zenodo.18904734  
  - **Usage:** 1,159 multi-focus Z-stacks (`11` planes, `17` pathology classes, `611` independent slides).

- **Lytro (External Natural Multi-Focus Dataset):**  
  - **Title:** Multi-focus image fusion using dictionary-based sparse representation (Lytro dataset source)  
  - **Authors:** Mansour Nejati, Shadrokh Samavi, Shahram Shirani  
  - **Year:** 2015 | **Venue:** Information Fusion, 25, 72–84 *(verify dataset distribution URL before submission)*  
  - **Usage:** Zero-shot cross-domain evaluation (20 two-image pairs + 4 triple series) with no parameter retuning.

---

## 5. Software Libraries

- **NumPy & SciPy:** Array computation, FFT/DFT phase shifting, paired `Wilcoxon` and `binomtest` (`McNemar`) statistics.
- **OpenCV (`opencv-python`) & Pillow:** Image I/O, Sobel/Laplacian/box/median/Gaussian filtering, and `cv2.phaseCorrelate`.
- **scikit-image:** Color space conversions (`rgb2hsv`, `rgb2lab`), Otsu thresholding, `GLCM`, `LBP`, and image metrics.
- **scikit-fuzzy:** Type-1 fuzzy baseline toolkit (`src/fuzzy_baseline.py`).
- **scikit-learn, LightGBM, XGBoost:** `StratifiedGroupKFold`, `LogisticRegression`, `SVC`, `ExtraTrees`, `LGBMClassifier`, `XGBClassifier`, ROC-AUC, Top-3 Accuracy.
- **PyTorch & torchvision:** Pretrained `ResNet18` GPU fine-tuning with cosine LR warmup and dihedral D4 augmentation.
- **Pandas, Matplotlib, tqdm, PyYAML, threadpoolctl:** Data logging, 300-DPI publication figures (`SVG/PDF/PNG`), progress tracking, configs, and worker thread control.
