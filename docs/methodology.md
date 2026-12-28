# Methodology: How `NA-IT2-FIS` Works (Plain-Language Guide)

This document explains our proposed **Noise-Adaptive Interval Type-2 Fuzzy Inference System (`NA-IT2-FIS`, implemented as `fuse_v5_final` in `src/v5_it2_fis.py`)** from first principles—using simple intuition and concrete examples so that any reader can follow every design decision before diving into code.

---

## 1. The Core Problem in One Minute

Optical microscopes have a very shallow **depth-of-field**. Because a biological cell is 3D, a single photo can show the nucleus in sharp focus while the outer cell membrane is blurred (or vice versa). To solve this, the microscope captures a **Z-stack** of $N = 11$ partially focused images at different depths (`Z = 0..10`).

Our goal is to combine those 11 slices into one sharp **All-in-Focus (AiF)** image.

Why don't classical methods solve this completely?
- **Sharpness-seeking methods (`LP`, `Haar DWT`, `MSMG-CV`, `GFF`)** split the image into smooth base content and fine high-frequency details, then pick whichever slice has the strongest high-frequency activity. On clean images this looks great. When noise is added, however, **noise is also high-frequency**, so these methods mistake noisy grains for crisp cellular edges and copy the noise directly into the output.
- **Averaging methods (`Averaging`, `PCA`)** mix all 11 slices together with fixed weights. Because random noise cancels out across independent slices (reducing noise amplitude by $1 - 1/\sqrt{N}$—about **70%** for $N = 11$), they handle noise well, **but** they blur real cell boundaries even on completely clean slides.

**Our key idea:** Use different strategies in different places of the same image.
- On a **clean stack**, keep razor-sharp focus (like `GFF`).
- On a **noisy stack**, keep **sharp winner-take-all focus on confident cell edges**, while switching to **multi-slice averaging on ambiguous noisy backgrounds**—and smoothly blend between the two using fuzzy logic.

---

## 2. Step-by-Step Pipeline (`src/v5_it2_fis.py`)

### Step 1: Impulse Guard (`_detect_impulses_mask`)
Before measuring noise or sharpness, we must handle **salt-and-pepper (impulse) noise**. Unlike gentle Gaussian noise that slightly shifts every pixel, salt-and-pepper corrupts only ~1% of pixels—but pushes them all the way to `0` (black) or `255` (white).

For each slice, we compare every pixel against the `3x3` median of its neighbors:
- If a pixel is near pure black (`<= 2`) or pure white (`>= 253`) **and** differs from its `3x3` median by more than `25` gray levels, it is flagged as an impulse spike.
- A median-replaced proxy is used during noise and focus estimation so spikes cannot fool downstream decisions.
- During final RGB blending, flagged pixels receive zero weight (falling back to a `3x3` median across slices only if every slice is corrupted at the exact same pixel).

**Bonus effect:** If a clean image is hit *only* by 1% salt-and-pepper noise, the Impulse Guard catches the spikes first, so the noise estimator in Step 2 sees that the remaining 99% of pixels are clean and keeps the uncertainty band closed.

---

### Step 2: Luminance-Adaptive 8-Bin MAD Noise Estimator (`_estimate_local_sigma_map_v3`)
We cannot measure noise by taking the standard deviation of raw pixel values: a clean black-and-white checkerboard has huge standard deviation (~127.5) purely from contrast, not noise.

Instead, we isolate noise in two intuitive steps:
1. **Cancel smooth image content with a high-pass kernel:**  
   We apply the `3x3` Immerkaer Laplacian mask:
   ```text
   [  1  -2   1 ]
   [ -2   4  -2 ]
   [  1  -2   1 ]
   ```
   Because the entries sum to `0`, flat areas and gentle shading cancel out to zero. What remains is mostly **noise** (in flat regions) plus a smaller number of **real cell edges** (large outlier spikes).
2. **Use the median (`MAD`) instead of the mean:**  
   We restrict sampling to relatively flat pixels (bottom 65% of Sobel gradient magnitude, excluding saturated intensities near 0 or 255), take the absolute value of the kernel responses, sort them, and pick the **middle value (median)**. Edge outliers sit at the far end of the sorted list and cannot distort the median. Dividing by `6.0` (the kernel's L2 norm) and `0.6745` (for a Gaussian bell curve, 50% of values lie within $\pm 0.6745\sigma$) converts that median directly into the estimated noise standard deviation $\hat{\sigma}_Y$ on the 0–255 scale.

**Why 8 luminance bins instead of one global number?**  
In real microscope cameras (**Poisson–Gaussian noise**), brighter regions have *higher* noise variance than darker regions. You cannot compute variance from a single isolated pixel, so we group flat pixels across up to 5 sampled slices into **8 brightness bins** (thousands of pixels per bin), estimate noise in each bin separately, and fit a linear **variance-vs-luminance** model when brightness-dependent noise is detected (`max(sb)/min(sb) >= 1.15` and positive median pairwise slope). This yields:
- One **global switch** ($\hat{\sigma}_Y$): tells the system whether the stack is clean or noisy overall.
- One **pixel-wise noise map** ($\hat{\sigma}_Y(x, y)$): drives every local decision downstream.

**Why is `0.5` the threshold between "clean" and "noisy"?**  
Standard 8-bit images store only integer intensities (`0..255`). Continuous real-world light gets rounded to the nearest integer, so even a noiseless photograph has quantization error in `[-0.5, +0.5]` (theoretical standard deviation $1/\sqrt{12} \approx 0.29$). In practice, clean images register around `0.1–0.4` under the MAD estimator (e.g., `0.31` and `0.35` on clean `Lytro` stacks). Setting `0.5`—half a gray level—acts as a clean engineering safety margin between normal rounding noise and genuine camera noise.

---

### Step 3: Multi-Scale Focus & Opponent Chroma Cues (`_multiscale_focus_maps`, `_opponent_chroma_pair`)
For each slice $i$, we measure local sharpness using two complementary cues averaged across three box-filter scales (`3x3`, `7x7`, `11x11`):
- **Modified Laplacian (`ml_raw`)**: sum of absolute horizontal and vertical second derivatives.
- **Sobel Gradient Magnitude (`sf_raw`)**: first-derivative edge strength.

When the stack is noisy ($\hat{\sigma}_Y > 0.5$), a gentle Gaussian pre-smoothing (`eff_pre = clip((sigma_y - 0.5) / 2.5, 0, 1) * 0.8`) keeps noise spikes from exploding the derivatives.

Because cytology slides are stained in color, nuclei and cytoplasm often differ more in hue than brightness. We also compute two opponent color channels—`c1 = 0.5 * (R - G)` and `c2 = 0.25 * (R + G - 2B)`—and blend their sharpness cues with weight `eff_cw = 0.5 * clip((2.0 - sigma_y) / 1.5, 0, 1)`. This adds useful color cues on clean images (`+0.25 dB` in ablation) and automatically fades to zero on noisy stacks where color noise dominates.

Finally, each pixel's cues are normalized by the maximum across the $N$ slices (`ml_rel`, `sf_rel` in `[0, 1]`).

---

### Step 4: Noise-Adaptive Interval Type-2 Fuzzy Inference & Exact KM Reduction (`_it2_trapmf`, `_it2_reduce_slice`)
A standard **Type-1 fuzzifier** converts a sharpness value into three crisp membership numbers in `[0, 1]` corresponding to **Low**, **Medium**, and **High**. Under noise, however, those measured sharpness values wobble, so pretending the membership degree is an exact point estimate is overconfident.

An **Interval Type-2 (IT2)** fuzzy set widens each membership boundary into a shaded band called the **Footprint of Uncertainty (FOU)**—giving a lower bound (`LMF`) and upper bound (`UMF`) for each word. Our algorithm sets the band width adaptively at every pixel:
- If $\hat{\sigma}_Y < 0.5$ (**clean**): $\delta = 0$ (FOU collapses completely to crisp Type-1).
- If $\hat{\sigma}_Y \ge 0.5$ (**noisy**): $\delta(x, y) = \mathrm{clip}(0.008 \cdot \hat{\sigma}_Y(x, y),\, 0,\, 0.14)$, where `clip` simply caps the band so it never becomes negative or excessively wide.

The fuzzified inputs feed a 9-rule Mamdani table grouped into 6 consequent singleton levels `[0.00, 0.05, 0.25, 0.45, 0.80, 1.00]`. Running exact **Karnik–Mendel (KM)** type-reduction (followed by `11x11` Gaussian smoothing, $\sigma = 3.0$) produces a **score interval** $[s_{l,i}(x,y),\, s_{r,i}(x,y)]$ for **every slice $i$ at that pixel**.

From these intervals we extract two vital quantities at every pixel $(x, y)$:
1. **KM Margin ($m$):** Compare the *winning slice's* score interval with the *strongest runner-up slice's* interval **at that exact same pixel**:
   - **$m > 0$ (positive margin):** the two intervals do **not** overlap $\rightarrow$ we are confident which slice is truly sharpest.
   - **$m < 0$ (negative margin):** the two intervals overlap $\rightarrow$ noise makes the winner uncertain.
2. **Epistemic Uncertainty Map ($u_{\mathrm{epi}}$):** Average interval width across slices, $\frac{1}{N}\sum_i (s_{r,i} - s_{l,i})$. This parallel diagnostic output highlights uncertain background/boundary regions for pathologists and automated QC.

---

### Step 5: 4-Rule Fuzzy Supervisor & Noise-Scaled Guided Filtering
At each pixel, a 4-rule fuzzy supervisor combines two local signals:
- **Local SNR** (`ml_max / noise_q95`): Is there real cellular structure here, or just background noise? (The noise floor `noise_q95` is scaled from a precomputed unit-Gaussian 95th percentile.)
- **KM Margin ($m$)**: Is the winning focal plane clearly separated from the runner-up?

Using soft memberships (`mu_high_snr`, `mu_low_snr`, `mu_conf`, `mu_amb`), it blends three fusion behaviors pixel by pixel:

| Condition | Fuzzy Rule Action | Weight |
| :--- | :--- | :--- |
| High SNR & Confident Margin | **Winner-Take-All** (keep the sharpest slice) | `w_wta = mu_high_snr * mu_conf` |
| Mixed (High SNR & Ambiguous, or Low SNR & Confident) | **Top-2 Average** (blend the two best slices) | `w_top2 = mu_low_snr * 0.5*mu_conf + mu_high_snr * mu_amb` |
| Low SNR & Ambiguous Margin | **All-Slice Average** (average all $N$ slices to cancel noise) | `w_all = mu_low_snr * (mu_amb + 0.5*mu_conf)` |

On clean stacks ($\hat{\sigma}_Y < 0.5$), `mu_low_snr = 0`, `FOU = 0`, and `eff_pre = 0`, so the supervisor naturally degenerates into sharp focus selection matching `GFF`.

Finally, decision maps are smoothed with a **Guided Filter** (`radius = 7`, `eps = max(1e-5, 2.5 * (sigma_y / 255)^2)`) so transitions follow real cellular edges without halo artifacts.

---

### Step 6 (Optional): Sub-Pixel Lateral Drift Alignment (`align_stack_mode`)
If the specimen shifts slightly between focal slices (e.g., 1-pixel microscope stage drift), fusing unaligned slices causes doubled edges. Enabling DFT alignment estimates inter-slice shifts via Hanning-windowed `cv2.phaseCorrelate` and realigns slices using sub-pixel Fourier phase shifting (with 16-px reflection padding), recovering **`+5.63 dB`** PSNR under 1-pixel drift on `test85`.

---

## 3. Why Downstream Evaluation Matters (And the `LBP` Discovery)

Higher `PSNR` or `Q_ABF` alone does not guarantee better medical diagnosis. We therefore evaluate fused outputs on **17-class cervical cell classification** across all `1,159` stacks (`611` independent slides) using **5-fold `StratifiedGroupKFold` on `slide_prefix`** (zero slide leakage between train and test) and reporting **Macro-F1** so rare pathology classes count equally with common classes.

- **Key Classical ML Finding (`LBP` Noise Sensitivity):** Local Binary Patterns (`LBP`) encode micro-texture by checking whether each of 8 neighboring pixels is brighter (`1`) or darker (`0`) than the center pixel. On a flat noisy background, tiny random fluctuations flip those bits wildly, fooling the classifier into seeing complex fake textures. Removing the 108 `LBP` features (retaining 166 color, morphology/nucleus, GLCM, gradient/DoG, and radial FFT features) boosted `NA-IT2-FIS` by **`+0.1482`** (`Gauss10`) and **`+0.1450`** (`Poisson–Gauss`) Macro-F1 under `Clean -> Noisy` domain shift, outperforming every baseline.
- **Deep Learning Trade-Off (`ResNet18`):** Across 75 fine-tuned `ResNet18` models, `Averaging` scored slightly higher under `Clean -> Noisy` shift only because it blurs clean training images too—teaching the network to ignore fine edges at the cost of clinical sharpness ($Q_{\mathrm{ABF}}$). `NA-IT2-FIS` sits on the **Pareto frontier**, preserving crisp cellular edges for pathologists while retaining **96.3–98.0%** of `Averaging`'s robustness (`+0.1738` Macro-F1 over `GFF` under Poisson–Gaussian noise).
