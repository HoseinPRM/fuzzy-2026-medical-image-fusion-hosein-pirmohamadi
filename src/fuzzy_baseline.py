import hashlib
import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter


def _trapmf(x, a, b, c, d):
    y = np.zeros_like(x, dtype=np.float64)
    idx1 = (x > a) & (x < b)
    if b > a:
        y[idx1] = (x[idx1] - a) / (b - a)
    idx2 = (x >= b) & (x <= c)
    y[idx2] = 1.0
    idx3 = (x > c) & (x < d)
    if d > c:
        y[idx3] = (d - x[idx3]) / (d - c)
    return y


def compute_local_eol_and_sf(gray_float, window_size=7):
    lap_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    lap = cv2.filter2D(gray_float, cv2.CV_64F, lap_kernel)
    eol = np.maximum(uniform_filter(lap ** 2, size=window_size), 0.0)

    dx = np.zeros_like(gray_float)
    dy = np.zeros_like(gray_float)
    dx[:, 1:] = gray_float[:, 1:] - gray_float[:, :-1]
    dy[1:, :] = gray_float[1:, :] - gray_float[:-1, :]

    rf = np.sqrt(np.maximum(uniform_filter(dx ** 2, size=window_size), 0.0))
    cf = np.sqrt(np.maximum(uniform_filter(dy ** 2, size=window_size), 0.0))
    sf = np.sqrt(rf ** 2 + cf ** 2)

    eol_norm = np.nan_to_num(eol / (np.percentile(eol, 99.5) + 1e-12), nan=0.0)
    sf_norm = np.nan_to_num(sf / (np.percentile(sf, 99.5) + 1e-12), nan=0.0)
    return np.clip(eol_norm, 0.0, 1.0), np.clip(sf_norm, 0.0, 1.0)


def fuzzy_inference_focus_weight(eol_norm, sf_norm):
    e_low = _trapmf(eol_norm, -0.1, 0.0, 0.15, 0.35)
    e_med = _trapmf(eol_norm, 0.20, 0.40, 0.60, 0.80)
    e_high = _trapmf(eol_norm, 0.65, 0.85, 1.0, 1.1)

    s_low = _trapmf(sf_norm, -0.1, 0.0, 0.15, 0.35)
    s_med = _trapmf(sf_norm, 0.20, 0.40, 0.60, 0.80)
    s_high = _trapmf(sf_norm, 0.65, 0.85, 1.0, 1.1)

    r1 = np.minimum(e_low, s_low) * 0.10
    r2 = np.minimum(e_low, s_med) * 0.30
    r3 = np.minimum(e_low, s_high) * 0.55
    r4 = np.minimum(e_med, s_low) * 0.30
    r5 = np.minimum(e_med, s_med) * 0.55
    r6 = np.minimum(e_med, s_high) * 0.80
    r7 = np.minimum(e_high, s_low) * 0.55
    r8 = np.minimum(e_high, s_med) * 0.80
    r9 = np.minimum(e_high, s_high) * 1.00

    rule_activations = (
        np.minimum(e_low, s_low)
        + np.minimum(e_low, s_med)
        + np.minimum(e_low, s_high)
        + np.minimum(e_med, s_low)
        + np.minimum(e_med, s_med)
        + np.minimum(e_med, s_high)
        + np.minimum(e_high, s_low)
        + np.minimum(e_high, s_med)
        + np.minimum(e_high, s_high)
    ) + 1e-12

    crisp_weight = (r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8 + r9) / rule_activations
    return crisp_weight


class FuzzyBaselineFBHFM:
    def __init__(self, window_size=7, cache_dir=None):
        self.window_size = window_size
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_file(self, stack_id, num_slices):
        key = f"{stack_id}_n{num_slices}_w{self.window_size}_v2".encode("utf-8")
        digest = hashlib.md5(key).hexdigest()[:16]
        return self.cache_dir / f"fbhfm_feat_{digest}.npz"

    def fuse_stack(self, rgb_stack, stack_id=None):
        n, h, w, _ = rgb_stack.shape
        ycbcr_stack = np.zeros_like(rgb_stack, dtype=np.float64)
        for i in range(n):
            ycbcr_stack[i] = cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2YCrCb).astype(np.float64)

        cache_file = None
        if self.cache_dir and stack_id:
            cache_file = self._get_cache_file(stack_id, n)

        if cache_file and cache_file.exists():
            data = np.load(cache_file)
            eol_stack = data["eol"]
            sf_stack = data["sf"]
        else:
            eol_stack = np.zeros((n, h, w), dtype=np.float64)
            sf_stack = np.zeros((n, h, w), dtype=np.float64)
            for i in range(n):
                eol_i, sf_i = compute_local_eol_and_sf(ycbcr_stack[i, :, :, 0], self.window_size)
                eol_stack[i] = eol_i
                sf_stack[i] = sf_i
            if cache_file:
                np.savez_compressed(cache_file, eol=eol_stack, sf=sf_stack)

        raw_weights = np.zeros((n, h, w), dtype=np.float64)
        for i in range(n):
            raw_weights[i] = fuzzy_inference_focus_weight(eol_stack[i], sf_stack[i])

        norm_weights = raw_weights / (np.sum(raw_weights, axis=0, keepdims=True) + 1e-12)
        fused_ycbcr = np.sum(ycbcr_stack * norm_weights[:, :, :, None], axis=0)
        fused_ycbcr = np.clip(np.round(fused_ycbcr), 0, 255).astype(np.uint8)
        fused_rgb = cv2.cvtColor(fused_ycbcr, cv2.COLOR_YCrCb2RGB)
        return fused_rgb, norm_weights
