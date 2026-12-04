import cv2
import numpy as np
from scipy.ndimage import uniform_filter
from src.fuzzy_baseline import compute_local_eol_and_sf, _trapmf


def _guided_filter_gray(guide, src, radius=10, eps=1e-3):
    win = 2 * radius + 1
    mean_i = uniform_filter(guide, size=win)
    mean_p = uniform_filter(src, size=win)
    corr_i = uniform_filter(guide * guide, size=win)
    corr_ip = uniform_filter(guide * src, size=win)

    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = uniform_filter(a, size=win)
    mean_b = uniform_filter(b, size=win)
    return mean_a * guide + mean_b


def sparsity_aware_fuzzy_inference(eol_norm, sf_norm):
    e_low = _trapmf(eol_norm, -0.1, 0.0, 0.20, 0.40)
    e_med = _trapmf(eol_norm, 0.25, 0.45, 0.65, 0.85)
    e_high = _trapmf(eol_norm, 0.70, 0.88, 1.0, 1.1)

    s_low = _trapmf(sf_norm, -0.1, 0.0, 0.20, 0.40)
    s_med = _trapmf(sf_norm, 0.25, 0.45, 0.65, 0.85)
    s_high = _trapmf(sf_norm, 0.70, 0.88, 1.0, 1.1)

    r1 = np.minimum(e_low, s_low) * 0.00
    r2 = np.minimum(e_low, s_med) * 0.15
    r3 = np.minimum(e_low, s_high) * 0.45
    r4 = np.minimum(e_med, s_low) * 0.15
    r5 = np.minimum(e_med, s_med) * 0.50
    r6 = np.minimum(e_med, s_high) * 0.85
    r7 = np.minimum(e_high, s_low) * 0.45
    r8 = np.minimum(e_high, s_med) * 0.85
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


class ProposedFuzzyGuidedV1:
    def __init__(self, window_size=7, gf_radius=10, gf_eps=1e-3, sharpness_gamma=2.5):
        self.window_size = window_size
        self.gf_radius = gf_radius
        self.gf_eps = gf_eps
        self.sharpness_gamma = sharpness_gamma

    def fuse_stack(self, rgb_stack):
        n, h, w, _ = rgb_stack.shape
        ycbcr_stack = np.zeros_like(rgb_stack, dtype=np.float64)
        for i in range(n):
            ycbcr_stack[i] = cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2YCrCb).astype(np.float64)

        fuzzy_weights = np.zeros((n, h, w), dtype=np.float64)
        for i in range(n):
            eol_i, sf_i = compute_local_eol_and_sf(ycbcr_stack[i, :, :, 0], self.window_size)
            fuzzy_weights[i] = sparsity_aware_fuzzy_inference(eol_i, sf_i)

        sharpened = np.power(np.maximum(fuzzy_weights, 0.0), self.sharpness_gamma)
        norm_init = (sharpened + 1e-8) / np.sum(sharpened + 1e-8, axis=0, keepdims=True)

        refined_weights = np.zeros((n, h, w), dtype=np.float64)
        for i in range(n):
            guide_i = ycbcr_stack[i, :, :, 0] / 255.0
            w_ref = _guided_filter_gray(guide_i, norm_init[i], radius=self.gf_radius, eps=self.gf_eps)
            refined_weights[i] = np.clip(w_ref, 0.0, 1.0)

        final_weights = (refined_weights + 1e-8) / np.sum(refined_weights + 1e-8, axis=0, keepdims=True)

        fused_ycbcr = np.sum(ycbcr_stack * final_weights[:, :, :, None], axis=0)
        fused_ycbcr = np.clip(np.round(fused_ycbcr), 0, 255).astype(np.uint8)
        fused_rgb = cv2.cvtColor(fused_ycbcr, cv2.COLOR_YCrCb2RGB)
        return fused_rgb, final_weights
