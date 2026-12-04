import cv2
import numpy as np
from scipy.ndimage import sobel


def _to_gray_float(img):
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    return gray.astype(np.float64)


def entropy(img):
    gray = np.clip(np.round(_to_gray_float(img)), 0, 255).astype(np.uint8)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / (hist.sum() + 1e-12)
    prob = prob[prob > 0]
    return float(-np.sum(prob * np.log2(prob)))


def spatial_frequency(img):
    gray = _to_gray_float(img)
    rf = np.sqrt(np.mean(np.diff(gray, axis=1) ** 2))
    cf = np.sqrt(np.mean(np.diff(gray, axis=0) ** 2))
    return float(np.sqrt(rf ** 2 + cf ** 2))


def average_gradient(img):
    gray = _to_gray_float(img)
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    dx = dx[:-1, :]
    dy = dy[:, :-1]
    grad = np.sqrt((dx ** 2 + dy ** 2) / 2.0)
    return float(np.mean(grad))


def standard_deviation(img):
    gray = _to_gray_float(img)
    return float(np.std(gray))


def _edge_strength_and_orientation(gray):
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    g = np.sqrt(gx ** 2 + gy ** 2)
    alpha = np.arctan2(gy, gx)
    return g, alpha


def q_abf(source_images, fused_img):
    fused_gray = _to_gray_float(fused_img)
    g_f, a_f = _edge_strength_and_orientation(fused_gray)

    gamma_g, kappa_g, sigma_g = 0.9994, -15.0, 0.5
    gamma_a, kappa_a, sigma_a = 0.9879, -22.0, 0.8

    numerator = np.zeros_like(fused_gray)
    denominator = np.zeros_like(fused_gray)

    for src in source_images:
        src_gray = _to_gray_float(src)
        g_s, a_s = _edge_strength_and_orientation(src_gray)

        g_ratio = np.where(g_s > g_f, g_f / (g_s + 1e-12), g_s / (g_f + 1e-12))
        a_diff = 1.0 - np.abs(a_s - a_f) / (np.pi / 2.0)

        q_g = gamma_g / (1.0 + np.exp(kappa_g * (g_ratio - sigma_g)))
        q_a = gamma_a / (1.0 + np.exp(kappa_a * (a_diff - sigma_a)))
        q_sf = q_g * q_a

        numerator += q_sf * g_s
        denominator += g_s

    return float(np.sum(numerator) / (np.sum(denominator) + 1e-12))


def evaluate_fusion(source_images, fused_img):
    return {
        "EN": round(entropy(fused_img), 4),
        "SF": round(spatial_frequency(fused_img), 4),
        "AG": round(average_gradient(fused_img), 4),
        "SD": round(standard_deviation(fused_img), 4),
        "Q_ABF": round(q_abf(source_images, fused_img), 4),
    }
