import cv2
import numpy as np
from scipy.ndimage import uniform_filter


def _guided_filter_gray(guide, src, radius=8, eps=1e-4):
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


def fuse_averaging(img1, img2):
    fused = 0.5 * img1.astype(np.float64) + 0.5 * img2.astype(np.float64)
    return np.clip(np.round(fused), 0, 255).astype(np.uint8)


def _haar_dwt2(channel):
    h, w = channel.shape
    h_even = h - (h % 2)
    w_even = w - (w % 2)
    img = channel[:h_even, :w_even]

    row_low = (img[:, 0::2] + img[:, 1::2]) / 2.0
    row_high = (img[:, 0::2] - img[:, 1::2]) / 2.0

    ll = (row_low[0::2, :] + row_low[1::2, :]) / 2.0
    lh = (row_low[0::2, :] - row_low[1::2, :]) / 2.0
    hl = (row_high[0::2, :] + row_high[1::2, :]) / 2.0
    hh = (row_high[0::2, :] - row_high[1::2, :]) / 2.0
    return ll, (lh, hl, hh), (h, w)


def _haar_idwt2(ll, details, orig_shape):
    lh, hl, hh = details
    row_low = np.zeros((ll.shape[0] * 2, ll.shape[1]), dtype=np.float64)
    row_high = np.zeros_like(row_low)

    row_low[0::2, :] = ll + lh
    row_low[1::2, :] = ll - lh
    row_high[0::2, :] = hl + hh
    row_high[1::2, :] = hl - hh

    rec = np.zeros((row_low.shape[0], row_low.shape[1] * 2), dtype=np.float64)
    rec[:, 0::2] = row_low + row_high
    rec[:, 1::2] = row_low - row_high

    h, w = orig_shape
    if rec.shape != (h, w):
        rec = cv2.resize(rec, (w, h), interpolation=cv2.INTER_LINEAR)
    return rec


def fuse_dwt(img1, img2):
    ycbcr1 = cv2.cvtColor(img1, cv2.COLOR_RGB2YCrCb).astype(np.float64)
    ycbcr2 = cv2.cvtColor(img2, cv2.COLOR_RGB2YCrCb).astype(np.float64)

    fused_ycbcr = np.zeros_like(ycbcr1)
    for c in range(3):
        ll1, (lh1, hl1, hh1), shape = _haar_dwt2(ycbcr1[:, :, c])
        ll2, (lh2, hl2, hh2), _ = _haar_dwt2(ycbcr2[:, :, c])

        ll_f = 0.5 * (ll1 + ll2)
        lh_f = np.where(np.abs(lh1) >= np.abs(lh2), lh1, lh2)
        hl_f = np.where(np.abs(hl1) >= np.abs(hl2), hl1, hl2)
        hh_f = np.where(np.abs(hh1) >= np.abs(hh2), hh1, hh2)

        fused_ycbcr[:, :, c] = _haar_idwt2(ll_f, (lh_f, hl_f, hh_f), shape)

    fused_ycbcr = np.clip(np.round(fused_ycbcr), 0, 255).astype(np.uint8)
    return cv2.cvtColor(fused_ycbcr, cv2.COLOR_YCrCb2RGB)


def fuse_guided_filter(img1, img2, radius=12, eps=1e-3):
    ycbcr1 = cv2.cvtColor(img1, cv2.COLOR_RGB2YCrCb).astype(np.float64)
    ycbcr2 = cv2.cvtColor(img2, cv2.COLOR_RGB2YCrCb).astype(np.float64)

    g1 = ycbcr1[:, :, 0] / 255.0
    g2 = ycbcr2[:, :, 0] / 255.0

    lap1 = np.abs(cv2.Laplacian(g1, cv2.CV_64F))
    lap2 = np.abs(cv2.Laplacian(g2, cv2.CV_64F))

    s1 = cv2.GaussianBlur(lap1, (11, 11), 2.0)
    s2 = cv2.GaussianBlur(lap2, (11, 11), 2.0)

    p1 = (s1 >= s2).astype(np.float64)
    p2 = 1.0 - p1

    w1 = np.clip(_guided_filter_gray(g1, p1, radius=radius, eps=eps), 0.0, 1.0)
    w2 = np.clip(_guided_filter_gray(g2, p2, radius=radius, eps=eps), 0.0, 1.0)
    w_sum = w1 + w2 + 1e-12
    w1 /= w_sum
    w2 /= w_sum

    fused_ycbcr = ycbcr1 * w1[:, :, None] + ycbcr2 * w2[:, :, None]
    fused_ycbcr = np.clip(np.round(fused_ycbcr), 0, 255).astype(np.uint8)
    return cv2.cvtColor(fused_ycbcr, cv2.COLOR_YCrCb2RGB)
