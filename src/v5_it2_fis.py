"""Locked V5-Final (NA-IT2-FIS) fusion module and core baselines for CCCID."""

import cv2
import numpy as np


_IT2_YC = np.array([0.00, 0.05, 0.25, 0.45, 0.80, 1.00], dtype=np.float64)[:, None, None]
_joint_nf_cache = {}


def estimate_noise_sigma(gray_f):
    k_imm = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    resp = cv2.filter2D(gray_f, cv2.CV_64F, k_imm)
    valid = (gray_f > 5.0) & (gray_f < 250.0)
    vals = np.abs(resp[valid]) if np.sum(valid) >= 100 else np.abs(resp).ravel()
    return float(np.median(vals) / (6.0 * 0.6745))


def _estimate_local_sigma_map_v3(y_stack, n_bins=8):
    k_imm = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    n = y_stack.shape[0]
    y_mean = np.mean(y_stack, axis=0)
    y_smooth = cv2.GaussianBlur(y_mean, (15, 15), 4.0)
    gx = cv2.Sobel(y_mean, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_mean, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_thr = float(np.percentile(grad, 65))
    flat_mask = (grad <= grad_thr) & (y_smooth > 10.0) & (y_smooth < 242.0)
    if np.sum(flat_mask) < 300:
        flat_mask = (y_smooth > 5.0) & (y_smooth < 246.0)

    idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
    ys, rs = [], []
    for i in idxs:
        resp = np.abs(cv2.filter2D(y_stack[i], cv2.CV_64F, k_imm))
        m = flat_mask & (y_stack[i] > 2.0) & (y_stack[i] < 253.0)
        if np.sum(m) >= 200:
            ys.append(y_smooth[m])
            rs.append(resp[m])

    if not ys:
        s_glob = float(np.median([estimate_noise_sigma(y_stack[i]) for i in range(n)]))
        return np.full_like(y_smooth, s_glob), s_glob

    yv = np.concatenate(ys)
    rv = np.concatenate(rs)
    s_glob = float(np.median(rv) / (6.0 * 0.6745))
    edges = np.linspace(float(np.min(yv)), float(np.max(yv)), n_bins + 1)
    yb, sb = [], []
    for j in range(n_bins):
        lo, hi = edges[j], edges[j + 1]
        m = (yv >= lo) & (yv <= hi if j == n_bins - 1 else yv < hi)
        if np.sum(m) >= 150:
            yb.append(float(np.median(yv[m])))
            sb.append(float(np.median(rv[m]) / (6.0 * 0.6745)))

    if len(yb) < 3 or (max(sb) / (min(sb) + 1e-6) < 1.15):
        return np.full_like(y_smooth, s_glob), s_glob

    yb_arr = np.array(yb, dtype=np.float64)
    sb2_arr = np.array(sb, dtype=np.float64) ** 2
    slopes = []
    for a in range(len(yb_arr)):
        for b in range(a + 1, len(yb_arr)):
            dx = yb_arr[b] - yb_arr[a]
            if abs(dx) >= 15.0:
                slopes.append((sb2_arr[b] - sb2_arr[a]) / dx)
    if not slopes:
        return np.full_like(y_smooth, s_glob), s_glob

    slope = float(np.median(slopes))
    if slope <= 0.0 or (slope * (yb_arr.max() - yb_arr.min()) < 0.25 * float(np.median(sb2_arr))):
        return np.full_like(y_smooth, s_glob), s_glob

    intercept = float(max(np.median(sb2_arr - slope * yb_arr), 0.0))
    sig_map = np.sqrt(np.maximum(slope * y_smooth + intercept, (0.2 * s_glob) ** 2))
    return sig_map, s_glob


def _gf_gray(guide, src, radius=8, eps=1e-3):
    win = (2 * radius + 1, 2 * radius + 1)
    bt = cv2.BORDER_REFLECT_101
    mean_i = cv2.boxFilter(guide, cv2.CV_64F, win, borderType=bt)
    mean_p = cv2.boxFilter(src, cv2.CV_64F, win, borderType=bt)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_64F, win, borderType=bt)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_64F, win, borderType=bt)
    var_i = np.maximum(corr_i - mean_i * mean_i, 0.0)
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_64F, win, borderType=bt)
    mean_b = cv2.boxFilter(b, cv2.CV_64F, win, borderType=bt)
    return mean_a * guide + mean_b


def _refine_weights(guides, decision_maps, radius, eps):
    n = decision_maps.shape[0]
    w = np.zeros_like(decision_maps)
    for i in range(n):
        w[i] = np.clip(_gf_gray(guides[i], decision_maps[i], radius=radius, eps=eps), 0.0, 1.0)
    return (w + 1e-8) / np.sum(w + 1e-8, axis=0, keepdims=True)


def _multiscale_focus_maps(y_stack, scales=(3, 7, 11), pre_sigma=0.8):
    kx = np.array([[0, 0, 0], [-1, 2, -1], [0, 0, 0]], dtype=np.float64)
    ky = kx.T
    bt = cv2.BORDER_REFLECT_101
    n, h, w = y_stack.shape
    ml_raw = np.zeros((n, h, w), dtype=np.float64)
    sf_raw = np.zeros((n, h, w), dtype=np.float64)
    for i in range(n):
        img = cv2.GaussianBlur(y_stack[i], (0, 0), pre_sigma) if pre_sigma > 0 else y_stack[i]
        ml = np.abs(cv2.filter2D(img, cv2.CV_64F, kx)) + np.abs(cv2.filter2D(img, cv2.CV_64F, ky))
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        ml_acc = np.zeros((h, w), dtype=np.float64)
        sf_acc = np.zeros((h, w), dtype=np.float64)
        for s in scales:
            ml_acc += cv2.boxFilter(ml, cv2.CV_64F, (s, s), borderType=bt)
            sf_acc += cv2.boxFilter(grad, cv2.CV_64F, (s, s), borderType=bt)
        ml_raw[i] = ml_acc / len(scales)
        sf_raw[i] = sf_acc / len(scales)
    return ml_raw, sf_raw


def _opponent_chroma_pair(rgb_f):
    r, g, b = rgb_f[:, :, :, 0], rgb_f[:, :, :, 1], rgb_f[:, :, :, 2]
    return 0.5 * (r - g), 0.25 * (r + g - 2.0 * b)


def _joint_noise_q95_cached(scales=(3, 7, 11), pre_sigma=0.0, chroma_w=0.0):
    key = (tuple(scales), round(float(pre_sigma), 3), round(float(chroma_w), 3))
    if key not in _joint_nf_cache:
        rng = np.random.default_rng(0)
        p_rgb = rng.normal(0.0, 1.0, (256, 256, 3))
        py = 0.299 * p_rgb[:, :, 0] + 0.587 * p_rgb[:, :, 1] + 0.114 * p_rgb[:, :, 2]
        ml_tot, _ = _multiscale_focus_maps(py[None, :, :], scales=scales, pre_sigma=pre_sigma)
        if chroma_w > 0.0:
            pc1 = 0.5 * (p_rgb[:, :, 0] - p_rgb[:, :, 1])
            pc2 = 0.25 * (p_rgb[:, :, 0] + p_rgb[:, :, 1] - 2.0 * p_rgb[:, :, 2])
            ml_c1, _ = _multiscale_focus_maps(pc1[None, :, :], scales=scales, pre_sigma=pre_sigma)
            ml_c2, _ = _multiscale_focus_maps(pc2[None, :, :], scales=scales, pre_sigma=pre_sigma)
            ml_tot = ml_tot + chroma_w * (ml_c1 + ml_c2)
        _joint_nf_cache[key] = float(np.percentile(ml_tot[0, 16:-16, 16:-16], 95))
    return _joint_nf_cache[key]


def _it2_trapmf(x, a, b, c, d, delta, pin_left=False, pin_right=False):
    if pin_left:
        u_l = np.ones_like(x)
        l_l = np.ones_like(x)
    else:
        wa = max(b - a, 1e-8)
        u_l = (x - (a - delta)) / wa
        l_l = (x - (a + delta)) / wa
    if pin_right:
        u_r = np.ones_like(x)
        l_r = np.ones_like(x)
    else:
        wd = max(d - c, 1e-8)
        u_r = ((d + delta) - x) / wd
        l_r = ((d - delta) - x) / wd
    umf = np.clip(np.minimum(u_l, u_r), 0.0, 1.0)
    lmf = np.clip(np.minimum(l_l, l_r), 0.0, 1.0)
    return lmf, umf


def _it2_rule_bins(e_rel, s_rel, delta):
    el_l, el_u = _it2_trapmf(e_rel, -0.1, 0.0, 0.55, 0.75, delta, pin_left=True)
    em_l, em_u = _it2_trapmf(e_rel, 0.60, 0.75, 0.85, 0.94, delta)
    eh_l, eh_u = _it2_trapmf(e_rel, 0.86, 0.95, 1.0, 1.1, delta, pin_right=True)

    sl_l, sl_u = _it2_trapmf(s_rel, -0.1, 0.0, 0.55, 0.75, delta, pin_left=True)
    sm_l, sm_u = _it2_trapmf(s_rel, 0.60, 0.75, 0.85, 0.94, delta)
    sh_l, sh_u = _it2_trapmf(s_rel, 0.86, 0.95, 1.0, 1.1, delta, pin_right=True)

    fl = np.stack([
        np.minimum(el_l, sl_l),
        np.minimum(el_l, sm_l) + np.minimum(em_l, sl_l),
        np.minimum(el_l, sh_l) + np.minimum(eh_l, sl_l),
        np.minimum(em_l, sm_l),
        np.minimum(em_l, sh_l) + np.minimum(eh_l, sm_l),
        np.minimum(eh_l, sh_l),
    ], axis=0)
    fu = np.stack([
        np.minimum(el_u, sl_u),
        np.minimum(el_u, sm_u) + np.minimum(em_u, sl_u),
        np.minimum(el_u, sh_u) + np.minimum(eh_u, sl_u),
        np.minimum(em_u, sm_u),
        np.minimum(em_u, sh_u) + np.minimum(eh_u, sm_u),
        np.minimum(eh_u, sh_u),
    ], axis=0)
    return fl, fu


def _it2_reduce_slice(e_rel, s_rel, delta, reducer="km"):
    fl, fu = _it2_rule_bins(e_rel, s_rel, delta)
    fl_y = fl * _IT2_YC
    fu_y = fu * _IT2_YC
    tot_fu = np.sum(fu, axis=0, keepdims=True)
    tot_fu_y = np.sum(fu_y, axis=0, keepdims=True)
    tot_fl = np.sum(fl, axis=0, keepdims=True)
    tot_fl_y = np.sum(fl_y, axis=0, keepdims=True)
    y_nt = (tot_fl_y[0] + tot_fu_y[0]) / np.maximum(tot_fl[0] + tot_fu[0], 1e-12)
    if reducer == "nt":
        return y_nt, y_nt, y_nt

    y_all_fu = tot_fu_y[0] / np.maximum(tot_fu[0], 1e-12)
    c_fu = np.cumsum(fu, axis=0)
    c_fu_y = np.cumsum(fu_y, axis=0)
    c_fl = np.cumsum(fl, axis=0)
    c_fl_y = np.cumsum(fl_y, axis=0)

    den_l = c_fu + (tot_fl - c_fl)
    num_l = c_fu_y + (tot_fl_y - c_fl_y)
    cand_l = np.where(den_l > 1e-12, num_l / np.maximum(den_l, 1e-12), np.inf)
    y_l = np.min(cand_l, axis=0)
    y_l = np.where(np.isfinite(y_l), y_l, y_all_fu)

    den_r = c_fl + (tot_fu - c_fu)
    num_r = c_fl_y + (tot_fu_y - c_fu_y)
    cand_r = np.where(den_r > 1e-12, num_r / np.maximum(den_r, 1e-12), -np.inf)
    y_r = np.max(cand_r, axis=0)
    y_r = np.where(np.isfinite(y_r), y_r, y_all_fu)

    inactive = tot_fu[0] <= 1e-12
    y_l = np.where(inactive, 0.0, y_l)
    y_r = np.where(inactive, 0.0, y_r)
    return y_l, y_r, y_nt


def _detect_impulses_mask(y_stack_u8):
    n = y_stack_u8.shape[0]
    imp_mask = np.zeros_like(y_stack_u8, dtype=bool)
    y_clean_proxy = np.zeros_like(y_stack_u8, dtype=np.float64)
    for i in range(n):
        yu = y_stack_u8[i]
        yf = yu.astype(np.float64)
        med = cv2.medianBlur(yu, 3).astype(np.float64)
        m_low = (yf <= 2.0) & ((med - yf) > 25.0)
        m_high = (yf >= 253.0) & ((yf - med) > 25.0)
        m = m_low | m_high
        imp_mask[i] = m
        y_clean_proxy[i] = np.where(m, med, yf)
    return imp_mask, y_clean_proxy


def fuse_v5_final(
    rgb_stack,
    scales=(3, 7, 11),
    reducer="km",
    chroma_mode="snr",
    impulse_guard=True,
    z_k=11,
    snr_hi=1.8,
    gf_scale=2.5,
    fou_slope=0.008,
    return_diag=False,
):
    rgb_f = rgb_stack.astype(np.float64)
    n, h, w_img, _ = rgb_f.shape
    y_u8 = np.stack([cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2GRAY) for i in range(n)], axis=0)

    if impulse_guard:
        imp_mask, y_stack = _detect_impulses_mask(y_u8)
        has_imp = bool(np.any(imp_mask))
    else:
        imp_mask = None
        y_stack = y_u8.astype(np.float64)
        has_imp = False

    sigma_y_map, sigma_y = _estimate_local_sigma_map_v3(y_stack)
    eff_pre = float(np.clip((sigma_y - 0.5) / 2.5, 0.0, 1.0) * 0.8)
    guides = np.stack([
        cv2.GaussianBlur(y_stack[i], (0, 0), eff_pre) / 255.0 if eff_pre > 0 else y_stack[i] / 255.0
        for i in range(n)
    ], axis=0)

    eff_cw = 0.5 * float(np.clip((2.0 - sigma_y) / 1.5, 0.0, 1.0)) if chroma_mode == "snr" else 0.0
    ml_raw, sf_raw = _multiscale_focus_maps(y_stack, scales=scales, pre_sigma=eff_pre)
    if eff_cw > 0.0:
        c1, c2 = _opponent_chroma_pair(rgb_f)
        if has_imp:
            for i in range(n):
                if np.any(imp_mask[i]):
                    c1_m = cv2.medianBlur(c1[i].astype(np.float32), 3).astype(np.float64)
                    c2_m = cv2.medianBlur(c2[i].astype(np.float32), 3).astype(np.float64)
                    c1[i] = np.where(imp_mask[i], c1_m, c1[i])
                    c2[i] = np.where(imp_mask[i], c2_m, c2[i])
        ml_c1, sf_c1 = _multiscale_focus_maps(c1, scales=scales, pre_sigma=eff_pre)
        ml_c2, sf_c2 = _multiscale_focus_maps(c2, scales=scales, pre_sigma=eff_pre)
        ml_raw = ml_raw + eff_cw * (ml_c1 + ml_c2)
        sf_raw = sf_raw + eff_cw * (sf_c1 + sf_c2)

    ml_rel = ml_raw / (np.max(ml_raw, axis=0, keepdims=True) + 1e-8)
    sf_rel = sf_raw / (np.max(sf_raw, axis=0, keepdims=True) + 1e-8)

    use_fou = (reducer != "t1") and (sigma_y >= 0.5)
    delta = np.clip(fou_slope * sigma_y_map, 0.0, 0.14) if use_fou else 0.0
    use_km = (reducer == "km") and use_fou
    z_s = 3.0 if z_k >= 11 else (1.0 if z_k >= 5 else 0.0)

    s_l = np.zeros((n, h, w_img), dtype=np.float64)
    s_r = np.zeros((n, h, w_img), dtype=np.float64)
    s_mid = np.zeros((n, h, w_img), dtype=np.float64)
    for i in range(n):
        if use_km:
            yl, yr, _ = _it2_reduce_slice(ml_rel[i], sf_rel[i], delta, reducer="km")
            if z_k > 1:
                yl = cv2.GaussianBlur(yl, (z_k, z_k), z_s)
                yr = cv2.GaussianBlur(yr, (z_k, z_k), z_s)
            s_l[i], s_r[i] = yl, yr
            s_mid[i] = 0.5 * (yl + yr)
        else:
            _, _, ynt = _it2_reduce_slice(ml_rel[i], sf_rel[i], delta if use_fou else 0.0, reducer="nt")
            if z_k > 1:
                ynt = cv2.GaussianBlur(ynt, (z_k, z_k), z_s)
            s_l[i] = s_r[i] = s_mid[i] = ynt

    win = np.argmax(s_mid, axis=0)
    is_win = (np.arange(n)[:, None, None] == win[None, :, :])
    margin = np.take_along_axis(s_l, win[None, :, :], axis=0)[0] - np.max(np.where(is_win, -1.0, s_r), axis=0)

    q_unit = _joint_noise_q95_cached(scales=scales, pre_sigma=eff_pre, chroma_w=eff_cw)
    noise_q95 = q_unit * (sigma_y_map / 0.6686)
    ml_max = np.max(ml_raw, axis=0)

    mu_low_snr = np.zeros_like(ml_max) if sigma_y < 0.5 else np.clip((snr_hi - ml_max / (noise_q95 + 1e-6)) / 0.8, 0.0, 1.0)
    mu_high_snr = 1.0 - mu_low_snr
    s_sc = float(np.clip((sigma_y - 0.5) / 1.5, 0.0, 1.0))
    m_lo, m_hi = -0.05 - 0.10 * s_sc, 0.35 * s_sc
    mu_conf = np.clip((margin - m_lo) / max(m_hi - m_lo, 1e-6), 0.0, 1.0)
    mu_amb = 1.0 - mu_conf
    w_all = mu_low_snr * (mu_amb + 0.5 * mu_conf)
    w_top2 = mu_low_snr * (0.5 * mu_conf) + mu_high_snr * mu_amb
    w_wta = mu_high_snr * mu_conf

    part_idx = np.argpartition(s_mid, n - 2, axis=0)[n - 2:]
    t2 = np.zeros_like(s_mid)
    np.put_along_axis(t2, part_idx, 1.0, axis=0)
    t2 /= np.sum(t2, axis=0, keepdims=True)
    dm = w_all[None] * (1.0 / n) + w_top2[None] * t2 + w_wta[None] * is_win.astype(np.float64)

    gf_eps = float(max(1e-5, gf_scale * (sigma_y / 255.0) ** 2))
    w = _refine_weights(guides, dm, radius=7, eps=gf_eps)

    if has_imp:
        w_v = w * (~imp_mask).astype(np.float64)
        w_sum = np.sum(w_v, axis=0, keepdims=True)
        fused = np.sum(rgb_f * (w_v / np.maximum(w_sum, 1e-12))[:, :, :, None], axis=0)
        none_v = w_sum[0] <= 1e-12
        if np.any(none_v):
            med_fb = np.median(np.stack([cv2.medianBlur(rgb_stack[i], 3).astype(np.float64) for i in range(n)], axis=0), axis=0)
            fused[none_v] = med_fb[none_v]
    else:
        fused = np.sum(rgb_f * w[:, :, :, None], axis=0)

    out = np.clip(np.round(fused), 0, 255).astype(np.uint8)
    if return_diag:
        return out, {
            "sigma_y": sigma_y,
            "sigma_y_map": sigma_y_map,
            "w_all": w_all,
            "w_top2": w_top2,
            "w_wta": w_wta,
            "epi_u": np.mean(s_r - s_l, axis=0),
            "winner": win,
        }
    return out


def fuse_center_slice(rgb_stack):
    return rgb_stack[rgb_stack.shape[0] // 2].copy()


def fuse_avg_stack(rgb_stack):
    return np.clip(np.round(np.mean(rgb_stack.astype(np.float64), axis=0)), 0, 255).astype(np.uint8)


def fuse_pca_stack(rgb_stack):
    n, _, _, _ = rgb_stack.shape
    rgb_f = rgb_stack.astype(np.float64)
    y_mat = np.stack([
        cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2GRAY).astype(np.float64).ravel()
        for i in range(n)
    ], axis=0)
    y_c = y_mat - np.mean(y_mat, axis=1, keepdims=True)
    cov = (y_c @ y_c.T) / max(y_c.shape[1] - 1, 1)
    _, eigvecs = np.linalg.eigh(cov)
    w_vec = eigvecs[:, -1]
    if np.sum(w_vec) < 0:
        w_vec = -w_vec
    w_vec = np.maximum(w_vec, 0.0)
    w_vec = w_vec / (np.sum(w_vec) + 1e-12) if np.sum(w_vec) > 1e-12 else np.full(n, 1.0 / n)
    fused = np.tensordot(w_vec, rgb_f, axes=(0, 0))
    return np.clip(np.round(fused), 0, 255).astype(np.uint8)


def fuse_gff_multistack(rgb_stack, r_b=45, eps_b=0.3, r_d=7, eps_d=1e-6):
    rgb_f = rgb_stack.astype(np.float64)
    n = rgb_f.shape[0]
    bt = cv2.BORDER_REFLECT_101
    y_stack = np.stack([
        cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2GRAY).astype(np.float64)
        for i in range(n)
    ], axis=0)
    guides = y_stack / 255.0
    lap_k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

    base = np.stack([cv2.boxFilter(rgb_f[i], cv2.CV_64F, (31, 31), borderType=bt) for i in range(n)], axis=0)
    detail = rgb_f - base
    sal = np.stack([
        cv2.GaussianBlur(np.abs(cv2.filter2D(y_stack[i], cv2.CV_64F, lap_k)), (11, 11), 5.0)
        for i in range(n)
    ], axis=0)

    win = np.argmax(sal, axis=0)
    p_init = (np.arange(n)[:, None, None] == win[None, :, :]).astype(np.float64)
    w_b = _refine_weights(guides, p_init, radius=r_b, eps=eps_b)
    w_d = _refine_weights(guides, p_init, radius=r_d, eps=eps_d)

    fused = np.sum(w_b[:, :, :, None] * base + w_d[:, :, :, None] * detail, axis=0)
    return np.clip(np.round(fused), 0, 255).astype(np.uint8)


def add_gaussian_noise(img, sigma, seed=0):
    if sigma <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def add_noise_stack(rgb_stack, sigma, seed_base=500):
    if sigma <= 0:
        return rgb_stack.copy()
    return np.stack([
        add_gaussian_noise(rgb_stack[i], sigma, seed=seed_base + i)
        for i in range(rgb_stack.shape[0])
    ], axis=0)


def add_poisson_gaussian(rgb_stack, gain=1.0, read_sigma=3.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.maximum(rgb_stack.astype(np.float64), 0.0)
    noisy = rng.poisson(x * gain) / gain + rng.normal(0.0, read_sigma, x.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def _pair_mi_gray(src_gray, fused_gray, bins=64):
    hist_2d, _, _ = np.histogram2d(
        src_gray.ravel(), fused_gray.ravel(), bins=bins, range=[[0, 256], [0, 256]]
    )
    pxy = hist_2d / (hist_2d.sum() + 1e-12)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log2(pxy[nz] / (px * py)[nz])))


def compute_mi(sources, fused_rgb):
    fused_gray = cv2.cvtColor(fused_rgb, cv2.COLOR_RGB2GRAY)
    return float(np.mean([
        _pair_mi_gray(cv2.cvtColor(s, cv2.COLOR_RGB2GRAY), fused_gray)
        for s in sources
    ]))


def _dft_shift_rgb(img_u8, tx, ty, pad=16):
    padded = cv2.copyMakeBorder(img_u8.astype(np.float64), pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    hp, wp, _ = padded.shape
    fy = np.fft.fftfreq(hp)[:, None]
    fx = np.fft.rfftfreq(wp)[None, :]
    phase = np.exp(-2j * np.pi * (fx * tx + fy * ty))
    out = np.empty_like(padded)
    for c in range(3):
        out[:, :, c] = np.fft.irfft2(np.fft.rfft2(padded[:, :, c]) * phase, s=(hp, wp))
    crop = out[pad:pad + img_u8.shape[0], pad:pad + img_u8.shape[1]]
    return np.clip(np.round(crop), 0, 255).astype(np.uint8)


def align_stack_mode(rgb_stack, mode="dft", min_resp=0.25, max_step=4.0):
    n, h, w, _ = rgb_stack.shape
    c = n // 2
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    grays = [cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2GRAY).astype(np.float32) for i in range(n)]
    cum_dx = np.zeros(n, dtype=np.float64)
    cum_dy = np.zeros(n, dtype=np.float64)
    for direction in (1, -1):
        idxs = range(c, n - 1) if direction == 1 else range(c, 0, -1)
        for i in idxs:
            j = i + direction
            (dx, dy), r = cv2.phaseCorrelate(grays[i] - grays[i].mean(), grays[j] - grays[j].mean(), hann)
            if r >= min_resp and np.hypot(dx, dy) <= max_step:
                cum_dx[j] = cum_dx[i] + dx
                cum_dy[j] = cum_dy[i] + dy
            else:
                cum_dx[j] = cum_dx[i]
                cum_dy[j] = cum_dy[i]

    aligned = rgb_stack.copy()
    for j in range(n):
        if np.hypot(cum_dx[j], cum_dy[j]) > 0.05:
            tx, ty = -cum_dx[j], -cum_dy[j]
            if mode == "dft":
                aligned[j] = _dft_shift_rgb(rgb_stack[j], tx, ty, pad=16)
            else:
                flag = cv2.INTER_CUBIC if mode == "cubic" else cv2.INTER_LINEAR
                m = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
                aligned[j] = cv2.warpAffine(rgb_stack[j], m, (w, h), flags=flag, borderMode=cv2.BORDER_REFLECT_101)
    return aligned, cum_dx, cum_dy