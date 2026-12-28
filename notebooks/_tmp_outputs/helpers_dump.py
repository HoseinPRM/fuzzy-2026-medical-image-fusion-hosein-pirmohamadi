# === estimate_noise_sigma (module: __main__) ===
def estimate_noise_sigma(gray_f):
    k_imm = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    resp = cv2.filter2D(gray_f, cv2.CV_64F, k_imm)
    valid = (gray_f > 5.0) & (gray_f < 250.0)
    vals = np.abs(resp[valid]) if np.sum(valid) >= 100 else np.abs(resp).ravel()
    return float(np.median(vals) / (6.0 * 0.6745))

# === _multiscale_focus_maps (module: __main__) ===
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

# === _opponent_chroma_pair (module: __main__) ===
def _opponent_chroma_pair(rgb_f):
    r, g, b = rgb_f[:, :, :, 0], rgb_f[:, :, :, 1], rgb_f[:, :, :, 2]
    return 0.5 * (r - g), 0.25 * (r + g - 2.0 * b)

# === _joint_noise_q95_cached (module: __main__) ===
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

# === _refine_weights (module: __main__) ===
def _refine_weights(guides, decision_maps, radius, eps):
    n = decision_maps.shape[0]
    w = np.zeros_like(decision_maps)
    for i in range(n):
        w[i] = np.clip(_gf_gray(guides[i], decision_maps[i], radius=radius, eps=eps), 0.0, 1.0)
    return (w + 1e-8) / np.sum(w + 1e-8, axis=0, keepdims=True)

# === fuse_gff_multistack (module: __main__) ===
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

# === fuse_avg_stack (module: __main__) ===
def fuse_avg_stack(rgb_stack):
    return np.clip(np.round(np.mean(rgb_stack.astype(np.float64), axis=0)), 0, 255).astype(np.uint8)

# === add_gaussian_noise (module: __main__) ===
def add_gaussian_noise(img, sigma, seed=0):
    if sigma <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)

# === add_noise_stack (module: __main__) ===
def add_noise_stack(rgb_stack, sigma, seed_base=500):
    if sigma <= 0:
        return rgb_stack.copy()
    return np.stack([
        add_gaussian_noise(rgb_stack[i], sigma, seed=seed_base + i)
        for i in range(rgb_stack.shape[0])
    ], axis=0)

# === add_poisson_gaussian (module: __main__) ===
def add_poisson_gaussian(rgb_stack, gain=1.0, read_sigma=3.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.maximum(rgb_stack.astype(np.float64), 0.0)
    noisy = rng.poisson(x * gain) / gain + rng.normal(0.0, read_sigma, x.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
