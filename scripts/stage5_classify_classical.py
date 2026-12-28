"""Stage 5A: Classical downstream classification on CCCID AiF images (N=1,159).

Protocols (strict StratifiedGroupKFold on slide_prefix, 0 leakage):
- Matched: train and test inside the same scenario (clean, gauss10, poisson_gauss).
- Cross-domain (Clean -> Noisy): train on clean, evaluate on unseen-slide gauss10
  and poisson_gauss.

Upgrades in this version:
- Parallel (method, classifier, fold) execution with n_jobs=1 per worker and
  longest-processing-time-first scheduling (xgboost -> lgbm -> others).
- LogisticRegression uses alpha=2.0 (equivalent to C=0.5 in sklearn 1.10+).
- Saves OOF probabilities for all 5 classifiers to compute Macro ROC-AUC,
  Top-3 Accuracy, and a 5-model soft-voting ensemble (ensemble5).
- Per-fold atomic .npz checkpoints for instant resume.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import binomtest
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from skimage.filters import threshold_otsu
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from xgboost import XGBClassifier

SCENARIOS = ("clean", "gauss10", "poisson_gauss")
METHODS = ("center_z5", "averaging", "pca", "gff", "v5_final")
CLASSIFIERS = ("logreg", "svc_rbf", "extratrees", "lgbm", "xgboost")
ALL_CLASSIFIERS = CLASSIFIERS + ("ensemble5",)
TASK_PRIORITY = ("xgboost", "lgbm", "extratrees", "svc_rbf", "logreg")
EVAL_KEYS = (
    ("matched", "clean", "clean", "matched__clean"),
    ("matched", "gauss10", "gauss10", "matched__gauss10"),
    ("matched", "poisson_gauss", "poisson_gauss", "matched__poisson_gauss"),
    ("clean2noisy", "clean", "gauss10", "clean2noisy__gauss10"),
    ("clean2noisy", "clean", "poisson_gauss", "clean2noisy__poisson_gauss"),
)

GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GLCM_DISTS = (1, 2, 4)
GLCM_ANGLES = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
LBP_CONFIGS = ((8, 1), (16, 2), (24, 3))
DOG_SIGMAS = ((1.0, 2.0), (2.0, 4.0), (4.0, 8.0), (8.0, 16.0))
N_CLASSES = 17
ALL_LABELS = np.arange(N_CLASSES, dtype=np.int64)

_W_FEAT_CACHE = {}
_W_Y = None
_W_FOLDS = None
_W_FEAT_DIR = None


def _color_stats(arr, mask=None):
    feats = []
    for c in range(arr.shape[2]):
        vals = arr[:, :, c][mask] if mask is not None else arr[:, :, c].ravel()
        if vals.size < 16:
            vals = arr[:, :, c].ravel()
        q10, q50, q90 = np.percentile(vals, (10, 50, 90))
        feats.extend([float(np.mean(vals)), float(np.std(vals)), float(q10), float(q50), float(q90)])
    return feats


def _lbp_hist(lbp_arr, n_bins, mask=None):
    vals = lbp_arr[mask] if mask is not None else lbp_arr.ravel()
    if vals.size < 16:
        vals = lbp_arr.ravel()
    iv = np.clip(vals.astype(np.int64), 0, n_bins - 1)
    h = np.bincount(iv, minlength=n_bins).astype(np.float64)
    return (h / max(h.sum(), 1.0)).tolist()


def _grad_stats(arr, mask=None):
    vals = arr[mask] if mask is not None else arr.ravel()
    if vals.size < 16:
        vals = arr.ravel()
    q90, q95 = np.percentile(vals, (90, 95))
    return [float(np.mean(vals)), float(np.std(vals)), float(q90), float(q95)]


def _lap_stats(arr, mask=None):
    vals = arr[mask] if mask is not None else arr.ravel()
    if vals.size < 16:
        vals = arr.ravel()
    return [float(np.mean(vals)), float(np.std(vals)), float(np.percentile(vals, 90))]


def _morphology_and_nucleus_feats(gray_u8, gray_s, lab, roi):
    h, w = gray_u8.shape
    roi_u8 = (roi.astype(np.uint8) * 255)
    roi_area_frac = float(roi.mean())

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(roi.astype(np.uint8), connectivity=8)
    valid_areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([], dtype=np.int32)
    big_areas = valid_areas[valid_areas >= 30]
    n_comps = float(len(big_areas))

    largest_frac = 0.0
    solidity = 0.0
    extent = 0.0
    aspect = 1.0
    eq_diam = 0.0
    ecc = 0.0
    filled_frac = roi_area_frac

    contours, _ = cv2.findContours(roi_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area >= 10.0:
            largest_frac = area / float(h * w)
            eq_diam = float(np.sqrt(4.0 * area / np.pi)) / float(max(h, w))
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            if hull_area > 1e-6:
                solidity = area / hull_area
            _, _, bw, bh = cv2.boundingRect(cnt)
            if bw > 0 and bh > 0:
                extent = area / float(bw * bh)
                aspect = float(min(bw, bh)) / float(max(bw, bh))
            if len(cnt) >= 5:
                try:
                    _, (ax1, ax2), _ = cv2.fitEllipse(cnt)
                    ma, m_maj = sorted((float(ax1), float(ax2)))
                    if m_maj > 1e-6:
                        ecc = float(np.sqrt(max(0.0, 1.0 - (ma / m_maj) ** 2)))
                except cv2.error:
                    ecc = 0.0
            filled_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(filled_mask, contours, -1, 1, thickness=cv2.FILLED)
            filled_frac = float(filled_mask.mean())

    m = cv2.moments(roi.astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(m).ravel()
    hu_log = (-np.sign(hu) * np.log10(np.abs(hu) + 1e-12)).tolist()

    roi_vals = gray_s[roi]
    if roi_vals.size >= 50 and int(roi_vals.max()) > int(roi_vals.min()):
        thr_nuc = float(threshold_otsu(roi_vals))
        nuc_mask = roi & (gray_s <= thr_nuc)
        if nuc_mask.sum() < 10:
            nuc_mask = roi & (gray_s <= np.percentile(roi_vals, 20))
    else:
        nuc_mask = roi

    cyto_mask = roi & (~nuc_mask)
    nuc_frac = float(nuc_mask.sum()) / max(float(roi.sum()), 1.0)
    gf = gray_u8.astype(np.float64)
    nuc_mean = float(gf[nuc_mask].mean()) if nuc_mask.sum() >= 5 else float(gf.mean())
    nuc_std = float(gf[nuc_mask].std()) if nuc_mask.sum() >= 5 else float(gf.std())
    cyto_mean = float(gf[cyto_mask].mean()) if cyto_mask.sum() >= 5 else float(gf.mean())
    nc_contrast = cyto_mean - nuc_mean
    nuc_a = float(lab[:, :, 1][nuc_mask].mean()) if nuc_mask.sum() >= 5 else float(lab[:, :, 1].mean())
    nuc_b = float(lab[:, :, 2][nuc_mask].mean()) if nuc_mask.sum() >= 5 else float(lab[:, :, 2].mean())

    return [
        roi_area_frac,
        filled_frac,
        n_comps,
        largest_frac,
        solidity,
        ecc,
        extent,
        aspect,
        eq_diam,
        *hu_log,
        nuc_frac,
        nuc_mean,
        nuc_std,
        nuc_a,
        nuc_b,
        nc_contrast,
    ]


def _radial_fft_energy(gray_f, n_bands=8):
    h, w = gray_f.shape
    zc = gray_f - float(gray_f.mean())
    fshift = np.fft.fftshift(np.fft.fft2(zc))
    power = (fshift.real ** 2 + fshift.imag ** 2)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = float(min(h, w) / 2.0)
    edges = np.geomspace(1.0, r_max, n_bands + 1)
    total_e = float(power[rad >= 1.0].sum()) + 1e-12
    feats = []
    for i in range(n_bands):
        m = (rad >= edges[i]) & (rad <= edges[i + 1] if i == n_bands - 1 else rad < edges[i + 1])
        feats.append(float(np.log10(float(power[m].sum()) / total_e + 1e-12)))
    return feats


def extract_image_features(img_path):
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_f = rgb.astype(np.float64) / 255.0
    hsv = rgb2hsv(rgb_f)
    lab = rgb2lab(rgb_f)
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_f = gray_u8.astype(np.float64)
    gray_s = cv2.GaussianBlur(gray_u8, (0, 0), 1.5)

    if int(gray_s.max()) == int(gray_s.min()):
        roi = np.ones_like(gray_u8, dtype=bool)
    else:
        thr = float(threshold_otsu(gray_s))
        roi = gray_s < thr
        if roi.mean() > 0.85:
            roi = gray_s <= thr
        if roi.sum() < 50:
            roi = np.ones_like(gray_u8, dtype=bool)

    feats = []
    feats.extend(_color_stats(rgb_f, None))
    feats.extend(_color_stats(hsv, None))
    feats.extend(_color_stats(lab, None))
    feats.extend(_color_stats(rgb_f, roi))
    feats.extend(_color_stats(hsv, roi))
    feats.extend(_color_stats(lab, roi))

    rf, gf, bf = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    for dch in (rf - gf, rf - bf, gf - bf):
        vals = dch[roi]
        feats.extend([float(vals.mean()), float(vals.std())])

    feats.extend(_morphology_and_nucleus_feats(gray_u8, gray_s, lab, roi))

    for p, r in LBP_CONFIGS:
        lbp = local_binary_pattern(gray_u8, P=p, R=r, method="uniform")
        feats.extend(_lbp_hist(lbp, p + 2, None))
        feats.extend(_lbp_hist(lbp, p + 2, roi))

    gray_q = (gray_u8 // 8).astype(np.uint8)
    glcm = graycomatrix(gray_q, distances=list(GLCM_DISTS), angles=list(GLCM_ANGLES), levels=32, symmetric=True, normed=True)
    for prop in GLCM_PROPS:
        mat = graycoprops(glcm, prop)
        for d_idx in range(len(GLCM_DISTS)):
            feats.append(float(np.mean(mat[d_idx])))

    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    lap = np.abs(cv2.Laplacian(gray_f, cv2.CV_64F, ksize=3))
    feats.extend(_grad_stats(gmag, None))
    feats.extend(_grad_stats(gmag, roi))
    feats.extend(_lap_stats(lap, None))
    feats.extend(_lap_stats(lap, roi))
    for s1, s2 in DOG_SIGMAS:
        dog = cv2.GaussianBlur(gray_f, (0, 0), s1) - cv2.GaussianBlur(gray_f, (0, 0), s2)
        feats.append(float(dog.std()))
        feats.append(float(dog[roi].std()) if roi.sum() >= 16 else float(dog.std()))

    feats.extend(_radial_fft_energy(gray_f, n_bands=8))

    vec = np.asarray(feats, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def _extract_chunk(task):
    paths, indices = task
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        out = [extract_image_features(p) for p in paths]
    return indices, np.stack(out, axis=0)


def _save_npy_atomic(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npy")
    with open(tmp_path, "wb") as f:
        np.save(f, arr)
    os.replace(tmp_path, path)


def _save_npz_atomic(path, arrays_dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **arrays_dict)
    os.replace(tmp_path, path)


def extract_or_load_features(out_root, df_man, scenario, method, workers=6, chunk_size=64):
    feat_path = out_root / "_features" / f"{scenario}_{method}.npy"
    if feat_path.exists():
        arr = np.load(feat_path)
        if arr.shape[0] == len(df_man) and np.isfinite(arr).all():
            return arr, 0.0

    t0 = time.perf_counter()
    img_dir = out_root / scenario / method
    filenames = df_man["filename"].tolist()
    paths = [str(img_dir / fn) for fn in filenames]
    idxs = list(range(len(paths)))

    tasks = [
        (paths[i:i + chunk_size], idxs[i:i + chunk_size])
        for i in range(0, len(paths), chunk_size)
    ]
    rows = [None] * len(paths)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_extract_chunk, t) for t in tasks]
        for fut in as_completed(futs):
            c_idx, c_arr = fut.result()
            for j, real_i in enumerate(c_idx):
                rows[real_i] = c_arr[j]

    mat = np.stack(rows, axis=0).astype(np.float32)
    if not np.isfinite(mat).all():
        raise RuntimeError(f"Non-finite features detected for {scenario}/{method}")
    _save_npy_atomic(feat_path, mat)
    return mat, time.perf_counter() - t0


def build_classifier(name, n_jobs=1, seed=42):
    if name == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=2.0, max_iter=2000, class_weight="balanced", random_state=seed)),
        ])
    if name == "svc_rbf":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed)),
        ])
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=400,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        )
    if name == "lgbm":
        return LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            colsample_bytree=0.7,
            subsample=0.8,
            subsample_freq=1,
            class_weight="balanced",
            n_jobs=n_jobs,
            random_state=seed,
            verbose=-1,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_lambda=2.0,
            min_child_weight=2,
            tree_method="hist",
            eval_metric="mlogloss",
            n_jobs=n_jobs,
            random_state=seed,
        )
    raise ValueError(f"Unknown classifier: {name}")


def fit_classifier(clf, name, X_tr, y_tr):
    if name == "xgboost":
        sw = compute_sample_weight("balanced", y_tr)
        clf.fit(X_tr, y_tr, sample_weight=sw)
    else:
        clf.fit(X_tr, y_tr)
    return clf


def _predict_proba_aligned(clf, X, n_classes=N_CLASSES):
    raw = clf.predict_proba(X).astype(np.float32)
    classes = np.asarray(clf.classes_, dtype=np.int64)
    if len(classes) == n_classes and np.array_equal(classes, ALL_LABELS):
        out = raw
    else:
        out = np.zeros((X.shape[0], n_classes), dtype=np.float32)
        out[:, classes] = raw
    row_sum = np.sum(out, axis=1, keepdims=True)
    return out / np.maximum(row_sum, 1e-12)


def _init_worker_clf(manifest_path_str, feat_dir_str):
    global _W_Y, _W_FOLDS, _W_FEAT_DIR, _W_FEAT_CACHE
    df_man = pd.read_csv(manifest_path_str).sort_values("idx").reset_index(drop=True)
    _W_Y = df_man["class_id"].to_numpy(dtype=np.int64)
    _W_FOLDS = df_man["fold"].to_numpy(dtype=np.int64)
    _W_FEAT_DIR = Path(feat_dir_str)
    _W_FEAT_CACHE = {}


def _get_worker_feat(scenario, method):
    key = (scenario, method)
    if key not in _W_FEAT_CACHE:
        _W_FEAT_CACHE[key] = np.load(_W_FEAT_DIR / f"{scenario}_{method}.npy")
    return _W_FEAT_CACHE[key]


def _run_clf_fold(task):
    method, c_name, f_id, ckpt_dir_str = task
    ckpt_path = Path(ckpt_dir_str) / f"{method}__{c_name}__f{f_id}.npz"
    if ckpt_path.exists():
        return ("skipped", method, c_name, f_id, 0.0)

    t0 = time.perf_counter()
    with threadpool_limits(limits=1):
        tr = _W_FOLDS != f_id
        va = _W_FOLDS == f_id
        va_idx = np.flatnonzero(va).astype(np.int64)

        X_c = _get_worker_feat("clean", method)
        X_g = _get_worker_feat("gauss10", method)
        X_p = _get_worker_feat("poisson_gauss", method)
        y_tr = _W_Y[tr]

        out = {"va_idx": va_idx}

        clf_c = build_classifier(c_name, n_jobs=1, seed=42 + f_id)
        fit_classifier(clf_c, c_name, X_c[tr], y_tr)
        out["pred__matched__clean"] = clf_c.predict(X_c[va]).astype(np.int64)
        out["prob__matched__clean"] = _predict_proba_aligned(clf_c, X_c[va])
        out["pred__clean2noisy__gauss10"] = clf_c.predict(X_g[va]).astype(np.int64)
        out["prob__clean2noisy__gauss10"] = _predict_proba_aligned(clf_c, X_g[va])
        out["pred__clean2noisy__poisson_gauss"] = clf_c.predict(X_p[va]).astype(np.int64)
        out["prob__clean2noisy__poisson_gauss"] = _predict_proba_aligned(clf_c, X_p[va])

        for sc, X_s in (("gauss10", X_g), ("poisson_gauss", X_p)):
            clf_n = build_classifier(c_name, n_jobs=1, seed=42 + f_id)
            fit_classifier(clf_n, c_name, X_s[tr], y_tr)
            out[f"pred__matched__{sc}"] = clf_n.predict(X_s[va]).astype(np.int64)
            out[f"prob__matched__{sc}"] = _predict_proba_aligned(clf_n, X_s[va])

        _save_npz_atomic(ckpt_path, out)
    return ("done", method, c_name, f_id, time.perf_counter() - t0)


def holm_bonferroni(p_vals):
    p_arr = np.asarray(p_vals, dtype=np.float64)
    m = len(p_arr)
    order = np.argsort(p_arr)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_arr[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def _slide_confusion_tensors(y_true, y_pred, slide_codes, n_slides, n_classes=N_CLASSES):
    cm_s = np.zeros((n_slides, n_classes, n_classes), dtype=np.int32)
    np.add.at(cm_s, (slide_codes, y_true, y_pred), 1)
    return cm_s


def _metrics_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    row_s = cm.sum(axis=1).astype(np.float64)
    col_s = cm.sum(axis=0).astype(np.float64)
    pres = row_s > 0
    acc = float(tp.sum() / max(cm.sum(), 1))
    bal_acc = float((tp[pres] / row_s[pres]).mean())
    denom = row_s + col_s
    f1_c = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    macro_f1 = float(f1_c[pres].mean())
    return acc, bal_acc, macro_f1


def cluster_boot_ci_and_diff(y_true, pred_a, pred_b, slide_codes, n_boot=1000, seed=42):
    n_slides = int(slide_codes.max()) + 1
    cm_a = _slide_confusion_tensors(y_true, pred_a, slide_codes, n_slides)
    cm_b = None if pred_b is None else _slide_confusion_tensors(y_true, pred_b, slide_codes, n_slides)
    rng = np.random.default_rng(seed)

    flat_a = cm_a.reshape(n_slides, N_CLASSES * N_CLASSES).astype(np.float64)
    flat_b = None if cm_b is None else cm_b.reshape(n_slides, N_CLASSES * N_CLASSES).astype(np.float64)

    f1_a = np.empty(n_boot, dtype=np.float64)
    acc_a = np.empty(n_boot, dtype=np.float64)
    f1_d = np.empty(n_boot, dtype=np.float64) if flat_b is not None else None
    acc_d = np.empty(n_boot, dtype=np.float64) if flat_b is not None else None

    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_slides, size=n_slides), minlength=n_slides).astype(np.float64)
        cma = (w @ flat_a).reshape(N_CLASSES, N_CLASSES)
        aa, _, fa = _metrics_from_cm(cma)
        acc_a[b] = aa
        f1_a[b] = fa
        if flat_b is not None:
            cmb = (w @ flat_b).reshape(N_CLASSES, N_CLASSES)
            ab, _, fb = _metrics_from_cm(cmb)
            acc_d[b] = aa - ab
            f1_d[b] = fa - fb

    if flat_b is None:
        return (
            float(np.percentile(f1_a, 2.5)),
            float(np.percentile(f1_a, 97.5)),
            float(np.percentile(acc_a, 2.5)),
            float(np.percentile(acc_a, 97.5)),
        )
    return (
        float(np.percentile(f1_d, 2.5)),
        float(np.percentile(f1_d, 97.5)),
        float(np.percentile(acc_d, 2.5)),
        float(np.percentile(acc_d, 97.5)),
    )


def _safe_macro_auc(y_true, probs):
    p_norm = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return float(roc_auc_score(y_true, p_norm, multi_class="ovr", average="macro", labels=ALL_LABELS))


def _safe_top3(y_true, probs):
    p_norm = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return float(top_k_accuracy_score(y_true, p_norm, k=3, labels=ALL_LABELS))


def run_selftest(out_root, df_man, workers=6):
    import tempfile

    print("[SELFTEST] Checking feature extraction on 5 images...")
    t0 = time.perf_counter()
    vecs = []
    for i in range(5):
        p = out_root / "clean" / "v5_final" / df_man.loc[i, "filename"]
        v = extract_image_features(p)
        if not np.isfinite(v).all():
            raise AssertionError(f"Non-finite features on idx={i}")
        vecs.append(v)
    dt_feat = (time.perf_counter() - t0) / 5.0
    n_feat = vecs[0].shape[0]
    est_feat_min = (len(df_man) * len(SCENARIOS) * len(METHODS) * dt_feat) / (max(workers, 1) * 60.0)
    print(f"[PASS] Feature dim={n_feat} | {dt_feat:.3f}s/img (1 core) | est. 17,385 imgs ({workers} workers): ~{est_feat_min:.1f} min")

    print("[SELFTEST] Checking all 5 classifiers (n_jobs=1, predict_proba, alpha=2.0) on fold 0...")
    rng = np.random.default_rng(42)
    X_syn = rng.normal(0.0, 1.0, (len(df_man), n_feat)).astype(np.float32)
    y = df_man["class_id"].to_numpy()
    folds = df_man["fold"].to_numpy()
    tr, va = folds != 0, folds == 0

    tot_1fold = 0.0
    probs_list = []
    with threadpool_limits(limits=1):
        for c_name in CLASSIFIERS:
            t1 = time.perf_counter()
            clf = build_classifier(c_name, n_jobs=1, seed=42)
            fit_classifier(clf, c_name, X_syn[tr], y[tr])
            preds = clf.predict(X_syn[va])
            probs = _predict_proba_aligned(clf, X_syn[va])
            dt = time.perf_counter() - t1
            tot_1fold += dt
            if preds.shape != (va.sum(),) or probs.shape != (va.sum(), N_CLASSES):
                raise AssertionError(f"Bad shapes for {c_name}: {preds.shape}, {probs.shape}")
            if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
                raise AssertionError(f"Invalid probabilities for {c_name}")
            probs_list.append(probs)
            print(f"  {c_name:12s}: OK ({dt:.2f}s / 1 fold, n_jobs=1)")

    ens_prob = np.mean(probs_list, axis=0)
    t3 = _safe_top3(y[va], ens_prob)
    auc_txt = f"{_safe_macro_auc(y[va], ens_prob):.3f}" if len(np.unique(y[va])) == N_CLASSES else "skip(fold-missing-cls)"
    print(f"[PASS] Probabilities, ensemble5, Top-3 ({t3:.3f}), Macro-AUC ({auc_txt}) OK")

    with tempfile.TemporaryDirectory() as td:
        p_tmp = Path(td) / "test_ckpt.npz"
        _save_npz_atomic(p_tmp, {"a": np.array([1, 2, 3], dtype=np.int64), "p": ens_prob})
        with np.load(p_tmp) as loaded:
              if not np.array_equal(loaded["a"], np.array([1, 2, 3], dtype=np.int64)):
                  raise AssertionError("Atomic npz roundtrip failed!")
    print("[PASS] Atomic .npz checkpoint roundtrip OK")

    # 75 (scenario, method, fold) fits across 6 parallel workers (n_jobs=1 each)
    est_clf_min_ideal = (tot_1fold * 75.0) / (max(workers, 1) * 60.0)
    est_clf_min_hi = est_clf_min_ideal * 1.25
    print(f"[PASS] Est. parallel training (75 fits, {workers} workers x n_jobs=1): ~{est_clf_min_ideal:.1f}–{est_clf_min_hi:.1f} min")
    print(f"[ESTIMATE] Total end-to-end Stage 5A (first run): ~{est_feat_min + est_clf_min_ideal:.1f}–{est_feat_min + est_clf_min_hi:.1f} min")


def main():
    parser = argparse.ArgumentParser(description="Stage 5A classical cytology classification on CCCID AiF.")
    parser.add_argument("--data-dir", default="data/processed/cccid_aif")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    out_root = ROOT / args.data_dir
    res_dir = ROOT / "results"
    ckpt_dir = res_dir / "_stage5_classical_ckpts"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_root / "manifest.csv"
    df_man = pd.read_csv(manifest_path).sort_values("idx").reset_index(drop=True)
    y = df_man["class_id"].to_numpy(dtype=np.int64)
    folds = df_man["fold"].to_numpy(dtype=np.int64)
    slide_codes = pd.Categorical(df_man["slide_prefix"]).codes.astype(np.int64)

    if args.selftest:
        run_selftest(out_root, df_man, workers=args.workers)
        return

    print("=== 1. Extracting / Loading Cached Features (15 sets x 1,159 images) ===")
    t_f0 = time.perf_counter()
    for sc in SCENARIOS:
        for m in METHODS:
            X_sm, dt = extract_or_load_features(out_root, df_man, sc, m, workers=args.workers)
            tag = "cached" if dt == 0.0 else f"{dt:.1f}s"
            print(f"  {sc:14s} | {m:10s} | shape={X_sm.shape} ({tag})")
    print(f"Feature stage ready in {time.perf_counter() - t_f0:.1f}s")

    print("\n=== 2. Running Parallel 5-Fold StratifiedGroupKFold (Matched + Clean->Noisy) ===")
    all_tasks = [
        (m, c_name, f_id, str(ckpt_dir))
        for c_name in TASK_PRIORITY
        for m in METHODS
        for f_id in range(5)
    ]
    pending_tasks = [
        t for t in all_tasks
        if not (ckpt_dir / f"{t[0]}__{t[1]}__f{t[2]}.npz").exists()
    ]
    print(
        f"Fold tasks: {len(all_tasks)} total | already complete: {len(all_tasks) - len(pending_tasks)} | "
        f"pending: {len(pending_tasks)} | workers: {args.workers} (n_jobs=1 each)"
    )

    if pending_tasks:
        t_c0 = time.perf_counter()
        interrupted = False
        feat_dir = out_root / "_features"
        ex = ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_init_worker_clf,
            initargs=(str(manifest_path), str(feat_dir)),
        )
        try:
            futs = [ex.submit(_run_clf_fold, t) for t in pending_tasks]
            with tqdm(total=len(pending_tasks), desc="Stage 5A folds") as pbar:
                for fut in as_completed(futs):
                    fut.result()
                    pbar.update(1)
        except KeyboardInterrupt:
            interrupted = True
            print("\n[INTERRUPTED] Finished fold checkpoints are safely saved; re-run to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
        else:
            ex.shutdown(wait=True)
        print(f"Training stage wall time: {(time.perf_counter() - t_c0) / 60.0:.2f} min")
        if interrupted:
            sys.exit(130)

    print("\n=== 3. Assembling OOF Predictions, Probabilities & Ensemble5 ===")
    n_samples = len(df_man)
    oof_pred = {}
    oof_prob = {}
    for m in METHODS:
        for c_name in CLASSIFIERS:
            for _, _, _, ekey in EVAL_KEYS:
                oof_pred[(m, c_name, ekey)] = np.full(n_samples, -1, dtype=np.int64)
                oof_prob[(m, c_name, ekey)] = np.zeros((n_samples, N_CLASSES), dtype=np.float32)

            for f_id in range(5):
                cp = ckpt_dir / f"{m}__{c_name}__f{f_id}.npz"
                with np.load(cp) as data:
                    va_idx = data["va_idx"]
                    for _, _, _, ekey in EVAL_KEYS:
                        oof_pred[(m, c_name, ekey)][va_idx] = data[f"pred__{ekey}"]
                        oof_prob[(m, c_name, ekey)][va_idx] = data[f"prob__{ekey}"]
            for _, _, _, ekey in EVAL_KEYS:
                if (oof_pred[(m, c_name, ekey)] < 0).any():
                    raise RuntimeError(f"Missing OOF preds for {m}/{c_name}/{ekey}")

        for _, _, _, ekey in EVAL_KEYS:
            ens_p = np.mean([oof_prob[(m, c_name, ekey)] for c_name in CLASSIFIERS], axis=0).astype(np.float32)
            ens_p /= np.maximum(ens_p.sum(axis=1, keepdims=True), 1e-12)
            oof_prob[(m, "ensemble5", ekey)] = ens_p
            oof_pred[(m, "ensemble5", ekey)] = np.argmax(ens_p, axis=1).astype(np.int64)

    print("\n=== 4. Computing Summary Metrics & Cluster-Bootstrap / McNemar Statistics ===")
    sum_rows = []
    for proto, tr_sc, te_sc, ekey in EVAL_KEYS:
        for c_name in ALL_CLASSIFIERS:
            for m in METHODS:
                pred = oof_pred[(m, c_name, ekey)]
                prob = oof_prob[(m, c_name, ekey)]
                acc = float(accuracy_score(y, pred))
                bal = float(balanced_accuracy_score(y, pred))
                mf1 = float(f1_score(y, pred, average="macro", zero_division=0))
                wf1 = float(f1_score(y, pred, average="weighted", zero_division=0))
                mauc = _safe_macro_auc(y, prob)
                top3 = _safe_top3(y, prob)
                f1_lo, f1_hi, acc_lo, acc_hi = cluster_boot_ci_and_diff(y, pred, None, slide_codes, n_boot=1000, seed=42)
                sum_rows.append({
                    "protocol": proto,
                    "train_sc": tr_sc,
                    "test_sc": te_sc,
                    "classifier": c_name,
                    "method": m,
                    "accuracy": acc,
                    "acc_ci_lo": acc_lo,
                    "acc_ci_hi": acc_hi,
                    "balanced_acc": bal,
                    "macro_f1": mf1,
                    "f1_ci_lo": f1_lo,
                    "f1_ci_hi": f1_hi,
                    "weighted_f1": wf1,
                    "macro_auc": mauc,
                    "top3_acc": top3,
                })

    df_sum = pd.DataFrame(sum_rows)
    sum_path = res_dir / "stage5_classical_summary.csv"
    df_sum.to_csv(sum_path, index=False)

    stat_rows = []
    for proto, tr_sc, te_sc, ekey in EVAL_KEYS:
        for c_name in ALL_CLASSIFIERS:
            p_v5 = oof_pred[("v5_final", c_name, ekey)]
            ok_v5 = (p_v5 == y)
            f1_v5 = float(f1_score(y, p_v5, average="macro", zero_division=0))
            acc_v5 = float(np.mean(ok_v5))
            for base in ("center_z5", "averaging", "pca", "gff"):
                p_b = oof_pred[(base, c_name, ekey)]
                ok_b = (p_b == y)
                b_win = int(np.sum(ok_v5 & (~ok_b)))
                c_win = int(np.sum((~ok_v5) & ok_b))
                p_mcn = float(binomtest(b_win, b_win + c_win, 0.5).pvalue) if (b_win + c_win) > 0 else 1.0
                f1_b = float(f1_score(y, p_b, average="macro", zero_division=0))
                acc_b = float(np.mean(ok_b))
                fd_lo, fd_hi, ad_lo, ad_hi = cluster_boot_ci_and_diff(y, p_v5, p_b, slide_codes, n_boot=1000, seed=42)
                stat_rows.append({
                    "protocol": proto,
                    "test_sc": te_sc,
                    "classifier": c_name,
                    "vs": base,
                    "f1_diff": f1_v5 - f1_b,
                    "f1_diff_lo": fd_lo,
                    "f1_diff_hi": fd_hi,
                    "acc_diff": acc_v5 - acc_b,
                    "acc_diff_lo": ad_lo,
                    "acc_diff_hi": ad_hi,
                    "v5_only_ok": b_win,
                    "base_only_ok": c_win,
                    "p_mcnemar": p_mcn,
                })

    df_st = pd.DataFrame(stat_rows)
    df_st["p_holm"] = holm_bonferroni(df_st["p_mcnemar"].to_numpy())
    df_st["sig_005"] = df_st["p_holm"] < 0.05
    st_path = res_dir / "stage5_classical_stats.csv"
    df_st.to_csv(st_path, index=False)

    oof_save = {"y_true": y, "fold": folds}
    prob_save = {"y_true": y, "fold": folds}
    for (m, c_name, ekey), arr in oof_pred.items():
        oof_save[f"{m}__{c_name}__{ekey}"] = arr
        prob_save[f"{m}__{c_name}__{ekey}"] = oof_prob[(m, c_name, ekey)]
    np.savez_compressed(res_dir / "stage5_classical_oof.npz", **oof_save)
    np.savez_compressed(res_dir / "stage5_classical_probs.npz", **prob_save)

    print(f"\nSaved: {sum_path}")
    print(f"Saved: {st_path} (sig_005={int(df_st['sig_005'].sum())}/{len(df_st)})")
    print(f"Saved: {res_dir / 'stage5_classical_oof.npz'}")
    print(f"Saved: {res_dir / 'stage5_classical_probs.npz'}")

    print("\n=== Mean Macro-F1 across 5 base classifiers ===")
    piv_f1 = df_sum[df_sum["classifier"].isin(CLASSIFIERS)].pivot_table(
        index=["protocol", "test_sc"], columns="method", values="macro_f1", aggfunc="mean"
    )
    print(piv_f1[["center_z5", "averaging", "pca", "gff", "v5_final"]].round(4).to_string())

    print("\n=== Ensemble5 — Macro-F1 ===")
    piv_ef1 = df_sum[df_sum["classifier"] == "ensemble5"].pivot_table(
        index=["protocol", "test_sc"], columns="method", values="macro_f1"
    )
    print(piv_ef1[["center_z5", "averaging", "pca", "gff", "v5_final"]].round(4).to_string())

    print("\n=== Ensemble5 — Macro ROC-AUC ===")
    piv_auc = df_sum[df_sum["classifier"] == "ensemble5"].pivot_table(
        index=["protocol", "test_sc"], columns="method", values="macro_auc"
    )
    print(piv_auc[["center_z5", "averaging", "pca", "gff", "v5_final"]].round(4).to_string())

    print("\n=== Ensemble5 — Accuracy ===")
    piv_acc = df_sum[df_sum["classifier"] == "ensemble5"].pivot_table(
        index=["protocol", "test_sc"], columns="method", values="accuracy"
    )
    print(piv_acc[["center_z5", "averaging", "pca", "gff", "v5_final"]].round(4).to_string())

    print("\n=== Per-Classifier Macro-F1 ===")
    piv_all = df_sum.pivot_table(index=["protocol", "test_sc", "classifier"], columns="method", values="macro_f1")
    print(piv_all[["center_z5", "averaging", "pca", "gff", "v5_final"]].round(4).to_string())


if __name__ == "__main__":
    main()