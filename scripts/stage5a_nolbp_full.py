"""Stage 5A-bis: Full 5-classifier + ensemble5 ablation without LBP (166 features).

Uses cached features in data/processed/cccid_aif/_features/ with LBP indices
[118..225] dropped (retaining color, opponent, morphology/nucleus, GLCM,
gradient/Laplacian/DoG, and radial FFT = 166 dims). Hyperparameters match
stage5_classify_classical.py for an exact apples-to-apples ablation.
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

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV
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
KEEP_IDX = np.r_[:118, 226:274]
N_CLASSES = 17
ALL_LABELS = np.arange(N_CLASSES, dtype=np.int64)

_W_FEAT_CACHE = {}
_W_Y = None
_W_FOLDS = None
_W_FEAT_DIR = None


def _save_npz_atomic(path, arrays_dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **arrays_dict)
    os.replace(tmp_path, path)


def build_classifier(name, cv_k=5, seed=42):
    if name == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=2.0, max_iter=2000, class_weight="balanced", random_state=seed)),
        ])
    if name == "svc_rbf":
        base_svc = SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(base_svc, method="sigmoid", cv=cv_k, ensemble=False)),
        ])
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=400,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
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
            n_jobs=1,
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
            n_jobs=1,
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


def _predict_proba_aligned(clf, X):
    raw = clf.predict_proba(X).astype(np.float32)
    classes = np.asarray(clf.classes_, dtype=np.int64)
    if len(classes) == N_CLASSES and np.array_equal(classes, ALL_LABELS):
        out = raw
    else:
        out = np.zeros((X.shape[0], N_CLASSES), dtype=np.float32)
        out[:, classes] = raw
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def _init_worker(manifest_path_str, feat_dir_str):
    global _W_Y, _W_FOLDS, _W_FEAT_DIR, _W_FEAT_CACHE
    df_man = pd.read_csv(manifest_path_str).sort_values("idx").reset_index(drop=True)
    _W_Y = df_man["class_id"].to_numpy(dtype=np.int64)
    _W_FOLDS = df_man["fold"].to_numpy(dtype=np.int64)
    _W_FEAT_DIR = Path(feat_dir_str)
    _W_FEAT_CACHE = {}


def _get_feat(scenario, method):
    key = (scenario, method)
    if key not in _W_FEAT_CACHE:
        _W_FEAT_CACHE[key] = np.load(_W_FEAT_DIR / f"{scenario}_{method}.npy")[:, KEEP_IDX]
    return _W_FEAT_CACHE[key]


def _run_fold(task):
    method, c_name, f_id, ckpt_dir_str = task
    ckpt_path = Path(ckpt_dir_str) / f"{method}__{c_name}__f{f_id}.npz"
    if ckpt_path.exists():
        return ("skipped", method, c_name, f_id, 0.0)

    t0 = time.perf_counter()
    with threadpool_limits(limits=1):
        tr = _W_FOLDS != f_id
        va = _W_FOLDS == f_id
        va_idx = np.flatnonzero(va).astype(np.int64)
        y_tr = _W_Y[tr]
        counts = np.bincount(y_tr, minlength=N_CLASSES)
        cv_k = max(2, min(5, int(counts[counts > 0].min())))

        X_c = _get_feat("clean", method)
        X_g = _get_feat("gauss10", method)
        X_p = _get_feat("poisson_gauss", method)

        out = {"va_idx": va_idx}
        clf_c = build_classifier(c_name, cv_k=cv_k, seed=42 + f_id)
        fit_classifier(clf_c, c_name, X_c[tr], y_tr)
        out["pred__matched__clean"] = clf_c.predict(X_c[va]).astype(np.int64)
        out["prob__matched__clean"] = _predict_proba_aligned(clf_c, X_c[va])
        out["pred__clean2noisy__gauss10"] = clf_c.predict(X_g[va]).astype(np.int64)
        out["prob__clean2noisy__gauss10"] = _predict_proba_aligned(clf_c, X_g[va])
        out["pred__clean2noisy__poisson_gauss"] = clf_c.predict(X_p[va]).astype(np.int64)
        out["prob__clean2noisy__poisson_gauss"] = _predict_proba_aligned(clf_c, X_p[va])

        for sc, X_s in (("gauss10", X_g), ("poisson_gauss", X_p)):
            clf_n = build_classifier(c_name, cv_k=cv_k, seed=42 + f_id)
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
    rm = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_arr[idx])
        rm = max(rm, val)
        adj[idx] = rm
    return adj


def _metrics_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    row_s = cm.sum(axis=1).astype(np.float64)
    col_s = cm.sum(axis=0).astype(np.float64)
    pres = row_s > 0
    acc = float(tp.sum() / max(cm.sum(), 1))
    bal_acc = float((tp[pres] / row_s[pres]).mean())
    denom = row_s + col_s
    f1_c = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return acc, bal_acc, float(f1_c[pres].mean())


def cluster_boot_ci_and_diff(y_true, pred_a, pred_b, slide_codes, n_boot=1000, seed=42):
    n_slides = int(slide_codes.max()) + 1
    cm_a = np.zeros((n_slides, N_CLASSES, N_CLASSES), dtype=np.int32)
    np.add.at(cm_a, (slide_codes, y_true, pred_a), 1)
    flat_a = cm_a.reshape(n_slides, N_CLASSES * N_CLASSES).astype(np.float64)

    flat_b = None
    if pred_b is not None:
        cm_b = np.zeros((n_slides, N_CLASSES, N_CLASSES), dtype=np.int32)
        np.add.at(cm_b, (slide_codes, y_true, pred_b), 1)
        flat_b = cm_b.reshape(n_slides, N_CLASSES * N_CLASSES).astype(np.float64)

    rng = np.random.default_rng(seed)
    f1_arr = np.empty(n_boot, dtype=np.float64)
    acc_arr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_slides, size=n_slides), minlength=n_slides).astype(np.float64)
        aa, _, fa = _metrics_from_cm((w @ flat_a).reshape(N_CLASSES, N_CLASSES))
        if flat_b is None:
            acc_arr[b], f1_arr[b] = aa, fa
        else:
            ab, _, fb = _metrics_from_cm((w @ flat_b).reshape(N_CLASSES, N_CLASSES))
            acc_arr[b], f1_arr[b] = aa - ab, fa - fb

    return (
        float(np.percentile(f1_arr, 2.5)),
        float(np.percentile(f1_arr, 97.5)),
        float(np.percentile(acc_arr, 2.5)),
        float(np.percentile(acc_arr, 97.5)),
    )


def _safe_macro_auc(y_true, probs):
    p_norm = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return float(roc_auc_score(y_true, p_norm, multi_class="ovr", average="macro", labels=ALL_LABELS))


def _safe_top3(y_true, probs):
    p_norm = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return float(top_k_accuracy_score(y_true, p_norm, k=3, labels=ALL_LABELS))


def main():
    parser = argparse.ArgumentParser(description="Stage 5A-bis No-LBP (166 feats) classification.")
    parser.add_argument("--data-dir", default="data/processed/cccid_aif")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out_root = ROOT / args.data_dir
    feat_dir = out_root / "_features"
    res_dir = ROOT / "results"
    ckpt_dir = res_dir / "_stage5a_nolbp_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_root / "manifest.csv"
    df_man = pd.read_csv(manifest_path).sort_values("idx").reset_index(drop=True)
    y = df_man["class_id"].to_numpy(dtype=np.int64)
    folds = df_man["fold"].to_numpy(dtype=np.int64)
    slide_codes = pd.Categorical(df_man["slide_prefix"]).codes.astype(np.int64)

    all_tasks = [
        (m, c_name, f_id, str(ckpt_dir))
        for c_name in TASK_PRIORITY
        for m in METHODS
        for f_id in range(5)
    ]
    pending = [t for t in all_tasks if not (ckpt_dir / f"{t[0]}__{t[1]}__f{t[2]}.npz").exists()]
    print(f"No-LBP (166 feats) tasks: {len(all_tasks)} total | done: {len(all_tasks) - len(pending)} | pending: {len(pending)} | workers: {args.workers}")

    if pending:
        t0 = time.perf_counter()
        interrupted = False
        ex = ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            initializer=_init_worker,
            initargs=(str(manifest_path), str(feat_dir)),
        )
        try:
            futs = [ex.submit(_run_fold, t) for t in pending]
            with tqdm(total=len(pending), desc="Stage 5A No-LBP") as pbar:
                for fut in as_completed(futs):
                    fut.result()
                    pbar.update(1)
        except KeyboardInterrupt:
            interrupted = True
            print("\n[INTERRUPTED] Finished checkpoints saved; re-run to resume.")
            ex.shutdown(wait=False, cancel_futures=True)
        else:
            ex.shutdown(wait=True)
        print(f"Wall time: {(time.perf_counter() - t0) / 60.0:.2f} min")
        if interrupted:
            sys.exit(130)

    n_samples = len(df_man)
    oof_pred, oof_prob = {}, {}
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

    sum_rows = []
    for proto, tr_sc, te_sc, ekey in EVAL_KEYS:
        for c_name in ALL_CLASSIFIERS:
            for m in METHODS:
                pred = oof_pred[(m, c_name, ekey)]
                prob = oof_prob[(m, c_name, ekey)]
                f1_lo, f1_hi, acc_lo, acc_hi = cluster_boot_ci_and_diff(y, pred, None, slide_codes, n_boot=1000, seed=42)
                sum_rows.append({
                    "protocol": proto,
                    "train_sc": tr_sc,
                    "test_sc": te_sc,
                    "classifier": c_name,
                    "method": m,
                    "accuracy": float(accuracy_score(y, pred)),
                    "acc_ci_lo": acc_lo,
                    "acc_ci_hi": acc_hi,
                    "balanced_acc": float(balanced_accuracy_score(y, pred)),
                    "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
                    "f1_ci_lo": f1_lo,
                    "f1_ci_hi": f1_hi,
                    "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
                    "macro_auc": _safe_macro_auc(y, prob),
                    "top3_acc": _safe_top3(y, prob),
                })

    df_sum = pd.DataFrame(sum_rows)
    sum_path = res_dir / "stage5a_nolbp_summary.csv"
    df_sum.to_csv(sum_path, index=False)

    stat_rows = []
    for proto, _, te_sc, ekey in EVAL_KEYS:
        for c_name in ALL_CLASSIFIERS:
            p_v5 = oof_pred[("v5_final", c_name, ekey)]
            ok_v5 = (p_v5 == y)
            f1_v5 = float(f1_score(y, p_v5, average="macro", zero_division=0))
            acc_v5 = float(np.mean(ok_v5))
            for base in ("center_z5", "averaging", "pca", "gff"):
                p_b = oof_pred[(base, c_name, ekey)]
                ok_b = (p_b == y)
                bw = int(np.sum(ok_v5 & (~ok_b)))
                cw = int(np.sum((~ok_v5) & ok_b))
                p_mcn = float(binomtest(bw, bw + cw, 0.5).pvalue) if (bw + cw) > 0 else 1.0
                fd_lo, fd_hi, ad_lo, ad_hi = cluster_boot_ci_and_diff(y, p_v5, p_b, slide_codes, n_boot=1000, seed=42)
                stat_rows.append({
                    "protocol": proto,
                    "test_sc": te_sc,
                    "classifier": c_name,
                    "vs": base,
                    "f1_diff": f1_v5 - float(f1_score(y, p_b, average="macro", zero_division=0)),
                    "f1_diff_lo": fd_lo,
                    "f1_diff_hi": fd_hi,
                    "acc_diff": acc_v5 - float(np.mean(ok_b)),
                    "acc_diff_lo": ad_lo,
                    "acc_diff_hi": ad_hi,
                    "v5_only_ok": bw,
                    "base_only_ok": cw,
                    "p_mcnemar": p_mcn,
                })

    df_st = pd.DataFrame(stat_rows)
    df_st["p_holm_m120"] = holm_bonferroni(df_st["p_mcnemar"].to_numpy())
    df_st["sig_m120"] = df_st["p_holm_m120"] < 0.05
    st_path = res_dir / "stage5a_nolbp_stats.csv"
    df_st.to_csv(st_path, index=False)

    oof_save = {"y_true": y, "fold": folds}
    prob_save = {"y_true": y, "fold": folds}
    for (m, c_name, ekey), arr in oof_pred.items():
        oof_save[f"{m}__{c_name}__{ekey}"] = arr
        prob_save[f"{m}__{c_name}__{ekey}"] = oof_prob[(m, c_name, ekey)]
    np.savez_compressed(res_dir / "stage5a_nolbp_oof.npz", **oof_save)
    np.savez_compressed(res_dir / "stage5a_nolbp_probs.npz", **prob_save)

    print(f"\nSaved: {sum_path}")
    print(f"Saved: {st_path} (sig_m120={int(df_st['sig_m120'].sum())}/{len(df_st)})")

    print("\n=== No-LBP Mean Macro-F1 (5 base classifiers) ===")
    print(
        df_sum[df_sum["classifier"].isin(CLASSIFIERS)]
        .pivot_table(index=["protocol", "test_sc"], columns="method", values="macro_f1", aggfunc="mean")[list(METHODS)]
        .round(4)
        .to_string()
    )

    print("\n=== No-LBP Ensemble5 — Macro-F1 / Accuracy / Macro-AUC ===")
    for met, title in (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("macro_auc", "Macro ROC-AUC")):
        print(f"\n-- {title} --")
        print(
            df_sum[df_sum["classifier"] == "ensemble5"]
            .pivot_table(index=["protocol", "test_sc"], columns="method", values=met)[list(METHODS)]
            .round(4)
            .to_string()
        )

    print("\n=== No-LBP Ensemble5 Family Holm (m=8 each for noisy matched & clean2noisy) ===")
    for proto in ("matched", "clean2noisy"):
        sub = df_st[(df_st["classifier"] == "ensemble5") & (df_st["protocol"] == proto) & (df_st["test_sc"] != "clean")].copy()
        sub["p_holm_m8"] = holm_bonferroni(sub["p_mcnemar"].to_numpy())
        print(f"\n-- {proto} --")
        print(
            sub[["test_sc", "vs", "f1_diff", "f1_diff_lo", "f1_diff_hi", "acc_diff", "v5_only_ok", "base_only_ok", "p_mcnemar", "p_holm_m8"]]
            .assign(
                p_mcnemar=lambda d: d["p_mcnemar"].map(lambda v: f"{v:.2e}"),
                p_holm_m8=lambda d: d["p_holm_m8"].map(lambda v: f"{v:.2e}"),
            )
            .round(4)
            .to_string(index=False)
        )

    old_sum_path = res_dir / "stage5_classical_summary.csv"
    if old_sum_path.exists():
        old = pd.read_csv(old_sum_path)
        old_e = old[old["classifier"] == "ensemble5"][["protocol", "test_sc", "method", "macro_f1"]].rename(columns={"macro_f1": "f1_274"})
        new_e = df_sum[df_sum["classifier"] == "ensemble5"][["protocol", "test_sc", "method", "macro_f1"]].rename(columns={"macro_f1": "f1_166"})
        mg = new_e.merge(old_e, on=["protocol", "test_sc", "method"])
        mg["delta"] = mg["f1_166"] - mg["f1_274"]
        print("\n=== Ensemble5 Delta: No-LBP (166) minus Full (274) ===")
        print(mg.pivot_table(index=["protocol", "test_sc"], columns="method", values="delta")[list(METHODS)].round(4).to_string())


if __name__ == "__main__":
    main()