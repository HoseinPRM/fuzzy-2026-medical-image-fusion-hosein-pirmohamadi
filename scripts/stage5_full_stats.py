"""Stage 4d audit, full N=1,159 paired statistics, and Stage 5 readiness check."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.dataset import CCCIDDataset

SCENARIOS = ("clean", "gauss10", "poisson_gauss")
METHODS = ("center_z5", "averaging", "pca", "gff", "v5_final")
METRICS = ("EN", "SF", "AG", "SD", "Q_ABF_11", "Q_ABF_pair", "MI_pair")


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


def boot_ci95(diff, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(diff[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    out_root = ROOT / "data" / "processed" / "cccid_aif"
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    df_man = pd.read_csv(out_root / "manifest.csv")
    df_met = pd.read_csv(out_root / "cccid_full_metrics.csv")

    print("=== 1. Dataset & PNG Integrity Audit ===")
    expected_rows = len(df_man) * len(SCENARIOS) * len(METHODS)
    print(f"manifest rows: {len(df_man)} | slides: {df_man['slide_prefix'].nunique()} | folds: {sorted(df_man['fold'].unique().tolist())}")
    print(f"metrics rows : {len(df_met)} (expected {expected_rows}) | NaNs: {int(df_met[list(METRICS)].isna().sum().sum())}")
    slide_leak = int((df_man.groupby("slide_prefix")["fold"].nunique() > 1).sum())
    print(f"slide leakage across folds: {slide_leak}")
    print("fold counts:", df_man["fold"].value_counts().sort_index().to_dict())

    png_files = list(out_root.rglob("*.png"))
    missing_png = 0
    empty_png = 0
    for sc in SCENARIOS:
        for m in METHODS:
            for fn in df_man["filename"]:
                p = out_root / sc / m / fn
                if not p.exists():
                    missing_png += 1
                elif p.stat().st_size == 0:
                    empty_png += 1
    total_gb = sum(p.stat().st_size for p in png_files) / (1024 ** 3)
    print(f"PNG count: {len(png_files)} | missing: {missing_png} | empty: {empty_png} | total size: {total_gb:.2f} GB")

    rng = np.random.default_rng(7)
    sample_idx = rng.choice(len(df_man), size=15, replace=False)
    shapes = set()
    bad_read = 0
    for i in sample_idx:
        p = out_root / "gauss10" / "v5_final" / df_man.loc[i, "filename"]
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            bad_read += 1
        else:
            shapes.add(img.shape)
    print(f"Sample read check (15 PNGs): bad_read={bad_read} | shapes={sorted(shapes)}")

    print("\n=== 2. Center Z=5 Complementary-Pair Self-Match Check (150 stacks) ===")
    ds = CCCIDDataset(raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=False)
    probe_idxs = np.linspace(0, len(ds.stacks) - 1, 150, dtype=int)
    exact_c = 0
    near_1 = 0
    dists = []
    t0 = time.perf_counter()
    for idx in probe_idxs:
        c = ds.stacks[int(idx)]["num_slices"] // 2
        _, _, (z1, z2), _ = ds.get_complementary_pair(int(idx), color_mode="RGB")
        d = min(abs(z1 - c), abs(z2 - c))
        dists.append(d)
        if d == 0:
            exact_c += 1
        if d <= 1:
            near_1 += 1
    print(
        f"Checked {len(probe_idxs)} stacks in {time.perf_counter() - t0:.1f}s | "
        f"exact center in pair: {exact_c}/{len(probe_idxs)} ({100*exact_c/len(probe_idxs):.1f}%) | "
        f"within +-1 slice: {near_1}/{len(probe_idxs)} ({100*near_1/len(probe_idxs):.1f}%) | "
        f"median dist={np.median(dists):.1f}"
    )

    print("\n=== 3. Full N=1,159 Paired Statistics (v5_final vs baselines) ===")
    stat_rows = []
    for sc in SCENARIOS:
        sub = df_met[df_met["scenario"] == sc]
        a = sub[sub["method"] == "v5_final"].sort_values("idx")
        for base in ("center_z5", "averaging", "pca", "gff"):
            b = sub[sub["method"] == base].sort_values("idx")
            if not np.array_equal(a["idx"].to_numpy(), b["idx"].to_numpy()):
                raise RuntimeError(f"Index mismatch for {sc} / {base}")
            for met in METRICS:
                diff = a[met].to_numpy() - b[met].to_numpy()
                p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
                lo, hi = boot_ci95(diff, n_boot=2000, seed=42)
                wins = int(np.sum(diff > 0))
                stat_rows.append({
                    "scenario": sc,
                    "vs": base,
                    "metric": met,
                    "v5_mean": float(a[met].mean()),
                    "base_mean": float(b[met].mean()),
                    "mean_diff": float(np.mean(diff)),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "wins": f"{wins}/{len(diff)}",
                    "p_raw": p_raw,
                })

    df_st = pd.DataFrame(stat_rows)
    df_st["p_holm"] = holm_bonferroni(df_st["p_raw"].to_numpy())
    df_st["sig_005"] = df_st["p_holm"] < 0.05
    st_path = res_dir / "cccid_full_n1159_stats.csv"
    df_st.to_csv(st_path, index=False)

    key_st = df_st[df_st["metric"].isin(["EN", "SF", "SD", "Q_ABF_11", "Q_ABF_pair", "MI_pair"])].copy()
    key_show = key_st[key_st["vs"].isin(["gff", "pca", "center_z5"])].copy()
    for col in ("v5_mean", "base_mean", "mean_diff", "ci95_lo", "ci95_hi"):
        key_show[col] = key_show[col].round(4)
    key_show["p_holm"] = key_show["p_holm"].map(lambda v: f"{v:.2e}")
    print(f"Saved: {st_path} ({len(df_st)} rows, sig_005={int(df_st['sig_005'].sum())}/{len(df_st)})")
    print(key_show[["scenario", "vs", "metric", "mean_diff", "ci95_lo", "ci95_hi", "wins", "p_holm", "sig_005"]].to_string(index=False))

    cls_summary = (
        df_met.groupby(["scenario", "class_name", "method"])[["EN", "SF", "SD", "Q_ABF_11", "Q_ABF_pair"]]
        .mean()
        .reset_index()
    )
    cls_summary.to_csv(res_dir / "cccid_full_n1159_by_class.csv", index=False)
    print(f"\nSaved per-class summary: {res_dir / 'cccid_full_n1159_by_class.csv'}")

    print("\n=== 4. Stage 5 Classical Feature Extraction Readiness ===")
    from skimage.color import rgb2hsv, rgb2lab
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.filters import threshold_otsu
    print("[PASS] skimage imports OK: rgb2hsv, rgb2lab, local_binary_pattern, graycomatrix, graycoprops, threshold_otsu")


if __name__ == "__main__":
    main()