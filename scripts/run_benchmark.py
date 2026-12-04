import sys
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import CCCIDDataset
from src.fuzzy_baseline import FuzzyBaselineFBHFM
from src.non_fuzzy_baselines import fuse_averaging, fuse_dwt, fuse_guided_filter
from src.metrics import evaluate_fusion


def select_representative_indices(dataset, num_samples=17):
    by_class = {}
    for idx, item in enumerate(dataset.stacks):
        by_class.setdefault(item["class_name"], []).append(idx)
    selected = []
    classes = sorted(by_class.keys())
    ptr = 0
    while len(selected) < min(num_samples, len(dataset)):
        for cls in classes:
            if ptr < len(by_class[cls]):
                selected.append(by_class[cls][ptr])
                if len(selected) >= min(num_samples, len(dataset)):
                    break
        ptr += 1
    return selected


def plot_method_visual_comparison(methods_dict, stack_id, out_path):
    ref_img = methods_dict["FBHFM (Fuzzy)"]
    gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY).astype(np.float64)
    lap_abs = np.abs(cv2.Laplacian(gray_ref, cv2.CV_64F))
    h, w = gray_ref.shape
    half = 36
    margin = half + 10
    sub_lap = lap_abs[margin:h - margin, margin:w - margin]
    cy_sub, cx_sub = np.unravel_index(np.argmax(sub_lap), sub_lap.shape)
    cy, cx = cy_sub + margin, cx_sub + margin
    y0, y1 = cy - half, cy + half
    x0, x1 = cx - half, cx + half

    names = list(methods_dict.keys())
    fig, axes = plt.subplots(2, len(names), figsize=(15, 7.2), dpi=300)

    for col, name in enumerate(names):
        img = methods_dict[name]
        boxed = img.copy()
        cv2.rectangle(boxed, (x0, y0), (x1, y1), (255, 30, 30), 2)
        axes[0, col].imshow(boxed)
        axes[0, col].set_title(name, fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        patch = img[y0:y1, x0:x1]
        axes[1, col].imshow(patch)
        axes[1, col].set_title("3x Zoomed ROI", fontsize=9, color="#b30000")
        for spine in axes[1, col].spines.values():
            spine.set_edgecolor("#ff1e1e")
            spine.set_linewidth(2)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    fig.suptitle(f"Non-Fuzzy vs. Fuzzy Baseline Visual Comparison | {stack_id}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_benchmark_bars(df, out_path):
    metrics = ["EN", "SF", "AG", "SD", "Q_ABF"]
    method_order = ["Averaging", "DWT", "Guided Filter (GFF)", "FBHFM (Fuzzy)"]
    colors = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 4.2), dpi=300)
    for ax, m in zip(axes, metrics):
        means = [df[df["method"] == meth][m].mean() for meth in method_order]
        bars = ax.bar(["Avg", "DWT", "GFF", "FBHFM"], means, color=colors, width=0.58)
        ax.set_title(m, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        y_max = max(means) * 1.18
        ax.set_ylim(0, y_max)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + (y_max * 0.02), f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Phase 3 Benchmark: Non-Fuzzy Methods vs. FBHFM Fuzzy Baseline (17 CCCID Classes)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    ds = CCCIDDataset(raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=False)
    fuzzy_model = FuzzyBaselineFBHFM(window_size=7, cache_dir="data/processed/feature_cache")

    fig_dir = Path("results/figures/phase3_benchmark")
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path("results/tables/phase3_non_fuzzy_benchmark.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    indices = select_representative_indices(ds, num_samples=17)
    rows = []

    for i, idx in enumerate(tqdm(indices, desc="Benchmarking Non-Fuzzy vs Fuzzy")):
        img1, img2, (z1, z2), info = ds.get_complementary_pair(idx, color_mode="RGB")
        sources = [img1, img2]

        t0 = time.perf_counter()
        out_avg = fuse_averaging(img1, img2)
        t_avg = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_dwt = fuse_dwt(img1, img2)
        t_dwt = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_gff = fuse_guided_filter(img1, img2)
        t_gff = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_fuzzy, _ = fuzzy_model.fuse_stack(np.stack([img1, img2], axis=0), stack_id=f"{info['stack_id']}_pair_{z1}_{z2}")
        t_fuzzy = time.perf_counter() - t0

        outputs = {
            "Averaging": (out_avg, t_avg),
            "DWT": (out_dwt, t_dwt),
            "Guided Filter (GFF)": (out_gff, t_gff),
            "FBHFM (Fuzzy)": (out_fuzzy, t_fuzzy),
        }

        for meth_name, (fused_img, rt) in outputs.items():
            m = evaluate_fusion(sources, fused_img)
            rows.append({
                "stack_id": info["stack_id"],
                "class_name": info["class_name"],
                "method": meth_name,
                **m,
                "runtime_sec": round(rt, 4)
            })

        if i == 0:
            plot_method_visual_comparison(
                {k: v[0] for k, v in outputs.items()},
                info["stack_id"],
                fig_dir / "01_non_fuzzy_vs_fuzzy_visual.png"
            )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    plot_benchmark_bars(df, fig_dir / "02_non_fuzzy_vs_fuzzy_metrics.png")

    summary = df.groupby("method")[["EN", "SF", "AG", "SD", "Q_ABF", "runtime_sec"]].mean().round(4)
    print()
    print("=== Phase 3 Benchmark Summary (Mean across 17 Pathology Classes) ===")
    print(summary.to_string())
    print("Saved benchmark table to:", csv_path)
    print("Saved benchmark figures to:", fig_dir)


if __name__ == "__main__":
    main()
