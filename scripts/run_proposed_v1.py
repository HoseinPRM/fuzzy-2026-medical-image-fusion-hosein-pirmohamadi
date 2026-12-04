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
from src.non_fuzzy_baselines import fuse_guided_filter
from src.proposed_fuzzy_guided import ProposedFuzzyGuidedV1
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


def plot_v1_visual_comparison(methods_dict, stack_id, out_path):
    ref_img = methods_dict["Proposed V1 (Pair)"]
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
    fig, axes = plt.subplots(2, len(names), figsize=(16, 7.2), dpi=300)

    for col, name in enumerate(names):
        img = methods_dict[name]
        boxed = img.copy()
        cv2.rectangle(boxed, (x0, y0), (x1, y1), (255, 30, 30), 2)
        axes[0, col].imshow(boxed)
        axes[0, col].set_title(name, fontsize=9.5, fontweight="bold")
        axes[0, col].axis("off")

        patch = img[y0:y1, x0:x1]
        axes[1, col].imshow(patch)
        axes[1, col].set_title("3x Zoomed ROI", fontsize=9, color="#b30000")
        for spine in axes[1, col].spines.values():
            spine.set_edgecolor("#ff1e1e")
            spine.set_linewidth(2)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    fig.suptitle(f"Phase 4 Experimental Comparison: Baselines vs. Proposed V1 | {stack_id}", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_v1_metrics_comparison(df, out_path):
    metrics = ["EN", "SF", "AG", "SD", "Q_ABF"]
    order = [
        "FBHFM (11-Stack)",
        "FBHFM (Pair)",
        "Guided Filter (Pair)",
        "Proposed V1 (Pair)",
        "Proposed V1 (11-Stack)"
    ]
    short_labels = ["FBHFM\n(11)", "FBHFM\n(Pair)", "GFF\n(Pair)", "Prop V1\n(Pair)", "Prop V1\n(11)"]
    colors = ["#969696", "#6baed6", "#74c476", "#1f77b4", "#d62728"]

    fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.4), dpi=300)
    for ax, m in zip(axes, metrics):
        means = [df[df["method"] == meth][m].mean() for meth in order]
        bars = ax.bar(short_labels, means, color=colors, width=0.62)
        ax.set_title(m, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.tick_params(axis="x", labelsize=8)
        y_max = max(means) * 1.20
        ax.set_ylim(0, y_max)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + (y_max * 0.02), f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.suptitle("Phase 4 Evaluation: Baselines vs. Proposed Fuzzy-Guided V1 (17 CCCID Classes)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    ds = CCCIDDataset(raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=False)
    fbhfm = FuzzyBaselineFBHFM(window_size=7, cache_dir="data/processed/feature_cache")
    proposed_v1 = ProposedFuzzyGuidedV1(window_size=7, gf_radius=10, gf_eps=1e-3, sharpness_gamma=2.5)

    fig_dir = Path("results/figures/phase4_proposed_v1")
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path("results/tables/phase4_proposed_v1_metrics.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    indices = select_representative_indices(ds, num_samples=17)
    rows = []

    for i, idx in enumerate(tqdm(indices, desc="Evaluating Proposed Fuzzy-Guided V1")):
        stack, info = ds.load_stack(idx, color_mode="RGB")
        img1, img2, (z1, z2), _ = ds.get_complementary_pair(idx, color_mode="RGB")
        pair_stack = np.stack([img1, img2], axis=0)

        out_fbhfm_pair, _ = fbhfm.fuse_stack(pair_stack, stack_id=f"{info['stack_id']}_pair_{z1}_{z2}")
        out_fbhfm_full, _ = fbhfm.fuse_stack(stack, stack_id=f"{info['stack_id']}_full11")
        out_gff_pair = fuse_guided_filter(img1, img2)

        t0 = time.perf_counter()
        out_v1_pair, _ = proposed_v1.fuse_stack(pair_stack)
        t_v1_pair = time.perf_counter() - t0

        t1 = time.perf_counter()
        out_v1_full, _ = proposed_v1.fuse_stack(stack)
        t_v1_full = time.perf_counter() - t1

        eval_items = [
            ("FBHFM (Pair)", [img1, img2], out_fbhfm_pair, 0.0),
            ("FBHFM (11-Stack)", list(stack), out_fbhfm_full, 0.0),
            ("Guided Filter (Pair)", [img1, img2], out_gff_pair, 0.0),
            ("Proposed V1 (Pair)", [img1, img2], out_v1_pair, t_v1_pair),
            ("Proposed V1 (11-Stack)", list(stack), out_v1_full, t_v1_full),
        ]

        for meth_name, srcs, fused_img, rt in eval_items:
            m = evaluate_fusion(srcs, fused_img)
            rows.append({
                "stack_id": info["stack_id"],
                "class_name": info["class_name"],
                "method": meth_name,
                **m,
                "runtime_sec": round(rt, 4)
            })

        if i == 0:
            plot_v1_visual_comparison(
                {
                    "FBHFM (11-Stack)": out_fbhfm_full,
                    "Guided Filter (Pair)": out_gff_pair,
                    "Proposed V1 (Pair)": out_v1_pair,
                    "Proposed V1 (11-Stack)": out_v1_full,
                },
                info["stack_id"],
                fig_dir / "01_proposed_v1_visual_comparison.png"
            )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    plot_v1_metrics_comparison(df, fig_dir / "02_proposed_v1_metrics_comparison.png")

    summary = df.groupby("method")[["EN", "SF", "AG", "SD", "Q_ABF", "runtime_sec"]].mean().round(4)
    print()
    print("=== Phase 4 Summary: Baselines vs. Proposed Fuzzy-Guided V1 ===")
    print(summary.to_string())
    print("Saved Phase 4 table to:", csv_path)
    print("Saved Phase 4 figures to:", fig_dir)


if __name__ == "__main__":
    main()
