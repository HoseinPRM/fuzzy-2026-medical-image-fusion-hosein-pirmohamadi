import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from src.fuzzy_baseline import compute_local_eol_and_sf


def plot_zstack_focus_profile(rgb_stack, pair_indices, stack_id, out_path):
    n = rgb_stack.shape[0]
    eol_means, sf_means = [], []
    for i in range(n):
        gray = cv2.cvtColor(rgb_stack[i], cv2.COLOR_RGB2GRAY).astype(np.float64)
        eol_map, sf_map = compute_local_eol_and_sf(gray, window_size=7)
        eol_means.append(float(np.mean(eol_map)))
        sf_means.append(float(np.mean(sf_map)))

    z_axis = np.arange(n)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    ax.plot(z_axis, eol_means, marker="o", linewidth=2, color="#1f77b4", label="Normalized EOL (Edge Sharpness)")
    ax.plot(z_axis, sf_means, marker="s", linewidth=2, color="#d62728", label="Normalized SF (Texture Frequency)")

    z1, z2 = pair_indices
    ax.axvline(z1, color="#2ca02c", linestyle="--", linewidth=1.5, label=f"Selected Plane Z1 = {z1}")
    ax.axvline(z2, color="#9467bd", linestyle="-.", linewidth=1.5, label=f"Selected Plane Z2 = {z2}")

    ax.set_title(f"Focus Measure Profile Across Z-Stack | {stack_id}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Focal Plane Index (Z-Slice 0 to 10)", fontsize=10)
    ax.set_ylabel("Mean Normalized Focus Score", fontsize=10)
    ax.set_xticks(z_axis)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fuzzy_weights_and_winner_map(rgb_stack, pair_weights, full_weights, pair_indices, stack_id, out_path):
    z1, z2 = pair_indices
    winner_map = np.argmax(full_weights, axis=0)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=300)

    im0 = axes[0].imshow(pair_weights[0], cmap="inferno", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"Pair Mode: Fuzzy Weight (Z={z1})", fontsize=9.5, fontweight="bold")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(pair_weights[1], cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"Pair Mode: Fuzzy Weight (Z={z2})", fontsize=9.5, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(np.max(full_weights, axis=0), cmap="viridis", vmin=0.0, vmax=0.5)
    axes[2].set_title("11-Stack Mode: Max Slice Weight", fontsize=9.5, fontweight="bold")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    im3 = axes[3].imshow(winner_map, cmap="tab20", vmin=0, vmax=rgb_stack.shape[0] - 1)
    axes[3].set_title("11-Stack Mode: Dominant Slice Index", fontsize=9.5, fontweight="bold")
    axes[3].axis("off")
    cbar3 = plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
    cbar3.set_label("Z-Slice (0..10)", fontsize=8)

    fig.suptitle(f"Fuzzy Inference Weight Distribution & Decision Map | {stack_id}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_zoomed_comparison(img1, img2, fused_pair, fused_full, pair_indices, stack_id, out_path):
    gray_ref = cv2.cvtColor(fused_pair, cv2.COLOR_RGB2GRAY).astype(np.float64)
    lap_abs = np.abs(cv2.Laplacian(gray_ref, cv2.CV_64F))
    h, w = gray_ref.shape
    patch_size = 72
    half = patch_size // 2

    margin = half + 10
    sub_lap = lap_abs[margin:h - margin, margin:w - margin]
    cy_sub, cx_sub = np.unravel_index(np.argmax(sub_lap), sub_lap.shape)
    cy, cx = cy_sub + margin, cx_sub + margin
    y0, y1 = cy - half, cy + half
    x0, x1 = cx - half, cx + half

    z1, z2 = pair_indices
    titles = [
        f"Input Plane 1 (Z={z1})",
        f"Input Plane 2 (Z={z2})",
        "FBHFM Baseline (Pair Z1,Z2)",
        "FBHFM Baseline (Full 11-Stack)"
    ]
    images = [img1, img2, fused_pair, fused_full]

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=300)
    for col, (img, title) in enumerate(zip(images, titles)):
        boxed = img.copy()
        cv2.rectangle(boxed, (x0, y0), (x1, y1), (255, 30, 30), 2)
        axes[0, col].imshow(boxed)
        axes[0, col].set_title(title, fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        patch = img[y0:y1, x0:x1]
        axes[1, col].imshow(patch)
        axes[1, col].set_title("3x Zoomed Cellular ROI", fontsize=9, color="#b30000")
        for spine in axes[1, col].spines.values():
            spine.set_edgecolor("#ff1e1e")
            spine.set_linewidth(2)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    fig.suptitle(f"Visual & ROI Sharpness Comparison | {stack_id}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_metrics_summary(csv_path, out_path):
    df = pd.read_csv(csv_path)
    metrics = ["EN", "SF", "AG", "SD", "Q_ABF"]
    modes = ["Pair(Z1,Z2)", "FullStack(11)"]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), dpi=300)
    colors = ["#2b8cbe", "#e34a33"]

    for ax, m in zip(axes, metrics):
        means = [df[df["mode"] == mode][m].mean() for mode in modes]
        stds = [df[df["mode"] == mode][m].std() for mode in modes]
        bars = ax.bar(["Pair", "11-Stack"], means, yerr=stds, capsize=4, color=colors, alpha=0.9, width=0.55)
        ax.set_title(m, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        for bar, val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + (max(stds) * 0.15), f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Quantitative Comparison Across 17 CCCID Pathology Classes (Mean +/- SD)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
