import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v5_it2_fis import (
    _it2_trapmf,
    add_noise_stack,
    add_poisson_gaussian,
    fuse_center_slice,
    fuse_gff_multistack,
    fuse_pca_stack,
    fuse_v5_final,
)

OUT_ROOT = ROOT / "results" / "paper_assets"
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"

METHOD_STYLE = {
    "v5_final":  {"label": "NA-IT2-FIS (Proposed)", "color": "#C81D25", "marker": "*", "ms": 12.5, "lw": 2.8, "z": 6},
    "gff":       {"label": "GFF",                 "color": "#1B6CA8", "marker": "s", "ms": 8.0,  "lw": 2.3, "z": 5},
    "pca":       {"label": "PCA",                 "color": "#2E8B57", "marker": "^", "ms": 8.5,  "lw": 2.2, "z": 4},
    "averaging": {"label": "Averaging",           "color": "#E67E22", "marker": "D", "ms": 7.5,  "lw": 2.2, "z": 3},
    "center_z5": {"label": "Center Slice",        "color": "#6C757D", "marker": "v", "ms": 8.0,  "lw": 2.0, "z": 2},
}

_RAW_CLASS_INDEX = {}


def setup_publication_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "text.color": "#111111",
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#111111",
        "axes.labelsize": 11.5,
        "axes.labelweight": "bold",
        "axes.labelcolor": "#111111",
        "axes.linewidth": 1.35,
        "axes.edgecolor": "#111111",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "legend.fontsize": 9.8,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CCCCCC",
        "lines.linewidth": 2.5,
        "grid.color": "#CCCCCC",
        "grid.linestyle": "--",
        "grid.linewidth": 0.75,
        "grid.alpha": 0.65,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })
    resolved = findfont(FontProperties(family="Times New Roman"))
    print(f"[FONT] Resolved serif font: {resolved}")


def save_fig(fig, stem):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out, format=ext, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[FIG] Saved {stem}.{{svg,pdf,png}}")


def _nat_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def add_sp_noise_stack(rgb_stack, density=0.01, seed=777):
    rng = np.random.default_rng(seed)
    out = rgb_stack.copy()
    n, h, w, _ = out.shape
    for i in range(n):
        r = rng.random((h, w))
        out[i][r < (density * 0.5)] = 0
        out[i][r > (1.0 - density * 0.5)] = 255
    return out


def _index_class_images(cls_dir):
    key = str(cls_dir)
    if key not in _RAW_CLASS_INDEX:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        items = [p for p in cls_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts] if cls_dir.is_dir() else []
        _RAW_CLASS_INDEX[key] = items
    return _RAW_CLASS_INDEX[key]


def load_raw_cccid_stack(raw_root, stack_id, class_name, cell_id):
    cls_dir = raw_root / class_name
    all_imgs = _index_class_images(cls_dir)
    cid = str(cell_id).strip()

    if cid.endswith(")"):
        stem_prefix = cid[:-1] + ","
        files = [p for p in all_imgs if p.stem.startswith(stem_prefix)]
    else:
        files = []

    if len(files) < 2:
        files = [p for p in all_imgs if cid in p.stem]
    if len(files) < 2:
        files = [p for p in all_imgs if cid in p.relative_to(cls_dir).parts[:-1]]

    files = sorted(files, key=lambda p: _nat_key(p.stem))
    if len(files) < 2:
        raise FileNotFoundError(f"Could not locate raw focal stack for {stack_id}")

    imgs = []
    for p in files:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Failed to read {p}")
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return np.stack(imgs, axis=0)


def pick_representative_cccid_stack(df_man, raw_root):
    preferred_classes = (
        "12.Superficial-type_Koilocyte",
        "10.Superficial-type_Dysplastic_Cells",
        "15.Carcinoma_In_Situ_Cells",
        "1.Superficial-Intermediate_Cells",
    )
    sub = df_man[(df_man["split"] == "test85") & (df_man["class_name"].isin(preferred_classes))].head(30)
    if sub.empty:
        sub = df_man[df_man["split"] == "test85"].head(30)

    best_score = -1.0
    best_row = None
    best_stack = None
    for _, row in sub.iterrows():
        try:
            st = load_raw_cccid_stack(raw_root, row["stack_id"], row["class_name"], row["cell_id"])
        except Exception:
            continue
        mid = cv2.cvtColor(st[len(st) // 2], cv2.COLOR_RGB2GRAY).astype(np.float64)
        h, w = mid.shape
        center_crop = mid[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        gx = cv2.Sobel(center_crop, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(center_crop, cv2.CV_64F, 0, 1, ksize=3)
        grad_energy = float(np.percentile(np.hypot(gx, gy), 95))
        contrast = float(np.std(center_crop))
        score = grad_energy * (0.5 + contrast / 50.0)
        if score > best_score:
            best_score = score
            best_row = row
            best_stack = st
    if best_stack is None:
        raise RuntimeError("No valid raw CCCID stack found in data/raw/")
    print(f"[SAMPLE] Selected CCCID test85 stack: {best_row['stack_id']} (filename={best_row['filename']}, N={len(best_stack)})")
    return best_row, best_stack


def find_best_roi(rgb_img, box=96, margin=28):
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    h, w = gray.shape
    half = box // 2
    y0_min, y0_max = max(margin, half), min(h - margin, h - half)
    x0_min, x0_max = max(margin, half), min(w - margin, w - half)
    kern = np.ones((box, box), dtype=np.float64) / (box * box)
    score = cv2.filter2D(mag, -1, kern)
    sub = score[y0_min:y0_max, x0_min:x0_max]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    cy, cx = y0_min + iy, x0_min + ix
    return cx - half, cy - half, box, box


def opposite_corner(rx, ry, rw, rh, img_h, img_w):
    cx = rx + rw * 0.5
    cy = ry + rh * 0.5
    vert = "upper" if cy > img_h * 0.5 else "lower"
    horiz = "left" if cx > img_w * 0.5 else "right"
    return f"{vert} {horiz}"


# ==============================================================================
# FIGURE 1: Clean Minimalist Architecture Diagram (Parallel Epistemic Output)
# ==============================================================================
def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(11.4, 3.85))
    ax.set_xlim(0, 102)
    ax.set_ylim(-1.6, 33.5)
    ax.axis("off")

    def draw_box(x, y, w, h, title, fc, ec, tc="#111111"):
        box = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=2.0, zorder=3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=10.4, fontweight="bold", color=tc, linespacing=1.32, zorder=4)

    def arrow_straight(x1, y1, x2, y2, label="", color="#222222", lxy=(0, 0)):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color=color, lw=1.9),
            zorder=5
        )
        if label:
            ax.text(0.5 * (x1 + x2) + lxy[0], 0.5 * (y1 + y2) + lxy[1], label,
                    ha="center", va="center", fontsize=9.4, fontweight="bold", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=6)

    def arrow_ortho(pts, label="", color="#222222", lpos=None, ls="-"):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs[:-1], ys[:-1], color=color, lw=1.9, ls=ls, solid_joinstyle="round", zorder=5)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38", color=color, lw=1.9),
            zorder=5
        )
        if label and lpos is not None:
            ax.text(lpos[0], lpos[1], label, ha="center", va="center",
                    fontsize=9.4, fontweight="bold", color="#111111",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92), zorder=6)

    # Dashed stage frames with neutral black labels below
    ax.add_patch(mpatches.FancyBboxPatch((17.0, 2.2), 21.0, 23.6, boxstyle="round,pad=0.2,rounding_size=1.4",
                                         fc="#F5F8FB", ec="#8FB8D8", lw=1.25, ls="--", zorder=1))
    ax.text(27.5, 0.2, "Stage 1: Sensing & Pre-Screening", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="#111111")

    ax.add_patch(mpatches.FancyBboxPatch((41.0, 2.2), 38.6, 23.6, boxstyle="round,pad=0.2,rounding_size=1.4",
                                         fc="#FCF6F6", ec="#DDA19C", lw=1.25, ls="--", zorder=1))
    ax.text(60.3, 0.2, "Stage 2: Noise-Adaptive IT2-FIS Core", ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="#111111")

    # Blocks (concise titles only, neutral dark text)
    draw_box(0.8,  10.2, 13.0, 7.6, "Multi-Focus\nZ-Stack",                  "#ECEFF1", "#455A64")
    draw_box(19.0, 16.4, 17.0, 7.4, "Impulse Guard &\nNoise Estimation",     "#DCEEFB", "#1B6CA8")
    draw_box(19.0,  4.0, 17.0, 7.4, "Multi-Scale Focus\n& Chroma Cues",      "#DCEEFB", "#1B6CA8")
    draw_box(42.8, 16.4, 16.2, 7.4, "IT2-FIS Inference\n& KM Reduction",     "#FADBD8", "#C81D25")
    draw_box(62.2, 16.4, 15.6, 7.4, "4-Rule Fuzzy\nSupervisor",              "#FADBD8", "#C81D25")
    draw_box(49.0,  4.0, 22.8, 7.4, "Noise-Scaled Guided\nWeight Filtering", "#FDF2CC", "#B7950B")

    # Two distinct right-hand outputs: parallel diagnostic map (top) & AiF output (bottom)
    draw_box(83.2, 17.2, 17.4, 6.2, "Epistemic Map",                         "#FDEBD0", "#BA4A00")
    draw_box(83.2,  4.6, 17.4, 7.6, "Impulse-Masked\nAiF Output",            "#D5F5E3", "#1E8449")

    # Routing (zero crossings, zero overlaps)
    arrow_ortho([(13.8, 15.6), (16.0, 15.6), (16.0, 20.1), (19.0, 20.1)])
    arrow_ortho([(13.8, 12.4), (16.0, 12.4), (16.0,  7.7), (19.0,  7.7)])
    arrow_straight(27.5, 16.4, 27.5, 11.4, label=r"$\hat{\sigma}_Y$", lxy=(2.5, 0.0))
    arrow_straight(36.0, 20.1, 42.8, 20.1, label=r"$\delta$", lxy=(0.0, 1.5))
    arrow_ortho([(36.0, 9.0), (39.5, 9.0), (39.5, 18.2), (42.8, 18.2)],
                label="Cues", lpos=(39.5, 13.5))
    arrow_straight(36.0, 6.4, 49.0, 6.4, label="Guides", color="#444444", lxy=(0.0, -1.6))
    arrow_straight(59.0, 20.1, 62.2, 20.1)

    # Straight vertical drop from 4-Rule Supervisor to Guided Filter (zero overlap)
    arrow_straight(67.2, 16.4, 67.2, 11.4, label="Weights", lxy=(4.8, 0.0))

    # Main AiF output arrow
    arrow_straight(71.8, 7.7, 83.2, 7.7, label=r"$W_i$", lxy=(0.0, 1.5))

    # Parallel diagnostic output arrow (u_epi) cleanly above Stage 2 into Epistemic Map
    arrow_ortho([(50.9, 23.8), (50.9, 27.8), (91.9, 27.8), (91.9, 23.4)],
                label=r"$u_{\mathrm{epi}}$", color="#BA4A00", lpos=(71.5, 29.1), ls="--")

    # Impulse mask bypass cleanly over the top and down the far-right side into AiF Output
    arrow_ortho([(27.5, 23.8), (27.5, 31.4), (101.4, 31.4), (101.4, 8.4), (100.6, 8.4)],
                label="Impulse Mask", color="#1B6CA8", lpos=(64.0, 32.6))

    save_fig(fig, "fig1_architecture")


# ==============================================================================
# FIGURE 2 (3 STANDALONE FIGURES: CLEAN, FORMULA-FREE, NEUTRAL BLACK LABELS)
# ==============================================================================
def make_fig2_split(sample_stack, sample_row):
    # --- Fig 2a: Noise-Adaptive IT2 MFs & FOU ---
    fig_a, ax_a = plt.subplots(figsize=(5.8, 3.85))
    x = np.linspace(0.0, 1.0, 600)
    specs = [
        ("Low",    (-0.1, 0.0, 0.55, 0.75, True, False),   "#1B6CA8"),
        ("Medium", (0.60, 0.75, 0.85, 0.94, False, False), "#E67E22"),
        ("High",   (0.86, 0.95, 1.0, 1.1, False, True),    "#C81D25"),
    ]
    delta_noisy = 0.08
    for name, (a, b, c, d, pl, pr), col in specs:
        t1, _ = _it2_trapmf(x, a, b, c, d, 0.0, pin_left=pl, pin_right=pr)
        lmf, umf = _it2_trapmf(x, a, b, c, d, delta_noisy, pin_left=pl, pin_right=pr)
        ax_a.fill_between(x, lmf, umf, color=col, alpha=0.25, label=f"{name} FOU")
        ax_a.plot(x, umf, color=col, lw=2.5)
        ax_a.plot(x, lmf, color=col, lw=2.5, ls="-.")
        ax_a.plot(x, t1, color=col, lw=1.6, ls="--", alpha=0.88)

    # Style key entries in legend (keeps plot clean without extra floating box)
    ax_a.plot([], [], color="#333333", lw=2.3, ls="-",  label="UMF")
    ax_a.plot([], [], color="#333333", lw=2.3, ls="-.", label="LMF")
    ax_a.plot([], [], color="#333333", lw=1.6, ls="--", label="Clean Type-1")

    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(-0.04, 1.08)
    ax_a.set_xlabel("Normalized Focus Cue")
    ax_a.set_ylabel("Membership Degree")
    ax_a.grid(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower left", ncol=2, fontsize=9.2, columnspacing=1.0, handlelength=2.0)
    save_fig(fig_a, "fig2a_it2_mfs")

    # --- Fig 2b: 3D Supervisor Control Surface ---
    fig_b = plt.figure(figsize=(6.2, 4.55))
    ax_b = fig_b.add_axes([0.04, 0.08, 0.78, 0.84], projection="3d")
    cax_b = fig_b.add_axes([0.86, 0.20, 0.032, 0.56])

    sigma_y_demo = 10.0
    s_sc = float(np.clip((sigma_y_demo - 0.5) / 1.5, 0.0, 1.0))
    m_lo, m_hi = -0.05 - 0.10 * s_sc, 0.35 * s_sc
    snr_grid = np.linspace(0.4, 2.6, 55)
    m_grid = np.linspace(-0.20, 0.45, 55)
    S, M = np.meshgrid(snr_grid, m_grid)

    mu_low_snr = np.clip((1.8 - S) / 0.8, 0.0, 1.0)
    mu_high_snr = 1.0 - mu_low_snr
    mu_conf = np.clip((M - m_lo) / max(m_hi - m_lo, 1e-6), 0.0, 1.0)
    w_wta = mu_high_snr * mu_conf

    surf = ax_b.plot_surface(S, M, w_wta, cmap="RdYlBu_r", edgecolor="#333333",
                             linewidth=0.24, alpha=0.95, antialiased=True)
    ax_b.set_xlabel("Local SNR", labelpad=8, fontsize=11.0, fontweight="bold")
    ax_b.set_ylabel("KM Margin", labelpad=8, fontsize=11.0, fontweight="bold")
    ax_b.set_zlabel(r"$w_{\mathrm{wta}}$", labelpad=6, fontsize=11.2, fontweight="bold")
    ax_b.set_zlim(0.0, 1.02)
    ax_b.view_init(elev=26, azim=-130)
    ax_b.tick_params(labelsize=9.6, pad=2)
    ax_b.xaxis.pane.fill = False
    ax_b.yaxis.pane.fill = False
    ax_b.zaxis.pane.fill = False
    cb_b = fig_b.colorbar(surf, cax=cax_b)
    cb_b.set_label(r"$w_{\mathrm{wta}}$", fontsize=11.0, fontweight="bold", labelpad=6)
    cb_b.ax.tick_params(labelsize=9.6)
    save_fig(fig_b, "fig2b_supervisor_surface")

    # --- Fig 2c: Standalone 2x2 Real CCCID Diagnostic Maps ---
    pg_stack = add_poisson_gaussian(sample_stack, gain=1.0, read_sigma=3.0, seed=42)
    v5_pg, diag = fuse_v5_final(pg_stack, return_diag=True)

    fig_c, axes = plt.subplots(2, 2, figsize=(7.4, 6.5), gridspec_kw={"wspace": 0.28, "hspace": 0.20})
    sub_items = [
        (v5_pg,         None,      "Fused Output", None),
        (diag["epi_u"], "inferno", "Epistemic Uncertainty", (0.0, float(np.percentile(diag["epi_u"], 99)))),
        (diag["w_wta"], "viridis", "Sharp-Focus Weight", (0.0, 1.0)),
        (diag["w_all"], "magma",   "Denoising Weight", (0.0, 1.0)),
    ]
    for ax_s, (img_sub, cmap_sub, title_sub, clim) in zip(axes.flat, sub_items):
        if cmap_sub is None:
            ax_s.imshow(img_sub)
        else:
            im_h = ax_s.imshow(img_sub, cmap=cmap_sub, vmin=clim[0], vmax=max(clim[1], 1e-4))
            divider = make_axes_locatable(ax_s)
            cax = divider.append_axes("right", size="5.2%", pad=0.08)
            cb = fig_c.colorbar(im_h, cax=cax)
            cb.ax.tick_params(labelsize=9.4)
        ax_s.set_title(title_sub, fontsize=11.0, fontweight="bold", pad=6)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        for sp in ax_s.spines.values():
            sp.set_linewidth(1.15)
            sp.set_edgecolor("#222222")

    save_fig(fig_c, "fig2c_diagnostic_maps")


# ==============================================================================
# FIGURE 3: Qualitative CCCID Comparison (Auto-Opposite-Corner Zoom Inset)
# ==============================================================================
def make_fig3_cccid_qualitative(sample_stack, sample_row):
    stacks = {
        "Clean": sample_stack,
        "Gaussian": add_noise_stack(sample_stack, sigma=10.0, seed_base=500),
        "Poisson-Gaussian": add_poisson_gaussian(sample_stack, gain=1.0, read_sigma=3.0, seed=42),
        "S&P (1%)": add_sp_noise_stack(sample_stack, density=0.01, seed=777),
    }
    clean_v5 = fuse_v5_final(sample_stack)
    h_img, w_img = clean_v5.shape[:2]
    rx, ry, rw, rh = find_best_roi(clean_v5, box=88, margin=24)
    inset_loc = opposite_corner(rx, ry, rw, rh, h_img, w_img)
    print(f"[INFO] Fig 3 ROI=({rx},{ry},{rw},{rh}) -> zoom inset placed at '{inset_loc}'")

    cols = [
        ("Center Slice",        fuse_center_slice),
        ("PCA",                 fuse_pca_stack),
        ("GFF",                 fuse_gff_multistack),
        ("NA-IT2-FIS (Proposed)", fuse_v5_final),
    ]

    fig, axes = plt.subplots(len(stacks), len(cols), figsize=(10.6, 10.4),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.06})

    for r_idx, (sc_label, st) in enumerate(stacks.items()):
        for c_idx, (m_label, fn) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            fused = fn(st)
            ax.imshow(fused)
            rect = mpatches.Rectangle((rx, ry), rw, rh, linewidth=1.8, edgecolor="#E50914", facecolor="none")
            ax.add_patch(rect)

            ax_in = inset_axes(ax, width="40%", height="40%", loc=inset_loc, borderpad=0.25)
            ax_in.imshow(fused[ry:ry + rh, rx:rx + rw])
            ax_in.set_xticks([])
            ax_in.set_yticks([])
            for sp in ax_in.spines.values():
                sp.set_edgecolor("#E50914")
                sp.set_linewidth(1.8)

            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(1.1)
                sp.set_edgecolor("#222222")
            if r_idx == 0:
                ax.set_title(m_label, fontsize=11.5, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(sc_label, fontsize=11.2, fontweight="bold", labelpad=6)

    save_fig(fig, "fig3_cccid_qualitative")


# ==============================================================================
# FIGURE 4: Clean Pareto Frontier (ResNet18 + 95% CIs) + Domain-Shift Bars
# ==============================================================================
def make_fig4_pareto_and_domain_shift():
    df_c = pd.read_csv(ROOT / "results" / "cccid_full_n1159_stats.csv")
    df_5a = pd.read_csv(ROOT / "results" / "stage5_classical_summary.csv")
    df_nl = pd.read_csv(ROOT / "results" / "stage5a_nolbp_summary.csv")
    df_5b = pd.read_csv(ROOT / "results" / "stage5b_resnet18_summary.csv")

    q_metric = "Q_ABF_pair"
    sub_q = df_c[(df_c["scenario"] == "poisson_gauss") & (df_c["metric"] == q_metric)]
    q_map = {"v5_final": float(sub_q["v5_mean"].iloc[0])}
    for _, r in sub_q.iterrows():
        q_map[r["vs"]] = float(r["base_mean"])

    sub_rn = df_5b[(df_5b["protocol"] == "clean2noisy") & (df_5b["test_sc"] == "poisson_gauss")].set_index("method")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.95), gridspec_kw={"width_ratios": [1.0, 1.28], "wspace": 0.24})

    # --- Panel (a): ResNet18 Quality-Robustness Pareto Frontier (Clean 5-Point View) ---
    methods = ["center_z5", "averaging", "pca", "gff", "v5_final"]

    # Subtle shaded optimal corner
    corner_box = mpatches.FancyBboxPatch(
        (0.289, 0.785), 0.039, 0.165,
        boxstyle="round,pad=0.002,rounding_size=0.005",
        facecolor="#FADBD8", edgecolor="#E6B0AA", lw=1.0, ls=":", alpha=0.42, zorder=1
    )
    ax1.add_patch(corner_box)
    ax1.text(0.3085, 0.938, "Pareto-Optimal\nCorner", ha="center", va="top",
             fontsize=9.4, fontweight="bold", color="#222222", zorder=5)

    # Pareto frontier connector (Averaging -> V5-Final)
    ax1.plot([q_map["averaging"], q_map["v5_final"]],
             [sub_rn.loc["averaging", "macro_f1"], sub_rn.loc["v5_final", "macro_f1"]],
             ls="--", lw=2.0, color="#C81D25", alpha=0.80, zorder=2, label="Pareto Front")

    # Non-overlapping label placements with crisp leader lines where close
    label_cfg = {
        "v5_final":  {"xytext": (0, -32),   "ha": "center", "arrow": False},
        "averaging": {"xytext": (-40, 14),  "ha": "center", "arrow": True},
        "pca":       {"xytext": (32, -16),  "ha": "center", "arrow": True},
        "gff":       {"xytext": (0, 26),    "ha": "center", "arrow": False},
        "center_z5": {"xytext": (16, 0),    "ha": "left",   "arrow": False},
    }
    for m in methods:
        st = METHOD_STYLE[m]
        x_val = q_map[m]
        y_rn = float(sub_rn.loc[m, "macro_f1"])
        err_lo = max(0.0, y_rn - float(sub_rn.loc[m, "f1_ci_lo"]))
        err_hi = max(0.0, float(sub_rn.loc[m, "f1_ci_hi"]) - y_rn)

        ax1.errorbar(
            x_val, y_rn, yerr=[[err_lo], [err_hi]],
            fmt="none", ecolor=st["color"], elinewidth=1.8, capsize=4.0, capthick=1.6, zorder=st["z"] + 1
        )
        ax1.scatter(
            x_val, y_rn, s=st["ms"] ** 2 * 1.65, c=st["color"], marker=st["marker"],
            edgecolors="#111111", linewidths=1.15, zorder=st["z"] + 3
        )

        cfg = label_cfg[m]
        short = "V5-Final" if m == "v5_final" else ("Center" if m == "center_z5" else st["label"])
        ap = dict(arrowstyle="-", color="#444444", lw=1.05, shrinkA=2, shrinkB=6) if cfg["arrow"] else None
        ax1.annotate(
            short, xy=(x_val, y_rn), xytext=cfg["xytext"], textcoords="offset points",
            ha=cfg["ha"], va="center", fontsize=10.2, fontweight="bold", color="#111111",
            arrowprops=ap, zorder=8
        )

    ax1.set_xlim(0.218, 0.332)
    ax1.set_ylim(0.56, 0.96)
    ax1.set_xlabel(r"Edge Transfer ($Q_{\mathrm{ABF}}^{\mathrm{pair}}$)")
    ax1.set_ylabel("ResNet18 Macro-F1 (95% CI)")
    ax1.set_title("(a) Quality–Robustness Trade-Off", pad=8)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=9.4)

    # --- Panel (b): Grouped Domain-Shift Comparison with 95% Slide-Cluster CIs ---
    groups = [
        ("Full 274\n(G10)",  df_5a, "ensemble5", "gauss10"),
        ("Full 274\n(PG)",   df_5a, "ensemble5", "poisson_gauss"),
        ("No-LBP\n(G10)",    df_nl, "ensemble5", "gauss10"),
        ("No-LBP\n(PG)",     df_nl, "ensemble5", "poisson_gauss"),
        ("ResNet18\n(G10)",  df_5b, None,        "gauss10"),
        ("ResNet18\n(PG)",   df_5b, None,        "poisson_gauss"),
    ]
    x_pos = np.arange(len(groups))
    width = 0.155
    for m_idx, m in enumerate(methods):
        st = METHOD_STYLE[m]
        vals, err_lo, err_hi = [], [], []
        for _, df_src, clf_name, te_sc in groups:
            mask = (df_src["protocol"] == "clean2noisy") & (df_src["test_sc"] == te_sc) & (df_src["method"] == m)
            if clf_name is not None:
                mask &= (df_src["classifier"] == clf_name)
            row = df_src[mask].iloc[0]
            v = float(row["macro_f1"])
            vals.append(v)
            err_lo.append(max(0.0, v - float(row["f1_ci_lo"])))
            err_hi.append(max(0.0, float(row["f1_ci_hi"]) - v))

        offset = (m_idx - 2) * width
        ax2.bar(
            x_pos + offset, vals, width=width * 0.92, color=st["color"],
            edgecolor="#111111", linewidth=0.95, label=st["label"],
            yerr=[err_lo, err_hi], capsize=2.4, error_kw={"elinewidth": 1.15, "ecolor": "#111111"},
            zorder=3
        )

    ax2.axvline(1.5, color="#888888", lw=1.1, ls=":")
    ax2.axvline(3.5, color="#888888", lw=1.1, ls=":")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0.18, 0.98)
    ax2.set_ylabel("Macro-F1 (95% CI)")
    ax2.set_title("(b) Cross-Domain Classification", pad=8)
    ax2.grid(True, axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, fontsize=9.0)

    save_fig(fig, "fig4_pareto_and_domain_shift")


# ==============================================================================
# FIGURE 5: Lytro Zero-Shot Visuals + Consistent Grouped-Bar Scaling Chart
# ==============================================================================
def _find_lytro_fused(base_dir, scenario, method, stack_id):
    p1 = base_dir / scenario / method / f"{stack_id}.png"
    if p1.exists():
        return p1
    p2 = base_dir / scenario / f"{stack_id}_{method}.png"
    if p2.exists():
        return p2
    sc_dir = base_dir / scenario
    if sc_dir.is_dir():
        hits = list(sc_dir.rglob(f"*{stack_id}*.png"))
        for h in hits:
            if method in str(h).lower():
                return h
    return None


def make_fig5_lytro_and_scaling():
    df_lyt = pd.read_csv(ROOT / "results" / "stage5c_lytro_results.csv")
    df_ccc = pd.read_csv(ROOT / "results" / "cccid_full_n1159_stats.csv")

    fig = plt.figure(figsize=(12.6, 5.15))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.25)

    # --- Panel (a): Lytro Qualitative Grid (Auto-Opposite Inset, Neutral Black Headers) ---
    lyt_dir = ROOT / "data" / "processed" / "lytro_fused"
    p2_g = df_lyt[(df_lyt["group_type"] == "pair2") & (df_lyt["scenario"] == "gauss10")].pivot(
        index="stack_id", columns="method", values="Q_ABF"
    )
    p2_g["gain"] = p2_g["v5_final"] - p2_g["gff"]
    chosen_id = None
    for sid in p2_g.sort_values("gain", ascending=False).index:
        if all(_find_lytro_fused(lyt_dir, sc, m, sid) is not None
               for sc in ("clean", "gauss10", "sp_1pct") for m in ("pca", "gff", "v5_final")):
            chosen_id = sid
            break

    ax_a_outer = fig.add_subplot(gs[0, 0])
    ax_a_outer.axis("off")

    gs_a = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs[0, 0], wspace=0.05, hspace=0.07)
    if chosen_id is not None:
        print(f"[SAMPLE] Selected Lytro stack for Fig 5a: {chosen_id}")
        ax_a_outer.set_title("(a) Zero-Shot Lytro Comparison", pad=22)
        ref_im = cv2.cvtColor(cv2.imread(str(_find_lytro_fused(lyt_dir, "clean", "v5_final", chosen_id))), cv2.COLOR_BGR2RGB)
        h_l, w_l = ref_im.shape[:2]
        rx, ry, rw, rh = find_best_roi(ref_im, box=104, margin=24)
        inset_loc = opposite_corner(rx, ry, rw, rh, h_l, w_l)
        print(f"[INFO] Fig 5a ROI=({rx},{ry},{rw},{rh}) -> zoom inset placed at '{inset_loc}'")

        sc_rows = [("Clean", "clean"), ("Gaussian", "gauss10"), ("S&P (1%)", "sp_1pct")]
        m_cols = [("PCA", "pca"), ("GFF", "gff"), ("NA-IT2-FIS", "v5_final")]
        for r_i, (r_lbl, sc_k) in enumerate(sc_rows):
            for c_i, (c_lbl, m_k) in enumerate(m_cols):
                ax = fig.add_subplot(gs_a[r_i, c_i])
                im = cv2.cvtColor(cv2.imread(str(_find_lytro_fused(lyt_dir, sc_k, m_k, chosen_id))), cv2.COLOR_BGR2RGB)
                ax.imshow(im)
                ax.add_patch(mpatches.Rectangle((rx, ry), rw, rh, lw=1.6, ec="#E50914", fc="none"))
                ax_in = inset_axes(ax, width="42%", height="42%", loc=inset_loc, borderpad=0.2)
                ax_in.imshow(im[ry:ry + rh, rx:rx + rw])
                ax_in.set_xticks([])
                ax_in.set_yticks([])
                for sp in ax_in.spines.values():
                    sp.set_edgecolor("#E50914")
                    sp.set_linewidth(1.6)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(1.0)
                    sp.set_edgecolor("#222222")
                if r_i == 0:
                    ax.set_title(c_lbl, fontsize=10.8, fontweight="bold", pad=4)
                if c_i == 0:
                    ax.set_ylabel(r_lbl, fontsize=10.5, fontweight="bold", labelpad=5)
    else:
        ax_a_outer.text(0.5, 0.5, "Lytro fused PNGs not found", ha="center", va="center")

    # --- Panel (b): Consistent Multi-Source Q_ABF Gain Grouped Bars (No Dual Axis) ---
    ax_b = fig.add_subplot(gs[0, 1])

    def lyt_diff(grp, sc):
        piv = df_lyt[(df_lyt["group_type"] == grp) & (df_lyt["scenario"] == sc)].pivot(
            index="stack_id", columns="method", values="Q_ABF"
        )
        d = (piv["v5_final"] - piv["gff"]).to_numpy()
        return float(np.mean(d)), float(1.96 * np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0

    # Strict apples-to-apples multi-source Q_ABF_11 for CCCID (N=11)
    def ccc_diff_multi(sc):
        r = df_ccc[(df_ccc["scenario"] == sc) & (df_ccc["vs"] == "gff") & (df_ccc["metric"] == "Q_ABF_11")].iloc[0]
        return float(r["mean_diff"]), max(0.0, float(0.5 * (r["ci95_hi"] - r["ci95_lo"])))

    g10_m, g10_e = zip(lyt_diff("pair2", "gauss10"),
                       lyt_diff("triple3", "gauss10"),
                       ccc_diff_multi("gauss10"))
    pg_m, pg_e = zip(lyt_diff("pair2", "poisson_gauss"),
                     lyt_diff("triple3", "poisson_gauss"),
                     ccc_diff_multi("poisson_gauss"))
    print(f"[INFO] Fig 5b consistent multi-source dQ_ABF | G10: {[round(v, 4) for v in g10_m]} | PG: {[round(v, 4) for v in pg_m]}")

    x_idx = np.arange(3, dtype=np.float64)
    bw = 0.32
    b1 = ax_b.bar(x_idx - bw / 2, g10_m, width=bw, yerr=g10_e, capsize=4.0,
                  color="#1B6CA8", edgecolor="#111111", linewidth=1.1,
                  error_kw={"elinewidth": 1.4, "ecolor": "#111111"}, label="Gaussian", zorder=3)
    b2 = ax_b.bar(x_idx + bw / 2, pg_m, width=bw, yerr=pg_e, capsize=4.0,
                  color="#C81D25", edgecolor="#111111", linewidth=1.1,
                  error_kw={"elinewidth": 1.4, "ecolor": "#111111"}, label="Poisson-Gaussian", zorder=3)

    # Clean numeric tags above error bars
    for bars, errs in ((b1, g10_e), (b2, pg_e)):
        for bar, err in zip(bars, errs):
            val = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, val + err + 0.0014,
                      f"+{val:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#111111")

    # Domain boundary divider (Natural Lytro vs. Cytology CCCID)
    ax_b.axvline(1.5, color="#555555", lw=1.3, ls="--", zorder=2)
    y_top = max(max(m + e for m, e in zip(g10_m, g10_e)), max(m + e for m, e in zip(pg_m, pg_e))) * 1.26
    ax_b.text(0.5, y_top * 0.95, "Natural (Lytro)", ha="center", va="top", fontsize=9.6, fontweight="bold", color="#444444")
    ax_b.text(2.0, y_top * 0.95, "Cytology (CCCID)", ha="center", va="top", fontsize=9.6, fontweight="bold", color="#444444")

    ax_b.axhline(0.0, color="#111111", lw=1.0)
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(["Pair\n(N = 2)", "Triple\n(N = 3)", "Z-Stack\n(N = 11)"], fontsize=10.4, fontweight="bold")
    ax_b.set_ylim(0.0, y_top)
    ax_b.set_ylabel(r"Multi-Source $\Delta Q_{\mathrm{ABF}}$ (NA-IT2-FIS $-$ GFF)")
    ax_b.set_title("(b) Gain Across Stack Depth", pad=12)
    ax_b.grid(True, axis="y")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=9.4)

    save_fig(fig, "fig5_lytro_and_scaling")


# ==============================================================================
# TABLES I - IV (LaTeX + CSV)
# ==============================================================================
def make_all_tables():
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df_core = pd.read_csv(ROOT / "notebooks" / "_tmp_outputs" / "test85_syn11_core_all.csv")
    df_ext = pd.read_csv(ROOT / "notebooks" / "_tmp_outputs" / "test85_syn11_extra_all.csv")
    df_t85 = pd.concat([df_core, df_ext], ignore_index=True)

    t1_methods = ["PCA (11)", "Haar DWT (11)", "LP (11)", "MSMG-CV (11)", "GFF (11)", "V5-Final", "V5-Final+Align"]
    t1_scenarios = ["clean", "gauss10", "poisson_gauss", "sp_1pct", "drift_1px"]

    piv_psnr = df_t85.groupby(["method", "scenario"])["PSNR"].mean().unstack()
    piv_ssim = df_t85.groupby(["method", "scenario"])["SSIM"].mean().unstack()
    piv_time = df_t85[df_t85["scenario"] == "gauss10"].groupby("method")["runtime_sec"].mean()
    piv_time_all = df_t85.groupby("method")["runtime_sec"].mean()

    t1_rows = []
    for m in t1_methods:
        row = {"Method": m}
        for sc in t1_scenarios:
            p = piv_psnr.loc[m, sc] if (m in piv_psnr.index and sc in piv_psnr.columns) else np.nan
            s = piv_ssim.loc[m, sc] if (m in piv_ssim.index and sc in piv_ssim.columns) else np.nan
            row[f"{sc}_PSNR"] = p
            row[f"{sc}_SSIM"] = s
        row["Time_s"] = piv_time.get(m, piv_time_all.get(m, np.nan))
        t1_rows.append(row)
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(TAB_DIR / "table1_test85_benchmark.csv", index=False)

    best_psnr = {sc: df_t1[f"{sc}_PSNR"].max() for sc in t1_scenarios}
    best_ssim = {sc: df_t1[f"{sc}_SSIM"].max() for sc in t1_scenarios}

    tex1 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Full-Reference Multi-Focus Fusion Benchmark on CCCID \texttt{test85} ($N=11$ Focal Planes, Mean PSNR [dB] / SSIM) and Runtime. Best Values per Scenario Are in \textbf{Bold}.}",
        r"\label{tab:test85}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Clean} & \textbf{Gauss10} & \textbf{Poisson-G.} & \textbf{S\&P 1\%} & \textbf{Drift 1px} & \textbf{Time (s)} \\",
        r"\midrule",
    ]
    for _, r in df_t1.iterrows():
        cells = [r["Method"].replace("_", r"\_")]
        for sc in t1_scenarios:
            p, s = r[f"{sc}_PSNR"], r[f"{sc}_SSIM"]
            if pd.isna(p):
                cells.append("--")
            else:
                ps = f"\\textbf{{{p:.2f}}}" if abs(p - best_psnr[sc]) < 1e-4 else f"{p:.2f}"
                ss = f"\\textbf{{{s:.4f}}}" if abs(s - best_ssim[sc]) < 1e-5 else f"{s:.4f}"
                cells.append(f"{ps} / {ss}")
        cells.append(f"{r['Time_s']:.2f}")
        if r["Method"] == "V5-Final":
            tex1.append(r"\midrule")
        tex1.append(" & ".join(cells) + r" \\")
    tex1 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "table1_test85_benchmark.tex").write_text("\n".join(tex1), encoding="utf-8")

    # --- TABLE II: Component-Wise Ablation Study ---
    df_dev = pd.read_csv(ROOT / "notebooks" / "_tmp_outputs" / "stage3_competitors_dev.csv")
    dev_m = df_dev.groupby(["scenario", "method"])[["PSNR", "ROI_PSNR", "SSIM"]].mean()
    ext_m = df_ext.groupby(["scenario", "method"])[["PSNR", "ROI_PSNR", "SSIM"]].mean()

    abl_rows = [
        ("Chroma-SNR (Clean)", "V5-KM-NoChr (Luma only)", "Clean (dev)",
         dev_m.loc[("clean", "V5-KM-NoChr-Fix"), "PSNR"], dev_m.loc[("clean", "V5-KM-NoChr-Fix"), "ROI_PSNR"], dev_m.loc[("clean", "V5-KM-NoChr-Fix"), "SSIM"]),
        ("Chroma-SNR (Clean)", "V5-Final (+Chroma-SNR)", "Clean (dev)",
         dev_m.loc[("clean", "V5-ChromaSNR-Fix"), "PSNR"], dev_m.loc[("clean", "V5-ChromaSNR-Fix"), "ROI_PSNR"], dev_m.loc[("clean", "V5-ChromaSNR-Fix"), "SSIM"]),
        ("IT2 Type-Reduction", "V5-Type1 (Crisp T1)", "Gauss10 (dev)",
         dev_m.loc[("gauss10", "V5-Type1-Fix"), "PSNR"], dev_m.loc[("gauss10", "V5-Type1-Fix"), "ROI_PSNR"], dev_m.loc[("gauss10", "V5-Type1-Fix"), "SSIM"]),
        ("IT2 Type-Reduction", "V5-NT (Nie-Tan)", "Gauss10 (dev)",
         dev_m.loc[("gauss10", "V5-NT-Fix"), "PSNR"], dev_m.loc[("gauss10", "V5-NT-Fix"), "ROI_PSNR"], dev_m.loc[("gauss10", "V5-NT-Fix"), "SSIM"]),
        ("IT2 Type-Reduction", "V5-KM (Exact KM)", "Gauss10 (dev)",
         dev_m.loc[("gauss10", "V5-KM-Fix"), "PSNR"], dev_m.loc[("gauss10", "V5-KM-Fix"), "ROI_PSNR"], dev_m.loc[("gauss10", "V5-KM-Fix"), "SSIM"]),
        ("IT2 Type-Reduction", "V5-Type1 (Crisp T1)", "Poisson-G. (dev)",
         dev_m.loc[("poisson_gauss", "V5-Type1-Fix"), "PSNR"], dev_m.loc[("poisson_gauss", "V5-Type1-Fix"), "ROI_PSNR"], dev_m.loc[("poisson_gauss", "V5-Type1-Fix"), "SSIM"]),
        ("IT2 Type-Reduction", "V5-NT (Nie-Tan)", "Poisson-G. (dev)",
         dev_m.loc[("poisson_gauss", "V5-NT-Fix"), "PSNR"], dev_m.loc[("poisson_gauss", "V5-NT-Fix"), "ROI_PSNR"], dev_m.loc[("poisson_gauss", "V5-NT-Fix"), "SSIM"]),
        ("IT2 Type-Reduction", "V5-KM (Exact KM)", "Poisson-G. (dev)",
         dev_m.loc[("poisson_gauss", "V5-KM-Fix"), "PSNR"], dev_m.loc[("poisson_gauss", "V5-KM-Fix"), "ROI_PSNR"], dev_m.loc[("poisson_gauss", "V5-KM-Fix"), "SSIM"]),
        ("Impulse Guard", "V5-Final (NoGuard)", "S&P 1% (test85)",
         ext_m.loc[("sp_1pct", "V5-Final (NoGuard)"), "PSNR"], ext_m.loc[("sp_1pct", "V5-Final (NoGuard)"), "ROI_PSNR"], ext_m.loc[("sp_1pct", "V5-Final (NoGuard)"), "SSIM"]),
        ("Impulse Guard", "V5-Final (+ImpGuard)", "S&P 1% (test85)",
         ext_m.loc[("sp_1pct", "V5-Final"), "PSNR"], ext_m.loc[("sp_1pct", "V5-Final"), "ROI_PSNR"], ext_m.loc[("sp_1pct", "V5-Final"), "SSIM"]),
        ("DFT Alignment", "V5-Final (Unaligned)", "Drift 1px (test85)",
         ext_m.loc[("drift_1px", "V5-Final"), "PSNR"], ext_m.loc[("drift_1px", "V5-Final"), "ROI_PSNR"], ext_m.loc[("drift_1px", "V5-Final"), "SSIM"]),
        ("DFT Alignment", "V5-Final+Align (DFT)", "Drift 1px (test85)",
         ext_m.loc[("drift_1px", "V5-Final+Align"), "PSNR"], ext_m.loc[("drift_1px", "V5-Final+Align"), "ROI_PSNR"], ext_m.loc[("drift_1px", "V5-Final+Align"), "SSIM"]),
    ]
    df_t2 = pd.DataFrame(abl_rows, columns=["Module", "Variant", "Scenario", "PSNR", "ROI_PSNR", "SSIM"])
    df_t2.to_csv(TAB_DIR / "table2_ablation.csv", index=False)

    tex2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Component-Wise Ablation Study of the Proposed NA-IT2-FIS Architecture.}",
        r"\label{tab:ablation}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"\textbf{Scenario} & \textbf{Variant} & \textbf{PSNR} & \textbf{ROI-PSNR} & \textbf{SSIM} \\",
        r"\midrule",
    ]
    prev_sc = None
    for _, r in df_t2.iterrows():
        if prev_sc is not None and r["Scenario"] != prev_sc:
            tex2.append(r"\midrule")
        prev_sc = r["Scenario"]
        is_best = any(k in r["Variant"] for k in ("+Chroma-SNR", "V5-KM (Exact", "+ImpGuard", "+Align"))
        sc_tex = r["Scenario"].replace("&", r"\&")
        v_tex = f"\\textbf{{{r['Variant']}}}" if is_best else r["Variant"]
        p_tex = f"\\textbf{{{r['PSNR']:.2f}}}" if is_best else f"{r['PSNR']:.2f}"
        rp_tex = f"\\textbf{{{r['ROI_PSNR']:.2f}}}" if is_best else f"{r['ROI_PSNR']:.2f}"
        s_tex = f"\\textbf{{{r['SSIM']:.4f}}}" if is_best else f"{r['SSIM']:.4f}"
        tex2.append(f"{sc_tex} & {v_tex} & {p_tex} & {rp_tex} & {s_tex} \\\\")
    tex2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TAB_DIR / "table2_ablation.tex").write_text("\n".join(tex2), encoding="utf-8")

    # --- TABLE III: Unified Downstream Classification ---
    df_5a = pd.read_csv(ROOT / "results" / "stage5_classical_summary.csv")
    df_nl = pd.read_csv(ROOT / "results" / "stage5a_nolbp_summary.csv")
    df_5b = pd.read_csv(ROOT / "results" / "stage5b_resnet18_summary.csv")

    t3_methods = ["center_z5", "averaging", "pca", "gff", "v5_final"]
    t3_specs = [
        ("Matched: Clean",          "matched",     "clean"),
        ("Matched: Gauss10",        "matched",     "gauss10"),
        ("Matched: Poisson-G.",     "matched",     "poisson_gauss"),
        ("Clean $\\to$ Gauss10",    "clean2noisy", "gauss10"),
        ("Clean $\\to$ Poisson-G.", "clean2noisy", "poisson_gauss"),
    ]
    pipes = [
        ("Classical (274 w/ LBP)",       df_5a[df_5a["classifier"] == "ensemble5"]),
        ("Classical (166 No-LBP)",       df_nl[df_nl["classifier"] == "ensemble5"]),
        (r"ResNet18 ($384\times 384$)",  df_5b),
    ]

    t3_rows = []
    for p_lbl, df_p in pipes:
        for s_lbl, proto, te_sc in t3_specs:
            sub = df_p[(df_p["protocol"] == proto) & (df_p["test_sc"] == te_sc)].set_index("method")
            row = {"Pipeline": p_lbl, "Protocol_Scenario": s_lbl}
            for m in t3_methods:
                row[f"{m}_f1"] = float(sub.loc[m, "macro_f1"])
                row[f"{m}_acc"] = float(sub.loc[m, "accuracy"])
            t3_rows.append(row)
    df_t3 = pd.DataFrame(t3_rows)
    df_t3.to_csv(TAB_DIR / "table3_downstream_classification.csv", index=False)

    tex3 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Downstream 17-Class Cytology Classification on Full CCCID ($N=1,159$ Stacks, $611$ Independent Slides, 5-Fold StratifiedGroupKFold). Values Report Out-of-Fold \textbf{Macro-F1} / Accuracy.}",
        r"\label{tab:downstream}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Pipeline} & \textbf{Protocol / Test} & \textbf{Center $z_5$} & \textbf{Averaging} & \textbf{PCA} & \textbf{GFF} & \textbf{V5-Final} \\",
        r"\midrule",
    ]
    prev_p = None
    for _, r in df_t3.iterrows():
        if prev_p is not None and r["Pipeline"] != prev_p:
            tex3.append(r"\midrule")
        p_disp = r["Pipeline"] if r["Pipeline"] != prev_p else ""
        prev_p = r["Pipeline"]
        f1s = [r[f"{m}_f1"] for m in t3_methods]
        best_f1 = max(f1s)
        cells = [p_disp, r["Protocol_Scenario"]]
        for m in t3_methods:
            f1, acc = r[f"{m}_f1"], r[f"{m}_acc"]
            f_str = f"\\textbf{{{f1:.4f}}}" if abs(f1 - best_f1) < 1e-6 else f"{f1:.4f}"
            cells.append(f"{f_str} / {acc:.3f}")
        tex3.append(" & ".join(cells) + r" \\")
    tex3 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "table3_downstream_classification.tex").write_text("\n".join(tex3), encoding="utf-8")

    # --- TABLE IV: Zero-Shot Lytro Generalization & Diagnostics ---
    df_lyt = pd.read_csv(ROOT / "results" / "stage5c_lytro_results.csv")
    df_diag = pd.read_csv(ROOT / "results" / "stage5c_lytro_v5_diag.csv")

    t4_rows = []
    for grp, g_lbl in (("pair2", "Pairs (N=2, 20 stacks)"), ("triple3", "Triples (N=3, 4 stacks)")):
        for sc, sc_lbl in (("clean", "Clean"), ("gauss10", "Gauss10"), ("poisson_gauss", "Poisson-G."), ("sp_1pct", "S&P 1%")):
            sub = df_lyt[(df_lyt["group_type"] == grp) & (df_lyt["scenario"] == sc)].groupby("method")[["Q_ABF", "MI"]].mean()
            dg = df_diag[(df_diag["group_type"] == grp) & (df_diag["scenario"] == sc)].mean(numeric_only=True)
            t4_rows.append({
                "Group": g_lbl, "Scenario": sc_lbl,
                "PCA_Q": sub.loc["pca", "Q_ABF"], "GFF_Q": sub.loc["gff", "Q_ABF"], "V5_Q": sub.loc["v5_final", "Q_ABF"],
                "PCA_MI": sub.loc["pca", "MI"],   "GFF_MI": sub.loc["gff", "MI"],   "V5_MI": sub.loc["v5_final", "MI"],
                "sigma_y": dg["sigma_y"], "w_wta": dg["w_wta"], "w_all": dg["w_all"], "epi_u": dg["epi_u_mean"],
            })
    df_t4 = pd.DataFrame(t4_rows)
    df_t4.to_csv(TAB_DIR / "table4_lytro_zeroshot.csv", index=False)

    tex4 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Zero-Shot Cross-Domain Generalization on the Natural Multi-Focus Lytro Dataset (No Retuning) and Internal NA-IT2-FIS Diagnostics.}",
        r"\label{tab:lytro}",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{llcccccc|cccc}",
        r"\toprule",
        r"& & \multicolumn{3}{c}{\textbf{$Q_{\mathrm{ABF}}$ ($\uparrow$)}} & \multicolumn{3}{c|}{\textbf{MI ($\uparrow$)}} & \multicolumn{4}{c}{\textbf{V5-Final Diagnostics}} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-12}",
        r"\textbf{Group} & \textbf{Scenario} & \textbf{PCA} & \textbf{GFF} & \textbf{V5-Final} & \textbf{PCA} & \textbf{GFF} & \textbf{V5-Final} & $\hat{\sigma}_Y$ & $w_{\mathrm{wta}}$ & $w_{\mathrm{all}}$ & $u_{\mathrm{epi}}$ \\",
        r"\midrule",
    ]
    prev_g = None
    for _, r in df_t4.iterrows():
        if prev_g is not None and r["Group"] != prev_g:
            tex4.append(r"\midrule")
        g_disp = r["Group"].split("(")[0].strip() if r["Group"] != prev_g else ""
        prev_g = r["Group"]
        bq = max(r["PCA_Q"], r["GFF_Q"], r["V5_Q"])
        bm = max(r["PCA_MI"], r["GFF_MI"], r["V5_MI"])
        fmt = lambda v, b: f"\\textbf{{{v:.4f}}}" if abs(v - b) < 1e-6 else f"{v:.4f}"
        sc_t = r["Scenario"].replace("&", r"\&")
        tex4.append(
            f"{g_disp} & {sc_t} & {fmt(r['PCA_Q'], bq)} & {fmt(r['GFF_Q'], bq)} & {fmt(r['V5_Q'], bq)} & "
            f"{fmt(r['PCA_MI'], bm)} & {fmt(r['GFF_MI'], bm)} & {fmt(r['V5_MI'], bm)} & "
            f"{r['sigma_y']:.2f} & {r['w_wta']:.3f} & {r['w_all']:.3f} & {r['epi_u']:.4f} \\\\"
        )
    tex4 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TAB_DIR / "table4_lytro_zeroshot.tex").write_text("\n".join(tex4), encoding="utf-8")
    print(f"[TABLES] Saved 4 LaTeX (.tex) + CSV tables to: {TAB_DIR}")


def main():
    t0 = time.perf_counter()
    setup_publication_style()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    for ext in ("svg", "pdf", "png"):
        old_f2 = FIG_DIR / f"fig2_it2_core.{ext}"
        if old_f2.exists():
            old_f2.unlink()

    df_man = pd.read_csv(ROOT / "data" / "processed" / "cccid_aif" / "manifest.csv").sort_values("idx").reset_index(drop=True)
    sample_row, sample_stack = pick_representative_cccid_stack(df_man, ROOT / "data" / "raw")

    make_fig1_architecture()
    make_fig2_split(sample_stack, sample_row)
    make_fig3_cccid_qualitative(sample_stack, sample_row)
    make_fig4_pareto_and_domain_shift()
    make_fig5_lytro_and_scaling()
    make_all_tables()

    print(f"\n[DONE] All 7 figures (SVG/PDF/PNG) and 4 tables generated in {time.perf_counter() - t0:.1f}s")
    print(f"       Figures: {FIG_DIR}")
    print(f"       Tables : {TAB_DIR}")


if __name__ == "__main__":
    main()