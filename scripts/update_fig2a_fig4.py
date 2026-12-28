import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v5_it2_fis import _it2_trapmf

FIG_DIR = ROOT / "results" / "paper_assets" / "figures"

METHOD_STYLE = {
    "v5_final":  {"label": "NA-IT2-FIS (Proposed)", "color": "#C81D25", "z": 6},
    "gff":       {"label": "GFF",                 "color": "#1B6CA8", "z": 5},
    "pca":       {"label": "PCA",                 "color": "#2E8B57", "z": 4},
    "averaging": {"label": "Averaging",           "color": "#E67E22", "z": 3},
    "center_z5": {"label": "Center Slice",        "color": "#6C757D", "z": 2},
}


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
    print(f"[FIG] Updated ONLY {stem}.{{svg,pdf,png}}")


def find_file(filename, alt_glob=None):
    patterns = [filename] + ([alt_glob] if alt_glob else [])
    search_dirs = [
        (ROOT / "results", True),
        (ROOT, False),
        (ROOT / "outputs", True),
        (ROOT / "notebooks", True),
        (Path.home() / "Downloads", False),
    ]
    for base, recursive in search_dirs:
        if not base.exists():
            continue
        for pat in patterns:
            it = base.rglob(pat) if recursive else base.glob(pat)
            for p in it:
                if p.is_file():
                    return p
    return None


def _macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    row_s = cm.sum(axis=1).astype(np.float64)
    col_s = cm.sum(axis=0).astype(np.float64)
    pres = row_s > 0
    denom = row_s + col_s
    f1_c = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1_c[pres].mean())


def _cluster_boot_f1(y_true, pred, slide_codes, n_boot=1000, seed=42):
    n_classes = 17
    n_slides = int(slide_codes.max()) + 1
    cm = np.zeros((n_slides, n_classes, n_classes), dtype=np.int32)
    np.add.at(cm, (slide_codes, y_true, pred), 1)
    point_f1 = _macro_f1_from_cm(cm.sum(axis=0))
    flat = cm.reshape(n_slides, n_classes * n_classes).astype(np.float64)

    rng = np.random.default_rng(seed)
    f1_arr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_slides, size=n_slides), minlength=n_slides).astype(np.float64)
        f1_arr[b] = _macro_f1_from_cm((w @ flat).reshape(n_classes, n_classes))
    return point_f1, float(np.percentile(f1_arr, 2.5)), float(np.percentile(f1_arr, 97.5))


def load_stage5b_summary():
    p_csv = find_file("stage5b_resnet18_summary.csv", "stage5b_resnet18_summary*.csv")
    if p_csv is not None:
        print(f"[LOAD] ResNet18 summary: {p_csv}")
        return pd.read_csv(p_csv)

    p_oof = find_file("stage5b_resnet18_oof.npz", "stage5b_resnet18_oof*.npz")
    p_man = ROOT / "data" / "processed" / "cccid_aif" / "manifest.csv"
    if p_oof is not None and p_man.exists():
        print(f"[REBUILD] stage5b_resnet18_summary.csv missing; recomputing CIs from {p_oof}")
        df_man = pd.read_csv(p_man).sort_values("idx").reset_index(drop=True)
        slide_codes = pd.Categorical(df_man["slide_prefix"]).codes.astype(np.int64)
        methods = ("center_z5", "averaging", "pca", "gff", "v5_final")
        eval_keys = (
            ("matched", "clean", "clean", "matched__clean"),
            ("matched", "gauss10", "gauss10", "matched__gauss10"),
            ("matched", "poisson_gauss", "poisson_gauss", "matched__poisson_gauss"),
            ("clean2noisy", "clean", "gauss10", "clean2noisy__gauss10"),
            ("clean2noisy", "clean", "poisson_gauss", "clean2noisy__poisson_gauss"),
        )
        rows = []
        with np.load(p_oof) as d:
            y_true = d["y_true"].astype(np.int64)
            for proto, tr_sc, te_sc, ekey in eval_keys:
                for m in methods:
                    pred = d[f"{m}__{ekey}"].astype(np.int64)
                    f1, f1_lo, f1_hi = _cluster_boot_f1(y_true, pred, slide_codes, n_boot=1000, seed=42)
                    rows.append({
                        "arch": "resnet18",
                        "protocol": proto,
                        "train_sc": tr_sc,
                        "test_sc": te_sc,
                        "method": m,
                        "accuracy": float(np.mean(pred == y_true)),
                        "macro_f1": f1,
                        "f1_ci_lo": f1_lo,
                        "f1_ci_hi": f1_hi,
                    })
        df_rebuilt = pd.DataFrame(rows)
        out_csv = ROOT / "results" / "stage5b_resnet18_summary.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df_rebuilt.to_csv(out_csv, index=False)
        print(f"[SAVED] Rebuilt summary saved to: {out_csv}")
        return df_rebuilt

    raise FileNotFoundError(
        "Could not locate stage5b_resnet18_summary.csv or stage5b_resnet18_oof.npz. "
        "Please download stage5b_resnet18_summary.csv from Google Drive (cccid_stage5b/outputs/) "
        f"into {ROOT / 'results'} and re-run."
    )


def update_fig2a():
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

    ax_a.legend(
        loc="center left",
        bbox_to_anchor=(0.025, 0.50),
        ncol=1,
        fontsize=9.2,
        handlelength=2.6,
        labelspacing=0.38,
    )
    save_fig(fig_a, "fig2a_it2_mfs")


def update_fig4():
    p_c = find_file("cccid_full_n1159_stats.csv")
    p_5a = find_file("stage5_classical_summary.csv")
    p_nl = find_file("stage5a_nolbp_summary.csv")
    if not all([p_c, p_5a, p_nl]):
        raise FileNotFoundError("Missing one of cccid_full_n1159_stats.csv, stage5_classical_summary.csv, or stage5a_nolbp_summary.csv")

    df_c = pd.read_csv(p_c)
    df_5a = pd.read_csv(p_5a)
    df_nl = pd.read_csv(p_nl)
    df_5b = load_stage5b_summary()

    q_metric = "Q_ABF_pair"
    sub_q = df_c[(df_c["scenario"] == "poisson_gauss") & (df_c["metric"] == q_metric)]
    q_map = {"v5_final": float(sub_q["v5_mean"].iloc[0])}
    for _, r in sub_q.iterrows():
        q_map[r["vs"]] = float(r["base_mean"])

    sub_rn = df_5b[(df_5b["protocol"] == "clean2noisy") & (df_5b["test_sc"] == "poisson_gauss")].set_index("method")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 4.95), gridspec_kw={"width_ratios": [1.0, 1.28], "wspace": 0.24}
    )

    methods = ["center_z5", "averaging", "pca", "gff", "v5_final"]

    corner_box = mpatches.FancyBboxPatch(
        (0.289, 0.785), 0.039, 0.165,
        boxstyle="round,pad=0.002,rounding_size=0.005",
        facecolor="#FADBD8", edgecolor="#E6B0AA", lw=1.0, ls=":", alpha=0.42, zorder=1
    )
    ax1.add_patch(corner_box)
    ax1.text(0.3085, 0.938, "Pareto-Optimal\nCorner", ha="center", va="top",
             fontsize=9.4, fontweight="bold", color="#222222", zorder=5)

    ax1.plot(
        [q_map["averaging"], q_map["v5_final"]],
        [sub_rn.loc["averaging", "macro_f1"], sub_rn.loc["v5_final", "macro_f1"]],
        ls="--", lw=2.0, color="#C81D25", alpha=0.80, zorder=2, label="Pareto Front"
    )

    label_cfg = {
        "v5_final":  {"xytext": (0, -34),   "ha": "center", "arrow": False},
        "averaging": {"xytext": (-42, 14),  "ha": "center", "arrow": True},
        "pca":       {"xytext": (34, -16),  "ha": "center", "arrow": True},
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
            x_val, y_rn, s=95, c=st["color"], marker="s",
            edgecolors="#111111", linewidths=1.15, zorder=st["z"] + 3
        )

        cfg = label_cfg[m]
        short = "NA-IT2-FIS" if m == "v5_final" else ("Center" if m == "center_z5" else st["label"])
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


if __name__ == "__main__":
    setup_publication_style()
    update_fig2a()
    update_fig4()
    print("[DONE] Only fig2a_it2_mfs and fig4_pareto_and_domain_shift were updated.")