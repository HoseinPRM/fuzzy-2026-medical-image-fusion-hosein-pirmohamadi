"""Stage 5C: Zero-shot cross-domain generalization on Lytro multi-focus dataset.

Evaluates the locked V5-Final (NA-IT2-FIS) parameters from CCCID without any
retuning against averaging, PCA, and GFF across:
- 20 standard two-image pairs (lytro-01..20 A/B)
- 4 triple series (Triple Series/lytro-01..04 A/B/C), reported separately

Scenarios: clean, gauss10, poisson_gauss (gain=1, read_sigma=3), sp_1pct (1% impulse).
For noisy scenarios, Q_ABF and MI are evaluated against the uncorrupted source images.
"""

import os
import re
import sys
import time
import zipfile
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.metrics import evaluate_fusion
from src.v5_it2_fis import (
    add_noise_stack,
    add_poisson_gaussian,
    compute_mi,
    fuse_avg_stack,
    fuse_gff_multistack,
    fuse_pca_stack,
    fuse_v5_final,
)

SCENARIOS = ("clean", "gauss10", "poisson_gauss", "sp_1pct")
METHODS = ("averaging", "pca", "gff", "v5_final")
BASELINES = ("averaging", "pca", "gff")
METRICS = ("EN", "SF", "AG", "SD", "Q_ABF", "MI")


def add_sp_noise_stack(rgb_stack, prob=0.01, seed=0):
    """Per-pixel RGB salt-and-pepper impulse noise (equal salt/pepper probability)."""
    rng = np.random.default_rng(seed)
    out = rgb_stack.copy()
    n, h, w, _ = out.shape
    for i in range(n):
        u = rng.random((h, w))
        salt = u < (prob / 2.0)
        pepper = (u >= (prob / 2.0)) & (u < prob)
        out[i][salt] = 255
        out[i][pepper] = 0
    return out


def make_scenario(st_clean, scenario, idx):
    if scenario == "clean":
        return st_clean
    if scenario == "gauss10":
        return add_noise_stack(st_clean, 10, seed_base=80000 + idx * 10)
    if scenario == "poisson_gauss":
        return add_poisson_gaussian(st_clean, gain=1.0, read_sigma=3.0, seed=90000 + idx)
    if scenario == "sp_1pct":
        return add_sp_noise_stack(st_clean, prob=0.01, seed=95000 + idx)
    raise ValueError(f"Unknown scenario: {scenario}")


def _decode_rgb_bytes(raw_bytes, name):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode image: {name}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_lytro_groups(lytro_dir):
    zip_path = lytro_dir / "archive.zip"
    pair_map = {}
    triple_map = {}

    if zip_path.exists():
        print(f"Loading directly from zip: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                norm = info.filename.replace("\\", "/").lstrip("./")
                m_p = re.fullmatch(r"lytro-(\d+)-([AB])\.jpg", norm, flags=re.IGNORECASE)
                m_t = re.fullmatch(r"Triple Series/lytro-(\d+)-([ABC])\.jpg", norm, flags=re.IGNORECASE)
                if m_p:
                    gid, lbl = int(m_p.group(1)), m_p.group(2).upper()
                    pair_map.setdefault(gid, {})[lbl] = _decode_rgb_bytes(zf.read(info), norm)
                elif m_t:
                    gid, lbl = int(m_t.group(1)), m_t.group(2).upper()
                    triple_map.setdefault(gid, {})[lbl] = _decode_rgb_bytes(zf.read(info), norm)
    else:
        print(f"archive.zip not found; scanning extracted files in {lytro_dir}")
        for fp in sorted(lytro_dir.rglob("*.jpg")):
            rel = fp.relative_to(lytro_dir).as_posix()
            base = fp.name
            is_triple = "triple" in rel.lower()
            m = re.fullmatch(r"lytro-(\d+)-([ABC])\.jpg", base, flags=re.IGNORECASE)
            if not m:
                continue
            gid, lbl = int(m.group(1)), m.group(2).upper()
            rgb = _decode_rgb_bytes(fp.read_bytes(), rel)
            if is_triple:
                triple_map.setdefault(gid, {})[lbl] = rgb
            elif lbl in ("A", "B"):
                pair_map.setdefault(gid, {})[lbl] = rgb

    groups = []
    for gid in sorted(pair_map):
        if set(pair_map[gid].keys()) != {"A", "B"}:
            raise RuntimeError(f"Incomplete pair lytro-{gid:02d}: {sorted(pair_map[gid].keys())}")
        imgs = [pair_map[gid]["A"], pair_map[gid]["B"]]
        shapes = {im.shape for im in imgs}
        if len(shapes) != 1:
            raise RuntimeError(f"Shape mismatch in pair lytro-{gid:02d}: {shapes}")
        groups.append(("pair2", f"lytro-{gid:02d}", np.stack(imgs, axis=0)))

    for gid in sorted(triple_map):
        if set(triple_map[gid].keys()) != {"A", "B", "C"}:
            raise RuntimeError(f"Incomplete triple lytro-{gid:02d}: {sorted(triple_map[gid].keys())}")
        imgs = [triple_map[gid]["A"], triple_map[gid]["B"], triple_map[gid]["C"]]
        shapes = {im.shape for im in imgs}
        if len(shapes) != 1:
            raise RuntimeError(f"Shape mismatch in triple lytro-{gid:02d}: {shapes}")
        groups.append(("triple3", f"triple-{gid:02d}", np.stack(imgs, axis=0)))

    if not groups:
        raise FileNotFoundError(
            f"No Lytro images found! Place archive.zip at {zip_path} and re-run."
        )
    return groups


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


def run_method(m_name, st_in):
    if m_name == "averaging":
        return fuse_avg_stack(st_in), None
    if m_name == "pca":
        return fuse_pca_stack(st_in), None
    if m_name == "gff":
        return fuse_gff_multistack(st_in), None
    if m_name == "v5_final":
        return fuse_v5_final(st_in, reducer="km", chroma_mode="snr", impulse_guard=True, return_diag=True)
    raise ValueError(f"Unknown method: {m_name}")


def save_qualitative_grid(samples, out_path):
    """Save 300 DPI comparison grid: rows=cases, cols=[Src A, Src B, PCA, GFF, V5-Final]."""
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 5, figsize=(15, 3.05 * n_rows), dpi=300)
    if n_rows == 1:
        axes = axes[None, :]
    col_titles = ("Source A (input)", "Source B (input)", "PCA", "GFF", "V5-Final (NA-IT2-FIS)")
    for r, (row_lbl, imgs) in enumerate(samples):
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=9.5, fontweight="bold", labelpad=8)
    plt.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Stage 5C Lytro multi-focus evaluation.")
    parser.add_argument("--lytro-dir", default="data/external/lytro")
    parser.add_argument("--save-images", action="store_true", help="Also save all fused PNGs")
    args = parser.parse_args()

    lytro_dir = ROOT / args.lytro_dir
    out_dir = ROOT / "results"
    fig_dir = out_dir / "figures"
    img_out = ROOT / "data" / "processed" / "lytro_fused"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    groups = load_lytro_groups(lytro_dir)
    n_pair = sum(1 for g, _, _ in groups if g == "pair2")
    n_trip = sum(1 for g, _, _ in groups if g == "triple3")
    shapes = sorted({st.shape for _, _, st in groups})
    print(f"Loaded Lytro groups: pair2={n_pair}, triple3={n_trip} | stack shapes={shapes}")

    rows = []
    diag_rows = []
    grid_cache = {}
    t_all = time.perf_counter()

    for idx, (gtype, gid, st_clean) in enumerate(groups):
        clean_list = [st_clean[i] for i in range(st_clean.shape[0])]
        for sc in SCENARIOS:
            st_in = make_scenario(st_clean, sc, idx)
            fused_sc = {}
            for m_name in METHODS:
                t0 = time.perf_counter()
                fused, diag = run_method(m_name, st_in)
                rt = time.perf_counter() - t0
                fused_sc[m_name] = fused

                if args.save_images:
                    p_save = img_out / sc / m_name / f"{gid}.png"
                    p_save.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(p_save), cv2.cvtColor(fused, cv2.COLOR_RGB2BGR))

                ev = evaluate_fusion(clean_list, fused)
                mi = compute_mi(clean_list, fused)
                rows.append({
                    "group_type": gtype,
                    "stack_id": gid,
                    "n_sources": int(st_clean.shape[0]),
                    "scenario": sc,
                    "method": m_name,
                    "EN": float(ev["EN"]),
                    "SF": float(ev["SF"]),
                    "AG": float(ev["AG"]),
                    "SD": float(ev["SD"]),
                    "Q_ABF": float(ev["Q_ABF"]),
                    "MI": float(mi),
                    "runtime_sec": float(rt),
                })

                if diag is not None:
                    diag_rows.append({
                        "group_type": gtype,
                        "stack_id": gid,
                        "scenario": sc,
                        "sigma_y": float(diag["sigma_y"]),
                        "w_all": float(np.mean(diag["w_all"])),
                        "w_top2": float(np.mean(diag["w_top2"])),
                        "w_wta": float(np.mean(diag["w_wta"])),
                        "epi_u_mean": float(np.mean(diag["epi_u"])),
                    })

            if (gid, sc) in {
                ("lytro-01", "clean"),
                ("lytro-01", "gauss10"),
                ("lytro-17", "clean"),
                ("lytro-17", "sp_1pct"),
            }:
                grid_cache[(gid, sc)] = [
                    st_in[0],
                    st_in[1],
                    fused_sc["pca"],
                    fused_sc["gff"],
                    fused_sc["v5_final"],
                ]

    print(f"Finished {len(groups)} stacks x {len(SCENARIOS)} scenarios x {len(METHODS)} methods in {time.perf_counter() - t_all:.1f}s")

    df = pd.DataFrame(rows)
    df_diag = pd.DataFrame(diag_rows)
    raw_csv = out_dir / "stage5c_lytro_results.csv"
    diag_csv = out_dir / "stage5c_lytro_v5_diag.csv"
    df.to_csv(raw_csv, index=False)
    df_diag.to_csv(diag_csv, index=False)

    print("\n=== V5-Final Internal Diagnostics (mean across pair2) ===")
    print(
        df_diag[df_diag["group_type"] == "pair2"]
        .groupby("scenario")[["sigma_y", "w_all", "w_top2", "w_wta", "epi_u_mean"]]
        .mean()
        .round(4)
        .to_string()
    )

    for gtype in ("pair2", "triple3"):
        sub = df[df["group_type"] == gtype]
        if sub.empty:
            continue
        n_g = sub["stack_id"].nunique()
        print(f"\n=== Mean Metrics: Lytro {gtype} (N={n_g}) ===")
        piv = sub.groupby(["scenario", "method"])[list(METRICS) + ["runtime_sec"]].mean()
        print(piv.round(4).to_string())

    # Paired Wilcoxon + Holm-Bonferroni on the primary benchmark (pair2, N=20)
    sub_p = df[df["group_type"] == "pair2"]
    stat_rows = []
    for sc in SCENARIOS:
        sc_df = sub_p[sub_p["scenario"] == sc]
        a = sc_df[sc_df["method"] == "v5_final"].sort_values("stack_id")
        for base in BASELINES:
            b = sc_df[sc_df["method"] == base].sort_values("stack_id")
            for met in METRICS:
                diff = a[met].to_numpy() - b[met].to_numpy()
                p_raw = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
                stat_rows.append({
                    "scenario": sc,
                    "vs": base,
                    "metric": met,
                    "v5_mean": float(a[met].mean()),
                    "base_mean": float(b[met].mean()),
                    "mean_diff": float(np.mean(diff)),
                    "wins": f"{int(np.sum(diff > 0))}/{len(diff)}",
                    "p_raw": p_raw,
                })

    df_st = pd.DataFrame(stat_rows)
    df_st["p_holm"] = holm_bonferroni(df_st["p_raw"].to_numpy())
    df_st["sig_005"] = df_st["p_holm"] < 0.05
    st_csv = out_dir / "stage5c_lytro_pair2_stats.csv"
    df_st.to_csv(st_csv, index=False)

    print(f"\n=== Key Paired Stats on Lytro pair2 (N={n_pair}) — Q_ABF, MI, EN, SF, SD ===")
    show = df_st[df_st["metric"].isin(["EN", "SF", "SD", "Q_ABF", "MI"])].copy()
    show["p_raw"] = show["p_raw"].map(lambda v: f"{v:.2e}")
    show["p_holm"] = show["p_holm"].map(lambda v: f"{v:.2e}")
    print(show[["scenario", "vs", "metric", "mean_diff", "wins", "p_raw", "p_holm", "sig_005"]].round(4).to_string(index=False))

    ordered_keys = [
        ("lytro-01", "clean"),
        ("lytro-01", "gauss10"),
        ("lytro-17", "clean"),
        ("lytro-17", "sp_1pct"),
    ]
    grid_samples = [(f"{gid}\n({sc})", grid_cache[(gid, sc)]) for gid, sc in ordered_keys if (gid, sc) in grid_cache]
    if grid_samples:
        grid_path = fig_dir / "lytro_qualitative_grid.png"
        save_qualitative_grid(grid_samples, grid_path)
        print(f"\nSaved qualitative grid: {grid_path}")

    print(f"\nSaved: {raw_csv}")
    print(f"Saved: {diag_csv}")
    print(f"Saved: {st_csv}")


if __name__ == "__main__":
    main()