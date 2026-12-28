"""Export All-in-Focus (AiF) PNGs and full-dataset metrics for CCCID (N=1,159).

Safety features:
- Runs a bit-exact selftest against notebooks/_tmp_outputs/locked_splits_and_ref.json
  before starting any export.
- Atomic writes (.tmp.png / .tmp.json -> os.replace) so interrupted runs leave no
  corrupted files.
- Automatic resume: completed stacks (all 15 PNGs + metric JSON) are skipped.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from src.dataset import CCCIDDataset
from src.metrics import evaluate_fusion
from src.v5_it2_fis import (
    add_noise_stack,
    add_poisson_gaussian,
    compute_mi,
    fuse_avg_stack,
    fuse_center_slice,
    fuse_gff_multistack,
    fuse_pca_stack,
    fuse_v5_final,
)

SCENARIOS = ("clean", "gauss10", "poisson_gauss")
METHODS = ("center_z5", "averaging", "pca", "gff", "v5_final")
_WORKER_DS = None


def _run_method(name, rgb_stack):
    if name == "center_z5":
        return fuse_center_slice(rgb_stack)
    if name == "averaging":
        return fuse_avg_stack(rgb_stack)
    if name == "pca":
        return fuse_pca_stack(rgb_stack)
    if name == "gff":
        return fuse_gff_multistack(rgb_stack)
    if name == "v5_final":
        return fuse_v5_final(rgb_stack, reducer="km", chroma_mode="snr", impulse_guard=True)
    raise ValueError(f"Unknown method: {name}")


def _make_scenario_stack(st_clean, scenario, idx):
    if scenario == "clean":
        return st_clean
    if scenario == "gauss10":
        return add_noise_stack(st_clean, 10, seed_base=60000 + idx * 20)
    if scenario == "poisson_gauss":
        return add_poisson_gaussian(st_clean, gain=1.0, read_sigma=3.0, seed=70000 + idx)
    raise ValueError(f"Unknown scenario: {scenario}")


def _save_png_atomic(path, rgb_u8):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.png")
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(tmp_path), bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not ok:
        raise RuntimeError(f"Failed to write PNG: {tmp_path}")
    os.replace(tmp_path, path)


def _write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _class_sort_key(name):
    m = re.match(r"^(\d+)", str(name))
    return (0, int(m.group(1)), str(name)) if m else (1, 0, str(name))


def build_manifest(ds, ref_info, out_dir):
    dev_set = set(ref_info.get("dev_stack_ids", []))
    test_set = set(ref_info.get("test_stack_ids", []))
    classes = sorted({x["class_name"] for x in ds.stacks}, key=_class_sort_key)
    cls_to_id = {c: i for i, c in enumerate(classes)}

    rows = []
    for idx, x in enumerate(ds.stacks):
        sid = x["stack_id"]
        cname = x["class_name"]
        split = "dev" if sid in dev_set else ("test85" if sid in test_set else "train_pool")
        rows.append({
            "idx": idx,
            "filename": f"{idx:04d}.png",
            "stack_id": sid,
            "class_name": cname,
            "class_id": cls_to_id[cname],
            "slide_prefix": sid.split("_(")[0],
            "cell_id": x["cell_id"],
            "split": split,
        })

    df = pd.DataFrame(rows)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.full(len(df), -1, dtype=int)
    for f_id, (_, val_idx) in enumerate(
        sgkf.split(np.zeros(len(df)), df["class_id"].to_numpy(), df["slide_prefix"].to_numpy())
    ):
        folds[val_idx] = f_id
    df["fold"] = folds

    if (df["fold"] < 0).any():
        raise RuntimeError("Some stacks were not assigned a fold.")
    slide_nfolds = df.groupby("slide_prefix")["fold"].nunique()
    if (slide_nfolds > 1).any():
        raise RuntimeError("Slide leakage detected across StratifiedGroupKFold folds!")
    n_cls_per_fold = df.groupby("fold")["class_id"].nunique().to_dict()

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_dir / "manifest.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, out_dir / "manifest.csv")
    return df, n_cls_per_fold


def run_selftest(ds, ref_info):
    ref_id = ref_info["ref_stack_id"]
    matches = [i for i, x in enumerate(ds.stacks) if x["stack_id"] == ref_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 match for ref_stack_id={ref_id}, found {matches}")
    ref_idx = matches[0]
    st0, _ = ds.load_stack(ref_idx, color_mode="RGB")
    img1, img2, _, _ = ds.get_complementary_pair(ref_idx, color_mode="RGB")
    st0_g = add_noise_stack(st0, 10, seed_base=50000)

    f0_c = fuse_v5_final(st0, reducer="km", chroma_mode="snr", impulse_guard=True)
    f0_g = fuse_v5_final(st0_g, reducer="km", chroma_mode="snr", impulse_guard=True)

    c_sum, c_mean = int(f0_c.sum()), float(f0_c.mean())
    g_sum, g_mean = int(f0_g.sum()), float(f0_g.mean())
    exp_cs, exp_cm = int(ref_info["ref_clean_sum"]), float(ref_info["ref_clean_mean"])
    exp_gs, exp_gm = int(ref_info["ref_g10_sum"]), float(ref_info["ref_g10_mean"])

    print(f"[CHECK] ref_idx={ref_idx} | id={ref_id} | shape={st0.shape}")
    print(f"  clean   : sum={c_sum} (expected {exp_cs}) | mean={c_mean:.6f} (expected {exp_cm:.6f})")
    print(f"  gauss10 : sum={g_sum} (expected {exp_gs}) | mean={g_mean:.6f} (expected {exp_gm:.6f})")

    if c_sum != exp_cs or abs(c_mean - exp_cm) > 1e-6:
        raise AssertionError("Clean checksum mismatch! Aborting before export.")
    if g_sum != exp_gs or abs(g_mean - exp_gm) > 1e-6:
        raise AssertionError("Gauss10 checksum mismatch! Aborting before export.")
    print("[PASS] Bit-exact V5-Final checksum matches notebook.")

    st_list = [st0[i] for i in range(st0.shape[0])]
    pair_list = [img1, img2]
    for sc in SCENARIOS:
        st_in = _make_scenario_stack(st0, sc, ref_idx)
        for m_name in METHODS:
            out = _run_method(m_name, st_in)
            if out.shape != st0.shape[1:] or out.dtype != np.uint8:
                raise AssertionError(f"Bad output for {sc}/{m_name}: {out.shape} {out.dtype}")
            mf = evaluate_fusion(st_list, out)
            mp = evaluate_fusion(pair_list, out)
            mi = compute_mi(pair_list, out)
            vals = [mf["EN"], mf["SF"], mf["AG"], mf["SD"], mf["Q_ABF"], mp["Q_ABF"], mi]
            if not all(np.isfinite(v) for v in vals):
                raise AssertionError(f"Non-finite metric for {sc}/{m_name}: {vals}")

    with tempfile.TemporaryDirectory() as td:
        p_test = Path(td) / "roundtrip.png"
        _save_png_atomic(p_test, f0_c)
        back_bgr = cv2.imread(str(p_test), cv2.IMREAD_COLOR)
        back_rgb = cv2.cvtColor(back_bgr, cv2.COLOR_BGR2RGB)
        if not np.array_equal(f0_c, back_rgb):
            raise AssertionError("PNG roundtrip mismatch!")
    print("[PASS] All 3x5 method/scenario outputs, metrics, and lossless PNG roundtrip verified.")


def _init_worker(raw_dir, cache_path):
    global _WORKER_DS
    cv2.setNumThreads(1)
    _WORKER_DS = CCCIDDataset(raw_dir=raw_dir, cache_path=cache_path, rebuild_cache=False)


def _stack_is_complete(out_root, idx):
    meta_path = out_root / "_metrics" / f"{idx:04d}.json"
    if not meta_path.exists():
        return False
    for sc in SCENARIOS:
        for m_name in METHODS:
            if not (out_root / sc / m_name / f"{idx:04d}.png").exists():
                return False
    return True


def _process_one_stack(task):
    idx, out_root_str, compute_metrics = task
    out_root = Path(out_root_str)
    if _stack_is_complete(out_root, idx):
        return ("skipped", idx, 0.0)

    t_start = time.perf_counter()
    st_clean, info = _WORKER_DS.load_stack(idx, color_mode="RGB")
    img1, img2, _, _ = _WORKER_DS.get_complementary_pair(idx, color_mode="RGB")
    st_clean_list = [st_clean[i] for i in range(st_clean.shape[0])]
    pair_clean = [img1, img2]

    rows = []
    for sc in SCENARIOS:
        st_in = _make_scenario_stack(st_clean, sc, idx)
        for m_name in METHODS:
            t0 = time.perf_counter()
            fused = _run_method(m_name, st_in)
            rt = time.perf_counter() - t0
            _save_png_atomic(out_root / sc / m_name / f"{idx:04d}.png", fused)

            row = {
                "idx": idx,
                "stack_id": info["stack_id"],
                "class_name": info["class_name"],
                "scenario": sc,
                "method": m_name,
                "runtime_sec": float(rt),
            }
            if compute_metrics:
                mf = evaluate_fusion(st_clean_list, fused)
                mp = evaluate_fusion(pair_clean, fused)
                row.update({
                    "EN": float(mf["EN"]),
                    "SF": float(mf["SF"]),
                    "AG": float(mf["AG"]),
                    "SD": float(mf["SD"]),
                    "Q_ABF_11": float(mf["Q_ABF"]),
                    "Q_ABF_pair": float(mp["Q_ABF"]),
                    "MI_pair": float(compute_mi(pair_clean, fused)),
                })
            rows.append(row)

    _write_json_atomic(
        out_root / "_metrics" / f"{idx:04d}.json",
        {"idx": idx, "stack_id": info["stack_id"], "class_name": info["class_name"], "rows": rows},
    )
    return ("done", idx, time.perf_counter() - t_start)


def aggregate_metrics(out_root, total_stacks):
    meta_dir = out_root / "_metrics"
    if not meta_dir.exists():
        return
    files = sorted(meta_dir.glob("*.json"))
    all_rows = []
    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        all_rows.extend(data["rows"])
    if not all_rows:
        return
    df = pd.DataFrame(all_rows).sort_values(["idx", "scenario", "method"]).reset_index(drop=True)
    tmp_csv = out_root / "cccid_full_metrics.tmp.csv"
    df.to_csv(tmp_csv, index=False)
    os.replace(tmp_csv, out_root / "cccid_full_metrics.csv")
    print(f"\nAggregated metrics: {len(files)}/{total_stacks} stacks -> {out_root / 'cccid_full_metrics.csv'}")
    metric_cols = [c for c in ("EN", "SF", "AG", "SD", "Q_ABF_11", "Q_ABF_pair", "MI_pair", "runtime_sec") if c in df.columns]
    print(df.groupby(["scenario", "method"])[metric_cols].mean().round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description="Export CCCID AiF images and full-dataset metrics.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--cache-path", default="data/processed/cccid_index.json")
    parser.add_argument("--out-dir", default="data/processed/cccid_aif")
    parser.add_argument("--ref-json", default="notebooks/_tmp_outputs/locked_splits_and_ref.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="0 = all stacks; >0 = smoke test first N stacks")
    parser.add_argument("--selftest", action="store_true", help="Run checksum & smoke test only")
    parser.add_argument("--skip-metrics", action="store_true", help="Export PNGs without computing no-reference metrics")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    ref_path = ROOT / args.ref_json
    if not ref_path.exists():
        raise FileNotFoundError(f"Missing reference file: {ref_path}")
    ref_info = json.loads(ref_path.read_text(encoding="utf-8"))

    ds = CCCIDDataset(raw_dir=args.raw_dir, cache_path=args.cache_path, rebuild_cache=False)
    out_root = ROOT / args.out_dir

    run_selftest(ds, ref_info)
    df_manifest, n_cls_per_fold = build_manifest(ds, ref_info, out_root)
    print(
        f"[PASS] manifest.csv written ({len(df_manifest)} stacks, "
        f"{df_manifest['slide_prefix'].nunique()} slides, classes/fold={n_cls_per_fold})"
    )

    if args.selftest:
        print("\nSelftest completed successfully.")
        return

    n_total = len(ds.stacks)
    target_indices = list(range(min(args.limit, n_total))) if args.limit > 0 else list(range(n_total))
    pending = [i for i in target_indices if not _stack_is_complete(out_root, i)]
    already = len(target_indices) - len(pending)
    print(
        f"\nTarget: {len(target_indices)} stacks | already complete: {already} | "
        f"pending: {len(pending)} | workers: {args.workers} | metrics: {not args.skip_metrics}"
    )

    if not pending:
        aggregate_metrics(out_root, n_total)
        return

    t_wall0 = time.perf_counter()
    done_times = []
    interrupted = False
    compute_metrics = not args.skip_metrics
    tasks = [(i, str(out_root), compute_metrics) for i in pending]

    executor = ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        initializer=_init_worker,
        initargs=(args.raw_dir, args.cache_path),
    )
    try:
        futures = {executor.submit(_process_one_stack, t): t[0] for t in tasks}
        with tqdm(total=len(pending), desc="Export CCCID AiF") as pbar:
            for fut in as_completed(futures):
                status, _, elapsed = fut.result()
                if status == "done":
                    done_times.append(elapsed)
                pbar.update(1)
    except KeyboardInterrupt:
        interrupted = True
        print("\n[INTERRUPTED] Stopping cleanly. Finished stacks are safely saved; re-run to resume.")
        executor.shutdown(wait=False, cancel_futures=True)
    else:
        executor.shutdown(wait=True)

    wall = time.perf_counter() - t_wall0
    if done_times:
        eff_per_stack = wall / len(done_times)
        print(
            f"\nWall time: {wall:.1f}s for {len(done_times)} stacks "
            f"(avg CPU/stack={np.mean(done_times):.2f}s | effective wall={eff_per_stack:.2f}s/stack)"
        )
        print(f"Estimated wall time for full {n_total} stacks: ~{(n_total * eff_per_stack) / 60:.1f} min")

    aggregate_metrics(out_root, n_total)
    if interrupted:
        sys.exit(130)


if __name__ == "__main__":
    main()