"""Stage 5B: Fine-tuned deep learning downstream evaluation on CCCID AiF (N=1,159).

Run with the isolated GPU environment:
  python scripts/stage5b_dl_cccid.py --arch resnet18 --selftest
  python scripts/stage5b_dl_cccid.py --arch resnet18

Design (matched apples-to-apples with Stage 5A):
- Exact same manifest.csv (1,159 stacks, 611 slides, 5-fold StratifiedGroupKFold).
- Full original lossless 384x384 PNGs loaded into RAM per method (zero disk bottleneck).
- FP32 on Quadro P5200 (Pascal sm_61), vectorized GPU D4 dihedral augmentation.
- Fixed-epoch cosine schedule with linear warmup; evaluates the final epoch (no
  validation-fold checkpoint cherry-picking) and uses identical per-(train_sc, fold)
  seeds across all fusion methods for variance-reduced paired comparisons.
- Evaluates both Matched and Clean -> Noisy (cross-domain) protocols.
- Atomic per-(method, train_sc, fold) .npz checkpoints for instant resume.
"""

import os


import argparse
import gc
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from tqdm import tqdm

import torch
import torch.nn as nn
from torchvision import models

SCENARIOS = ("clean", "gauss10", "poisson_gauss")
METHODS = ("center_z5", "averaging", "pca", "gff", "v5_final")
BASELINES = ("center_z5", "averaging", "pca", "gff")
EVAL_KEYS = (
    ("matched", "clean", "clean", "matched__clean"),
    ("matched", "gauss10", "gauss10", "matched__gauss10"),
    ("matched", "poisson_gauss", "poisson_gauss", "matched__poisson_gauss"),
    ("clean2noisy", "clean", "gauss10", "clean2noisy__gauss10"),
    ("clean2noisy", "clean", "poisson_gauss", "clean2noisy__poisson_gauss"),
)
N_CLASSES = 17
ALL_LABELS = np.arange(N_CLASSES, dtype=np.int64)


def _default_hparams(arch):
    if arch == "resnet18":
        return {"lr": 3e-4, "batch_size": 32, "epochs": 25, "weight_decay": 1e-2}
    if arch == "densenet121":
        return {"lr": 2e-4, "batch_size": 16, "epochs": 25, "weight_decay": 1e-2}
    if arch == "convnext_tiny":
        return {"lr": 1e-4, "batch_size": 16, "epochs": 25, "weight_decay": 5e-2}
    raise ValueError(f"Unsupported architecture: {arch}")


def build_model(arch, num_classes=N_CLASSES, pretrained=True):
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_npz_atomic(path, arrays_dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **arrays_dict)
    os.replace(tmp_path, path)


def load_scenario_array(out_root, df_man, scenario, method):
    img_dir = out_root / scenario / method
    filenames = df_man["filename"].tolist()
    n = len(filenames)
    first_path = img_dir / filenames[0]
    with Image.open(first_path) as im0:
        w, h = im0.size
    arr = np.empty((n, 3, h, w), dtype=np.uint8)
    for i, fn in enumerate(filenames):
        with Image.open(img_dir / fn) as im:
            rgb = im.convert("RGB")
            arr[i] = np.asarray(rgb, dtype=np.uint8).transpose(2, 0, 1)
    return arr


def apply_d4_batch(x, gen):
    b = x.shape[0]
    dev = x.device
    hf = torch.rand(b, device=dev, generator=gen) < 0.5
    vf = torch.rand(b, device=dev, generator=gen) < 0.5
    tr = torch.rand(b, device=dev, generator=gen) < 0.5
    if hf.any():
        x[hf] = torch.flip(x[hf], dims=(3,))
    if vf.any():
        x[vf] = torch.flip(x[vf], dims=(2,))
    if tr.any():
        x[tr] = x[tr].transpose(2, 3)
    return x


def _lr_at(step, total_steps, warmup_steps, lr, min_lr=1e-6):
    if step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps - 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_subset(model, X_arr, idx_arr, y_arr, mean_t, std_t, device, eval_bs=64, criterion=None):
    model.eval()
    n = len(idx_arr)
    probs = np.empty((n, N_CLASSES), dtype=np.float32)
    loss_sum = 0.0
    for s in range(0, n, eval_bs):
        b_idx = idx_arr[s:s + eval_bs]
        x = torch.from_numpy(X_arr[b_idx]).to(device, dtype=torch.float32).div_(255.0)
        x.sub_(mean_t).div_(std_t)
        logits = model(x)
        if criterion is not None:
            yb = torch.from_numpy(y_arr[b_idx]).to(device, dtype=torch.long)
            loss_sum += float(criterion(logits, yb).item()) * len(b_idx)
        p = torch.softmax(logits, dim=1)
        probs[s:s + len(b_idx)] = p.cpu().numpy().astype(np.float32)
    preds = np.argmax(probs, axis=1).astype(np.int64)
    avg_loss = (loss_sum / max(n, 1)) if criterion is not None else float("nan")
    return preds, probs, avg_loss


def compute_class_weights(y_tr, device):
    counts = np.bincount(y_tr, minlength=N_CLASSES).astype(np.float64)
    pos = counts > 0
    w = np.zeros(N_CLASSES, dtype=np.float64)
    w[pos] = (len(y_tr) / (N_CLASSES * counts[pos])) ** 0.5
    w[pos] /= np.mean(w[pos])
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_one_model(
    arch,
    X_tr_arr,
    tr_idx,
    y_all,
    device,
    lr,
    weight_decay,
    batch_size,
    epochs,
    seed,
    eval_sets=None,
    log_epochs=None,
):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model = build_model(arch, num_classes=N_CLASSES, pretrained=True).to(device)
    class_w = compute_class_weights(y_all[tr_idx], device)
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    steps_per_epoch = max(1, (len(tr_idx) + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(2 * steps_per_epoch, max(1, total_steps // 10))
    step = 0
    last_train_loss = 0.0
    eval_bs = max(16, batch_size * 2)

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        ep_loss = 0.0
        seen = 0
        for s in range(0, len(perm), batch_size):
            b_idx = perm[s:s + batch_size]
            if len(b_idx) < 2:
                continue
            cur_lr = _lr_at(step, total_steps, warmup_steps, lr, min_lr=1e-6)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            x = torch.from_numpy(X_tr_arr[b_idx]).to(device, dtype=torch.float32).div_(255.0)
            x = apply_d4_batch(x, gen)
            x.sub_(mean_t).div_(std_t)
            yb = torch.from_numpy(y_all[b_idx]).to(device, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss += float(loss.item()) * len(b_idx)
            seen += len(b_idx)
            step += 1

        last_train_loss = ep_loss / max(seen, 1)

        if eval_sets and log_epochs and (ep in log_epochs):
            parts = [f"ep {ep:2d}/{epochs} | tr_loss={last_train_loss:.4f}"]
            for name, arr_e, va_idx in eval_sets:
                pr_e, _, vl_e = evaluate_subset(model, arr_e, va_idx, y_all, mean_t, std_t, device, eval_bs=eval_bs, criterion=criterion)
                f1_e = float(f1_score(y_all[va_idx], pr_e, average="macro", zero_division=0))
                acc_e = float(accuracy_score(y_all[va_idx], pr_e))
                parts.append(f"{name}: loss={vl_e:.3f} acc={acc_e:.3f} f1={f1_e:.3f}")
            print(" | ".join(parts), flush=True)

    return model, mean_t, std_t, criterion, last_train_loss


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


def run_selftest(out_root, df_man, arch, lr, weight_decay, batch_size, epochs, device):
    print(f"[SELFTEST] arch={arch} | device={device} | TORCH_HOME={os.environ.get('TORCH_HOME')}")
    print(f"[SELFTEST] hparams: lr={lr}, wd={weight_decay}, bs={batch_size}, epochs={epochs}, precision=FP32")
    print("[SELFTEST] Preloading clean/gauss10/poisson_gauss for v5_final...")
    t_ld = time.perf_counter()
    x_c = load_scenario_array(out_root, df_man, "clean", "v5_final")
    x_g = load_scenario_array(out_root, df_man, "gauss10", "v5_final")
    x_p = load_scenario_array(out_root, df_man, "poisson_gauss", "v5_final")
    print(f"[PASS] Loaded 3x{x_c.shape} uint8 ({3 * x_c.nbytes / 1048576:.1f} MB) in {time.perf_counter() - t_ld:.1f}s")

    y = df_man["class_id"].to_numpy(dtype=np.int64)
    folds = df_man["fold"].to_numpy(dtype=np.int64)
    tr_idx = np.flatnonzero(folds != 0).astype(np.int64)
    va_idx = np.flatnonzero(folds == 0).astype(np.int64)

    print("[SELFTEST] Ensuring pretrained weights are downloaded and running fold 0 (clean/v5_final)...")
    if device.type == "cuda":
      torch.cuda.init()
      torch.empty(1, device=device)
      torch.cuda.reset_peak_memory_stats(device)
    log_eps = sorted({1, 5, 10, 15, 20, epochs})
    t0 = time.perf_counter()
    model, mean_t, std_t, _, _ = train_one_model(
        arch=arch,
        X_tr_arr=x_c,
        tr_idx=tr_idx,
        y_all=y,
        device=device,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        seed=42,
        eval_sets=[("clean", x_c, va_idx), ("c2g", x_g, va_idx), ("c2p", x_p, va_idx)],
        log_epochs=log_eps,
    )
    dt = time.perf_counter() - t0
    peak_mb = (torch.cuda.max_memory_allocated(device) / 1048576.0) if device.type == "cuda" else 0.0
    pr_c, pb_c, _ = evaluate_subset(model, x_c, va_idx, y, mean_t, std_t, device, eval_bs=max(16, batch_size * 2))
    assert np.isfinite(pb_c).all() and np.allclose(pb_c.sum(axis=1), 1.0, atol=1e-4)
    print(f"[PASS] Fold 0 verified in {dt:.1f}s | peak VRAM={peak_mb:.0f} MB | final acc={accuracy_score(y[va_idx], pr_c):.3f} | macro_f1={f1_score(y[va_idx], pr_c, average='macro', zero_division=0):.3f}")
    est_min = (dt * 75.0) / 60.0
    print(f"[ESTIMATE] Full 75-model run (5 methods x 3 scenarios x 5 folds): ~{est_min:.1f} min (upper bound; noisy folds skip 2 extra evals)")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Stage 5B deep learning fine-tuning on CCCID AiF.")
    parser.add_argument("--arch", default="resnet18", choices=("resnet18", "densenet121", "convnext_tiny"))
    parser.add_argument("--data-dir", default="data/processed/cccid_aif")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available!")
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True

    hp = _default_hparams(args.arch)
    epochs = hp["epochs"] if args.epochs is None else args.epochs
    batch_size = hp["batch_size"] if args.batch_size is None else args.batch_size
    lr = hp["lr"] if args.lr is None else args.lr
    weight_decay = hp["weight_decay"] if args.weight_decay is None else args.weight_decay

    out_root = ROOT / args.data_dir
    res_dir = ROOT / "results"
    ckpt_dir = res_dir / f"_stage5b_{args.arch}_ckpts"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df_man = pd.read_csv(out_root / "manifest.csv").sort_values("idx").reset_index(drop=True)
    y = df_man["class_id"].to_numpy(dtype=np.int64)
    folds = df_man["fold"].to_numpy(dtype=np.int64)
    slide_codes = pd.Categorical(df_man["slide_prefix"]).codes.astype(np.int64)

    if args.selftest:
        run_selftest(out_root, df_man, args.arch, lr, weight_decay, batch_size, epochs, device)
        return

    print(f"=== Stage 5B Training: arch={args.arch} | gpu={torch.cuda.get_device_name(0)} ===")
    print(f"    methods={args.methods} | epochs={epochs} | bs={batch_size} | lr={lr} | wd={weight_decay} | FP32")

    # Warm pretrained weight download once
    _ = build_model(args.arch, num_classes=N_CLASSES, pretrained=True)
    del _

    all_jobs = [(m, sc, f_id) for m in args.methods for sc in SCENARIOS for f_id in range(5)]
    pending = [j for j in all_jobs if not (ckpt_dir / f"{j[0]}__{j[1]}__f{j[2]}.npz").exists()]
    print(f"Models: {len(all_jobs)} total | already complete: {len(all_jobs) - len(pending)} | pending: {len(pending)}")

    t_all = time.perf_counter()
    interrupted = False
    eval_bs = max(16, batch_size * 2)

    try:
        with tqdm(total=len(pending), desc=f"Stage 5B ({args.arch})") as pbar:
            for m in args.methods:
                m_pending = [j for j in pending if j[0] == m]
                if not m_pending:
                    continue

                t_ld = time.perf_counter()
                need_clean_sc = any(j[1] == "clean" for j in m_pending)
                arrs = {}
                if need_clean_sc:
                    for sc in SCENARIOS:
                        arrs[sc] = load_scenario_array(out_root, df_man, sc, m)
                else:
                    for sc in sorted({j[1] for j in m_pending}):
                        arrs[sc] = load_scenario_array(out_root, df_man, sc, m)
                tqdm.write(f"[LOAD] {m}: loaded {list(arrs.keys())} in {time.perf_counter() - t_ld:.1f}s")

                for _, sc, f_id in m_pending:
                    cp = ckpt_dir / f"{m}__{sc}__f{f_id}.npz"
                    if cp.exists():
                        continue
                    t0 = time.perf_counter()
                    tr_idx = np.flatnonzero(folds != f_id).astype(np.int64)
                    va_idx = np.flatnonzero(folds == f_id).astype(np.int64)
                    sc_off = {"clean": 0, "gauss10": 100, "poisson_gauss": 200}[sc]
                    seed = 42 + f_id * 1000 + sc_off

                    model, mean_t, std_t, criterion, tr_loss = train_one_model(
                        arch=args.arch,
                        X_tr_arr=arrs[sc],
                        tr_idx=tr_idx,
                        y_all=y,
                        device=device,
                        lr=lr,
                        weight_decay=weight_decay,
                        batch_size=batch_size,
                        epochs=epochs,
                        seed=seed,
                    )

                    out = {"va_idx": va_idx, "train_loss": np.array([tr_loss], dtype=np.float32)}
                    if sc == "clean":
                        pc, pbc, _ = evaluate_subset(model, arrs["clean"], va_idx, y, mean_t, std_t, device, eval_bs, criterion)
                        pg, pbg, _ = evaluate_subset(model, arrs["gauss10"], va_idx, y, mean_t, std_t, device, eval_bs, criterion)
                        pp, pbp, _ = evaluate_subset(model, arrs["poisson_gauss"], va_idx, y, mean_t, std_t, device, eval_bs, criterion)
                        out["pred__matched__clean"] = pc
                        out["prob__matched__clean"] = pbc
                        out["pred__clean2noisy__gauss10"] = pg
                        out["prob__clean2noisy__gauss10"] = pbg
                        out["pred__clean2noisy__poisson_gauss"] = pp
                        out["prob__clean2noisy__poisson_gauss"] = pbp
                        msg = (
                            f"{m:9s} | {sc:13s} | f{f_id} | {time.perf_counter() - t0:5.1f}s | "
                            f"f1={f1_score(y[va_idx], pc, average='macro', zero_division=0):.3f} "
                            f"c2g={f1_score(y[va_idx], pg, average='macro', zero_division=0):.3f} "
                            f"c2p={f1_score(y[va_idx], pp, average='macro', zero_division=0):.3f}"
                        )
                    else:
                        pn, pbn, _ = evaluate_subset(model, arrs[sc], va_idx, y, mean_t, std_t, device, eval_bs, criterion)
                        out[f"pred__matched__{sc}"] = pn
                        out[f"prob__matched__{sc}"] = pbn
                        msg = (
                            f"{m:9s} | {sc:13s} | f{f_id} | {time.perf_counter() - t0:5.1f}s | "
                            f"f1={f1_score(y[va_idx], pn, average='macro', zero_division=0):.3f}"
                        )

                    _save_npz_atomic(cp, out)
                    del model
                    torch.cuda.empty_cache()
                    tqdm.write(msg)
                    pbar.update(1)

                del arrs
                gc.collect()
    except KeyboardInterrupt:
        interrupted = True
        print("\n[INTERRUPTED] All completed fold checkpoints are saved; re-run to resume.")

    print(f"Training stage wall time: {(time.perf_counter() - t_all) / 60.0:.2f} min")
    if interrupted:
        sys.exit(130)

    if len(args.methods) != len(METHODS):
        print(f"[INFO] Subset run complete ({args.methods}). Run all 5 methods to compile full summary & stats.")
        return

    print("\n=== Assembling OOF Predictions, Probabilities & Final Statistics ===")
    n_samples = len(df_man)
    oof_pred = {}
    oof_prob = {}
    for m in METHODS:
        for _, _, _, ekey in EVAL_KEYS:
            oof_pred[(m, ekey)] = np.full(n_samples, -1, dtype=np.int64)
            oof_prob[(m, ekey)] = np.zeros((n_samples, N_CLASSES), dtype=np.float32)

        for f_id in range(5):
            with np.load(ckpt_dir / f"{m}__clean__f{f_id}.npz") as d:
                vi = d["va_idx"]
                for ekey in ("matched__clean", "clean2noisy__gauss10", "clean2noisy__poisson_gauss"):
                    oof_pred[(m, ekey)][vi] = d[f"pred__{ekey}"]
                    oof_prob[(m, ekey)][vi] = d[f"prob__{ekey}"]
            for sc in ("gauss10", "poisson_gauss"):
                with np.load(ckpt_dir / f"{m}__{sc}__f{f_id}.npz") as d:
                    vi = d["va_idx"]
                    ekey = f"matched__{sc}"
                    oof_pred[(m, ekey)][vi] = d[f"pred__{ekey}"]
                    oof_prob[(m, ekey)][vi] = d[f"prob__{ekey}"]

        for _, _, _, ekey in EVAL_KEYS:
            if (oof_pred[(m, ekey)] < 0).any() or not np.isfinite(oof_prob[(m, ekey)]).all():
                raise RuntimeError(f"Invalid OOF data for {m}/{ekey}")

    sum_rows = []
    for proto, tr_sc, te_sc, ekey in EVAL_KEYS:
        for m in METHODS:
            pred = oof_pred[(m, ekey)]
            prob = oof_prob[(m, ekey)]
            f1_lo, f1_hi, acc_lo, acc_hi = cluster_boot_ci_and_diff(y, pred, None, slide_codes, n_boot=1000, seed=42)
            sum_rows.append({
                "arch": args.arch,
                "protocol": proto,
                "train_sc": tr_sc,
                "test_sc": te_sc,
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
    sum_path = res_dir / f"stage5b_{args.arch}_summary.csv"
    df_sum.to_csv(sum_path, index=False)

    stat_rows = []
    for proto, _, te_sc, ekey in EVAL_KEYS:
        p_v5 = oof_pred[("v5_final", ekey)]
        ok_v5 = (p_v5 == y)
        f1_v5 = float(f1_score(y, p_v5, average="macro", zero_division=0))
        acc_v5 = float(np.mean(ok_v5))
        for base in BASELINES:
            p_b = oof_pred[(base, ekey)]
            ok_b = (p_b == y)
            bw = int(np.sum(ok_v5 & (~ok_b)))
            cw = int(np.sum((~ok_v5) & ok_b))
            p_mcn = float(binomtest(bw, bw + cw, 0.5).pvalue) if (bw + cw) > 0 else 1.0
            fd_lo, fd_hi, ad_lo, ad_hi = cluster_boot_ci_and_diff(y, p_v5, p_b, slide_codes, n_boot=1000, seed=42)
            stat_rows.append({
                "arch": args.arch,
                "protocol": proto,
                "test_sc": te_sc,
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
    df_st["p_holm_m20"] = holm_bonferroni(df_st["p_mcnemar"].to_numpy())
    df_st["sig_m20"] = df_st["p_holm_m20"] < 0.05
    st_path = res_dir / f"stage5b_{args.arch}_stats.csv"
    df_st.to_csv(st_path, index=False)

    oof_save = {"y_true": y, "fold": folds}
    prob_save = {"y_true": y, "fold": folds}
    for (m, ekey), arr in oof_pred.items():
        oof_save[f"{m}__{ekey}"] = arr
        prob_save[f"{m}__{ekey}"] = oof_prob[(m, ekey)]
    np.savez_compressed(res_dir / f"stage5b_{args.arch}_oof.npz", **oof_save)
    np.savez_compressed(res_dir / f"stage5b_{args.arch}_probs.npz", **prob_save)

    print(f"\nSaved: {sum_path}")
    print(f"Saved: {st_path} (sig_m20={int(df_st['sig_m20'].sum())}/{len(df_st)})")
    print(f"Saved: {res_dir / f'stage5b_{args.arch}_oof.npz'}")
    print(f"Saved: {res_dir / f'stage5b_{args.arch}_probs.npz'}")

    for met, title in (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("macro_auc", "Macro ROC-AUC"), ("top3_acc", "Top-3 Accuracy")):
        print(f"\n=== {args.arch} — {title} ===")
        print(df_sum.pivot_table(index=["protocol", "test_sc"], columns="method", values=met)[list(METHODS)].round(4).to_string())

    print(f"\n=== {args.arch} — Family Holm (m=8 each for noisy matched & clean2noisy) ===")
    for proto in ("matched", "clean2noisy"):
        sub = df_st[(df_st["protocol"] == proto) & (df_st["test_sc"] != "clean")].copy()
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


if __name__ == "__main__":
    main()