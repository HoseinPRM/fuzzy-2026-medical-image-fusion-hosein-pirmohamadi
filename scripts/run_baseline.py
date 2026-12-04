import sys
import time
import yaml
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import CCCIDDataset
from src.fuzzy_baseline import FuzzyBaselineFBHFM
from src.metrics import evaluate_fusion


def select_representative_indices(dataset, num_samples):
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


def save_comparison_figure(img1, img2, fused_pair, fused_full, out_path, title_text):
    h, w, _ = img1.shape
    gap = np.ones((h, 8, 3), dtype=np.uint8) * 255
    panel = np.concatenate([img1, gap, img2, gap, fused_pair, gap, fused_full], axis=1)
    header = np.ones((36, panel.shape[1], 3), dtype=np.uint8) * 245
    cv2.putText(header, title_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
    canvas = np.vstack([header, panel])
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    with open("configs/baseline.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds = CCCIDDataset(
        raw_dir=cfg["dataset"]["raw_dir"],
        cache_path=cfg["dataset"]["index_cache"],
        rebuild_cache=False
    )
    model = FuzzyBaselineFBHFM(
        window_size=cfg["fuzzy_baseline"]["window_size"],
        cache_dir=cfg["dataset"]["feature_cache_dir"]
    )

    fig_dir = Path(cfg["output"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg["output"]["metrics_csv"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    indices = select_representative_indices(ds, cfg["dataset"]["num_eval_stacks"])
    rows = []

    for i, idx in enumerate(tqdm(indices, desc="Running FBHFM Baseline")):
        stack, info = ds.load_stack(idx, color_mode="RGB")
        img1, img2, (z1, z2), _ = ds.get_complementary_pair(idx, color_mode="RGB")

        t0 = time.perf_counter()
        pair_stack = np.stack([img1, img2], axis=0)
        fused_pair, _ = model.fuse_stack(pair_stack, stack_id=f"{info['stack_id']}_pair_{z1}_{z2}")
        t_pair = time.perf_counter() - t0

        t1 = time.perf_counter()
        fused_full, _ = model.fuse_stack(stack, stack_id=f"{info['stack_id']}_full11")
        t_full = time.perf_counter() - t1

        m_pair = evaluate_fusion([img1, img2], fused_pair)
        m_full = evaluate_fusion(list(stack), fused_full)

        rows.append({
            "stack_id": info["stack_id"],
            "class_name": info["class_name"],
            "mode": "Pair(Z1,Z2)",
            "planes": f"{z1},{z2}",
            **m_pair,
            "runtime_sec": round(t_pair, 4)
        })
        rows.append({
            "stack_id": info["stack_id"],
            "class_name": info["class_name"],
            "mode": "FullStack(11)",
            "planes": "0..10",
            **m_full,
            "runtime_sec": round(t_full, 4)
        })

        if i < 5:
            safe_name = info["stack_id"].replace("/", "_").replace("(", "").replace(")", "").replace(",", "_")
            save_comparison_figure(
                img1, img2, fused_pair, fused_full,
                fig_dir / f"{safe_name}.png",
                f"{info['stack_id']} | Left-to-Right: Z={z1}, Z={z2}, FBHFM(Pair), FBHFM(11-Stack)"
            )

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    summary = df.groupby("mode")[["EN", "SF", "AG", "SD", "Q_ABF", "runtime_sec"]].mean().round(4)
    print()
    print("=== Baseline FBHFM Summary Results (Mean across 17 Classes) ===")
    print(summary.to_string())
    print("Saved metrics table to:", csv_path)
    print("Saved sample comparison figures to:", fig_dir)


if __name__ == "__main__":
    main()
