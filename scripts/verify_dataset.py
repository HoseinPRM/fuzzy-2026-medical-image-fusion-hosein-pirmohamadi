import sys
import time
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import CCCIDDataset
from src.metrics import evaluate_fusion


def main():
    t0 = time.perf_counter()
    ds = CCCIDDataset(raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=True)
    t_build = time.perf_counter() - t0

    t1 = time.perf_counter()
    ds_cached = CCCIDDataset(raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=False)
    t_cache = time.perf_counter() - t1

    class_counts = Counter(item["class_name"] for item in ds_cached.stacks)
    print(f"Total cellular Z-stacks indexed: {len(ds_cached)}")
    print(f"Total classes found: {len(class_counts)}")
    print(f"Index build time: {t_build:.3f}s | Cached load time: {t_cache:.5f}s")
    print("-" * 55)
    for cls_name, count in sorted(class_counts.items()):
        print(f"  {cls_name:<38}: {count} stacks")

    if len(ds_cached) > 0:
        stack, info = ds_cached.load_stack(0, color_mode="RGB")
        img1, img2, pair_idx, _ = ds_cached.get_complementary_pair(0, color_mode="RGB")
        dummy_avg = ((img1.astype("float32") + img2.astype("float32")) / 2.0).astype("uint8")
        metrics = evaluate_fusion([img1, img2], dummy_avg)
        print("-" * 55)
        print(f"Sample Stack[0]: {info['stack_id']} | Shape: {stack.shape}")
        print(f"Selected complementary planes: Z={pair_idx[0]} and Z={pair_idx[1]}")
        print(f"Sanity-check metrics (simple average): {metrics}")


if __name__ == "__main__":
    main()
