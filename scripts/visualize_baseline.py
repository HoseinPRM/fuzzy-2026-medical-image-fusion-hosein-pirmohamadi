import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import CCCIDDataset
from src.fuzzy_baseline import FuzzyBaselineFBHFM
from src.visualization import (
    plot_zstack_focus_profile,
    plot_fuzzy_weights_and_winner_map,
    plot_zoomed_comparison,
    plot_metrics_summary,
)


def main():
    out_dir = Path("results/figures/visualization_suite")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = CCCIDDataset(raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=False)
    model = FuzzyBaselineFBHFM(window_size=7, cache_dir="data/processed/feature_cache")

    sample_idx = 0
    stack, info = ds.load_stack(sample_idx, color_mode="RGB")
    img1, img2, pair_idx, _ = ds.get_complementary_pair(sample_idx, color_mode="RGB")

    pair_stack = np.stack([img1, img2], axis=0)
    fused_pair, pair_weights = model.fuse_stack(pair_stack, stack_id=f"{info['stack_id']}_pair_{pair_idx[0]}_{pair_idx[1]}")
    fused_full, full_weights = model.fuse_stack(stack, stack_id=f"{info['stack_id']}_full11")

    plot_zstack_focus_profile(
        stack, pair_idx, info["stack_id"],
        out_dir / "01_zstack_focus_profile.png"
    )
    plot_fuzzy_weights_and_winner_map(
        stack, pair_weights, full_weights, pair_idx, info["stack_id"],
        out_dir / "02_fuzzy_weight_analysis.png"
    )
    plot_zoomed_comparison(
        img1, img2, fused_pair, fused_full, pair_idx, info["stack_id"],
        out_dir / "03_zoomed_cell_comparison.png"
    )

    csv_path = Path("results/tables/baseline_fbhfm_metrics.csv")
    if csv_path.exists():
        plot_metrics_summary(csv_path, out_dir / "04_baseline_metrics_summary.png")

    print("All scientific visualizations saved successfully in:", out_dir)


if __name__ == "__main__":
    main()
