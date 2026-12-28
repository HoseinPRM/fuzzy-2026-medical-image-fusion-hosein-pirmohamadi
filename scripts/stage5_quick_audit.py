"""Quick disk/inventory check and No-LBP ablation on cached Stage 5A features."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "cccid_aif"
FEAT_DIR = DATA_DIR / "_features"
OUT_CSV = ROOT / "results" / "stage5_nolbp_ablation.csv"

METHODS = ("center_z5", "averaging", "pca", "gff", "v5_final")
# Keep 166 non-LBP features: [0..117] color/opp/morph_nuc + [226..273] glcm/grad_lap_dog/fft
KEEP_IDX = np.r_[:118, 226:274]


def main():
    print("=== 1. Disk & Existing Artifacts Check ===")
    for drv in (str(ROOT),):
        if Path(drv).exists():
            u = shutil.disk_usage(drv)
            print(f"  Free {drv} : {u.free / (1024**3):.1f} GB / {u.total / (1024**3):.1f} GB")

    for csv_name in ("test85_syn11_core_all.csv", "test85_syn11_extra_all.csv", "stage3_competitors_dev.csv"):
        p = ROOT / "notebooks" / "_tmp_outputs" / csv_name
        if p.exists():
            methods = sorted(pd.read_csv(p)["method"].unique().tolist())
            print(f"  {csv_name}: {methods}")

    res_files = sorted(p.name for p in (ROOT / "results").iterdir())
    print(f"  results/: {res_files}")

    print("\n=== 2. No-LBP (166 feats) |z-shift| & Clean->Noisy Ablation ===")
    df_man = pd.read_csv(DATA_DIR / "manifest.csv").sort_values("idx").reset_index(drop=True)
    y = df_man["class_id"].to_numpy(dtype=np.int64)
    folds = df_man["fold"].to_numpy(dtype=np.int64)

    rows = []
    for m in METHODS:
        xc = np.load(FEAT_DIR / f"clean_{m}.npy")[:, KEEP_IDX]
        xg = np.load(FEAT_DIR / f"gauss10_{m}.npy")[:, KEEP_IDX]
        xp = np.load(FEAT_DIR / f"poisson_gauss_{m}.npy")[:, KEEP_IDX]

        z = np.abs(xg.mean(0) - xc.mean(0)) / (xc.std(0) + 1e-6)
        preds = {
            "lr_clean": np.zeros(len(y), dtype=np.int64),
            "lr_c2g": np.zeros(len(y), dtype=np.int64),
            "lr_c2p": np.zeros(len(y), dtype=np.int64),
            "et_clean": np.zeros(len(y), dtype=np.int64),
            "et_c2g": np.zeros(len(y), dtype=np.int64),
            "et_c2p": np.zeros(len(y), dtype=np.int64),
        }

        for f in range(5):
            tr, va = folds != f, folds == f
            lr = make_pipeline(
                StandardScaler(),
                LogisticRegression(alpha=2.0, max_iter=2000, class_weight="balanced", random_state=42 + f),
            )
            lr.fit(xc[tr], y[tr])
            preds["lr_clean"][va] = lr.predict(xc[va])
            preds["lr_c2g"][va] = lr.predict(xg[va])
            preds["lr_c2p"][va] = lr.predict(xp[va])

            et = ExtraTreesClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                n_jobs=6,
                random_state=42 + f,
            )
            et.fit(xc[tr], y[tr])
            preds["et_clean"][va] = et.predict(xc[va])
            preds["et_c2g"][va] = et.predict(xg[va])
            preds["et_c2p"][va] = et.predict(xp[va])

        row = {
            "method": m,
            "z_med": float(np.median(z)),
            "z_p90": float(np.percentile(z, 90)),
            "z_max": float(np.max(z)),
        }
        for k, p_arr in preds.items():
            row[k] = float(f1_score(y, p_arr, average="macro", zero_division=0))
        rows.append(row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(df_out.round(4).to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()