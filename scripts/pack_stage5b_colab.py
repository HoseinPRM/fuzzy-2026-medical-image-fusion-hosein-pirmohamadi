"""Pack CCCID AiF images into per-scenario ZIPs for fast, resumable Colab upload."""

import argparse
import json
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("clean", "gauss10", "poisson_gauss")
DEFAULT_METHODS = ("center_z5", "averaging", "pca", "gff", "v5_final")


def main():
    parser = argparse.ArgumentParser(description="Create per-scenario ZIP bundle for Google Colab Stage 5B.")
    parser.add_argument("--src", default="data/processed/cccid_aif")
    parser.add_argument("--out", default="data/processed/cccid_stage5b_colab")
    parser.add_argument("--size", type=int, default=256, choices=(224, 256, 384), help="Target square PNG size")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=list(DEFAULT_METHODS))
    args = parser.parse_args()

    src_root = ROOT / args.src
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    man_path = src_root / "manifest.csv"
    df_man = pd.read_csv(man_path).sort_values("idx").reset_index(drop=True)
    filenames = df_man["filename"].tolist()

    # Check every file exists upfront
    missing = 0
    for sc in SCENARIOS:
        for m in args.methods:
            d = src_root / sc / m
            for fn in filenames:
                if not (d / fn).exists():
                    missing += 1
                    if missing <= 5:
                        print(f"[MISSING] {d / fn}")
    if missing:
        raise FileNotFoundError(f"{missing} PNG files missing under {src_root}")

    total_bytes = 0
    print(f"Packing {len(SCENARIOS)} scenarios x {len(args.methods)} methods x {len(filenames)} imgs | size={args.size}x{args.size} (lossless PNG)")
    for sc in SCENARIOS:
        zpath = out_dir / f"{sc}.zip"
        tmp_zpath = out_dir / f"{sc}.tmp.zip"
        t0 = time.perf_counter()
        with zipfile.ZipFile(tmp_zpath, "w", compression=zipfile.ZIP_STORED) as zf:
            for m in args.methods:
                d = src_root / sc / m
                for fn in filenames:
                    fp = d / fn
                    arc = f"{sc}/{m}/{fn}"
                    if args.size == 384:
                        zf.write(fp, arcname=arc)
                    else:
                        im = cv2.imread(str(fp), cv2.IMREAD_COLOR)
                        if im is None:
                            raise RuntimeError(f"Failed to read {fp}")
                        if im.shape[0] != args.size or im.shape[1] != args.size:
                            im = cv2.resize(im, (args.size, args.size), interpolation=cv2.INTER_AREA)
                        ok, buf = cv2.imencode(".png", im, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                        if not ok:
                            raise RuntimeError(f"Failed to encode {fp}")
                        zf.writestr(arc, buf.tobytes())
        tmp_zpath.replace(zpath)
        sz = zpath.stat().st_size
        total_bytes += sz
        print(f"  {zpath.name:18s}: {sz / 1048576:7.1f} MB ({time.perf_counter() - t0:.1f}s)")

    shutil.copy2(man_path, out_dir / "manifest.csv")
    colab_script = ROOT / "scripts" / "stage5b_colab.py"
    if colab_script.exists():
        shutil.copy2(colab_script, out_dir / "stage5b_colab.py")
    else:
        print("[WARN] scripts/stage5b_colab.py not found; copy it manually into the upload folder.")

    meta = {
        "size": args.size,
        "methods": args.methods,
        "scenarios": list(SCENARIOS),
        "n_stacks": len(filenames),
        "total_zip_mb": round(total_bytes / 1048576, 1),
    }
    (out_dir / "pack_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\n[DONE] Folder ready to upload: {out_dir}")
    print(f"Total ZIP size: {total_bytes / 1048576:.1f} MB ({total_bytes / (1024**3):.2f} GB)")
    print("Files to upload into Google Drive folder 'cccid_stage5b':")
    for p in sorted(out_dir.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size / 1048576:.2f} MB)")


if __name__ == "__main__":
    main()