import os
import re
import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict


FILENAME_PATTERN = re.compile(r"^(.+?)_\((\d+),(\d+),(\d+)\)\.(jpe?g|png)$", re.IGNORECASE)


class CCCIDDataset:
    def __init__(self, raw_dir="data/raw", cache_path="data/processed/cccid_index.json", rebuild_cache=False):
        self.raw_dir = Path(raw_dir)
        self.cache_path = Path(cache_path)
        self.stacks = self._load_or_build_index(rebuild=rebuild_cache)

    def _load_or_build_index(self, rebuild=False):
        if self.cache_path.exists() and not rebuild:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        grouped = defaultdict(list)
        if not self.raw_dir.exists():
            raise FileNotFoundError(f"Raw dataset directory not found: {self.raw_dir}")

        for class_dir in sorted(self.raw_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            for img_path in class_dir.iterdir():
                if not img_path.is_file():
                    continue
                match = FILENAME_PATTERN.match(img_path.name)
                if not match:
                    continue
                slide_id, x_str, y_str, z_str, _ = match.groups()
                stack_key = f"{class_name}/{slide_id}_({x_str},{y_str})"
                grouped[stack_key].append((int(z_str), img_path.as_posix()))

        stacks = []
        for stack_key in sorted(grouped.keys()):
            items = sorted(grouped[stack_key], key=lambda t: t[0])
            class_name, cell_id = stack_key.split("/", 1)
            stacks.append({
                "stack_id": stack_key,
                "class_name": class_name,
                "cell_id": cell_id,
                "num_slices": len(items),
                "z_indices": [z for z, _ in items],
                "paths": [p for _, p in items]
            })

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(stacks, f, indent=2)

        return stacks

    def __len__(self):
        return len(self.stacks)

    def get_stack_info(self, idx):
        return self.stacks[idx]

    def load_stack(self, idx, color_mode="RGB"):
        info = self.stacks[idx]
        images = []
        for p in info["paths"]:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Failed to read image: {p}")
            if color_mode.upper() == "RGB":
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            elif color_mode.upper() == "GRAY":
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            images.append(img)
        return np.stack(images, axis=0), info

    def get_complementary_pair(self, idx, color_mode="RGB"):
        stack, info = self.load_stack(idx, color_mode=color_mode)
        lap_vars = []
        for slice_img in stack:
            gray = slice_img if slice_img.ndim == 2 else cv2.cvtColor(slice_img, cv2.COLOR_RGB2GRAY)
            lap_vars.append(cv2.Laplacian(gray, cv2.CV_64F).var())
        z1 = int(np.argmax(lap_vars[:len(lap_vars)//2]))
        z2 = int(len(lap_vars)//2 + np.argmax(lap_vars[len(lap_vars)//2:]))
        return stack[z1], stack[z2], (z1, z2), info
