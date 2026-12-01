"""
Count the ground-truth crack components of the test splits that the minimum
area rule removes.

    python src/min_area_count.py --data-root DATA --out paper_results/min_area_count.csv

For every test image, the annotation is joined with the same rule as the
analysis (closing with a disk of radius `--link-radius`, labels restricted to
the original pixels) and its components are counted with and without the
minimum area. The kept count per source must equal the number of test cracks
the analysis scores.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from width import instances_from_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--sources", default=Path("index/sources.csv"), type=Path)
    ap.add_argument("--partition", default=Path("splits/partition.csv"), type=Path)
    ap.add_argument("--min-area", default=10, type=int)
    ap.add_argument("--link-radius", default=3, type=int)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    src = pd.read_csv(a.sources)
    part = pd.read_csv(a.partition)
    test = part[part.role == "test"].merge(src[["image_id", "gt"]], on="image_id")
    rows = []
    for _, r in test.iterrows():
        gt = np.array(Image.open(a.data_root / r["gt"]).convert("L")) > 127
        _, n_kept = instances_from_mask(gt, min_area=a.min_area, link_radius=a.link_radius)
        _, n_all = instances_from_mask(gt, min_area=1, link_radius=a.link_radius)
        rows.append((r["source"], n_all, n_kept))
    d = pd.DataFrame(rows, columns=["source", "components", "kept"])
    g = d.groupby("source")[["components", "kept"]].sum()
    g["removed"] = g["components"] - g["kept"]
    g.loc["Total"] = g.sum()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(a.out)
    print(g.to_string())
    print("test images", len(test))


if __name__ == "__main__":
    main()
