"""
Where the error pixels of the in-source and held-out models lie.

For each test source and seed, on the same test images: false-positive pixels
are split by their distance to the nearest ground-truth crack pixel (<= 3 px
boundary band, 4 to 10 px, > 10 px), and false-negative pixels by their depth
inside the crack (<= 1 px rim, deeper). Counts are normalised by the number of
ground-truth crack pixels. Used to tell a model that draws cracks wider at their
edges (boundary false positives) from one that adds spurious detections (far
false positives) or draws cracks thinner (interior false negatives).

Outputs (in --out): error_location.csv (per source x seed x model, raw counts),
error_location_summary.csv (per source x model, mean shares over seeds, and the
held-out minus in-source difference per seed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

SOURCES = ("Crack500", "DeepCrack", "Masonry", "GAPS384", "Ceramic", "Volker", "CFD")
SHARES = ("fp_le3", "fp_4_10", "fp_gt10", "fn_rim", "fn_inner")


def _mask(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def image_counts(gt: np.ndarray, pred: np.ndarray) -> dict:
    dist = ndi.distance_transform_edt(~gt)     # distance to the nearest crack pixel
    depth = ndi.distance_transform_edt(gt)     # depth inside the crack
    fp, fn = pred & ~gt, gt & ~pred
    d, e = dist[fp], depth[fn]
    return {"gt_px": int(gt.sum()), "tp": int((pred & gt).sum()),
            "fp_le3": int((d <= 3).sum()), "fp_4_10": int(((d > 3) & (d <= 10)).sum()),
            "fp_gt10": int((d > 10).sum()),
            "fn_rim": int((e <= 1).sum()), "fn_inner": int((e > 1).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--splits", default=Path("splits"), type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sources", nargs="+", default=list(SOURCES))
    ap.add_argument("--seeds", nargs="+", type=int,
                    default=[20261126, 20261127, 20261128, 20261129, 20261130])
    ap.add_argument("--arch", default="unet-resnet34")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in args.sources:
        items = json.loads((args.splits / f"leave_out_{src}.json")
                           .read_text(encoding="utf-8"))["test"]
        gts = {it["image_id"]: _mask(args.data_root / it["gt"]) for it in items}
        for seed in args.seeds:
            for cond, split in (("in", "all_sources"), ("out", f"leave_out_{src}")):
                preds = args.runs / f"{split}__{args.arch}__seed{seed}" / "preds"
                c = pd.DataFrame([image_counts(g, _mask(preds / f"{k}.png"))
                                  for k, g in gts.items()]).sum()
                rows.append({"source": src, "seed": seed, "cond": cond, **c.to_dict()})
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "error_location.csv", index=False, lineterminator="\n")
    sh = df.copy()
    for c in SHARES:
        sh[c] = sh[c] / sh["gt_px"]
    mean = sh.groupby(["source", "cond"])[list(SHARES)].mean()
    wide = sh.pivot(index=["source", "seed"], columns="cond", values=list(SHARES))
    diff = (wide.xs("out", axis=1, level=1) - wide.xs("in", axis=1, level=1))
    dsum = diff.groupby("source").agg(["mean", "min", "max"])
    dsum.columns = [f"{a}_diff_{b}" for a, b in dsum.columns]
    out = mean.unstack("cond")
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.join(dsum).round(4)
    out.to_csv(args.out / "error_location_summary.csv", lineterminator="\n")
    pd.set_option("display.width", 250)
    print(mean.round(3).to_string())
    print(diff.round(3).to_string())


if __name__ == "__main__":
    main()
