"""
In-source vs held-out IoU on the shared test set T_S of each held-out source.

For every leave_out_<S> run that has a matching all_sources run (same arch,
encoder, seed), both models' binarised masks on T_S are compared with the GT:
dataset-level foreground IoU (sum of intersections / sum of unions over T_S),
mean per-image IoU, precision and recall, plus a paired bootstrap over parent
photographs for the IoU drop. This is the checkpoint before spending seeds.

    python src/compare_iou.py --runs <runs dir> --data-root <...>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _mask(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def per_image_counts(run_dir: Path, items, data_root: Path) -> pd.DataFrame:
    rows = []
    for it in items:
        gt = _mask(data_root / it["gt"])
        pr = _mask(run_dir / "preds" / f"{it['image_id']}.png")
        rows.append({"image_id": it["image_id"], "parent": it["parent"],
                     "tp": int((gt & pr).sum()), "fp": int((~gt & pr).sum()),
                     "fn": int((gt & ~pr).sum())})
    return pd.DataFrame(rows)


def summarise(c: pd.DataFrame) -> dict:
    tp, fp, fn = c["tp"].sum(), c["fp"].sum(), c["fn"].sum()
    u = c["tp"] + c["fp"] + c["fn"]
    return {"iou": tp / (tp + fp + fn), "iou_img_mean": float((c["tp"] / u.where(u > 0)).mean()),
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan}


def paired_drop_ci(ci: pd.DataFrame, co: pd.DataFrame, n_boot=2000, seed=20261126):
    parents = ci["parent"].to_numpy()
    groups = np.unique(parents)
    idx = {g: np.where(parents == g)[0] for g in groups}
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_boot):
        take = np.concatenate([idx[g] for g in rng.choice(groups, groups.size)])
        a, b = ci.iloc[take], co.iloc[take]
        drops.append(summarise(a)["iou"] - summarise(b)["iou"])
    lo, hi = np.percentile(drops, [2.5, 97.5])
    return float(lo), float(hi)  # plain floats: numpy 2 scalars repr as "np.float64(...)" in CSV


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--splits", default=Path("splits"), type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    man = {}
    for mf in args.runs.glob("*/manifest.json"):
        m = json.loads(mf.read_text(encoding="utf-8"))
        key = (m["args"]["arch"], m["args"]["encoder"], int(m["args"]["seed"]))
        man[(m["split_file"], key)] = mf.parent
    rows = []
    for (split_file, key), run_dir in sorted(man.items()):
        if not split_file.startswith("leave_out_"):
            continue
        ref = man.get(("all_sources.json", key))
        if ref is None:
            print(f"no all_sources run for {key}; skipping {split_file}")
            continue
        sp = json.loads((args.splits / split_file).read_text(encoding="utf-8"))
        items = sp["test"]
        ci = per_image_counts(ref, items, args.data_root)
        co = per_image_counts(run_dir, items, args.data_root)
        si, so = summarise(ci), summarise(co)
        lo, hi = paired_drop_ci(ci, co)
        rows.append({"arch": f"{key[0]}-{key[1]}", "seed": key[2],
                     "source": sp["held_out_source"], "n_images": len(items),
                     "n_parents": ci["parent"].nunique(),
                     "iou_in": round(si["iou"], 4), "iou_out": round(so["iou"], 4),
                     "iou_drop": round(si["iou"] - so["iou"], 4),
                     "iou_drop_ci": (round(lo, 4), round(hi, 4)),
                     "iou_img_in": round(si["iou_img_mean"], 4),
                     "iou_img_out": round(so["iou_img_mean"], 4),
                     "precision_in": round(si["precision"], 4),
                     "precision_out": round(so["precision"], 4),
                     "recall_in": round(si["recall"], 4),
                     "recall_out": round(so["recall"], 4)})
    df = pd.DataFrame(rows)
    print(df.to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
