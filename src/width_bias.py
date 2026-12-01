"""
Width bias of the predicted mask, in-source against held-out.

For every ground-truth crack instance of a held-out source's test set, the width
is measured twice with the same validated estimator (width._instance_width,
median of 2 x EDT along the skeleton): once on the ground-truth instance and once
on the predicted pixels that belong to it. Belonging = predicted pixels of
connected components that overlap the instance, that lie within `band` px of it,
and whose nearest ground-truth pixel is in this instance (so two cracks close
together do not share predicted pixels).

An instance is "matched" by a model when the model covers >= tau of its pixels.
Comparisons are paired: only instances matched by BOTH models of a seed enter,
so the in-source and held-out widths come from the same cracks.

Outputs (in --out):
  width_instances.csv   one row per instance x seed: w_gt, w_in, w_out, cov_in, cov_out
  width_bias_seed.csv   per source x seed x tau x width floor: n, median w_pred/w_gt
                        for each model, geometric-mean ratio w_out/w_in with a paired
                        parent-bootstrap 95% interval
  width_bias_summary.csv per source x tau x floor over seeds: means, n seeds whose
                        interval lies above / below 1

Sizes are resized-image pixels; ratios only, compared within a source.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from width import instances_from_mask, _instance_width, LINK_RADIUS

_S8 = np.ones((3, 3), dtype=int)
SOURCES = ("Crack500", "DeepCrack", "Masonry", "GAPS384", "Ceramic", "Volker", "CFD")


def _mask(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def instance_widths(gt: np.ndarray, preds: dict[str, np.ndarray], band: int = 10,
                    min_area: int = 10, link_radius: int = LINK_RADIUS) -> list[dict]:
    """Per GT instance: w_gt, and for each named prediction w_<name>, cov_<name>."""
    labels, n = instances_from_mask(gt, min_area=min_area, link_radius=link_radius)
    if n == 0:
        return []
    # nearest GT instance and distance to it, for every pixel
    dist, (iy, ix) = ndi.distance_transform_edt(labels == 0, return_indices=True)
    nearest = labels[iy, ix]
    plabs = {k: ndi.label(p, structure=_S8)[0] for k, p in preds.items()}
    rows = []
    H, W = gt.shape
    for lab in range(1, n + 1):
        inst = labels == lab
        ys, xs = np.where(inst)
        y0, y1 = max(ys.min() - band - 2, 0), min(ys.max() + band + 3, H)
        x0, x1 = max(xs.min() - band - 2, 0), min(xs.max() + band + 3, W)
        sl = (slice(y0, y1), slice(x0, x1))
        ic = inst[sl]
        area = float(ic.sum())
        row = {"lab": lab, "w_gt": _instance_width(ic)[0], "area_px": area}
        zone = (nearest[sl] == lab) & (dist[sl] <= band)
        for k, p in preds.items():
            pc, plc = p[sl], plabs[k][sl]
            cov = float((pc & ic).sum()) / area
            ids = np.unique(plc[pc & ic])
            ids = ids[ids > 0]
            region = np.isin(plc, ids) & zone if ids.size else np.zeros_like(ic)
            row[f"cov_{k}"] = cov
            row[f"w_{k}"] = _instance_width(region)[0] if region.any() else np.nan
        rows.append(row)
    return rows


def paired_ci(df: pd.DataFrame, n_boot=2000, seed=20261126):
    """Geometric mean of w_out/w_in over instances, 95% CI by resampling parents."""
    lr = np.log(df["w_out"].to_numpy() / df["w_in"].to_numpy())
    parents = df["parent"].to_numpy()
    groups = np.unique(parents)
    idx = {g: np.where(parents == g)[0] for g in groups}
    rng = np.random.default_rng(seed)
    bs = [lr[np.concatenate([idx[g] for g in rng.choice(groups, groups.size)])].mean()
          for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(np.exp(lr.mean())), float(np.exp(lo)), float(np.exp(hi))


def summarise(inst: pd.DataFrame, taus=(0.5, 0.25), floors=(0.0, 3.0), n_boot=2000):
    rows = []
    for (src, seed), g in inst.groupby(["source", "seed"]):
        for tau in taus:
            for floor in floors:
                m = g[(g.cov_in >= tau) & (g.cov_out >= tau) & (g.w_gt >= floor)
                      & g.w_in.notna() & g.w_out.notna()]
                if len(m) < 5:
                    continue
                gm, lo, hi = paired_ci(m, n_boot)
                rows.append({"source": src, "seed": seed, "tau": tau, "w_gt_floor": floor,
                             "n_matched_both": len(m), "n_parents": m.parent.nunique(),
                             "w_gt_median": round(float(m.w_gt.median()), 3),
                             "ratio_in_median": round(float((m.w_in / m.w_gt).median()), 4),
                             "ratio_out_median": round(float((m.w_out / m.w_gt).median()), 4),
                             "out_over_in_gmean": round(gm, 4),
                             "out_over_in_ci": (round(lo, 4), round(hi, 4))})
    seed_df = pd.DataFrame(rows)
    if seed_df.empty:
        return seed_df, seed_df
    ci = pd.DataFrame(seed_df["out_over_in_ci"].tolist(), columns=["lo", "hi"])
    s = pd.concat([seed_df.reset_index(drop=True), ci], axis=1)
    summ = (s.groupby(["source", "tau", "w_gt_floor"])
             .agg(n_seeds=("seed", "nunique"), n_matched_mean=("n_matched_both", "mean"),
                  ratio_in_median_mean=("ratio_in_median", "mean"),
                  ratio_out_median_mean=("ratio_out_median", "mean"),
                  out_over_in_gmean=("out_over_in_gmean", lambda x: float(np.exp(np.log(x).mean()))),
                  out_over_in_min=("out_over_in_gmean", "min"),
                  out_over_in_max=("out_over_in_gmean", "max"),
                  n_ci_above_1=("lo", lambda x: int((x > 1).sum())),
                  n_ci_below_1=("hi", lambda x: int((x < 1).sum())))
             .round(4).reset_index())
    return seed_df, summ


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
    ap.add_argument("--band", type=int, default=10)
    ap.add_argument("--link-radius", type=int, default=LINK_RADIUS)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for src in args.sources:
        sp = json.loads((args.splits / f"leave_out_{src}.json").read_text(encoding="utf-8"))
        assert sp["held_out_source"] == src
        for it in sp["test"]:
            gt = _mask(args.data_root / it["gt"])
            for seed in args.seeds:
                run = lambda split: args.runs / f"{split}__{args.arch}__seed{seed}" / "preds"
                preds = {"in": _mask(run("all_sources") / f"{it['image_id']}.png"),
                         "out": _mask(run(f"leave_out_{src}") / f"{it['image_id']}.png")}
                for r in instance_widths(gt, preds, band=args.band,
                                         link_radius=args.link_radius):
                    rows.append({"source": src, "seed": seed, "image_id": it["image_id"],
                                 "parent": it["parent"],
                                 "instance_id": f"{it['image_id']}#{r.pop('lab')}", **r})
        print(f"{src}: done", flush=True)
    inst = pd.DataFrame(rows)
    inst.round(4).to_csv(args.out / "width_instances.csv", index=False, lineterminator="\n")
    seed_df, summ = summarise(inst, n_boot=args.n_boot)
    seed_df.to_csv(args.out / "width_bias_seed.csv", index=False, lineterminator="\n")
    summ.to_csv(args.out / "width_bias_summary.csv", index=False, lineterminator="\n")
    (args.out / "settings.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
