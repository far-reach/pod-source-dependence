"""
Orchestration for the POD-under-source-shift study.

The training step (src/seg_train.py) trains a segmentation model leave-one-source-out and writes a
predicted mask per test image. This module turns those masks into the per-crack
target table, fits POD in two conditions, and reports the shift.

Two conditions per source S:
  in_source : S was part of training (model also trained with S in);
              POD measured on a held-out split WITHIN S. Optimistic.
  held_out  : S was excluded from training (leave-S-out model);
              POD measured on S. Honest, field-like.

Headline: the WITHIN-SOURCE shift (`source_shift`). For each source S both
models are scored on the same test images T_S, so annotation style, resizing
and pixel units are identical across the two conditions and cancel. Sizes are
never pooled across sources and absolute a90 values are never compared between
sources. The headline per source is the empirical missed-length fraction of
both models on the same T_S cracks, their ratio, and a PAIRED parent-photo
bootstrap interval (same parents resampled for both conditions); it is defined
even when a curve never reaches 0.9. Where both curves reach a90 within the
measured sizes we also report a90 in / out with bootstrap intervals, the
disjoint-interval test, the a90 inflation with a paired interval, and the
a90/95 pair; elsewhere `a90_status` names the curve that did not reach it.
`average_shift` combines sources (geometric means); seeds are fitted
separately and summarised over seeds, never pooled into one fit.

Primary size variable: length_px. Secondary: width_px, only on sources with
real width variation (see WIDTH_SOURCES). Units are each source's resized
400 x 400 pixels; nothing here is in mm.

Depends on numpy/pandas/scipy/skimage/PIL. No torch here; the model is upstream.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from score import build_targets
from pod import fit_pod, bootstrap_a
from width import LINK_RADIUS

# sources where width is genuinely annotated (author decision 2026-11-26)
WIDTH_SOURCES = ("Crack500", "DeepCrack", "Masonry", "GAPS384", "Ceramic")
# sources eligible as held-out POD measurement sources (length)
POD_SOURCES = WIDTH_SOURCES + ("Volker", "CFD")


def _load_mask(path) -> np.ndarray:
    from PIL import Image
    return np.array(Image.open(path).convert("L")) > 127


def targets_for_image(gt_path, pred_path, source, image_id=None,
                      pixels_per_mm=None, tau=0.5, mode="recall",
                      min_area=10, link_radius=LINK_RADIUS) -> pd.DataFrame:
    """Per-crack size+hit table for one image, from GT and predicted mask files."""
    image_id = image_id or Path(gt_path).stem
    gt = _load_mask(gt_path)
    pred = _load_mask(pred_path)
    return build_targets(gt, pred, image_id, source,
                         pixels_per_mm=pixels_per_mm, tau=tau, mode=mode,
                         min_area=min_area, link_radius=link_radius)


def collect_targets(manifest: pd.DataFrame, **kw) -> pd.DataFrame:
    """
    manifest columns required: gt_path, pred_path, source, condition, arch, seed.
    Optional: image_id, parent (carried; parent is the bootstrap unit).
    Returns the concatenated per-crack target table with those tags carried.
    """
    need = {"gt_path", "pred_path", "source", "condition", "arch", "seed"}
    missing = need - set(manifest.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    out = []
    for _, r in manifest.iterrows():
        t = targets_for_image(r["gt_path"], r["pred_path"], r["source"],
                              image_id=r.get("image_id"), **kw)
        if len(t):
            if "parent" in manifest.columns:
                t["parent"] = r["parent"]
            t["condition"] = r["condition"]
            t["arch"] = r["arch"]
            t["seed"] = r["seed"]
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


SIZE_FLOOR_PX = 3.0   # below this, mask-derived width is too coarse to trust


def pod_summary(targets: pd.DataFrame, size_col="width_px",
                by=("arch", "condition"), group_col="source",
                fallback_group_col="image_id", n_boot=2000,
                pool_seeds=False, size_floor=SIZE_FLOOR_PX) -> pd.DataFrame:
    """
    Fit POD and bootstrap a90 / a90_95 for each cell of `by`.

    Bootstrap resamples at `group_col` (source) level. A cell that holds a
    single source (a per-source breakdown) cannot be resampled by source, so it
    falls back to `fallback_group_col` (image) and records which was used.

    Seeds: if a cell mixes several seeds, the same GT crack appears once per
    seed and a single fit would treat those copies as independent. That is
    refused unless pool_seeds=True; the normal route is to put "seed" in `by`
    and combine with `aggregate_seeds`.

    Flags per cell:
      converged        : fit_pod succeeded with a positive slope. Cells that
                         did not converge keep NaN metrics and must be
                         excluded and reported, never silently dropped.
      a90_extrapolated : a90 lies above the largest observed size.
      a90_below_floor  : a90 lies below `size_floor` px.
    """
    rows = []
    for key, g in targets.groupby(list(by)):
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        if "seed" in g.columns and "seed" not in by and g["seed"].nunique() > 1 \
                and not pool_seeds:
            raise ValueError(
                f"cell {rec} mixes {g['seed'].nunique()} seeds; add 'seed' to "
                "`by` or pass pool_seeds=True")
        gcol = group_col
        if g[group_col].nunique() < 2 and fallback_group_col in g.columns:
            gcol = fallback_group_col
        f = fit_pod(g[size_col], g["hit"])
        ok = bool(f.converged and np.isfinite(f.b1) and f.b1 > 0)
        if ok:
            _, a90_lo, a90_hi, _ = bootstrap_a(
                g[size_col].values, g["hit"].values,
                group=g[gcol].values, metric="a90", n_boot=n_boot)
            _, a9095_lo, a9095_hi, _ = bootstrap_a(
                g[size_col].values, g["hit"].values,
                group=g[gcol].values, metric="a90_95", n_boot=n_boot)
            a90, a9095 = f.a90, f.a90_95()
        else:
            a90 = a9095 = a90_lo = a90_hi = a9095_lo = a9095_hi = np.nan
        smax = float(np.nanmax(g[size_col].values)) if len(g) else np.nan
        rec.update({
            "n_targets": f.n, "n_hits": f.n_hits,
            "n_groups": int(g[gcol].nunique()), "boot_group": gcol,
            "converged": ok,
            "a50": round(f.a50, 3) if ok else np.nan,
            "a90": round(a90, 3) if ok else np.nan,
            "a90_ci": (round(a90_lo, 3), round(a90_hi, 3)),
            "a90_95": round(a9095, 3) if ok else np.nan,
            "a90_95_ci": (round(a9095_lo, 3), round(a9095_hi, 3)),
            "slope_b1": round(f.b1, 3) if np.isfinite(f.b1) else np.nan,
            "size_max": round(smax, 3),
            "a90_extrapolated": bool(ok and a90 > smax),
            "a90_below_floor": bool(ok and a90 < size_floor),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def aggregate_seeds(summary: pd.DataFrame, by=("arch", "condition"),
                    metrics=("a50", "a90", "a90_95")) -> pd.DataFrame:
    """
    Mean, SD and range of per-seed POD metrics, over converged seeds only.
    `n_seeds_excluded` counts seeds whose fit did not converge.
    """
    rows = []
    for key, g in summary.groupby(list(by)):
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        ok = g[g["converged"]]
        rec["n_seeds"] = int(len(ok))
        rec["n_seeds_excluded"] = int(len(g) - len(ok))
        for m in metrics:
            v = ok[m].astype(float)
            rec[f"{m}_mean"] = round(v.mean(), 3) if len(v) else np.nan
            rec[f"{m}_sd"] = round(v.std(ddof=1), 3) if len(v) > 1 else np.nan
            rec[f"{m}_min"] = round(v.min(), 3) if len(v) else np.nan
            rec[f"{m}_max"] = round(v.max(), 3) if len(v) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def _ratio(num, den):
    if not (np.isfinite(num) and np.isfinite(den)) or den == 0:
        return np.nan
    return round(float(num) / float(den), 2)


def shift_table(summary: pd.DataFrame, keys=("arch",)) -> pd.DataFrame:
    """
    From a summary with one in_source and one held_out row per `keys` cell
    (e.g. ("arch",) or ("arch", "seed")), compute:
      a90_inflation    : a90(held_out) / a90(in_source)   [pre-specified]
      a90_95_inflation : a90/95(held_out) / a90/95(in_source)
      disjoint_a90     : in-source a90 CI lies entirely below held-out CI
                         [pre-specified test]
    A cell where either condition did not converge is kept with NaN values and
    status "excluded: not converged", so exclusions stay visible.
    """
    keys = list(keys)
    rows = []
    for key, g in summary.groupby(keys):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        gi = g[g["condition"] == "in_source"]
        go = g[g["condition"] == "held_out"]
        if len(gi) != 1 or len(go) != 1:
            raise ValueError(f"cell {rec}: need exactly one in_source and one "
                             f"held_out row, got {len(gi)} and {len(go)}")
        gi, go = gi.iloc[0], go.iloc[0]
        both = bool(gi["converged"] and go["converged"])
        lo_out, hi_in = go["a90_ci"][0], gi["a90_ci"][1]
        disjoint = bool(both and np.isfinite(hi_in) and np.isfinite(lo_out)
                        and hi_in < lo_out)
        rec.update({
            "status": "ok" if both else "excluded: not converged",
            "a90_in": gi["a90"], "a90_in_ci": gi["a90_ci"],
            "a90_out": go["a90"], "a90_out_ci": go["a90_ci"],
            "a90_inflation": _ratio(go["a90"], gi["a90"]) if both else np.nan,
            "a90_95_in": gi["a90_95"], "a90_95_out": go["a90_95"],
            "a90_95_inflation": (_ratio(go["a90_95"], gi["a90_95"])
                                 if both else np.nan),
            "disjoint_a90": disjoint,
            "any_extrapolated": bool(gi["a90_extrapolated"]
                                     or go["a90_extrapolated"]),
            "any_below_floor": bool(gi["a90_below_floor"]
                                    or go["a90_below_floor"]),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# reliability consequence: turn the a90 shift into missed crack length
# --------------------------------------------------------------------------

def missed_length_fraction(pod_fit, size_dist_samples, weight=None) -> float:
    """
    Expected fraction of total crack length that goes undetected, given a POD
    curve and the crack stock. Each crack is missed with probability
    1 - POD(size) and weighted by its length.

      size_dist_samples : the POD size variable of each crack (e.g. width_px)
      weight            : each crack's length (length_px). Required when the
                          POD variable is not length itself; if None, the size
                          is used as its own weight (only correct when the POD
                          is fitted on length).

    Returns sum(weight * (1 - POD(size))) / sum(weight). Higher means more crack
    length slips through. Compare in_source vs held_out fits on the SAME stock
    to get the consequence of trusting a same-source POD.
    """
    s = np.asarray(size_dist_samples, dtype=float)
    w = s.copy() if weight is None else np.asarray(weight, dtype=float)
    if w.shape != s.shape:
        raise ValueError("weight must align with size_dist_samples")
    keep = np.isfinite(s) & (s > 0) & np.isfinite(w) & (w > 0)
    s, w = s[keep], w[keep]
    if s.size == 0 or not np.isfinite(pod_fit.b1):
        return float("nan")
    miss = 1.0 - pod_fit.pod(s)
    return float(np.sum(w * miss) / np.sum(w))


# --------------------------------------------------------------------------
# headline: within-source shift on a shared test set
# --------------------------------------------------------------------------

def _a90_or_nan(size, hit):
    f = fit_pod(size, hit)
    return f.a90 if (f.converged and np.isfinite(f.b1) and f.b1 > 0) else np.nan


def source_shift(targets: pd.DataFrame, size_col="length_px",
                 weight_col="length_px", keys=("arch", "seed"),
                 sources=None, group_col="parent", n_boot=2000,
                 seed=20261126, size_floor=SIZE_FLOOR_PX) -> pd.DataFrame:
    """
    One row per (keys, source). Both conditions must hold the SAME crack
    instances of S (same T_S images, same GT, same linking); this is checked.

    Headline (always defined, model free): the empirical missed-length
    fraction sum(length * (1 - hit)) / sum(length) of each condition on the
    same cracks, their ratio, and a paired parent-photo bootstrap interval
    for the ratio.

    a90 comparison (only where it exists): a curve's a90 counts as reached
    when its fit converged with a positive slope and a90 lies within the
    largest measured crack. The a90 inflation and its paired interval are
    reported only when both curves reach a90; otherwise `a90_status` says
    which did not, and the a90 columns of the unreached curve are NaN.
    `hit_in_above_a90_in` / `hit_out_above_a90_in` are the empirical hit
    rates of both models on cracks at least as large as the in-source a90.
    """
    rows = []
    t = targets if sources is None else targets[targets["source"].isin(sources)]
    for key, g in t.groupby(list(keys) + ["source"]):
        rec = dict(zip(list(keys) + ["source"], key))
        gi = g[g["condition"] == "in_source"].sort_values("instance_id")
        go = g[g["condition"] == "held_out"].sort_values("instance_id")
        if len(gi) == 0 or len(go) == 0:
            continue
        if list(gi["instance_id"]) != list(go["instance_id"]):
            raise ValueError(f"{rec}: conditions do not share the same cracks")
        size = gi[size_col].to_numpy(float)
        wts = gi[weight_col].to_numpy(float)
        grp = gi[group_col].to_numpy()
        hi_, ho_ = gi["hit"].to_numpy(float), go["hit"].to_numpy(float)
        smax = float(np.nanmax(size))
        groups, ginv = np.unique(grp, return_inverse=True)

        # ---- headline: empirical missed length, paired parent bootstrap ----
        w_tot = np.bincount(ginv, weights=wts, minlength=groups.size)
        w_mi = np.bincount(ginv, weights=wts * (1 - hi_), minlength=groups.size)
        w_mo = np.bincount(ginv, weights=wts * (1 - ho_), minlength=groups.size)
        ml_i, ml_o = w_mi.sum() / w_tot.sum(), w_mo.sum() / w_tot.sum()
        rng = np.random.default_rng(seed)
        cnt = np.stack([np.bincount(rng.integers(0, groups.size, groups.size),
                                    minlength=groups.size)
                        for _ in range(n_boot)])
        bi, bo = cnt @ w_mi, cnt @ w_mo
        valid = bi > 0
        mr = bo[valid] / bi[valid]
        mr_lo, mr_hi = (np.percentile(mr, [2.5, 97.5]) if mr.size
                        else (np.nan, np.nan))
        md = (bo - bi) / (cnt @ w_tot)
        md_lo, md_hi = np.percentile(md, [2.5, 97.5])

        fi, fo = fit_pod(size, hi_), fit_pod(size, ho_)
        ok_i = bool(fi.converged and np.isfinite(fi.b1) and fi.b1 > 0)
        ok_o = bool(fo.converged and np.isfinite(fo.b1) and fo.b1 > 0)
        reach_i = ok_i and np.isfinite(fi.a90) and fi.a90 <= smax
        reach_o = ok_o and np.isfinite(fo.a90) and fo.a90 <= smax
        if reach_i and reach_o:
            a90_status = "both reached"
        elif not ok_i or not ok_o:
            a90_status = ("not converged: "
                          + ",".join(n for n, ok in (("in", ok_i), ("out", ok_o))
                                     if not ok))
        elif reach_i:
            a90_status = "held-out a90 > largest crack"
        elif reach_o:
            a90_status = "in-source a90 > largest crack"
        else:
            a90_status = "neither a90 reached"
        big = size >= fi.a90 if reach_i else np.zeros(size.size, bool)

        rec.update({
            "n_targets": int(size.size),
            "n_images": int(gi["image_id"].nunique()),
            "n_groups": int(groups.size),
            "status": "ok",
            "hit_rate_in": round(float(hi_.mean()), 3),
            "hit_rate_out": round(float(ho_.mean()), 3),
            "missed_len_in": round(float(ml_i), 4),
            "missed_len_out": round(float(ml_o), 4),
            "missed_len_ratio": _ratio(ml_o, ml_i),
            "missed_len_ratio_ci": (round(float(mr_lo), 2), round(float(mr_hi), 2)),
            "missed_len_diff": round(float(ml_o - ml_i), 4),
            "missed_len_diff_ci": (round(float(md_lo), 4), round(float(md_hi), 4)),
            "size_max": round(smax, 3),
            "converged_in": ok_i, "converged_out": ok_o,
            "a90_status": a90_status,
            "a50_in": round(fi.a50, 3) if ok_i and fi.a50 <= smax else np.nan,
            "a50_out": round(fo.a50, 3) if ok_o and fo.a50 <= smax else np.nan,
            "a90_in": round(fi.a90, 3) if reach_i else np.nan,
            "a90_out": round(fo.a90, 3) if reach_o else np.nan,
            "n_above_a90_in": int(big.sum()),
            "hit_in_above_a90_in": (round(float(hi_[big].mean()), 3)
                                    if big.any() else np.nan),
            "hit_out_above_a90_in": (round(float(ho_[big].mean()), 3)
                                     if big.any() else np.nan),
            "missed_len_fit_in": (round(missed_length_fraction(fi, size, weight=wts), 4)
                                  if ok_i else np.nan),
            "missed_len_fit_out": (round(missed_length_fraction(fo, size, weight=wts), 4)
                                   if ok_o else np.nan),
        })
        if reach_i:
            _, li, ui, _ = bootstrap_a(size, hi_, group=grp, metric="a90",
                                       n_boot=n_boot, seed=seed)
            rec["a90_in_ci"] = (round(li, 3), round(ui, 3))
            rec["a90_95_in"] = round(fi.a90_95(), 3)
            rec["a90_below_floor"] = bool(fi.a90 < size_floor)
        if reach_i and reach_o:
            _, lo, uo, _ = bootstrap_a(size, ho_, group=grp, metric="a90",
                                       n_boot=n_boot, seed=seed)
            # paired bootstrap of the inflation: same parents for both conditions
            rng = np.random.default_rng(seed)
            members = {k: np.where(grp == k)[0] for k in groups}
            ratios = []
            for _ in range(n_boot):
                take = np.concatenate([members[k] for k in
                                       rng.choice(groups, groups.size, replace=True)])
                a_i = _a90_or_nan(size[take], hi_[take])
                a_o = _a90_or_nan(size[take], ho_[take])
                if np.isfinite(a_i) and np.isfinite(a_o) and a_i > 0:
                    ratios.append(a_o / a_i)
            ratios = np.array(ratios)
            r_lo, r_hi = (np.percentile(ratios, [2.5, 97.5]) if ratios.size
                          else (np.nan, np.nan))
            rec.update({
                "a90_out_ci": (round(lo, 3), round(uo, 3)),
                "a90_inflation": round(fo.a90 / fi.a90, 3),
                "a90_inflation_ci": (round(float(r_lo), 3), round(float(r_hi), 3)),
                "n_boot_valid": int(ratios.size),
                "a90_95_out": round(fo.a90_95(), 3),
                "a90_95_inflation": _ratio(fo.a90_95(), fi.a90_95()),
                "disjoint_a90": bool(np.isfinite(rec["a90_in_ci"][1])
                                     and np.isfinite(lo) and rec["a90_in_ci"][1] < lo),
                "a90_below_floor": bool(fi.a90 < size_floor or fo.a90 < size_floor),
            })
        rows.append(rec)
    return pd.DataFrame(rows)


def average_shift(per_source: pd.DataFrame, keys=("arch", "seed")) -> pd.DataFrame:
    """
    Combine sources. Headline: geometric mean of the empirical missed-length
    ratio over all sources (sources whose in-source missed length is zero are
    counted in n_ratio_undefined), mean missed-length fractions, and the count
    of sources whose paired ratio interval lies above 1. The a90 inflation is
    combined only over sources where both curves reach a90; every other
    source is counted and named by its a90_status, not hidden.
    """
    rows = []
    for key, g in per_source.groupby(list(keys)):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        mr = g["missed_len_ratio"].astype(float)
        mr_ok = mr[np.isfinite(mr) & (mr > 0)]
        both = g[g["a90_status"] == "both reached"]
        infl = (both["a90_inflation"].astype(float) if len(both)
                else pd.Series([], dtype=float))
        not_both = g[g["a90_status"] != "both reached"]
        rec.update({
            "n_sources": int(len(g)),
            "missed_len_in_mean": round(float(g["missed_len_in"].mean()), 4),
            "missed_len_out_mean": round(float(g["missed_len_out"].mean()), 4),
            "missed_len_diff_mean": round(float(g["missed_len_diff"].mean()), 4),
            "n_missed_diff_ci_above_0": int(sum(c[0] > 0 for c in
                                                g["missed_len_diff_ci"])),
            "missed_len_ratio_geomean": (round(float(np.exp(np.log(mr_ok).mean())), 3)
                                         if len(mr_ok) else np.nan),
            "n_ratio_undefined": int(len(mr) - len(mr_ok)),
            "n_missed_ratio_ci_above_1": int(sum(c[0] > 1 for c in
                                                 g["missed_len_ratio_ci"])),
            "n_a90_both_reached": int(len(both)),
            "a90_not_compared": ";".join(f"{s}={st}" for s, st in
                                         zip(not_both["source"], not_both["a90_status"])),
            "a90_inflation_geomean": (round(float(np.exp(np.log(infl).mean())), 3)
                                      if len(infl) else np.nan),
            "n_inflation_gt1": int((infl > 1).sum()),
            "n_disjoint_a90": int(both["disjoint_a90"].sum()) if len(both) else 0,
            "n_paired_ci_above_1": (int(sum(c[0] > 1 for c in both["a90_inflation_ci"]))
                                    if len(both) else 0),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# hit threshold: both values fixed in the protocol before any model was trained
# --------------------------------------------------------------------------

TAUS = (0.5, 0.25)


def apply_tau(targets: pd.DataFrame, tau: float) -> pd.DataFrame:
    """
    Re-derive `hit` for another threshold from the exact pixel counts
    (covered_px >= tau * area_px), so one scoring pass serves every tau and
    the rounded `recall` column never decides a hit.
    """
    t = targets.copy()
    t["hit"] = (t["covered_px"].to_numpy(float)
                >= tau * t["area_px"].to_numpy(float)).astype(int)
    return t


# --------------------------------------------------------------------------
# threshold-free view: per-crack coverage (covered GT pixels / GT pixels)
# --------------------------------------------------------------------------

TAU_GRID = tuple(round(x, 2) for x in np.arange(0.05, 1.0, 0.05))


def _paired(targets, keys, sources):
    t = targets if sources is None else targets[targets["source"].isin(sources)]
    for key, g in t.groupby(list(keys) + ["source"]):
        rec = dict(zip(list(keys) + ["source"], key))
        gi = g[g["condition"] == "in_source"].sort_values("instance_id")
        go = g[g["condition"] == "held_out"].sort_values("instance_id")
        if len(gi) == 0 or len(go) == 0:
            continue
        if list(gi["instance_id"]) != list(go["instance_id"]):
            raise ValueError(f"{rec}: conditions do not share the same cracks")
        ci = gi["covered_px"].to_numpy(float) / gi["area_px"].to_numpy(float)
        co = go["covered_px"].to_numpy(float) / go["area_px"].to_numpy(float)
        yield rec, gi, ci, co


def _boot_counts(n_groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_groups, n_groups),
                                 minlength=n_groups) for _ in range(n_boot)])


def _pct(x):
    x = x[np.isfinite(x)]
    if not x.size:
        return (np.nan, np.nan)
    lo, hi = np.percentile(x, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def coverage_shift(targets: pd.DataFrame, size_col="length_px",
                   weight_col="length_px", keys=("arch", "seed"), sources=None,
                   group_col="parent", n_bins=4, tau_grid=TAU_GRID,
                   n_boot=2000, seed=20261126):
    """
    Threshold-free comparison of the two models on the same cracks of S.
    Coverage of a crack = covered GT pixels / GT pixels (no tau involved).

    Returns three tables, one row per (keys, source[, bin | tau]):
      summary : length-weighted mean coverage in / out and their difference
                (paired parent bootstrap CI), median coverage, share of cracks
                with zero coverage, share of length covered 0.25 to 0.5.
      by_size : mean per-crack coverage in / out per size bin. Bins are
                quantiles of `size_col` WITHIN the source (never pooled across
                sources), so each bin holds about the same number of cracks;
                paired parent bootstrap CIs on both means and the difference.
      curve   : missed length fraction of both models as a function of the
                threshold, sum(L * [coverage < tau]) / sum(L), over tau_grid.
                Any tau's missed length can be read off this curve.
    """
    summ, bins, curve = [], [], []
    for rec, gi, ci, co in _paired(targets, keys, sources):
        L = gi[weight_col].to_numpy(float)
        size = gi[size_col].to_numpy(float)
        groups, ginv = np.unique(gi[group_col].to_numpy(), return_inverse=True)
        cnt = _boot_counts(groups.size, n_boot, seed)

        def gsum(v):
            return np.bincount(ginv, weights=v, minlength=groups.size)

        w, wi, wo = gsum(L), gsum(L * ci), gsum(L * co)
        bw = cnt @ w
        mi, mo = wi.sum() / w.sum(), wo.sum() / w.sum()
        band = lambda c: float(L[(c >= 0.25) & (c < 0.5)].sum() / L.sum())
        summ.append({**rec,
            "n_targets": int(ci.size), "n_groups": int(groups.size),
            "cov_in": round(float(mi), 4), "cov_out": round(float(mo), 4),
            "cov_diff": round(float(mo - mi), 4),
            "cov_diff_ci": _pct((cnt @ wo - cnt @ wi) / bw),
            "cov_median_in": round(float(np.median(ci)), 4),
            "cov_median_out": round(float(np.median(co)), 4),
            "zero_share_in": round(float((ci == 0).mean()), 4),
            "zero_share_out": round(float((co == 0).mean()), 4),
            "len_cov_25_50_in": round(band(ci), 4),
            "len_cov_25_50_out": round(band(co), 4),
        })

        edges = np.unique(np.quantile(size, np.linspace(0, 1, n_bins + 1)))
        b = np.clip(np.searchsorted(edges, size, side="right") - 1,
                    0, edges.size - 2)
        for k in range(edges.size - 1):
            m = b == k
            n_g, s_i, s_o = gsum(m.astype(float)), gsum(ci * m), gsum(co * m)
            bn = cnt @ n_g
            with np.errstate(invalid="ignore", divide="ignore"):
                bi_, bo_ = (cnt @ s_i) / bn, (cnt @ s_o) / bn
            bins.append({**rec, "bin": k, "n": int(m.sum()),
                "size_lo": round(float(size[m].min()), 2),
                "size_hi": round(float(size[m].max()), 2),
                "size_median": round(float(np.median(size[m])), 2),
                "cov_in": round(float(ci[m].mean()), 4),
                "cov_in_ci": _pct(bi_),
                "cov_out": round(float(co[m].mean()), 4),
                "cov_out_ci": _pct(bo_),
                "cov_diff": round(float(co[m].mean() - ci[m].mean()), 4),
                "cov_diff_ci": _pct(bo_ - bi_),
            })

        for tau in tau_grid:
            curve.append({**rec, "tau": tau,
                "missed_len_in": round(float(L[ci < tau].sum() / L.sum()), 4),
                "missed_len_out": round(float(L[co < tau].sum() / L.sum()), 4)})
    return pd.DataFrame(summ), pd.DataFrame(bins), pd.DataFrame(curve)


def tau_compare(shifts: dict, keys=("arch", "seed", "source")) -> pd.DataFrame:
    """
    Side-by-side headline at every tau: {tau: source_shift table} -> one row
    per (keys) with ratio, ratio CI, absolute difference and its CI per tau.
    Where ratio and difference disagree, the difference is the stable number
    (the ratio has the in-source missed length as its denominator).
    """
    cols = ["hit_rate_in", "hit_rate_out", "missed_len_in", "missed_len_out",
            "missed_len_ratio", "missed_len_ratio_ci", "missed_len_diff",
            "missed_len_diff_ci"]
    out = None
    for tau, sh in shifts.items():
        part = sh[list(keys) + cols].rename(
            columns={c: f"{c}@{tau:g}" for c in cols})
        out = part if out is None else out.merge(part, on=list(keys), how="outer")
    return out


# --------------------------------------------------------------------------
# across seeds: each seed is its own fit; this only summarises them
# --------------------------------------------------------------------------

def _gmean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x > 0)]
    return round(float(np.exp(np.log(x).mean())), 3) if x.size else np.nan


def _t(v):
    """CI cell as a tuple, whether in memory or read back from CSV."""
    if isinstance(v, str):
        import ast
        return tuple(ast.literal_eval(v))
    return tuple(v)


def _ms(x, nd=4):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return np.nan, np.nan
    sd = float(x.std(ddof=1)) if x.size > 1 else np.nan
    return round(float(x.mean()), nd), (round(sd, nd) if np.isfinite(sd) else np.nan)


def seed_summary(shift: pd.DataFrame, coverage: pd.DataFrame | None = None,
                 keys=("arch", "source")) -> pd.DataFrame:
    """
    One row per (keys) over seeds, for one tau. Never refits anything: every
    number is a summary of per-seed results.

      missed_len_in/out      mean (sd) over seeds
      missed_len_diff        mean (sd); n seeds whose paired CI lies above 0
      missed_len_ratio       geometric mean, min, max over seeds; n seeds
                             whose paired CI lies above 1
      a90                    n seeds where both curves reach a90 inside the
                             observed sizes; inflation geometric mean over
                             those seeds only (NaN when none)
      cov_diff (if given)    threshold-free coverage difference, mean (sd);
                             n seeds whose paired CI lies below 0
    """
    rows = []
    for key, g in shift.groupby(list(keys)):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        r = g["missed_len_ratio"].astype(float)
        both = g[g["a90_status"] == "both reached"]
        mi, si = _ms(g["missed_len_in"])
        mo, so = _ms(g["missed_len_out"])
        md, sd = _ms(g["missed_len_diff"])
        rec.update({
            "n_seeds": int(g["seed"].nunique()),
            "missed_len_in_mean": mi, "missed_len_in_sd": si,
            "missed_len_out_mean": mo, "missed_len_out_sd": so,
            "missed_len_diff_mean": md, "missed_len_diff_sd": sd,
            "n_diff_ci_above_0": int(sum(_t(c)[0] > 0 for c in g["missed_len_diff_ci"])),
            "missed_len_ratio_gmean": _gmean(r),
            "missed_len_ratio_min": round(float(r.min()), 2),
            "missed_len_ratio_max": round(float(r.max()), 2),
            "n_ratio_ci_above_1": int(sum(_t(c)[0] > 1 for c in g["missed_len_ratio_ci"])),
            "n_a90_both_reached": int(len(both)),
            "a90_inflation_gmean": (_gmean(both["a90_inflation"]) if len(both)
                                    else np.nan),
        })
        if coverage is not None and len(coverage):
            c = coverage
            for k, v in rec.items():
                if k in keys:
                    c = c[c[k] == v]
            cm, cs = _ms(c["cov_diff"])
            ci_in, _ = _ms(c["cov_in"])
            ci_out, _ = _ms(c["cov_out"])
            rec.update({"cov_in_mean": ci_in, "cov_out_mean": ci_out,
                        "cov_diff_mean": cm, "cov_diff_sd": cs,
                        "n_cov_ci_below_0": int(sum(_t(x)[1] < 0 for x in c["cov_diff_ci"]))})
        rows.append(rec)
    return pd.DataFrame(rows)


def check_complete(manifest: pd.DataFrame, sources=None) -> list:
    """
    Problems that make a run set unfit for the final table: per (arch, seed)
    the all_sources run plus one leave_out run per POD source must exist.
    Returns a list of human-readable problems (empty = complete).
    """
    sources = POD_SOURCES if sources is None else sources
    need = {"all_sources"} | {f"leave_out_{s}" for s in sources}
    probs = []
    for (arch, seed), g in manifest.groupby(["arch", "seed"]):
        have = {r.split("__")[0] for r in g["run"].unique()}
        miss = sorted(need - have)
        if miss:
            probs.append(f"{arch} seed {seed}: missing {', '.join(miss)}")
    return probs
