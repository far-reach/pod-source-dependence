"""
Guards for the engine fixes made before real data:
  - width estimator error on bars of known width at arbitrary angles stays
    within its documented band (+0.1 to +0.7 px mean)
  - length estimator is close to the true length at arbitrary angles
  - missed-length fraction weights by length, not by the POD size variable
  - pod_summary refuses to pool seeds into one fit
  - non-converged cells stay visible as excluded, never become a ratio
  - per-source cells fall back to image-level resampling
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from skimage.draw import polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from width import crack_table                                   # noqa: E402
from pod import fit_pod, _sigmoid                               # noqa: E402
from experiment import (pod_summary, shift_table, aggregate_seeds,  # noqa: E402
                        missed_length_fraction)


def bar(w, ang, length=160, size=240):
    """Filled rectangle of width w, length `length`, rotated by `ang` degrees."""
    t = np.deg2rad(ang)
    u = np.array([np.cos(t), np.sin(t)])
    n = np.array([-u[1], u[0]])
    c = np.array([size / 2, size / 2])
    pts = [c - u * length / 2 - n * w / 2, c + u * length / 2 - n * w / 2,
           c + u * length / 2 + n * w / 2, c - u * length / 2 + n * w / 2]
    m = np.zeros((size, size), bool)
    rr, cc = polygon([p[1] for p in pts], [p[0] for p in pts], (size, size))
    m[rr, cc] = True
    return m


ANGLES = list(range(0, 90, 5))


def test_width_error_band_on_rotated_bars():
    err = []
    for w in [2, 3, 4, 5, 6, 8, 12, 16]:
        for a in ANGLES:
            t = crack_table(bar(w, a), "b", "syn")
            assert len(t) == 1
            err.append(t["width_px"].iloc[0] - w)
    err = np.array(err)
    assert 0.0 < err.mean() < 0.5, err.mean()
    assert np.abs(err).mean() < 0.5, np.abs(err).mean()
    assert np.abs(err).max() <= 2.0, np.abs(err).max()


def test_one_pixel_crack_reads_two_pixels():
    # documented limitation: below the 3 px floor the estimate is unreliable
    m = np.zeros((50, 200), bool)
    m[25, 20:180] = True
    t = crack_table(m, "b", "syn")
    assert t["width_px"].iloc[0] == pytest.approx(2.0)


def test_border_touching_crack_is_measured_like_interior():
    inner = np.zeros((50, 200), bool)
    inner[20:23, :] = True
    edge = np.zeros((50, 200), bool)
    edge[0:3, :] = True                    # same crack along the top border
    w_in = crack_table(inner, "b", "syn")["width_px"].iloc[0]
    w_edge = crack_table(edge, "b", "syn")["width_px"].iloc[0]
    assert w_edge == pytest.approx(w_in)


def test_length_close_at_all_angles():
    rel = []
    for w in [1, 3, 6]:
        for a in ANGLES:
            t = crack_table(bar(w, a), "b", "syn")
            rel.append(t["length_px"].iloc[0] / 160.0 - 1.0)
    rel = np.array(rel)
    # chain length plus skeleton spurs reads up to ~13% long; the old pixel
    # count read up to ~30% short at 45 degrees
    assert rel.min() > -0.10 and rel.max() < 0.15, (rel.min(), rel.max())


def test_missed_length_weights_by_length():
    rng = np.random.default_rng(0)
    b1, b0 = 2.0, -2.0 * np.log(4.0)
    size = np.exp(rng.uniform(np.log(1), np.log(20), 4000))
    hit = (rng.random(size.size) < _sigmoid(b0 + b1 * np.log(size))).astype(int)
    f = fit_pod(size, hit)
    width = np.array([2.0, 20.0])
    length = np.array([100.0, 1.0])        # thin crack is the long one
    got = missed_length_fraction(f, width, weight=length)
    expect = (100 * (1 - f.pod(2.0)) + 1 * (1 - f.pod(20.0))) / 101
    assert got == pytest.approx(expect)
    # weighting by width instead would give a very different, wrong answer
    assert abs(missed_length_fraction(f, width) - got) > 0.2


def _targets(rng, a50, source, seed, condition, n=600, arch="unet"):
    b1 = 2.5
    size = np.exp(rng.uniform(np.log(1.5), np.log(30), n))
    hit = (rng.random(n) < _sigmoid(b1 * (np.log(size) - np.log(a50)))).astype(int)
    return pd.DataFrame({
        "width_px": size, "hit": hit, "source": source,
        "image_id": [f"{source}_{i // 3}" for i in range(n)],
        "seed": seed, "condition": condition, "arch": arch,
    })


def _table(rng, seeds=(0,), srcs=("A", "B", "C", "D")):
    parts = []
    for seed in seeds:
        for s in srcs:
            parts.append(_targets(rng, 3.0, s, seed, "in_source"))
            parts.append(_targets(rng, 8.0, s, seed, "held_out"))
    return pd.concat(parts, ignore_index=True)


def test_pod_summary_refuses_pooled_seeds():
    t = _table(np.random.default_rng(1), seeds=(0, 1))
    with pytest.raises(ValueError, match="seeds"):
        pod_summary(t, n_boot=20)
    s = pod_summary(t, by=("arch", "condition", "seed"), n_boot=50)
    assert len(s) == 4 and s["converged"].all()
    agg = aggregate_seeds(s)
    assert set(agg["n_seeds"]) == {2}
    st = shift_table(s, keys=("arch", "seed"))
    assert (st["a90_inflation"] > 1.5).all()
    assert st["a90_95_inflation"].notna().all()


def test_non_converged_cell_is_excluded_not_dropped():
    t = _table(np.random.default_rng(2))
    t.loc[t["condition"] == "held_out", "hit"] = 0      # all misses
    s = pod_summary(t, n_boot=20)
    ho = s[s["condition"] == "held_out"].iloc[0]
    assert not ho["converged"] and np.isnan(ho["a90"])
    st = shift_table(s)
    assert len(st) == 1
    assert st["status"].iloc[0].startswith("excluded")
    assert np.isnan(st["a90_inflation"].iloc[0])
    assert not st["disjoint_a90"].iloc[0]


def test_per_source_cell_falls_back_to_image_groups():
    t = _table(np.random.default_rng(3))
    s = pod_summary(t, by=("arch", "condition", "source"), n_boot=50)
    assert (s["boot_group"] == "image_id").all()
    assert s["a90_ci"].map(lambda c: np.isfinite(c[0]) and c[1] > c[0]).all()


def test_empty_mask_gives_empty_table_with_columns():
    from score import build_targets
    empty = np.zeros((64, 64), bool)
    t = build_targets(empty, empty, "e", "syn")
    assert len(t) == 0
    assert {"width_px", "length_px", "hit"} <= set(t.columns)
    full = crack_table(bar(5, 30), "b", "syn")
    both = pd.concat([crack_table(empty, "e", "syn"), full])
    assert both["width_px"].dtype == np.float64


# --------------------------------------------------------------------------
# fragment linking and the within-source shift
# --------------------------------------------------------------------------

def dashed(width=3, dash=12, gap=4, length=240, size=300):
    m = np.zeros((size, size), bool)
    y0 = size // 2
    x = 30
    while x < 30 + length:
        m[y0:y0 + width, x:min(x + dash, 30 + length)] = True
        x += dash + gap
    return m


def test_linking_joins_a_dashed_crack():
    m = dashed()
    unlinked = crack_table(m, "d", "syn", link_radius=0)
    linked = crack_table(m, "d", "syn", link_radius=3)
    assert len(unlinked) > 10
    assert len(linked) == 1
    assert linked["length_px"].iloc[0] == pytest.approx(240, rel=0.05)
    # width from original pixels only: linking adds no pixels
    assert linked["area_px"].iloc[0] == m.sum()
    assert linked["width_px"].iloc[0] == pytest.approx(
        np.median(unlinked["width_px"]), abs=0.01)


def test_linking_keeps_separate_cracks_apart():
    m = np.zeros((200, 200), bool)
    m[50:53, 20:180] = True
    m[70:73, 20:180] = True          # parallel crack 17 px away
    assert len(crack_table(m, "p", "syn", link_radius=3)) == 2


def test_score_uses_same_linked_instances():
    from score import score_image
    m = dashed()
    pred = m.copy()
    pred[:, :150] = False            # predict only the right half
    h = score_image(m, pred, "d", tau=0.5, link_radius=3)
    assert len(h) == 1 and 0.3 < h["recall"].iloc[0] < 0.7


def _shift_targets(rng, n_par=60, per=3, a50_in=20.0, a50_out=40.0):
    rows = []
    for p in range(n_par):
        for k in range(per):
            L = float(np.exp(rng.uniform(np.log(5), np.log(300))))
            iid = f"img{p}_{k}#1"
            for cond, a50 in (("in_source", a50_in), ("held_out", a50_out)):
                hit = int(rng.random() < _sigmoid(3.0 * (np.log(L) - np.log(a50))))
                rows.append({"instance_id": iid, "image_id": f"img{p}_{k}",
                             "parent": f"S:{p}", "source": "S", "length_px": L,
                             "width_px": 4.0, "hit": hit, "condition": cond,
                             "arch": "unet", "seed": 1})
    return pd.DataFrame(rows)


def test_source_shift_recovers_inflation_with_paired_ci():
    from experiment import source_shift, average_shift
    t = _shift_targets(np.random.default_rng(7))
    sh = source_shift(t, n_boot=300)
    r = sh.iloc[0]
    assert r["status"] == "ok"
    assert 1.4 < r["a90_inflation"] < 3.0          # truth 2.0
    assert r["a90_inflation_ci"][0] > 1.0
    assert r["missed_len_out"] > r["missed_len_in"]
    av = average_shift(sh)
    assert av["n_sources"].iloc[0] == 1
    assert av["a90_inflation_geomean"].iloc[0] == pytest.approx(r["a90_inflation"])


def test_source_shift_refuses_different_cracks():
    from experiment import source_shift
    t = _shift_targets(np.random.default_rng(8))
    t = t[~((t["condition"] == "held_out") & (t["image_id"] == "img0_0"))]
    with pytest.raises(ValueError, match="same cracks"):
        source_shift(t, n_boot=10)


def test_all_scripts_import():
    import importlib
    for mod in ("seg_train", "run_pod", "splits", "sources", "experiment",
                "compare_iou"):
        importlib.import_module(mod)


def test_source_shift_flat_held_out_curve():
    # held-out model detects ~25% of cracks whatever their length, as seen on
    # the Crack500 checkpoint: a90_out does not exist, missed length still does
    from experiment import source_shift, average_shift
    rng = np.random.default_rng(11)
    t = _shift_targets(rng, n_par=80)
    ho = t["condition"] == "held_out"
    t.loc[ho, "hit"] = (rng.random(int(ho.sum())) < 0.25).astype(int)
    sh = source_shift(t, n_boot=300)
    r = sh.iloc[0]
    assert r["status"] == "ok"
    assert r["a90_status"] != "both reached"
    assert np.isnan(r["a90_out"]) and np.isfinite(r["a90_in"])
    assert "a90_inflation" not in sh.columns or np.isnan(r["a90_inflation"])
    assert r["missed_len_ratio_ci"][0] > 1.0
    assert r["hit_out_above_a90_in"] < r["hit_in_above_a90_in"]
    av = average_shift(sh)
    assert av["n_a90_both_reached"].iloc[0] == 0
    assert av["n_missed_ratio_ci_above_1"].iloc[0] == 1
    assert "S=" in av["a90_not_compared"].iloc[0]
    assert np.isnan(av["a90_inflation_geomean"].iloc[0])
