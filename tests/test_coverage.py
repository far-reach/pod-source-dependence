"""
Guards for the threshold handling and the threshold-free coverage view:
  - re-deriving hits for another tau from pixel counts equals scoring at that tau
  - area_px from the size table matches the scorer's instance area
  - coverage_shift recovers a known coverage drop with a paired CI, bins sizes
    within a source, and its tau curve agrees with apply_tau + missed length
  - conditions on different cracks are refused
  - tau_compare and average_shift carry the absolute difference
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score import build_targets                                   # noqa: E402
from experiment import (apply_tau, coverage_shift, source_shift,  # noqa: E402
                        average_shift, tau_compare, TAUS)


def _image():
    gt = np.zeros((120, 200), bool)
    gt[20:24, 10:190] = True          # long crack
    gt[60:63, 30:110] = True          # medium crack
    gt[95:99, 140:180] = True         # short crack
    pred = np.zeros_like(gt)
    pred[20:24, 10:70] = True         # ~0.33 of the long crack
    pred[60:63, 30:100] = True        # ~0.87 of the medium crack
    return gt, pred


def test_taus_are_the_prespecified_pair():
    assert set(TAUS) == {0.5, 0.25}


@pytest.mark.parametrize("tau", [0.25, 0.5, 0.33])
def test_apply_tau_equals_scoring_at_tau(tau):
    gt, pred = _image()
    base = build_targets(gt, pred, "img", "syn", tau=0.25)
    ref = build_targets(gt, pred, "img", "syn", tau=tau)
    assert list(apply_tau(base, tau)["hit"]) == list(ref["hit"])


def test_area_matches_scorer_instances():
    gt, pred = _image()
    t = build_targets(gt, pred, "img", "syn")
    assert np.allclose(t["covered_px"] / t["area_px"], t["recall"], atol=1e-4)


def _synthetic(n_par=30, per=4, cov_in=0.8, cov_out=0.3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_par):
        for k in range(per):
            L = float(rng.uniform(20, 600))
            area = int(L * 4)
            iid = f"img{p}#{k}"
            for cond, c in (("in_source", cov_in), ("held_out", cov_out)):
                rows.append({"arch": "a", "seed": 1, "source": "S",
                             "instance_id": iid, "image_id": f"img{p}",
                             "parent": f"S:{p}", "condition": cond,
                             "length_px": L, "width_px": 4.0,
                             "area_px": area, "covered_px": int(round(c * area))})
    return pd.DataFrame(rows)


def test_coverage_shift_recovers_drop():
    summ, bins, curve = coverage_shift(_synthetic(), n_boot=300)
    r = summ.iloc[0]
    assert r["cov_in"] == pytest.approx(0.8, abs=0.01)
    assert r["cov_out"] == pytest.approx(0.3, abs=0.01)
    lo, hi = r["cov_diff_ci"]
    assert lo <= r["cov_diff"] <= hi < 0
    assert len(bins) == 4 and bins["n"].sum() == 120
    assert (bins["size_lo"].diff().dropna() > 0).all()
    at = curve.set_index("tau")
    assert at.loc[0.5, "missed_len_in"] == 0 and at.loc[0.5, "missed_len_out"] == 1


def test_curve_matches_tau_headline():
    t = _synthetic()
    rng = np.random.default_rng(3)
    t["covered_px"] = (t["area_px"] * rng.uniform(0, 1, len(t))).round().astype(int)
    _, _, curve = coverage_shift(t, n_boot=50)
    for tau in TAUS:
        sh = source_shift(apply_tau(t, tau), n_boot=50).iloc[0]
        c = curve[curve["tau"] == tau].iloc[0]
        assert c["missed_len_in"] == pytest.approx(sh["missed_len_in"], abs=1e-4)
        assert c["missed_len_out"] == pytest.approx(sh["missed_len_out"], abs=1e-4)


def test_coverage_refuses_different_cracks():
    t = _synthetic()
    t.loc[(t["condition"] == "held_out") & (t["instance_id"] == "img0#0"),
          "instance_id"] = "other#0"
    with pytest.raises(ValueError):
        coverage_shift(t, n_boot=10)


def test_difference_is_carried_everywhere():
    t = _synthetic(cov_in=0.6, cov_out=0.4)
    shifts = {tau: source_shift(apply_tau(t, tau), n_boot=50) for tau in TAUS}
    tc = tau_compare(shifts)
    for tau in TAUS:
        assert f"missed_len_diff@{tau:g}" in tc and f"missed_len_diff_ci@{tau:g}" in tc
    av = average_shift(shifts[0.5])
    assert {"missed_len_diff_mean", "n_missed_diff_ci_above_0"} <= set(av.columns)
    # tau 0.5: in-source (0.6) hits, held-out (0.4) misses everything
    assert tc.iloc[0]["missed_len_diff@0.5"] == pytest.approx(1.0)
    assert tc.iloc[0]["missed_len_diff@0.25"] == pytest.approx(0.0)
