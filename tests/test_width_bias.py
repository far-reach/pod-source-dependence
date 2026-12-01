"""Guards for width_bias: identical prediction reads ratio 1, a prediction drawn
wider reads above 1, a neighbouring crack's prediction is not attributed, and the
paired ratio is out/in on the same instances."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from width_bias import instance_widths, paired_ci, summarise   # noqa: E402


def two_bars(w=4, gap=12, size=120):
    m = np.zeros((size, size), bool)
    m[20:100, 30:30 + w] = True
    m[20:100, 30 + w + gap:30 + 2 * w + gap] = True
    return m


def test_identical_prediction_ratio_one():
    gt = two_bars()
    r = instance_widths(gt, {"p": gt.copy()}, link_radius=0)
    assert len(r) == 2
    for row in r:
        assert row["cov_p"] == 1.0
        assert abs(row["w_p"] - row["w_gt"]) < 1e-9


def test_dilated_prediction_reads_wider():
    gt = two_bars(w=4, gap=14)
    wide = ndi.binary_dilation(gt, iterations=2)          # about 4 px wider
    r = instance_widths(gt, {"p": wide}, link_radius=0)
    for row in r:
        assert row["w_p"] > row["w_gt"] + 2.5


def test_neighbour_prediction_not_attributed():
    gt = two_bars(w=4, gap=12)
    pred = gt.copy()
    pred[20:100, 46:60] = True                            # second crack drawn very wide
    r = sorted(instance_widths(gt, {"p": pred}, link_radius=0), key=lambda d: d["lab"])
    assert abs(r[0]["w_p"] - r[0]["w_gt"]) < 1e-9       # first crack unaffected


def test_paired_ratio_and_summary():
    df = pd.DataFrame({"source": "S", "seed": 1, "parent": list("aabbccddee"),
                       "w_gt": 4.0, "w_in": 4.0, "w_out": 6.0,
                       "cov_in": 1.0, "cov_out": 1.0})
    gm, lo, hi = paired_ci(df, n_boot=200)
    assert abs(gm - 1.5) < 1e-9 and abs(lo - 1.5) < 1e-9
    _, summ = summarise(df, taus=(0.5,), floors=(0.0,), n_boot=200)
    assert summ.loc[0, "n_ci_above_1"] == 1 and summ.loc[0, "n_ci_below_1"] == 0
