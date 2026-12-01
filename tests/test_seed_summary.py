"""
Guards for the final-table layer:
  - seed_summary summarises per-seed results (mean, sd, geometric mean,
    counts past the null) and never refits
  - it reads CI cells from memory or back from CSV identically
  - a90 inflation is summarised only over seeds where both curves reach a90
  - check_complete names every missing run of every (arch, seed)
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import seed_summary, check_complete, POD_SOURCES  # noqa: E402


def _shift():
    rows = []
    for seed, ratio, diff, dlo, rlo, st, infl in (
            (1, 2.0, 0.30, 0.10, 1.2, "both reached", 1.5),
            (2, 8.0, 0.50, 0.20, 0.9, "held-out a90 > largest crack", np.nan),
            (3, 4.0, 0.40, -0.05, 1.1, "both reached", 6.0)):
        rows.append({"arch": "a", "seed": seed, "source": "S",
                     "missed_len_in": 0.1, "missed_len_out": 0.1 + diff,
                     "missed_len_diff": diff, "missed_len_diff_ci": (dlo, 0.9),
                     "missed_len_ratio": ratio, "missed_len_ratio_ci": (rlo, 20.0),
                     "a90_status": st, "a90_inflation": infl})
    return pd.DataFrame(rows)


def _cov():
    return pd.DataFrame([
        {"arch": "a", "seed": s, "source": "S", "cov_in": 0.8, "cov_out": 0.8 + d,
         "cov_diff": d, "cov_diff_ci": (d - 0.05, d + hi)}
        for s, d, hi in ((1, -0.3, 0.05), (2, -0.2, 0.05), (3, -0.01, 0.2))])


def test_seed_summary_values():
    r = seed_summary(_shift(), _cov()).iloc[0]
    assert r["n_seeds"] == 3
    assert r["missed_len_diff_mean"] == pytest.approx(0.4)
    assert r["missed_len_diff_sd"] == pytest.approx(0.1)
    assert r["n_diff_ci_above_0"] == 2
    assert r["missed_len_ratio_gmean"] == pytest.approx(4.0)
    assert (r["missed_len_ratio_min"], r["missed_len_ratio_max"]) == (2.0, 8.0)
    assert r["n_ratio_ci_above_1"] == 2
    assert r["n_a90_both_reached"] == 2
    assert r["a90_inflation_gmean"] == pytest.approx(3.0)
    assert r["cov_diff_mean"] == pytest.approx(-0.17)
    assert r["n_cov_ci_below_0"] == 2


def test_seed_summary_same_from_csv():
    sh, cv = _shift(), _cov()
    back = lambda d: pd.read_csv(io.StringIO(d.to_csv(index=False)))
    a = seed_summary(sh, cv)
    b = seed_summary(back(sh), back(cv))
    pd.testing.assert_frame_equal(a, b)


def test_no_a90_inflation_without_reached_seeds():
    sh = _shift()
    sh["a90_status"] = "neither a90 reached"
    r = seed_summary(sh).iloc[0]
    assert r["n_a90_both_reached"] == 0 and np.isnan(r["a90_inflation_gmean"])


def test_check_complete():
    runs = ["all_sources"] + [f"leave_out_{s}" for s in POD_SOURCES]
    man = pd.DataFrame(
        [{"arch": "u", "seed": 1, "run": f"{r}__u__seed1"} for r in runs]
        + [{"arch": "u", "seed": 2, "run": f"{r}__u__seed2"} for r in runs[:-2]])
    probs = check_complete(man)
    assert len(probs) == 1
    assert "seed 2" in probs[0]
    for s in POD_SOURCES[-2:]:
        assert f"leave_out_{s}" in probs[0]
    assert check_complete(man[man["seed"] == 1]) == []
