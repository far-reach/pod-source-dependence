"""
Statistical validation of pod.py on data drawn from a KNOWN logistic POD.

If the fit is right, a50 and a90 recover the truth, the a90/95 is conservative
(>= a90), and a right-shifted "held-out source" produces a larger a90 with a
gap the bootstrap separates. No images here: this isolates the statistics.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pod import fit_pod, bootstrap_a, _sigmoid  # noqa: E402


def simulate(n, b0, b1, rng, size_lo=0.2, size_hi=20.0):
    """Draw crack sizes log-uniformly, label hits from the true logistic."""
    size = np.exp(rng.uniform(np.log(size_lo), np.log(size_hi), n))
    p = _sigmoid(b0 + b1 * np.log(size))
    hit = (rng.random(n) < p).astype(int)
    return size, hit


def true_a_at(p, b0, b1):
    return np.exp((np.log(p / (1 - p)) - b0) / b1)


def test_recovers_truth():
    rng = np.random.default_rng(0)
    # true curve: a50 and a90 chosen, solve for b0,b1
    b1 = 2.2
    b0 = -b1 * np.log(1.5)          # a50 = 1.5 mm
    size, hit = simulate(8000, b0, b1, rng)
    f = fit_pod(size, hit)
    assert f.converged
    a50_true = true_a_at(0.50, b0, b1)
    a90_true = true_a_at(0.90, b0, b1)
    assert abs(f.a50 - a50_true) / a50_true < 0.10, (f.a50, a50_true)
    assert abs(f.a90 - a90_true) / a90_true < 0.12, (f.a90, a90_true)
    # a90/95 must be conservative: larger than the a90 point estimate
    assert f.a90_95() >= f.a90
    print(f"  a50 {f.a50:.3f} (true {a50_true:.3f}) | "
          f"a90 {f.a90:.3f} (true {a90_true:.3f}) | a90/95 {f.a90_95():.3f}")


def test_source_shift_detected():
    """
    In-source detector is good (small a90). Held-out source is worse (curve
    shifted right -> larger a90). The two a90 bootstrap intervals should be
    well separated: that separation is the paper's headline.
    """
    rng = np.random.default_rng(1)
    b1 = 2.0
    b0_in = -b1 * np.log(1.0)       # in-source a50 = 1.0 mm
    b0_out = -b1 * np.log(3.0)      # held-out a50 = 3.0 mm (worse)

    s_in, h_in = simulate(3000, b0_in, b1, rng)
    s_out, h_out = simulate(3000, b0_out, b1, rng)
    g_in = rng.integers(0, 20, s_in.size)     # 20 pseudo-images as groups
    g_out = rng.integers(0, 20, s_out.size)

    a_in, lo_in, hi_in, _ = bootstrap_a(s_in, h_in, group=g_in,
                                        metric="a90", n_boot=600)
    a_out, lo_out, hi_out, _ = bootstrap_a(s_out, h_out, group=g_out,
                                           metric="a90", n_boot=600)
    print(f"  in-source  a90 {a_in:.2f} [{lo_in:.2f}, {hi_in:.2f}]")
    print(f"  held-out   a90 {a_out:.2f} [{lo_out:.2f}, {hi_out:.2f}]")
    assert a_out > a_in
    assert hi_in < lo_out, "a90 intervals overlap; shift not separated"
    print(f"  a90 inflation factor held-out/in = {a_out / a_in:.2f}x")


if __name__ == "__main__":
    test_recovers_truth()
    test_source_shift_detected()
    print("OK pod stats")
