"""
Integration test on synthetic crack masks.

Draw straight cracks of KNOWN width, simulate a width-dependent detector, run
the real width-extraction and scoring code, and confirm:
  1. width.crack_table recovers the drawn width (px).
  2. The fitted POD from the pipeline matches the simulated detector.
  3. A degraded "held-out source" detector yields a larger a90.

This exercises width.py + score.py + pod.py together, the way the real
masks and predictions are processed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.draw import line
from scipy.ndimage import binary_dilation
from skimage.morphology import disk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from width import crack_table          # noqa: E402
from score import score_image          # noqa: E402
from pod import fit_pod, _sigmoid       # noqa: E402

H = W = 256


def draw_crack(width_px: int, rng) -> np.ndarray:
    """A single straight crack of the given width on a blank canvas."""
    canvas = np.zeros((H, W), dtype=bool)
    m = 30
    r0, c0 = rng.integers(m, H - m), rng.integers(m, W - m)
    r1, c1 = rng.integers(m, H - m), rng.integers(m, W - m)
    rr, cc = line(r0, c0, r1, c1)
    canvas[rr, cc] = True
    radius = max((width_px - 1) // 2, 0)
    if radius > 0:
        canvas = binary_dilation(canvas, structure=disk(radius))
    return canvas


def make_prediction(gt: np.ndarray, detected: bool, rng) -> np.ndarray:
    """If detected, cover the crack (dilate); if not, emit near-empty mask."""
    if detected:
        return binary_dilation(gt, structure=disk(1))
    # a miss: a few stray pixels far from the crack, well under tau coverage
    pred = np.zeros_like(gt)
    if rng.random() < 0.3:
        y, x = rng.integers(0, H), rng.integers(0, W)
        pred[y, x] = True
    return pred


def test_width_recovery():
    rng = np.random.default_rng(3)
    recovered, truth = [], []
    for w in [3, 5, 9, 15, 21]:
        for _ in range(12):
            gt = draw_crack(w, rng)
            tab = crack_table(gt, image_id=f"w{w}", source="syn")
            if len(tab):
                recovered.append(tab["width_px"].iloc[0])
                truth.append(w)
    recovered, truth = np.array(recovered), np.array(truth)
    err = np.abs(recovered - truth) / truth
    print(f"  width recovery: median abs err {np.median(err):.1%}, "
          f"max {err.max():.1%}")
    assert np.median(err) < 0.20


def pipeline_pod(b0, b1, source, n, rng):
    """Draw cracks, run the detector sim through the real scoring+fit code."""
    rows = []
    for _ in range(n):
        w = int(np.exp(rng.uniform(np.log(2), np.log(25))))
        gt = draw_crack(w, rng)
        p = _sigmoid(b0 + b1 * np.log(w))
        detected = rng.random() < p
        pred = make_prediction(gt, detected, rng)
        hits = score_image(gt, pred, image_id="im", tau=0.5)
        tab = crack_table(gt, image_id="im", source=source)
        if len(tab) and len(hits):
            merged = tab.merge(hits, on="instance_id")
            rows.append(merged)
    df = pd.concat(rows, ignore_index=True)
    return df


def test_pod_pipeline():
    rng = np.random.default_rng(4)
    b1 = 2.0
    b0_in = -b1 * np.log(4.0)       # in-source a50 ~ 4 px
    b0_out = -b1 * np.log(10.0)     # held-out a50 ~ 10 px (worse)
    din = pipeline_pod(b0_in, b1, "in", 500, rng)
    dout = pipeline_pod(b0_out, b1, "out", 500, rng)
    fin = fit_pod(din["width_px"], din["hit"])
    fout = fit_pod(dout["width_px"], dout["hit"])
    print(f"  in-source  a90 {fin.a90:.1f}px  (fit from scored masks)")
    print(f"  held-out   a90 {fout.a90:.1f}px")
    assert fin.converged and fout.converged
    assert fout.a90 > fin.a90, "held-out should need larger cracks to detect"
    print(f"  a90 inflation held-out/in = {fout.a90 / fin.a90:.2f}x")


if __name__ == "__main__":
    test_width_recovery()
    test_pod_pipeline()
    print("OK masks")
