"""
Derive per-crack size from a segmentation mask.

The POD curve needs a size for every ground-truth crack instance. Segmentation
masks give that for free, so no crack has to be measured by hand. For each
connected crack instance we compute:

  width_px  : median local width along the skeleton, where local width at a
              skeleton pixel is 2 x the Euclidean distance to the nearest
              background pixel. The median is robust to the frayed tips a
              skeleton produces. Measured on rasterised bars of known width at
              5-degree steps from 0 to 85 degrees (tests/test_engine.py): mean
              error +0.1 to +0.7 px for widths 2 to 16 px. A 1 px crack reads
              2 px. Subtracting a constant (2 x EDT - 1 or - 0.5) was tried and
              is worse at oblique angles, where the staircase edge already pulls
              the distance down.
  length_px : skeleton path length with orthogonal steps = 1 and diagonal
              steps = sqrt(2); a diagonal is not counted where an orthogonal
              two-step path already joins the same pixels (L corners). On bars at
              0 to 85 degrees it reads -4% to +13% (8-connected chains read long
              at oblique angles, short spurs add on wider cracks, the skeleton
              stops short of the tips). The plain skeleton pixel count it
              replaces read about 30% short at 45 degrees.
  width_mean_px : area_px / length_px, a mean-width cross-check.
  area_px   : instance pixel count.

Width is quantised by the pixel grid: on synthetic bars at arbitrary angles the
median estimator is within about 1 px, which is a large relative error for 1 to
2 px cracks. Do not interpret POD below about 3 px.

Sizes are in pixels. Pass pixels_per_mm to also get millimetres; resolution is
itself a covariate worth recording, since detectability depends on it.

This runs on ground-truth masks to label the targets, and the same instance
regions are reused to score the prediction (see score.py). CPU only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


LINK_RADIUS = 3   # px; default fragment linking (bridges gaps up to ~2r)
_S8 = np.ones((3, 3), dtype=int)


def joined_mask(binary: np.ndarray, link_radius: int) -> np.ndarray:
    """Morphological closing with a disk of `link_radius`, OR-ed with the mask."""
    if link_radius <= 0:
        return binary
    from skimage.morphology import disk
    r = int(link_radius)
    padded = np.pad(binary, r + 1)
    closed = ndi.binary_closing(padded, structure=disk(r))[r + 1:-r - 1,
                                                           r + 1:-r - 1]
    return closed | binary


def instances_from_mask(gt_mask: np.ndarray, min_area: int = 10,
                        link_radius: int = LINK_RADIUS, return_joined=False):
    """
    Label crack instances in a binary ground-truth mask.

    Fragment linking: annotations that break one crack into pieces (dotted or
    anti-aliased thin lines) would otherwise count every piece as a crack.
    Instances are the connected components of the mask after a closing with a
    disk of `link_radius` px, restricted back to the ORIGINAL mask pixels, so
    no pixel is added to any instance. link_radius=0 gives plain 8-connected
    components (the unlinked variant, reported beside the linked one).

    Instances whose original pixel count is below min_area are dropped
    (annotation specks). Returns (labels, n), labels 0 = background; with
    return_joined=True also the joined label image (used for length).
    """
    binary = np.asarray(gt_mask) > 0
    joined = joined_mask(binary, link_radius)
    jlab, n = ndi.label(joined, structure=_S8)
    labels = np.where(binary, jlab, 0)
    if n > 0:
        counts = np.bincount(labels.ravel(), minlength=n + 1)
        keep = np.where(counts >= max(min_area, 1))[0]
        keep = keep[keep != 0]
        remap = np.zeros(n + 1, dtype=labels.dtype)
        remap[keep] = np.arange(1, keep.size + 1)
        labels, jlab, n = remap[labels], remap[jlab], int(keep.size)
    if return_joined:
        return labels, n, jlab
    return labels, n


def skeleton_length(skel: np.ndarray) -> float:
    """8-connected path length of a one-pixel skeleton (see module docstring)."""
    s = np.asarray(skel, dtype=bool)
    ortho = int((s[:, :-1] & s[:, 1:]).sum() + (s[:-1, :] & s[1:, :]).sum())
    d1 = s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1]
    d2 = s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:]
    return float(ortho + np.sqrt(2.0) * (int(d1.sum()) + int(d2.sum())))


def _instance_width(inst_mask: np.ndarray,
                    joined_inst: np.ndarray | None = None
                    ) -> tuple[float, float, float]:
    """
    width_px, length_px, area_px for one instance. Width and area come from the
    original pixels; length from the joined region when given, so a gap that
    linking bridged counts toward crack length.
    """
    area = float(inst_mask.sum())
    if area == 0:
        return 0.0, 0.0, 0.0
    # pad so instances touching the image border still see background there
    padded = np.pad(inst_mask, 1)
    edt = ndi.distance_transform_edt(padded)
    skel = skeletonize(padded)
    sk_vals = edt[skel]
    if sk_vals.size == 0:
        # degenerate (e.g. single pixel): fall back to EDT max
        width = 2.0 * float(edt.max())
    else:
        width = 2.0 * float(np.median(sk_vals))
    lskel = skel if joined_inst is None else skeletonize(np.pad(joined_inst, 1))
    length = max(skeleton_length(lskel), 1.0) if lskel.any() else 1.0
    return width, length, area


CRACK_COLUMNS = ["image_id", "source", "instance_id", "width_px", "length_px",
                 "width_mean_px", "area_px", "bbox_y0", "bbox_y1", "bbox_x0",
                 "bbox_x1"]


def crack_table(gt_mask: np.ndarray, image_id: str, source: str,
                pixels_per_mm: float | None = None,
                min_area: int = 10,
                link_radius: int = LINK_RADIUS) -> pd.DataFrame:
    """
    One row per ground-truth crack instance in an image.
    Columns: image_id, source, instance_id, width_px, length_px, area_px,
    (width_mm, length_mm if pixels_per_mm given), plus the pixel bbox so the
    prediction can be scored against the same region.
    """
    labels, n, jlab = instances_from_mask(gt_mask, min_area=min_area,
                                          link_radius=link_radius,
                                          return_joined=True)
    rows = []
    for lab in range(1, n + 1):
        inst = labels == lab
        w, L, a = _instance_width(inst, jlab == lab if link_radius > 0 else None)
        ys, xs = np.where(inst)
        row = {
            "image_id": image_id,
            "source": source,
            "instance_id": f"{image_id}#{lab}",
            "width_px": w,
            "length_px": L,
            "width_mean_px": a / L if L > 0 else np.nan,
            "area_px": a,
            "bbox_y0": int(ys.min()), "bbox_y1": int(ys.max()) + 1,
            "bbox_x0": int(xs.min()), "bbox_x1": int(xs.max()) + 1,
        }
        if pixels_per_mm:
            row["width_mm"] = w / pixels_per_mm
            row["length_mm"] = L / pixels_per_mm
        rows.append(row)
    cols = CRACK_COLUMNS + (["width_mm", "length_mm"] if pixels_per_mm else [])
    # an image with no crack instance still returns the full column set,
    # with numeric dtypes so concatenation never degrades to object columns
    df = pd.DataFrame(rows, columns=cols)
    num = [c for c in cols if c not in ("image_id", "source", "instance_id")]
    return df.astype({c: "float64" for c in num})
