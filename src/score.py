"""
Score a detector's prediction into per-crack hit/miss.

A ground-truth crack instance counts as detected (hit) when the predicted
foreground covers at least `tau` of its pixels (recall-based, the natural
criterion for a thin target where a few covered pixels already mean the
inspector's attention is drawn). Alternatives:

  mode="recall"  : (pred & instance) / area(instance) >= tau     [default]
  mode="any"     : any overlap at all counts as a hit
  mode="iou"     : IoU(pred-within-bbox, instance) >= tau

The GT is labelled once (width.instances_from_mask) so that the instance_id
used here matches the one in the crack table. Prediction is a binary mask at
the image's resolution. CPU only, no model dependency: the segmentation model
runs upstream and only its binarised mask is passed in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from width import instances_from_mask, LINK_RADIUS


def score_image(gt_mask: np.ndarray, pred_mask: np.ndarray, image_id: str,
                tau: float = 0.5, mode: str = "recall",
                min_area: int = 10,
                link_radius: int = LINK_RADIUS) -> pd.DataFrame:
    """
    Per-instance hit/miss for one image.
    Returns a DataFrame: instance_id, hit (0/1), recall, plus the covered pixel
    counts, aligned to width.crack_table's instance ids for the same image.
    """
    labels, n = instances_from_mask(gt_mask, min_area=min_area,
                                    link_radius=link_radius)
    pred = np.asarray(pred_mask) > 0
    rows = []
    for lab in range(1, n + 1):
        inst = labels == lab
        area = float(inst.sum())
        covered = float((pred & inst).sum())
        recall = covered / area if area > 0 else 0.0
        if mode == "recall":
            hit = recall >= tau
        elif mode == "any":
            hit = covered > 0
        elif mode == "iou":
            union = float((pred | inst).sum())
            hit = (covered / union if union > 0 else 0.0) >= tau
        else:
            raise ValueError(mode)
        rows.append({
            "instance_id": f"{image_id}#{lab}",
            "hit": int(hit),
            "recall": round(recall, 4),
            "covered_px": int(covered),
        })
    return pd.DataFrame(rows, columns=["instance_id", "hit", "recall",
                                       "covered_px"])


def build_targets(gt_mask, pred_mask, image_id, source,
                  pixels_per_mm=None, tau=0.5, mode="recall",
                  min_area=10, link_radius=LINK_RADIUS) -> pd.DataFrame:
    """
    Convenience: join sizes (width.crack_table) and hits (score_image) for one
    image into the per-target table the POD fit consumes.
    Columns include: image_id, source, instance_id, width_px, length_px, hit.
    """
    from width import crack_table
    sizes = crack_table(gt_mask, image_id, source,
                         pixels_per_mm=pixels_per_mm, min_area=min_area,
                         link_radius=link_radius)
    hits = score_image(gt_mask, pred_mask, image_id,
                       tau=tau, mode=mode, min_area=min_area,
                       link_radius=link_radius)
    return sizes.merge(hits, on="instance_id", how="left")
