"""
Across-source association between in-source performance and loss on transfer.

Inputs: the IoU table of compare_iou.py and the run_pod.py result folder (one link
radius). For each test source, in-source measures (pixel IoU, mean coverage,
missed length at each tau) and loss measures (IoU drop, relative IoU drop,
missed-length difference, coverage loss) are averaged over seeds; Spearman and
Pearson correlations across the sources get exact two-sided permutation p-values
over all orderings (7 sources: 5,040). Per-seed correlations are reported as a
range. Also checks whether any cut-off on an in-source measure separates the
sources that transferred (missed-length difference < --ok-below) from the rest.

Outputs (in --out): per_source_means.csv, transfer_correlation.csv, separation.csv.
With n = 7 sources these correlations are weak evidence either way; see the paper.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TAUS = ("0.5", "0.25")
PAIRS = [("iou_in", "iou_drop"), ("iou_in", "iou_drop_rel"), ("iou_in", "mldiff_0.5"),
         ("iou_in", "mldiff_0.25"), ("iou_in", "cov_loss"), ("cov_in", "cov_loss"),
         ("mlin_0.5", "mldiff_0.5"), ("mlin_0.25", "mldiff_0.25")]


def spearman(x, y):
    return stats.spearmanr(x, y)[0]


def pearson(x, y):
    return stats.pearsonr(x, y)[0]


def exact_p(x, y, f) -> float:
    """Two-sided permutation p-value over every ordering of y."""
    obs, n, c = f(x, y), 0, 0
    for p in itertools.permutations(range(len(y))):
        n += 1
        c += abs(f(x, y[list(p)])) >= abs(obs) - 1e-12
    return c / n


def load(iou_csv: Path, res: Path) -> pd.DataFrame:
    iou = pd.read_csv(iou_csv)
    cov = pd.read_csv(res / "coverage_summary.csv")
    d = iou.merge(cov[["seed", "source", "cov_in", "cov_out", "cov_diff"]],
                  on=["seed", "source"])
    for t in TAUS:
        sh = pd.read_csv(res / f"tau{t}" / "shift_length.csv")
        sh = sh[["seed", "source", "missed_len_in", "missed_len_diff"]].rename(
            columns={"missed_len_in": f"mlin_{t}", "missed_len_diff": f"mldiff_{t}"})
        d = d.merge(sh, on=["seed", "source"])
    d["iou_drop_rel"] = d["iou_drop"] / d["iou_in"]
    d["cov_loss"] = -d["cov_diff"]
    return d


def correlations(per_seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    src = per_seed.groupby("source").mean(numeric_only=True).drop(columns="seed")
    rows = []
    for x, y in PAIRS:
        a, b = src[x].to_numpy(), src[y].to_numpy()
        seeds = [(spearman(g[x].to_numpy(), g[y].to_numpy()),
                  pearson(g[x].to_numpy(), g[y].to_numpy()))
                 for _, g in per_seed.groupby("seed")]
        rows.append({"in_source": x, "transfer_loss": y, "n_sources": len(a),
                     "spearman": round(spearman(a, b), 3),
                     "spearman_p_exact": round(exact_p(a, b, spearman), 3),
                     "pearson": round(pearson(a, b), 3),
                     "pearson_p_exact": round(exact_p(a, b, pearson), 3),
                     "spearman_seed_min": round(min(s for s, _ in seeds), 3),
                     "spearman_seed_max": round(max(s for s, _ in seeds), 3),
                     "pearson_seed_min": round(min(p for _, p in seeds), 3),
                     "pearson_seed_max": round(max(p for _, p in seeds), 3)})
    return src, pd.DataFrame(rows)


def separation(src: pd.DataFrame, ok_below: float) -> pd.DataFrame:
    """Can any cut-off on an in-source measure split transferred from failed sources?"""
    rows = []
    for t in TAUS:
        ok = src[f"mldiff_{t}"] < ok_below
        for m, higher_is_better in (("iou_in", True), ("cov_in", True),
                                    ("mlin_0.5", False), ("mlin_0.25", False)):
            v = src[m] if higher_is_better else -src[m]
            sep = bool(v[ok].min() > v[~ok].max() or v[ok].max() < v[~ok].min())
            rows.append({"tau": t, "in_source_measure": m, "separable": sep,
                         "transferred": ";".join(src.index[ok]),
                         "order_best_first": ";".join(v.sort_values(ascending=False).index)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--iou", required=True, type=Path, help="iou.csv from compare_iou.py")
    ap.add_argument("--res", required=True, type=Path, help="run_pod.py output folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ok-below", type=float, default=0.05,
                    help="missed-length difference below which a source counts as transferred")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    per_seed = load(args.iou, args.res)
    src, res = correlations(per_seed)
    sep = separation(src, args.ok_below)
    src.round(4).to_csv(args.out / "per_source_means.csv", lineterminator="\n")
    res.to_csv(args.out / "transfer_correlation.csv", index=False, lineterminator="\n")
    sep.to_csv(args.out / "separation.csv", index=False, lineterminator="\n")
    for t in TAUS:
        d = per_seed.pivot(index="seed", columns="source", values=f"mldiff_{t}")
        print(f"tau {t}: sd of source average over seeds {d.mean(axis=1).std(ddof=1):.4f}; "
              f"sd between source means {d.mean().std(ddof=1):.4f}; "
              f"range {d.mean().min():.3f} to {d.mean().max():.3f}")
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    print(sep.to_string(index=False))


if __name__ == "__main__":
    main()
