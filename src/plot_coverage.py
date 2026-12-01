"""
Threshold-free figures from run_pod.py output (no tau involved in panel A).

  coverage_by_size.png/.pdf : mean per-crack coverage against crack length,
      in-source vs held-out, one panel per POD source. Size bins are quantiles
      within each source, so x-axes are not comparable between panels.
  coverage_curve.png/.pdf   : missed crack length fraction as a function of
      the hit threshold tau; dotted verticals mark the two pre-specified
      values 0.25 and 0.5.

Points are the mean over seeds; error bars span the union of the per-seed
paired-bootstrap 95% intervals (so they are never narrower than one seed's).

    python src/plot_coverage.py --res <run_pod out dir> [--out <dir>]
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

# panel order follows the degradation modes, not the alphabet
ORDER = ["Crack500", "Masonry", "GAPS384", "Volker", "Ceramic", "DeepCrack", "CFD"]
IN_C, OUT_C = "#2a78d6", "#eb6834"   # validated pair (light surface)
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def _ci(s):
    return pd.Series(s.map(lambda v: ast.literal_eval(v) if isinstance(v, str) else v)
                     .tolist(), index=s.index)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _panels(n):
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4), sharey=True)
    axes = axes.ravel()
    axes[-1].axis("off")
    return fig, axes[:n], axes[-1]


def _legend(slot, labels, markers=True):
    mi, mo = ("o", "s") if markers else ("", "")
    handles = [plt.Line2D([], [], color=IN_C, marker=mi, linewidth=2, markersize=6),
               plt.Line2D([], [], color=OUT_C, marker=mo, linewidth=2,
                          markersize=6, linestyle="--")]
    slot.legend(handles, labels, loc="center left", frameon=False, fontsize=9,
                labelcolor=INK)


def by_size(res: Path, out: Path):
    b = pd.read_csv(res / "coverage_by_size.csv")
    srcs = [s for s in ORDER if s in set(b["source"])]
    fig, axes, slot = _panels(len(srcs))
    for ax, src in zip(axes, srcs):
        d = b[b["source"] == src].copy()
        for col in ("cov_in_ci", "cov_out_ci"):
            d[col + "_lo"] = _ci(d[col]).map(lambda c: c[0])
            d[col + "_hi"] = _ci(d[col]).map(lambda c: c[1])
        g = d.groupby("bin").agg(x=("size_median", "mean"),
                                 i=("cov_in", "mean"), o=("cov_out", "mean"),
                                 il=("cov_in_ci_lo", "min"), ih=("cov_in_ci_hi", "max"),
                                 ol=("cov_out_ci_lo", "min"), oh=("cov_out_ci_hi", "max"),
                                 n=("n", "first"))
        for y, lo, hi, c, m, ls in (("i", "il", "ih", IN_C, "o", "-"),
                                    ("o", "ol", "oh", OUT_C, "s", "--")):
            ax.errorbar(g["x"], g[y], yerr=[g[y] - g[lo], g[hi] - g[y]],
                        color=c, marker=m, markersize=5, linewidth=2,
                        linestyle=ls, capsize=0, elinewidth=1)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 1)
        ax.set_title(f"{src}  (n={int(g['n'].sum())})", fontsize=9, color=INK,
                     loc="left")
        _style(ax)
    for ax in axes[4:] if len(axes) > 4 else axes:
        ax.set_xlabel("crack length, px (bin median, log)", fontsize=8, color=MUTED)
    for ax in (axes[0], axes[4] if len(axes) > 4 else axes[0]):
        ax.set_ylabel("mean per-crack coverage", fontsize=8, color=MUTED)
    _legend(slot, ["in-source (all-sources model)", "held-out (leave-source-out)"])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"coverage_by_size.{ext}", dpi=200)
    plt.close(fig)


def curve(res: Path, out: Path):
    c = pd.read_csv(res / "coverage_curve.csv")
    srcs = [s for s in ORDER if s in set(c["source"])]
    fig, axes, slot = _panels(len(srcs))
    for ax, src in zip(axes, srcs):
        g = c[c["source"] == src].groupby("tau")[["missed_len_in",
                                                  "missed_len_out"]].mean()
        for t in (0.25, 0.5):
            ax.axvline(t, color=MUTED, linewidth=0.8, linestyle=":")
        ax.plot(g.index, g["missed_len_in"], color=IN_C, linewidth=2)
        ax.plot(g.index, g["missed_len_out"], color=OUT_C, linewidth=2,
                linestyle="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(src, fontsize=9, color=INK, loc="left")
        _style(ax)
    for ax in axes[4:] if len(axes) > 4 else axes:
        ax.set_xlabel("hit threshold tau (coverage)", fontsize=8, color=MUTED)
    for ax in (axes[0], axes[4] if len(axes) > 4 else axes[0]):
        ax.set_ylabel("missed crack length fraction", fontsize=8, color=MUTED)
    _legend(slot, ["in-source", "held-out"], markers=False)
    slot.text(0.0, 0.25, "dotted: pre-specified tau 0.25 and 0.5", fontsize=8,
              color=MUTED, transform=slot.transAxes)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"coverage_curve.{ext}", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="threshold-free coverage figures")
    ap.add_argument("--res", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or a.res
    out.mkdir(parents=True, exist_ok=True)
    by_size(a.res, out)
    curve(a.res, out)


if __name__ == "__main__":
    main()
