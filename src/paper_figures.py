"""
Figures of the POD source-shift paper, built only from the final result files.

    python src/paper_figures.py --results <results_final/r3> \
        --width <results_width_bias> --out <figures dir>

Writes Figure_1..Figure_4 and Figure_A1 as PDF (vector, embedded fonts) and
PNG (600 dpi), plus figures_manifest.json with the SHA-256 of every input.

Figure 3 / A1 : fitted POD curves (logistic in log length), in-source and
                held-out, one line per seed, per test source; the range of
                crack lengths present in the test set is shaded. tau 0.5 / 0.25.
Figure 1      : missed crack length fraction per source, in-source and
                held-out, per seed and mean, at both tau.
Figure 4      : held-out over in-source crack width on the same cracks, per
                source (per seed and geometric mean over seeds).
Figure 2      : missed crack length fraction against the hit threshold tau.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pod import fit_pod                      # noqa: E402
from experiment import apply_tau             # noqa: E402

IN_C, OUT_C = "#2a78d6", "#eb6834"           # validated pair (CVD safe)
INK, MUTED, GRID = "#1a1a1a", "#666666", "#d9d9d9"
SHADE = "#ececec"
ORDER = ["DeepCrack", "Masonry", "Crack500", "Volker", "CFD", "GAPS384", "Ceramic"]
FULL_W, COL_W = 6.69, 3.54                   # inches: 17 cm and 9 cm

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 150,
})


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1/A1
def fig_pod_curves(targets: pd.DataFrame, tau: float, out: Path, name: str):
    t = apply_tau(targets, tau)
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 4.0), sharex=True, sharey=True)
    axes = axes.ravel()
    counts = {}
    for ax, src in zip(axes, ORDER):
        g = t[t.source == src]
        size_all = g[g.condition == "in_source"].length_px.to_numpy(float)
        lo, hi = float(np.nanmin(size_all)), float(np.nanmax(size_all))
        xs = np.exp(np.linspace(np.log(1.0), np.log(3e4), 400))
        ax.axvspan(lo, hi, color=SHADE, zorder=0, linewidth=0)
        ax.axhline(0.9, color=MUTED, linewidth=0.6, linestyle=":", zorder=1)
        nc = {"in_source": 0, "held_out": 0}
        for cond, col, ls in (("in_source", IN_C, "-"), ("held_out", OUT_C, "--")):
            for seed, gs in g[g.condition == cond].groupby("seed"):
                f = fit_pod(gs.length_px.to_numpy(float), gs.hit.to_numpy(float))
                if not (f.converged and np.isfinite(f.b1) and f.b1 > 0):
                    nc[cond] += 1
                    continue
                ax.plot(xs, f.pod(xs), color=col, linestyle=ls, linewidth=1.0,
                        alpha=0.85, zorder=3)
        counts[src] = nc
        ax.set_xscale("log")
        ax.set_xlim(1.0, 3e4)
        ax.set_xticks([1, 10, 100, 1000, 10000])
        ax.set_ylim(0, 1.0)
        ax.set_title(src, loc="left", fontweight="bold", pad=9)
        style(ax, grid_axis="both")
        note = []
        if nc["in_source"]:
            note.append(f"in-source: {nc['in_source']} of 5 fits\nnot converged")
        if nc["held_out"]:
            note.append(f"held-out: {nc['held_out']} of 5 fits\nnot converged")
        if note:
            ax.text(0.97, 0.04, "\n".join(note), transform=ax.transAxes,
                    va="bottom", ha="right", fontsize=6, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    for i in (0, 4):
        axes[i].set_ylabel("Probability of detection")
    for i in (3, 4, 5, 6):
        axes[i].set_xlabel("Crack length (px)")
        axes[i].xaxis.set_tick_params(labelbottom=True)
    leg = axes[7]
    leg.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    leg.legend(handles=[
        Line2D([], [], color=IN_C, linestyle="-", linewidth=1.2,
               label="In-source model"),
        Line2D([], [], color=OUT_C, linestyle="--", linewidth=1.2,
               label="Held-out model"),
        Patch(facecolor=SHADE, edgecolor="none",
              label="Crack lengths present\nin the test set"),
        Line2D([], [], color=MUTED, linestyle=":", linewidth=0.8,
               label="POD = 0.90"),
    ], loc="center left", frameon=False, title=f"τ = {tau}",
        title_fontsize=7.5, alignment="left")
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    save(fig, out, name)
    return counts


# ---------------------------------------------------------------- Figure 2
def fig_missed_length(shift: dict, out: Path, name: str):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.9), sharey=True)
    for ax, tau in zip(axes, ("0.5", "0.25")):
        d = shift[tau]
        for i, src in enumerate(ORDER):
            g = d[d.source == src]
            mi, mo = g.missed_len_in.mean(), g.missed_len_out.mean()
            ax.plot([i - 0.12, i + 0.12], [mi, mo], color=GRID, linewidth=1.2,
                    zorder=1)
            ax.scatter(np.full(len(g), i - 0.12), g.missed_len_in, s=9,
                       facecolor="white", edgecolor=IN_C, linewidth=0.7, zorder=2)
            ax.scatter(np.full(len(g), i + 0.12), g.missed_len_out, s=9,
                       marker="s", facecolor="white", edgecolor=OUT_C,
                       linewidth=0.7, zorder=2)
            ax.scatter([i - 0.12], [mi], s=34, color=IN_C, zorder=3,
                       edgecolor="white", linewidth=0.6)
            ax.scatter([i + 0.12], [mo], s=34, marker="s", color=OUT_C, zorder=3,
                       edgecolor="white", linewidth=0.6)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels(ORDER, rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(f"τ = {tau}", loc="left", fontweight="bold")
        style(ax)
    axes[0].set_ylabel("Missed crack length fraction")
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[
        Line2D([], [], marker="o", color=IN_C, linestyle="none", markersize=5,
               label="In-source, mean of 5 seeds"),
        Line2D([], [], marker="s", color=OUT_C, linestyle="none", markersize=5,
               label="Held-out, mean of 5 seeds"),
        Line2D([], [], marker="o", markerfacecolor="white", color=MUTED,
               linestyle="none", markersize=3.5, label="Single seed"),
    ], loc="upper right", frameon=False)
    fig.tight_layout()
    save(fig, out, name)


# ---------------------------------------------------------------- Figure 3
def fig_width_ratio(wseed: pd.DataFrame, wsum: pd.DataFrame, out: Path, name: str):
    s = wsum[(wsum.tau == 0.5) & (wsum.w_gt_floor == 3.0)].copy()
    s = s.sort_values("out_over_in_gmean")
    d = wseed[(wseed.tau == 0.5) & (wseed.w_gt_floor == 3.0)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.7))
    for i, src in enumerate(s.source):
        g = d[d.source == src]
        ax.scatter(g.out_over_in_gmean, np.full(len(g), i), s=10,
                   facecolor="white", edgecolor=INK, linewidth=0.6, zorder=2)
        gm = float(s[s.source == src].out_over_in_gmean.iloc[0])
        ax.scatter([gm], [i], s=30, color=INK, zorder=3)
        n = float(s[s.source == src].n_matched_mean.iloc[0])
        ax.text(1.42, i, f"{gm:.2f}  ({n:.0f})", va="center", ha="left",
                fontsize=6.5, color=INK)
    ax.axvline(1.0, color=MUTED, linewidth=0.7, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlim(0.62, 1.40)
    ticks = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{x:.1f}" for x in ticks])
    ax.minorticks_off()
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(list(s.source))
    ax.set_xlabel("Held-out / in-source crack width")
    ax.text(1.42, len(s) - 0.6, "ratio  (cracks)", ha="left", va="bottom",
            fontsize=6.5, color=MUTED)
    style(ax, grid_axis="x")
    fig.tight_layout()
    save(fig, out, name)


# ---------------------------------------------------------------- Figure 4
def fig_tau_curve(curve: pd.DataFrame, out: Path, name: str):
    m = curve.groupby(["source", "tau"])[["missed_len_in", "missed_len_out"]].mean()
    m = m.reset_index()
    fig, axes = plt.subplots(2, 4, figsize=(FULL_W, 3.7), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, src in zip(axes, ORDER):
        g = m[m.source == src].sort_values("tau")
        for x in (0.25, 0.5):
            ax.axvline(x, color=MUTED, linewidth=0.6, linestyle=":")
        ax.plot(g.tau, g.missed_len_in, color=IN_C, linewidth=1.2)
        ax.plot(g.tau, g.missed_len_out, color=OUT_C, linewidth=1.2, linestyle="--")
        ax.set_title(src, loc="left", fontweight="bold")
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0", "", "0.5", "", "1"])
        style(ax, grid_axis="both")
    for i in (0, 4):
        axes[i].set_ylabel("Missed length fraction")
    for i in (3, 4, 5, 6):
        axes[i].set_xlabel("Hit threshold τ")
        axes[i].xaxis.set_tick_params(labelbottom=True)
    axes[7].axis("off")
    from matplotlib.lines import Line2D
    axes[7].legend(handles=[
        Line2D([], [], color=IN_C, linewidth=1.2, label="In-source model"),
        Line2D([], [], color=OUT_C, linewidth=1.2, linestyle="--",
               label="Held-out model"),
        Line2D([], [], color=MUTED, linewidth=0.8, linestyle=":",
               label="τ = 0.25 and 0.5\n(fixed in advance)"),
    ], loc="center left", frameon=False, title="Mean of 5 seeds",
        title_fontsize=7.5, alignment="left")
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    save(fig, out, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--width", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    inputs = {
        "targets": a.results / "targets.csv",
        "shift_0.5": a.results / "tau0.5" / "shift_length.csv",
        "shift_0.25": a.results / "tau0.25" / "shift_length.csv",
        "coverage_curve": a.results / "coverage_curve.csv",
        "width_seed": a.width / "width_bias_seed.csv",
        "width_summary": a.width / "width_bias_summary.csv",
    }
    targets = pd.read_csv(inputs["targets"])
    shift = {"0.5": pd.read_csv(inputs["shift_0.5"]),
             "0.25": pd.read_csv(inputs["shift_0.25"])}
    c1 = fig_pod_curves(targets, 0.5, a.out, "Figure_3")
    cA = fig_pod_curves(targets, 0.25, a.out, "Figure_A1")
    fig_missed_length(shift, a.out, "Figure_1")
    fig_width_ratio(pd.read_csv(inputs["width_seed"]),
                    pd.read_csv(inputs["width_summary"]), a.out, "Figure_4")
    fig_tau_curve(pd.read_csv(inputs["coverage_curve"]), a.out, "Figure_2")
    manifest = {
        "script": "src/paper_figures.py",
        "inputs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in inputs.items()},
        "non_converged_fits": {"tau0.5": c1, "tau0.25": cA},
    }
    (a.out / "figures_manifest.json").write_text(json.dumps(manifest, indent=1),
                                                 encoding="utf-8")
    print(json.dumps(manifest["non_converged_fits"], indent=1))


if __name__ == "__main__":
    main()
