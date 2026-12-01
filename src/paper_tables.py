"""
Tables of the POD source-shift paper, built only from the final result files.

    python src/paper_tables.py --results <results_final/r3> --iou <iou.csv> \
        --width <results_width_bias> --corr <transfer_correlation.csv> \
        --sources index/sources.csv --out <tables dir>

Writes one CSV per table, tables.md (the same tables as Markdown pipe tables,
values exactly as printed in the paper) and tables_manifest.json with the
SHA-256 of every input. Every number in the paper's tables comes from here.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gmean

ORDER = ["DeepCrack", "Masonry", "Crack500", "Volker", "CFD", "GAPS384", "Ceramic"]
TRAIN_ONLY = ["CrackTree200", "Rissbilder", "SDNET2018"]
# Failure modes as defined in the paper (Section 3.2); a label, not a computation.
MODE = {"DeepCrack": "boundary degradation", "Masonry": "detection failure",
        "Crack500": "detection failure", "Volker": "coverage degradation",
        "CFD": "near-null", "GAPS384": "detection failure",
        "Ceramic": "floor-masked shift"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ci(s):
    return ast.literal_eval(s) if isinstance(s, str) else (np.nan, np.nan)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def f3(x):
    return f"{x:.3f}"


def h2(x):
    """Two decimals, round half up on the stored value (0.285 -> 0.29)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def table_sources(sources: pd.DataFrame, shift05: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s1 = shift05[shift05.seed == shift05.seed.min()]
    for src in ORDER + TRAIN_ONLY:
        g = sources[sources.source == src]
        r = {"Source": src, "Role": "test" if src in ORDER else "training only",
             "Images": f"{len(g):,}", "Parent photographs": f"{g.parent.nunique():,}"}
        if src in ORDER:
            t = s1[s1.source == src].iloc[0]
            r.update({"Test images": int(t.n_images), "Test parents": int(t.n_groups),
                      "Test cracks": f"{int(t.n_targets):,}",
                      "Longest test crack (px)": f"{t.size_max:.0f}"})
        else:
            r.update({"Test images": "-", "Test parents": "-", "Test cracks": "-",
                      "Longest test crack (px)": "-"})
        rows.append(r)
    other = sources[~sources.source.isin(ORDER + TRAIN_ONLY)]
    assert other.empty, f"unexpected sources {other.source.unique()}"
    rows.append({"Source": "Total", "Role": "", "Images": f"{len(sources):,}",
                 "Parent photographs": f"{sources.parent.nunique():,}",
                 "Test images": int(s1.n_images.sum()),
                 "Test parents": int(s1.n_groups.sum()),
                 "Test cracks": f"{int(s1.n_targets.sum()):,}",
                 "Longest test crack (px)": ""})
    return pd.DataFrame(rows)


def table_detection(ss05, ss025, iou, cov) -> pd.DataFrame:
    iou = iou.copy()
    iou["ci_lo"] = iou.iou_drop_ci.map(lambda s: ci(s)[0])
    rows = []
    for src in ORDER:
        a, b = ss05[ss05.source == src].iloc[0], ss025[ss025.source == src].iloc[0]
        i = iou[iou.source == src]
        c = cov[cov.source == src].copy()
        c["hi"] = c.cov_diff_ci.map(lambda s: ci(s)[1])
        rows.append({
            "Source": src,
            "IoU in-source": f3(i.iou_in.mean()),
            "IoU drop": f"{i.iou_drop.mean():.3f} ({int((i.ci_lo > 0).sum())})",
            "Missed, in / out, τ = 0.5": f"{a.missed_len_in_mean:.3f} / {a.missed_len_out_mean:.3f}",
            "Difference, τ = 0.5": f"{a.missed_len_diff_mean:+.3f} ({int(a.n_diff_ci_above_0)})",
            "Missed, in / out, τ = 0.25": f"{b.missed_len_in_mean:.3f} / {b.missed_len_out_mean:.3f}",
            "Difference, τ = 0.25": f"{b.missed_len_diff_mean:+.3f} ({int(b.n_diff_ci_above_0)})",
            "Coverage difference": f"{c.cov_diff.mean():+.3f} ({int((c.hi < 0).sum())})",
            "Mode": MODE[src],
        })
    a, b = ss05[ss05.source.isin(ORDER)], ss025[ss025.source.isin(ORDER)]
    rows.append({
        "Source": "Mean of 7 sources",
        "IoU in-source": f3(iou.groupby("source").iou_in.mean().mean()),
        "IoU drop": f3(iou.groupby("source").iou_drop.mean().mean()),
        "Missed, in / out, τ = 0.5": f"{a.missed_len_in_mean.mean():.3f} / {a.missed_len_out_mean.mean():.3f}",
        "Difference, τ = 0.5": f"{a.missed_len_diff_mean.mean():+.3f}",
        "Missed, in / out, τ = 0.25": f"{b.missed_len_in_mean.mean():.3f} / {b.missed_len_out_mean.mean():.3f}",
        "Difference, τ = 0.25": f"{b.missed_len_diff_mean.mean():+.3f}",
        "Coverage difference": f"{cov.groupby('source').cov_diff.mean().mean():+.3f}",
        "Mode": "",
    })
    return pd.DataFrame(rows)


def table_pod(shift: dict) -> pd.DataFrame:
    """Per source and tau: a50, a90, a90/95 medians over the seeds in which the
    quantity lies within the longest test crack, with that count; status of
    the held-out a90; a90 inflation where both curves reach a90."""
    rows = []
    for tau in ("0.5", "0.25"):
        d = shift[tau].copy()
        for src in ORDER:
            g = d[d.source == src]
            smax = g.size_max.to_numpy(float)

            def cell(col, within=True):
                v = g[col].to_numpy(float)
                ok = np.isfinite(v) & (v <= smax) if within else np.isfinite(v)
                return f"{np.median(v[ok]):.0f} ({ok.sum()})" if ok.any() else "- (0)"

            infl = g.a90_inflation.dropna()
            rows.append({
                "τ": tau, "Source": src,
                "a50 in": cell("a50_in"), "a50 out": cell("a50_out"),
                "a90 in": cell("a90_in"), "a90 out": cell("a90_out"),
                "a90/95 in": cell("a90_95_in"),
                "a90/95 out": cell("a90_95_out") if "a90_95_out" in g else "- (0)",
                "Held-out fit not converged": int((~g.converged_out).sum()),
                "a90 inflation": (f"{gmean(infl):.2f} ({len(infl)})" if len(infl) else "-"),
            })
    return pd.DataFrame(rows)


def table_width(wsum: pd.DataFrame, wseed: pd.DataFrame) -> pd.DataFrame:
    s = wsum[(wsum.tau == 0.5) & (wsum.w_gt_floor == 3.0)]
    rows = []
    for src in s.sort_values("out_over_in_gmean", ascending=False).source:
        r = s[s.source == src].iloc[0]
        rows.append({
            "Source": src,
            "Matched cracks per seed": f"{r.n_matched_mean:.0f}",
            "Held-out / in-source width": f"{r.out_over_in_gmean:.2f}",
            "Range over seeds": f"{r.out_over_in_min:.2f} to {r.out_over_in_max:.2f}",
            "Seeds above 1 / below 1": f"{int(r.n_ci_above_1)} / {int(r.n_ci_below_1)}",
            "Predicted / annotated, in-source": (
                f"{r.ratio_in_median_mean:.2f}" if src not in ("Volker", "CFD") else "-"),
        })
    return pd.DataFrame(rows)


def table_corr(corr: pd.DataFrame) -> pd.DataFrame:
    name = {"iou_in": "IoU", "cov_in": "Coverage", "mlin_0.5": "Missed length, τ = 0.5",
            "mlin_0.25": "Missed length, τ = 0.25", "iou_drop": "IoU drop",
            "iou_drop_rel": "IoU drop / in-source IoU",
            "mldiff_0.5": "Missed length difference, τ = 0.5",
            "mldiff_0.25": "Missed length difference, τ = 0.25",
            "cov_loss": "Coverage loss"}
    rows = []
    for _, r in corr.iterrows():
        rows.append({
            "In-source measure": name.get(r.in_source, r.in_source),
            "Loss on transfer": name.get(r.transfer_loss, r.transfer_loss),
            "Spearman (p)": f"{h2(r.spearman)} ({h2(r.spearman_p_exact)})",
            "Pearson (p)": f"{h2(r.pearson)} ({h2(r.pearson_p_exact)})",
            "Spearman, single seeds": f"{h2(r.spearman_seed_min)} to {h2(r.spearman_seed_max)}",
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--iou", required=True, type=Path)
    ap.add_argument("--width", required=True, type=Path)
    ap.add_argument("--corr", required=True, type=Path)
    ap.add_argument("--sources", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    inp = {
        "shift_0.5": a.results / "tau0.5" / "shift_length.csv",
        "shift_0.25": a.results / "tau0.25" / "shift_length.csv",
        "seed_summary_0.5": a.results / "tau0.5" / "seed_summary_length.csv",
        "seed_summary_0.25": a.results / "tau0.25" / "seed_summary_length.csv",
        "coverage_summary": a.results / "coverage_summary.csv",
        "iou": a.iou, "corr": a.corr, "sources": a.sources,
        "width_summary": a.width / "width_bias_summary.csv",
        "width_seed": a.width / "width_bias_seed.csv",
    }
    r = {k: pd.read_csv(v) for k, v in inp.items()}
    shift = {"0.5": r["shift_0.5"], "0.25": r["shift_0.25"]}
    tables = {
        "table1_sources": table_sources(r["sources"], r["shift_0.5"]),
        "table2_detection": table_detection(r["seed_summary_0.5"], r["seed_summary_0.25"],
                                            r["iou"], r["coverage_summary"]),
        "table3_pod": table_pod(shift),
        "table4_width": table_width(r["width_summary"], r["width_seed"]),
        "tableA1_correlation": table_corr(r["corr"]),
    }
    text = []
    for k, df in tables.items():
        df.to_csv(a.out / f"{k}.csv", index=False)
        text += [f"## {k}", "", md(df), ""]
    (a.out / "tables.md").write_text("\n".join(text), encoding="utf-8")
    (a.out / "tables_manifest.json").write_text(json.dumps(
        {"script": "src/paper_tables.py",
         "inputs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in inp.items()}},
        indent=1), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
