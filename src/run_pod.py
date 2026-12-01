"""
Turn finished training runs into POD results.

Reads every <runs>/<run>/manifest.json written by seg_train.py, pairs each
test image's GT mask with the run's predicted mask, and scores every GT crack
instance. In-source rows come from the all_sources model on T_S; held-out rows
from leave_out_<S> on the same T_S. Each crack is scored once; hits for every tau are re-derived from the exact
pixel counts. Both tau values (0.5 and 0.25) were fixed in the protocol before
any model was trained, and both are standard output. Outputs:

  targets.csv          one row per GT crack instance per run (size, covered
                       pixels, coverage); tau-free
  tau<t>/shift_length.csv   PRIMARY: per (arch, seed, source) within-source
                       shift, size = length_px, all POD sources: missed-length
                       ratio AND absolute difference, each with a paired CI
  tau<t>/shift_width.csv    SECONDARY: size = width_px, WIDTH_SOURCES only
  tau<t>/average_*.csv across sources per (arch, seed)
  tau<t>/seed_summary_*.csv per source over seeds (mean, sd, geometric mean,
                       counts of seeds with CI past the null); summaries of
                       per-seed fits, never a pooled fit
  tau_compare_length.csv    both tau side by side per source
  coverage_summary.csv / coverage_by_size.csv / coverage_curve.csv
                       threshold-free: per-crack coverage, in-source vs
                       held-out, overall, by size bin within each source, and
                       missed length as a function of tau
  completeness.txt     which (arch, seed) run sets are incomplete
  settings.json

Sizes are in each source's resized-pixel units. Nothing is pooled across
sources. Run once per joining setting, e.g. --link-radius 3 and 0.
--final refuses to run unless every (arch, seed) has all eight runs and, with
--expect-seeds N, every architecture has N seeds.

    python src/run_pod.py --runs <runs dir> --data-root <...> --out results/pod
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiment import (collect_targets, source_shift, average_shift,
                        apply_tau, coverage_shift, tau_compare, TAUS,
                        seed_summary, check_complete,
                        POD_SOURCES, WIDTH_SOURCES)
from width import LINK_RADIUS


def engine_manifest(runs: Path, data_root: Path, split_dir: Path) -> pd.DataFrame:
    rows = []
    for mf in sorted(runs.glob("*/manifest.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        split = json.loads((split_dir / m["split_file"]).read_text(encoding="utf-8"))
        arch = f"{m['args']['arch']}-{m['args']['encoder']}"
        test = split["test"][: m["limit"]] if m.get("limit") else split["test"]
        for it in test:
            rows.append({
                "image_id": it["image_id"],
                "gt_path": str(data_root / it["gt"]),
                "pred_path": str(mf.parent / "preds" / f"{it['image_id']}.png"),
                "source": it["source"],
                "parent": it["parent"],
                "condition": split["condition"],
                "arch": arch,
                "seed": int(m["args"]["seed"]),
                "run": m["run_name"],
            })
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="POD from finished runs")
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--splits", default=Path("splits"), type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tau", type=float, nargs="+", default=list(TAUS))
    ap.add_argument("--min-area", type=int, default=10)
    ap.add_argument("--link-radius", type=int, default=LINK_RADIUS)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--final", action="store_true",
                    help="refuse an incomplete run set (final tables only)")
    ap.add_argument("--expect-seeds", type=int, default=None,
                    help="number of seeds every architecture must have")
    args = ap.parse_args(argv)

    man = engine_manifest(args.runs, args.data_root, args.splits)
    if man.empty:
        raise SystemExit(f"no finished runs under {args.runs}")
    missing = [p for p in man["pred_path"] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} predicted masks missing, e.g. {missing[0]}")
    probs = check_complete(man)
    if args.expect_seeds:
        for arch, g in man.groupby("arch"):
            n = g["seed"].nunique()
            if n != args.expect_seeds:
                probs.append(f"{arch}: {n} seeds present, {args.expect_seeds} expected")
    if probs and args.final:
        raise SystemExit("incomplete run set:\n  " + "\n  ".join(probs))

    args.out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(man["seed"].unique())
    (args.out / "completeness.txt").write_text(
        f"seeds: {', '.join(map(str, seeds))}\n"
        + ("complete\n" if not probs else "INCOMPLETE\n" + "\n".join(probs) + "\n"),
        encoding="utf-8")
    print(f"seeds {seeds}; " + ("complete" if not probs else f"INCOMPLETE: {probs}"))

    t = collect_targets(man, tau=min(args.tau), min_area=args.min_area,
                        link_radius=args.link_radius)
    t = t.drop(columns=["hit"])
    t["coverage"] = (t["covered_px"] / t["area_px"]).round(4)
    t.to_csv(args.out / "targets.csv", index=False, lineterminator="\n")

    summ, by_size, curve = coverage_shift(t, sources=POD_SOURCES,
                                          n_boot=args.n_boot)
    for name, df in (("summary", summ), ("by_size", by_size), ("curve", curve)):
        df.to_csv(args.out / f"coverage_{name}.csv", index=False,
                  lineterminator="\n")

    shifts = {}
    for tau in args.tau:
        tt = apply_tau(t, tau)
        d = args.out / f"tau{tau:g}"
        d.mkdir(exist_ok=True)
        for name, size_col, srcs in (("length", "length_px", POD_SOURCES),
                                     ("width", "width_px", WIDTH_SOURCES)):
            sh = source_shift(tt, size_col=size_col, weight_col="length_px",
                              sources=srcs, n_boot=args.n_boot)
            if sh.empty:
                continue
            if name == "length":
                shifts[tau] = sh
            sh.to_csv(d / f"shift_{name}.csv", index=False, lineterminator="\n")
            av = average_shift(sh)
            av.to_csv(d / f"average_{name}.csv", index=False,
                      lineterminator="\n")
            ss = seed_summary(sh, summ if name == "length" else None)
            ss.to_csv(d / f"seed_summary_{name}.csv", index=False,
                      lineterminator="\n")
            print(f"== tau {tau:g} {name} ==")
            print(av.to_string())
            print(ss.to_string())
    if shifts:
        tc = tau_compare(shifts)
        tc.to_csv(args.out / "tau_compare_length.csv", index=False,
                  lineterminator="\n")
    (args.out / "settings.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
