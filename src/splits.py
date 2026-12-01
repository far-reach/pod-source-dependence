"""
Build the in-source and leave-one-source-out splits from index/sources.csv.

One partition, made once: inside every source, parent photographs are shuffled
with the study seed and assigned to train / val / test (default 70 / 10 / 20 of
images). Every model split is then a selection from that partition, so:

  all_sources.json         condition in_source. Trains on the train part of
                           every source, selects on the val part of every
                           source, and is tested on the test part of each
                           rotated source.
  leave_out_<S>.json       condition held_out for S. Trains and selects on
                           the train / val parts of every source except S, and
                           is tested on the SAME test images of S as the
                           in-source model, so both POD curves are fitted on
                           identical cracks. `test_all` additionally lists all
                           of S (secondary, more targets).

POD sources (held out in turn): Crack500, DeepCrack, Masonry, GAPS384,
Ceramic, Volker, CFD. Training-only sources: SDNET2018 (no crack pixels),
CrackTree200 and Rissbilder (one brush width, heavy fragmentation; never used
to measure POD). Training-only sources get no test part: their parents are
split 85 / 15 into train / val, and they are in every training set.

The leave-S-out model sees less training data than the all-sources model. That
is inherent to leave-one-out and is reported with the image counts.

`verify` is run on every build and fails loudly on: a parent in two roles, any
image of S in the training or validation set of leave_out_<S>, a test set that
differs between the two conditions, or a duplicated image.

    python src/splits.py --sources index/sources.csv --out splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261126
FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}
FRACTIONS_TRAIN_ONLY = {"train": 0.85, "val": 0.15, "test": 0.0}
POD_SOURCES = ("Crack500", "DeepCrack", "Masonry", "GAPS384", "Ceramic",
               "Volker", "CFD")
TRAIN_ONLY = ("SDNET2018", "CrackTree200", "Rissbilder")


def partition(df: pd.DataFrame, seed: int = SEED,
              fractions: dict = FRACTIONS,
              train_only=TRAIN_ONLY) -> pd.DataFrame:
    """Assign every parent photograph of every source to one role."""
    rng = np.random.default_rng(seed)
    out = []
    for src in sorted(df["source"].unique()):
        d = df[df["source"] == src]
        frac = FRACTIONS_TRAIN_ONLY if src in train_only else fractions
        sizes = d.groupby("parent").size()
        parents = np.array(sorted(sizes.index))
        rng.shuffle(parents)
        n = len(d)
        target_test = frac["test"] * n
        target_val = frac["val"] * n
        role, got = {}, {"test": 0, "val": 0}
        for p in parents:
            k = int(sizes[p])
            if target_test > 0 and got["test"] + k / 2 <= target_test:
                role[p] = "test"; got["test"] += k
            elif got["val"] + k / 2 <= target_val:
                role[p] = "val"; got["val"] += k
            else:
                role[p] = "train"
        out.append(d.assign(role=d["parent"].map(role)))
    return pd.concat(out).sort_values("image_id").reset_index(drop=True)


def _items(d: pd.DataFrame) -> list[dict]:
    return [{"image_id": r.image_id, "img": r.img, "gt": r.gt,
             "source": r.source, "parent": r.parent} for r in d.itertuples()]


def make_splits(part: pd.DataFrame, train_only=TRAIN_ONLY,
                rotate=None) -> dict[str, dict]:
    rotate = sorted(rotate or [s for s in part["source"].unique()
                               if s not in train_only])
    overlap = set(rotate) & set(train_only)
    if overlap:
        raise ValueError(f"training-only sources cannot be rotated: {overlap}")
    splits = {}
    test_rot = part[(part["role"] == "test") & part["source"].isin(rotate)]
    splits["all_sources"] = {
        "name": "all_sources", "condition": "in_source",
        "held_out_source": None,
        "train": _items(part[part["role"] == "train"]),
        "val": _items(part[part["role"] == "val"]),
        "test": _items(test_rot),
    }
    for s in rotate:
        keep = part[part["source"] != s]
        splits[f"leave_out_{s}"] = {
            "name": f"leave_out_{s}", "condition": "held_out",
            "held_out_source": s,
            "train": _items(keep[keep["role"] == "train"]),
            "val": _items(keep[keep["role"] == "val"]),
            "test": _items(part[(part["source"] == s)
                                & (part["role"] == "test")]),
            "test_all": _items(part[part["source"] == s]),
        }
    return splits


def verify(part: pd.DataFrame, splits: dict[str, dict]) -> list[str]:
    errs = []
    if part["image_id"].duplicated().any():
        errs.append("duplicate image_id in partition")
    multi = part.groupby("parent")["role"].nunique()
    if (multi > 1).any():
        errs.append(f"parents in more than one role: {list(multi[multi > 1].index)[:5]}")
    allsrc = splits["all_sources"]
    for name, sp in splits.items():
        ids = {r: {i["image_id"] for i in sp[r]} for r in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if ids[a] & ids[b]:
                errs.append(f"{name}: {a} and {b} share images")
        s = sp["held_out_source"]
        if s is None:
            continue
        for r in ("train", "val"):
            if any(i["source"] == s for i in sp[r]):
                errs.append(f"{name}: held-out source {s} appears in {r}")
        same = {i["image_id"] for i in allsrc["test"] if i["source"] == s}
        if same != ids["test"]:
            errs.append(f"{name}: test set differs from in-source test of {s}")
        in_train = {i["image_id"] for i in allsrc["train"]}
        par_test = set(part.loc[part["image_id"].isin(ids["test"]), "parent"])
        par_train = set(part.loc[part["image_id"].isin(in_train), "parent"])
        if par_test & par_train:
            errs.append(f"{name}: test parents also in in-source training")
    return errs


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build split files")
    ap.add_argument("--sources", default=Path("index/sources.csv"), type=Path)
    ap.add_argument("--out", default=Path("splits"), type=Path)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.sources)
    part = partition(df, seed=args.seed)
    splits = make_splits(part, rotate=list(POD_SOURCES))
    errs = verify(part, splits)
    if errs:
        raise SystemExit("split verification FAILED:\n  " + "\n  ".join(errs))

    args.out.mkdir(parents=True, exist_ok=True)
    part[["image_id", "source", "parent", "role"]].to_csv(
        args.out / "partition.csv", index=False, lineterminator="\n")
    manifest = {"seed": args.seed, "fractions": FRACTIONS,
                "fractions_train_only": FRACTIONS_TRAIN_ONLY,
                "pod_sources": list(POD_SOURCES),
                "train_only": list(TRAIN_ONLY),
                "sources_csv_sha256": sha256_bytes(args.sources.read_bytes()),
                "files": {}}
    for name, sp in splits.items():
        b = (json.dumps(sp, indent=1) + "\n").encode()
        (args.out / f"{name}.json").write_bytes(b)
        manifest["files"][f"{name}.json"] = {
            "sha256": sha256_bytes(b),
            **{r: len(sp[r]) for r in ("train", "val", "test")}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1)
                                            + "\n", encoding="utf-8")

    tab = (part.groupby(["source", "role"]).size().unstack(fill_value=0)
           [["train", "val", "test"]])
    tab["parents"] = part.groupby("source")["parent"].nunique()
    print(tab.to_string())
    print()
    for name, m in manifest["files"].items():
        print(f"{name:28s} train {m['train']:5d}  val {m['val']:4d}  "
              f"test {m['test']:5d}")
    print("verification passed")


if __name__ == "__main__":
    main()
