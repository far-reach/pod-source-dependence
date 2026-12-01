"""
Recover source and parent photograph for every CrackSeg9k image.

CrackSeg9k (Harvard Dataverse doi:10.7910/DVN/EGIEBY, V4) ships flat folders,
but every filename keeps the constituent dataset as a prefix and, for tiled
sources, the parent photograph and crop offsets. The rules below map all 9,159
files to exactly one source; the per-source counts equal Table 1 of the
CrackSeg9k paper (arXiv:2208.13054), where the "noncrack" files are the
SDNET2018 non-crack images.

The parent photograph is the grouping unit for every split: crops of one photo
never land on both sides of a train/test boundary. Two parent rules are
assumptions, not documented by the source datasets, and are flagged in the
`parent_rule` column:
  Masonry   : files a_<i>_<j> are grouped by a_<i>
  DeepCrack : files <id>-<k> are grouped by <id>
Both err on the side of larger groups, which can only make a split stricter.

Run:
    python src/sources.py --data-root <...>/crackseg9k/extracted --out index/sources.csv
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

MASK_DIR = "Final-Dataset-Vol1/Final_Masks/Masks"
IMAGE_DIRS = ("Final-Dataset-Vol1/Images", "Final-Dataset-Vol2/Images-2")

# (source, regex on file stem, parent template, parent rule)
RULES = [
    ("Crack500", r"^CRACK500_(\d{8}_\d{6})_\d+_\d+$", r"\1", "documented"),
    ("Crack500", r"^CRACK500_(IMG_\d+)_\d+_\d+$", r"\1", "documented"),
    ("Rissbilder", r"^Rissbilder_for_Florian_(9S6A\d+)_\d+_\d+_\d+_\d+$",
     r"\1", "documented"),
    ("SDNET2018", r"^noncrack_noncrack_concrete_wall_(\d+)_\d+$", r"wall_\1",
     "documented"),
    ("Volker", r"^Volker_(DSC\d+)_\d+_\d+_\d+_\d+$", r"\1", "documented"),
    ("GAPS384", r"^GAPS384_((?:train|test)_\d+)_\d+_\d+$", r"\1",
     "documented"),
    ("DeepCrack", r"^DeepCrack_(\d+)(?:-\d+)?$", r"\1", "assumed"),
    ("DeepCrack", r"^DeepCrack_(IMG_?\d+)(?:-\d+)?$", r"\1", "assumed"),
    ("DeepCrack", r"^DeepCrack_(7Q3A\d+)(?:-\d+)?$", r"\1", "assumed"),
    ("CrackTree200", r"^cracktree200_(\d+)$", r"\1", "one_per_image"),
    ("CFD", r"^CFD_(\d+)$", r"\1", "one_per_image"),
    ("Ceramic", r"^Ceramic_(\d+)$", r"\1", "one_per_image"),
    ("Masonry", r"^([abcdh]_\d+)_\d+$", r"\1", "assumed"),
]

# counts from CrackSeg9k Table 1; a mismatch means the download changed
EXPECTED = {"Masonry": 240, "CFD": 118, "CrackTree200": 175, "Volker": 427,
            "DeepCrack": 443, "Ceramic": 100, "SDNET2018": 1411,
            "Rissbilder": 2736, "Crack500": 3126, "GAPS384": 383}


def parse(stem: str) -> tuple[str, str, str]:
    hits = [(s, re.sub(rx, tpl, stem), rule)
            for s, rx, tpl, rule in RULES if re.match(rx, stem)]
    if len(hits) != 1:
        raise ValueError(f"{stem}: {len(hits)} source rules match")
    return hits[0]


def build(data_root: Path, fg_threshold: int = 127) -> pd.DataFrame:
    mask_dir = data_root / MASK_DIR
    where = {}
    for d in IMAGE_DIRS:
        for p in (data_root / d).iterdir():
            if p.name in where:
                raise ValueError(f"duplicate image name {p.name}")
            where[p.name] = d
    rows = []
    for m in sorted(mask_dir.iterdir()):
        if m.name not in where:
            raise ValueError(f"mask without image: {m.name}")
        src, parent, rule = parse(m.stem)
        a = np.asarray(Image.open(m).convert("L"))
        rows.append({
            "image_id": m.stem,
            "source": src,
            "parent": f"{src}:{parent}",
            "parent_rule": rule,
            "img": f"{where[m.name]}/{m.name}",
            "gt": f"{MASK_DIR}/{m.name}",
            "height": a.shape[0], "width": a.shape[1],
            "fg_px": int((a > fg_threshold).sum()),
            "gt_sha256": hashlib.sha256(m.read_bytes()).hexdigest(),
        })
    if len(rows) != len(where):
        raise ValueError(f"{len(where)} images but {len(rows)} masks")
    df = pd.DataFrame(rows)
    counts = df["source"].value_counts().to_dict()
    if counts != EXPECTED:
        raise ValueError(f"per-source counts differ from Table 1: {counts}")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build index/sources.csv")
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out", default=Path("index/sources.csv"), type=Path)
    args = ap.parse_args(argv)
    df = build(args.data_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, lineterminator="\n")
    summ = df.groupby("source").agg(images=("image_id", "size"),
                                    parents=("parent", "nunique"),
                                    empty_masks=("fg_px", lambda v: int((v == 0).sum())),
                                    parent_rule=("parent_rule", "first"))
    print(summ.to_string())
    print(f"total {len(df)} images, {df['source'].nunique()} sources, "
          f"{df['parent'].nunique()} parent photographs")


if __name__ == "__main__":
    main()
