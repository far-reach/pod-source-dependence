"""Split integrity on a synthetic index: grouping, leave-out exclusion, shared tests."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splits import partition, make_splits, verify   # noqa: E402


def fake_index():
    rows = []
    for s, n_par, per in [("A", 30, 4), ("B", 50, 1), ("C", 12, 9), ("SDNET2018", 10, 5)]:
        for p in range(n_par):
            for k in range(per):
                rows.append({"image_id": f"{s}_{p}_{k}", "source": s,
                             "parent": f"{s}:{p}", "img": "i", "gt": "g"})
    for p in range(20):   # a training-only fragmenting source
        rows.append({"image_id": f"Rissbilder_{p}", "source": "Rissbilder",
                     "parent": f"Rissbilder:{p}", "img": "i", "gt": "g"})
    return pd.DataFrame(rows)


def test_splits_clean_and_deterministic():
    df = fake_index()
    p1, p2 = partition(df), partition(df)
    assert p1.equals(p2)
    sp = make_splits(p1)
    assert verify(p1, sp) == []
    assert "leave_out_SDNET2018" not in sp and "leave_out_Rissbilder" not in sp
    assert (p1[p1.source.isin(["SDNET2018", "Rissbilder"])].role != "test").all()
    assert set(sp) == {"all_sources", "leave_out_A", "leave_out_B", "leave_out_C"}
    for s in "ABC":
        frac = (p1[p1.source == s].role == "test").mean()
        assert 0.1 < frac < 0.3


def test_verify_catches_leaks():
    df = fake_index()
    part = partition(df)
    sp = make_splits(part)
    # leak 1: held-out source image in training
    leak = sp["leave_out_A"]["test"][0]
    sp["leave_out_A"]["train"].append(leak)
    errs = verify(part, sp)
    assert any("appears in train" in e for e in errs)
    # leak 2: a parent split across roles
    part2 = part.copy()
    i = part2.index[(part2.source == "C")][0]
    part2.loc[i, "role"] = "test" if part2.loc[i, "role"] != "test" else "train"
    assert any("more than one role" in e for e in verify(part2, make_splits(part2)))
