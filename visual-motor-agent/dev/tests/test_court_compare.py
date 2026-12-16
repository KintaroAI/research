import json

import pytest

import court_compare as C


def record(value, label):
    return dict(mean=[value, value + .02], delta=[[value, value + .02]]*4,
                verdict=label, omissions=[label]*5+["unresolved"])


def test_join_by_comparison_and_offset():
    court = {"Mask minus Eight ball +8": record(.04, "ahead"),
             "Mask minus Eight ball +16": record(-.05, "behind")}
    discs = {"Mask minus Eight food +16": record(.01, "unresolved"),
             "Mask minus Eight centre +8": record(.31, "ahead"),
             "Mask minus Eight food +8": record(-.11, "behind")}
    table = C.compare(court, discs)
    assert "| +8 | -10.00 | behind (5/6) | +5.00 | ahead (5/6) |" in table
    assert "| +16 | +2.00 | unresolved (6/6) | -4.00 | behind (5/6) |" in table
    court.pop("Mask minus Eight ball +8")
    with pytest.raises(ValueError):
        C.compare(court, discs)


def test_compare_gap_decisions(tmp_path):
    court, discs = tmp_path/"court", tmp_path/"discs"
    for root, kind in ((court, "ball"), (discs, "food")):
        root.mkdir()
        for prefix, tick in (("", "+8"), ("probe_", "gap 32")):
            path = root / (prefix+"decisions.json")
            path.write_text(json.dumps({f"Carry minus Recent {kind} {tick}": record(.01,"unresolved")}))
    assert "gap 32" in C.report(court, discs)
    broken = record(.25, "ahead")
    broken["mean"] = [.1, .2]
    with pytest.raises(ValueError):
        C.read({"A minus B ball +16": broken}, "ball")
