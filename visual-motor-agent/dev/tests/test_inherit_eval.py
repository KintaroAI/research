"""Check F common cells, the forced route and readout parity with vm-00340."""
import numpy as np
import pytest

import inherit_eval as I


def examples(n):
    d = np.zeros((896, 16), np.uint8)
    f = d.copy()
    f[:, :3] = 1
    truth = dict(D=d, F=f, E=d+2, A=d+3)
    slots = []
    for i in range(n):
        loss = np.full(896, 4-i, np.float32)
        slot = {w: (loss, target.copy()) for w, target in truth.items()}
        if i != 1:
            slot["D"][1][:, :3] = 1
        if i != 3:
            slot["F"][1][:, :3] = 0
        else:
            slot["F"][1][:, 3] = 1
        slot["Discs"] = np.zeros(1024), np.tile([2, 1], (1024, 1))
        slot["Breakout"] = np.zeros(1024), np.zeros((1024, 2, 3), bool)
        slots.append(slot)
    key = {w: np.full(size, 1, np.uint8) for w, size in I.R.ROWS.items()}
    key["F"][::2] = 3
    return slots, key, truth, {}


@pytest.mark.parametrize("n", [4, 5])
def test_retains_original_metrics_and_measures_thirteen_common_cells(n):
    data = examples(n)
    before = I.N.table(*data)
    after = I.table(*data)
    assert ("ForcedF" in after) == (n == 5)
    assert after["Key"]["pct"]["F_common"] == 100*(25/26)
    assert after["Fourth"]["pct"]["F_common"] == 100*(12/13)
    assert after["Auto"]["pct"]["F_common"] == (100*(12/13) if n == 4 else 100.)
    assert after["Key"]["DF"] == 1344
    assert after["Copy"] == {}
    after.pop("ForcedF", None)
    for method, row in after.items():
        if method != "Copy":
            del row["pct"]["F_common"]
    assert after == before


def test_force_f_only_preserves_ordinary_d_choice():
    rows = I.table(*examples(5))
    diagnostic = rows["ForcedF"]
    assert diagnostic["choice"]["F"] == [0, 0, 0, 896, 0]
    for w in I.R.ROWS:
        if w != "F":
            assert diagnostic["choice"][w] == rows["Key"]["choice"][w]
    assert diagnostic["pct"]["F_common"] == rows["Fourth"]["pct"]["F_common"]
    assert diagnostic["DF"] == 2688 and diagnostic["pct"]["DF"] == 100
    assert rows["Fourth"]["DF"] == 0


def test_initialization_variants_share_forecasts_without_losing_their_slots(tmp_path):
    ids = np.arange(I.C.vectors.PRIVATE, dtype=np.int64)
    frozen = np.zeros(len(ids), np.float32)
    events = np.zeros(44, bool)
    events[-1] = True
    routes = {w+"_route": np.zeros((2, n), np.uint8) for w, n in I.R.ROWS.items()}
    for i, arm in enumerate(I.ARMS):
        folder = tmp_path/arm
        folder.mkdir()
        np.savez(folder/"selection.npz", ticks=[0, 44], split=events, **routes)
        values = np.zeros((4, len(ids)), np.float32)
        values[:, 0] = [1, 2, 3, 0 if arm == "Base" else 2]
        for prefix in ("", "slow_"):
            np.savez(folder/f"{prefix}0.npz", indices=ids, values=values[:3])
        np.savez(folder/"slow_44.npz", indices=ids, values=values)
        values[3, 0] = 4+i
        np.savez(folder/"44.npz", indices=ids, values=values)
    _, unique, rec = I.inventory(tmp_path, I.ARMS, [0, 44], frozen)
    assert len(unique) == 7 and len(rec) == 12
    for arm in I.ARMS:
        permanent = rec[arm, "permanent_", 44][0]
        assert permanent[3] == permanent[4 if arm == "Base" else 1]
        assert permanent[3] != rec[arm, "", 44][0][3]
    routes["F_route"][1, 3] = 2
    np.savez(tmp_path/"Base"/"selection.npz", ticks=[0, 44], split=events, **routes)
    with pytest.raises(AssertionError):
        I.inventory(tmp_path, I.ARMS, [44], frozen)
