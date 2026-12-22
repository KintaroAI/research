"""Task 00378. Check reference reindexing and seven-world score accounting."""
import numpy as np
import pytest

import seventh_eval as S


def checkpoints(out):
    ids = np.arange(S.C.vectors.PRIVATE, dtype=np.int64)
    base = np.full(len(ids), -1., np.float32)
    for arm in S.ARMS:
        folder = out/arm
        folder.mkdir()
        routes = {w+"_route":np.full((2, n), 5, np.uint8) for w, n in S.ROWS.items()}
        if arm == "Trade":
            routes["G_route"][1] = 4
        np.savez(folder/"selection.npz", ticks=np.array([0, 500], np.int64), **routes)
        for tick in (0, 500):
            n = 4+int(arm == "Trade" and tick > 0)
            values = np.zeros((n, len(ids)), np.float32)
            values[:, 0] = np.arange(n)
            np.savez(folder/f"slow_{tick}.npz", indices=ids, values=values)
            if n == 5:
                values[4, 0] = 5
            np.savez(folder/f"{tick}.npz", indices=ids, values=values)
    return base


def test_identical_reference_has_fixed_route_code_but_two_output_indices(tmp_path):
    base = checkpoints(tmp_path)
    _, unique, records = S.inventory(tmp_path, base, ticks=(0, 500))
    assert len(unique) == 7 and len(records) == 8
    for (arm, report, tick), (names, key) in records.items():
        assert names[-1] == S.fingerprint(base)
        assert (key["A"] == len(names)-1).all()
        if arm == "Trade" and tick:
            assert len(names) == 6 and (key["G"] == 4).all()
            assert unique[names[4]][0] == (4 if report else 5)
        else:
            assert len(names) == 5 and (key["G"] == 4).all()


def test_unavailable_fifth_vector_cannot_be_selected_as_reference(tmp_path):
    base = checkpoints(tmp_path)
    path = tmp_path/"Full"/"selection.npz"
    with np.load(path) as data:
        routes = dict(data)
    routes["G_route"][0, 0] = 4
    np.savez(path, **routes)
    with pytest.raises(ValueError, match="slot"):
        S.inventory(tmp_path, base, ticks=(0, 500))


def examples(n):
    # Every candidate can answer the ten shared successors. Only one can
    # answer G on the three cells where G differs from D.
    d = np.zeros((896, 16), np.uint8)
    truth = dict(A=d+3, D=d, E=d+4, F=d.copy(), G=d.copy())
    truth["F"][:, :3] = 1
    truth["G"][:, 3:6] = 2
    slots = []
    for i in range(n):
        slot = {w:(np.full(896, n-i, np.float32), t.copy()) for w, t in truth.items()}
        if i != 4:
            slot["G"][1][:, 3:6] = 0
        slot["Discs"] = np.zeros(1024), np.tile([2, 1], (1024, 1))
        slot["Breakout"] = np.zeros(1024), np.zeros((1024, 2, 3), bool)
        slots.append(slot)
    key = {w:np.zeros(n, np.uint8) for w, n in S.ROWS.items()}
    key["G"][::2] = 4
    return slots, key, truth, {}


@pytest.mark.parametrize("n", [5, 6])
def test_counts_disjoint_changes_preserving_every_familiar_readout(n):
    data = examples(n)
    before = S.N.table(*data)
    after = S.table(*data)
    assert after["Key"]["pct"]["G"] == 90.625
    assert after["Key"]["pct"]["G_conflict"] == 50
    assert after["Key"]["pct"]["D_on_G"] == 100
    assert after["Key"]["DG"] == 1344 and after["Key"]["DFG"] == 4032
    assert after["Key"]["pct"]["FG"] == after["Key"]["pct"]["DFG"] == 75
    assert after["Auto"]["DG"] == (2688 if n == 5 else 0)
    assert after["Fifth"]["DG"] == 2688 and after["Fifth"]["DFG"] == 5376
    for name, row in after.items():
        if name != "Copy":
            del row["choice"]["G"]
            for k in ("DG", "FG", "DFG"):
                del row[k]
            for k in ("G", "G_conflict", "D_on_G", "DG", "FG", "DFG"):
                del row["pct"][k]
    assert after == before


def test_three_way_hits_require_d_even_on_the_f_changes():
    data = examples(5)
    data[0][0]["D"][1][:, :3] = 1
    scored = S.table(*data)["Key"]
    assert scored["DG"] == 1344 and scored["FG"] == 4032
    assert scored["DFG"] == 1344


def test_rejects_a_shared_f_g_change():
    data = examples(5)
    data[2]["G"][:, [0, 3]] = data[2]["G"][:, [3, 0]]
    with pytest.raises(ValueError, match="conflict"):
        S.table(*data)
