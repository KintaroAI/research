"""Task 00357. Check inherited state, retrieval controls and differences on committed scores."""
import numpy as np

import inherit_check as I


def test_initialization_contrasts_change_only_one_component():
    parent = np.arange(8, dtype=np.float32), np.ones((2, 8), np.float32), np.int64(92345)
    base = np.zeros_like(parent[0])
    full, values, bare = (I.seed(a, parent, base) for a in I.ARMS)
    np.testing.assert_array_equal(full[0], values[0])
    np.testing.assert_array_equal(bare[0], base)
    assert full[2] == 92345 and full[1].all()
    for child in (values, bare):
        assert child[2] == 0 and not child[1].any()
        np.testing.assert_array_equal(child[1], np.zeros_like(parent[1]), strict=True)


def test_forcing_f_keeps_d_key_and_common_letters_ignore_conflicts(monkeypatch):
    d = np.zeros((896, 16), np.uint8)
    f = d.copy()
    f[:, :3] = 1
    slots = [dict(F=(np.full(896, i), d.copy())) for i in range(5)]
    slots[3]["F"][1][:] = f
    slots[3]["F"][1][:, 5] = 1
    keys = dict(D=np.ones(896, np.uint8), F=np.zeros(896, np.uint8))

    def routed(entries, key, truth, copy):
        def one():
            return dict(pct={}, d=int(key["D"][0]), f=int(key["F"][0]))
        return {name: one() for name in ("Key", "Auto", *I.Q.FORCED[:len(entries)])}

    monkeypatch.setattr(I.N, "scores", routed)
    before = I.score(slots[:4], keys, dict(D=d, F=f), {})
    assert "ForcedF" not in before
    result = I.score(slots, keys, dict(D=d, F=f), {})
    assert result["ForcedF"]["d"] == result["Key"]["d"] == 1
    assert result["ForcedF"]["f"] == 3 and result["Key"]["f"] == 0
    assert result["Key"]["pct"]["F_common"] == 100
    assert np.isclose(result["ForcedF"]["pct"]["F_common"], 100*12/13)


def results(late=60):
    rows = {}
    for t in I.TICKS:
        pct = dict(DF=late if t >= 500 else 59, D_conflict=89 if not t else 87,
                   joint=60, D=80, E=80, Discs=45)
        r = rows[str(t)] = dict(Key=dict(pct=pct, paddle=dict(n=10, hits=7)))
        if t:
            r["ForcedF"] = dict(pct=dict(DF=late if t >= 100 else 59))
    return rows


def test_crossing_does_not_replace_late_floors():
    rows = results()
    verdict = I.verdict(rows)
    assert verdict["passed"] and verdict["first"] == 500 and verdict["forced_first"] == 100
    rows["6000"]["Key"]["pct"].update(D_conflict=86, DF=59, joint=58, E=79, Discs=44, D=77)
    rows["6000"]["Key"]["paddle"]["hits"] = 6
    assert set(I.verdict(rows)["failed"]) == {"D_conflict", "DF", "joint", "E", "D", "Discs", "paddle"}
    assert I.verdict(results(59))["first"] is None


def test_material_effect_requires_five_points_permanent_at_250():
    data = {}
    for name, df in zip(I.ARMS, (45, 50, 46), strict=True):
        slow = results()
        slow["250"]["Key"]["pct"]["DF"] = df
        data[name] = dict(rows=results(), permanent=slow)
    effects = I.effects(data)
    optimizer = effects["Full_minus_Values"]
    values = effects["Values_minus_Base"]
    assert optimizer["rows"]["250"]["DF"] == 0 and optimizer["change_250"] == -5
    assert optimizer["material"] and not values["material"] and values["change_250"] == 4
