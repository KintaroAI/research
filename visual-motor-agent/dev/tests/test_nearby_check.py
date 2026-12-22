"""Task 00354. Verify neighbor conflicts, weak matches and assignment-only changes."""
import numpy as np

import nearby_check as N


def test_neighbor_matches_d_on_thirteen_letters_and_final_board():
    successor = N.rule()
    histories, targets = N.questions(successor)
    d, _, _, dt, _ = N.X.letters("D")
    np.testing.assert_array_equal(histories[:, -1], d.reshape(896, 24, 16)[:, -1])
    assert np.count_nonzero(successor != N.X.NEXT) == 3
    assert ((targets != np.tile(N.G.IDS[dt], (7, 1))).sum(1) == 3).all()


def test_changed_cells_require_both_answers_on_the_same_cell():
    d = np.zeros((896, 16), int)
    f = d.copy()
    f[:, :3] = 1
    old = d.copy()
    new = f.copy()
    old[:, 0] = 1
    new[:, 1] = 0
    pct, count = N.joint(old, new, {"D": d, "F": f})
    assert count == 896 and pct["DF"] == 100/3
    assert pct["D_common"] == 100 and pct["F"] == 93.75
    assert np.isclose(pct["D_conflict"], 200/3)
    assert np.isclose(pct["F_conflict"], 200/3)


def test_nonconsecutive_admissions_can_move_d_without_training_it():
    writes = np.full(1000, 3, np.uint8)
    writes[:12] = 0
    raw = np.full(1000, 255, np.uint8)
    raw[:12] = 1
    raw[[35, 47, 500, 501, 630]] = 2
    record = dict(writes=writes, chosen=raw, rescued=np.zeros(1000, bool))
    report = N.coverage(np.zeros(54, np.uint8), record, 1000)
    assert report["pure"]["accepted"] == 5 and report["pure"]["longest"] == 2
    assert report["pure"]["keys"] == [0, 0, 5, 0] and not any(report["pure"]["writes"])
    assert report["within_board"]["accepted"] == 3 and report["board_change"]["accepted"] == 2
    assert report["mixed"]["discarded"] == 12 and report["inherited_tail"]["committed"] == 32
    assert N.coverage(np.zeros(54, np.uint8), record, 0)["pure"]["longest"] == 0


def test_admission_and_retention_must_both_pass_screen():
    row = dict(Key=dict(pct=dict(joint=70, D=85, E=85, Discs=50, D_conflict=65, F_conflict=20, DF=0)),
               pure=dict(writes=[0, 0, 0], committed=0), paddle=70)
    rows = {"0": dict(Key=dict(pct=dict(D_conflict=85))), "6000": row}
    assert not N.decide(rows)["proceed"] and N.decide(rows)["protection_only"]
    row["pure"] = dict(writes=[0, 160, 0], committed=128)
    assert N.decide(rows)["proceed"]
    row["Key"]["pct"]["D_conflict"] = 64.9
    assert not N.decide(rows)["proceed"]
    row["Key"]["pct"].update(D_conflict=70, F_conflict=19)
    assert not N.decide(rows)["proceed"]


def test_only_isolated_weak_reader_bypasses_familiar_base():
    record = dict(sums=np.eye(4)[None]*64, counts=np.full((1, 4), 64),
                  high=np.array([[0, 64, 64, 64]]), mapping=np.array([[3, 0, 1, 2]], np.uint8))
    queries = np.array([[.2, 0, .6, 0], [.31, 0, .6, 0], [.2, 0, .48, 0]])
    N.lookup(record, queries)
    np.testing.assert_array_equal(record["F_route"], [[1, 3, 3]])
    np.testing.assert_array_equal(record["original_F_route"], [[3, 3, 3]])
