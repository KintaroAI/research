"""Task 00372. Evidence buffers, writer clocks and route comparison tests."""
import numpy as np

import presplit_check as P


def bank():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 64, 64, 64]], np.int64),
                mapping=np.array([[3, 0, 1, 2]], np.uint8), chosen=np.ones(31, np.uint8))


def observe(rows, ticks):
    return P.route(np.eye(6)[rows], np.ones(len(rows), bool), bank(), ticks)[0]


def test_held_first_half_only_and_no_early_visibility():
    r = observe([1]*128, (0, 32, 63, 64, 65, 127, 128))
    np.testing.assert_array_equal(r["age"], [0, 32, 63, 0, 1, 63, 0])
    np.testing.assert_array_equal(r["flags"], [0, 32, 32, 0, 1, 32, 0])
    np.testing.assert_array_equal(r["work"][:, 1], r["flags"])
    np.testing.assert_array_equal(r["counts"][:, 1], [64, 64, 64, 96, 96, 96, 128])
    np.testing.assert_array_equal(np.flatnonzero(r["promoted"]), [63, 127])
    np.testing.assert_array_equal(r["incorporated"], np.arange(128) % 64 < 32)
    assert not r["pending"].any() and not r["agreement_sum"].any()


def test_first_refusal_reuses_a_fully_held_writer_sum_without_contamination():
    r = observe([1]*63+[4]*95, (0, 63, 64, 94, 95, 126, 158))
    assert r["counts"][-1, 1] == 64
    assert not r["work"][2].any() and r["agreement_sum"][2, 4] == 1
    assert r["waiting"][3] == 31 and r["agreement_sum"][3].sum() == 31
    assert r["split"][94] and r["agreement"][94] == 1
    assert r["pending_flags"][5] == 31 and r["counts"][-1, 4] == 32
    assert r["incorporated"].sum() == 32


def test_abandoned_request_and_writer_gate_before_new_sum():
    r = observe([4]*31+[1]*95, (0, 31, 32, 62, 63, 126))
    np.testing.assert_array_equal(r["waiting"], [0, 31, 0, 0, 0, 0])
    np.testing.assert_array_equal(r["age"], [0, 0, 0, 0, 1, 0])
    assert not r["split"].any() and not r["agreement_sum"][2:].any()
    assert r["counts"][-1, 1] == 96 and r["incorporated"].sum() == 32


def test_old_idle_id_is_distinct_from_base_readout():
    x = dict(writes=np.array([3, 1, 0], np.uint8), cede=np.zeros(3, bool),
             D_route=np.array([[3, 0]], np.uint8))
    current = P.normalize(x)
    np.testing.assert_array_equal(current["writes"], [4, 1, 0])
    np.testing.assert_array_equal(current["D_route"], [[3, 0]])


def test_fallback_difference_is_separate_from_actual_route_change():
    r = observe([1]*64, (0, 64))
    r["D_route"] = np.zeros((2, 4), np.uint8)
    r["original_D_route"] = r["D_route"].copy()
    other = {k: np.copy(v) for k, v in r.items()}
    other["rescued"][3] = True
    other["original_D_route"][1, 3] = 1
    diff = P.compare(other, r, ("D",))
    assert diff["equivalent"] and diff["rescued"]["first"] == 4
    assert diff["open"]["D"]["fallback_changed"] == 1
    other["D_route"][1, 3] = 1
    assert not P.compare(other, r, ("D",))["equivalent"]


def test_key_updates_use_entire_context_for_purity_and_track_real_lrs():
    record = observe([1]*128, (0, 128))
    for w in P.R.WORLDS:
        record[w+"_route"] = record["original_"+w+"_route"] = np.zeros((2, 1), np.uint8)
    y = np.full(128, 4, np.uint8)
    y[60] = 3
    s = P.coverage(np.full(31, 4, np.uint8), record, y)
    assert s["mixed_added"] == 28 and s["correct_added"] == 36
    assert s["ordinary"] == 128 and s["reduced"] == 0
    assert s["by_key"]["1"]["additions"] == 64
