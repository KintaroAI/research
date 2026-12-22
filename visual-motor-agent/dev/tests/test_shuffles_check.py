"""Task 00365. Test block chronology, a possible non-allocation and retained evidence."""
import numpy as np

import shuffles_check as S


def trial(end=500, when=None):
    record = dict(split=np.zeros(end, bool), parent=-1, requests=np.zeros(end, bool), held=np.zeros(end, bool))
    if when is not None:
        record["split"][when-1] = True
        record["parent"] = 1
    return record


def test_trigger_ticks_can_follow_a_transition_while_history_still_spans_it():
    for end, crossing, mixed in ((280, True, True), (305, False, True), (318, False, True),
                                 (319, False, False)):
        tests = [dict(first=end-31, last=end, parent=1, rejected=False)]
        data = S.details(trial(when=end), tests, 256)
        assert data["mixed_trigger"] == mixed and data["crossing"] == crossing
        assert data["f_tick"] == end-256


def test_early_and_absent_recruitment_are_separate_outcomes():
    r = S.details(trial(when=256), [dict(first=225, last=256, parent=1, rejected=False)], 256)
    assert r["false_allocation"] and r["f_tick"] is None
    no = S.details(trial(), [], 256)
    assert no["split"] is None and not no["false_allocation"] and no["mixed_trigger"] is None
    np.testing.assert_array_equal(S.residents(None, -1, 500), [0, 1, 2])
    np.testing.assert_array_equal(S.residents(500, 2, 499), [0, 1, 2])
    np.testing.assert_array_equal(S.residents(500, 2, 500), [2, 3])


def test_delayed_child_starts_at_parent_committed_clock_after_promotion():
    prior = np.zeros(54, np.uint8)
    writes = np.full(S.LENGTH, 4, np.uint8)
    writes[:12] = 0
    writes[4096:4160] = 3
    records = (None, (None, None, np.array([12, 9, 10])))
    result = {t: (slow, live) for t, _, slow, live, _ in S.clocks(prior, writes, records, 4097, 0)}
    np.testing.assert_array_equal(result[4096][0], [44, 9, 10])
    np.testing.assert_array_equal(result[4596][0], [44, 9, 10, 76])


def test_transition_is_neither_pure_f_nor_pure_shuffles():
    record = trial(end=500, when=44)
    record.update(writes=np.full(500, 4, np.uint8), chosen=np.full(500, 255, np.uint8))
    record["writes"][240:336] = 3
    record["chosen"][240:336] = 4
    out = S.coverage(np.full(31, 4, np.uint8), record, 500, prefix=256)
    assert out["decoy"]["committed"] == 16
    assert out["transition"]["committed"] == 31
    assert out["pure"]["committed"] == 17 and out["pure"]["total"] == 213
