import numpy as np

from cursortemp_credit import attribution


def test_credit_stops_at_boundaries_and_counts_hits_once():
    flags = dict(starts=np.array([1, 0, 0, 1, 1, 0, 1], bool),
                 hits=np.array([0, 0, 1, 0, 0, 1, 0], bool),
                 cursor_moved=np.array([1, 1, 0, 1, 1, 0, 1], bool))
    greedy = np.array(list("UUDCLCU"), "S1")
    actions = np.array(list("LRCULCD"), "S1")
    got = attribution(flags, flags["hits"], greedy, actions)
    assert got == dict(sampled=5, sampled_moves=4, credited=3, sampled_credited=2,
                       hits_with_sampled_move=1, opportunities=2, skipped_hits=0, added_hits=1,
                       skipped_wrong=1, added_wrong=0)


def test_count_changed_clicks_only_on_the_actual_board():
    flags = dict(starts=np.array([1, 0, 0], bool), hits=np.zeros(3, bool),
                 cursor_moved=np.array([0, 1, 0], bool))
    got = attribution(flags, np.array([0, 1, 0], bool),
                      np.array(list("UCC"), "S1"), np.array(list("CDC"), "S1"))
    assert got["added_wrong"] == got["skipped_hits"] == 1
    assert got["credited"] == got["added_hits"] == got["skipped_wrong"] == 0
