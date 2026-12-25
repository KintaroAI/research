import numpy as np

from cursorrepeat_escape import escapes


def test_first_response_only_and_no_credit_across_timeouts_or_an_open_tail():
    # Revisit followed by an immediate escape and success, a timeout with a
    # delayed escape, a repeat on the last turn, then an unfinished attempt.
    args = (  # starts, done, hit, repeated, changed
        "1000 1000 10 100",
        "0001 0001 01 000",
        "0001 0000 00 000",
        "1010 1101 01 101",
        "0101 0010 10 010",
    )
    row = escapes(*(np.array(list(s.replace(" ", "")), int).astype(bool) for s in args))
    assert row == dict(resolved=3, eligible=2, changed=1, immediate=1, escaped=2,
                       successes=1, unresolved=1)


def test_timeout_without_escape_and_hit_on_first_response():
    starts = np.array([1, 0, 0, 1, 0], bool)
    hits = np.array([0, 0, 0, 0, 1], bool)
    row = escapes(starts, np.array([0, 0, 1, 0, 1], bool), hits,
                  np.ones(5, bool), np.zeros(5, bool))
    assert row == dict(resolved=2, eligible=2, changed=0, immediate=1, escaped=1,
                       successes=1, unresolved=0)
