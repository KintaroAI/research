"""Task 00415. Provenance, admission timing and exclusions."""
import numpy as np
import pytest

from newcomer import exposure, sample
from newcomer_scores import coverage, runs, summarize, world
from tencontest import Contest


def test_pretraining_requires_every_domain_even_after_dropping_mixed_windows():
    # Cycle all five tested rows, keeping the two writers distinct.
    visits = np.arange(31, 1000000)
    i = visits % 5
    ids = np.array([3, 5, 7, 9, 1], np.uint8)
    rows = np.column_stack((ids[i], ids[(i+1) % 5]))
    counts = exposure(rows)
    assert counts[:, 3].sum() == 2*499*31
    assert counts.sum() == 2*999969
    rows[(rows == 9) & ((visits//2000 % 3 == 0) & (visits % 2000 >= 31))[:, None]] = 2
    with pytest.raises(ValueError, match="Missing pretraining"):
        exposure(rows)


def test_access_and_final_admission_are_different():
    origins = np.arange(40, 59993, 16)
    opener = np.array([0, 1], np.uint8)
    ids = np.tile([0, 1, 4], (len(origins), 1))
    errors = np.tile([.01, .02, .02], (len(origins), 1))
    after = ids[:, :2].copy()
    errors[-1, 2] = .015
    after[-1, 1] = 4
    log = dict(origin=origins, ids=ids, errors=errors, after=after,
               writes=np.tile(opener, (59969, 1)))
    s = summarize(log, opener)
    assert s["all"]["admissions"][-1] == 1
    assert s["all"]["counts"][-1] == 0 and s["activity"][-1]["first"] is None
    assert s["switches"] == 0
    assert sum(s["mixed"]["counts"]) == 2*31*29
    assert sum(s["all"]["counts"]) == 119938
    assert s["pairs"] == {"T4+T6": 59969}
    assert len(sample(origins)) == 718


def test_challengers_have_to_beat_the_weaker_incumbent():
    contest = Contest(5)
    contest.start(np.array([.02, .01, .4, .9, .7]))
    trials = []
    for _ in range(3):
        ids = contest.entrants()
        trials.append(ids[-1])
        contest.decide(ids, np.array([.01, .02, .02]))
        assert contest.active == [1, 0]
    assert set(trials) == {2, 3, 4}
    ids = contest.entrants()
    contest.decide(ids, np.array([.01, .02, .015]))
    assert contest.active == [1, ids[2]]
    assert not contest.waiting


def test_boundary_and_spells():
    assert world(2000) == ("Discs", False)
    assert world(2001) == ("Breakout", True)
    assert world(2031) == ("Breakout", True)
    assert world(2032) == ("Breakout", False)
    assert world(60000) == ("A", False)
    assert runs([True, False, True, True], 32) == [(32, 32), (34, 35)]
    assert runs([], 32) == []
    assert coverage(np.array([10, 75, 10, 5, 0]))["needed"] == 3
