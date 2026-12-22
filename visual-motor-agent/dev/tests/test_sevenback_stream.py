from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sevenback_inputs as I
import sevenback_route as R
import sevenback_train as T
import sevenback_visits as V


def test_each_pair_occurs_twice_from_prior_g():
    order, lengths = I.schedule()
    previous = np.r_[6, order[:-1]]
    pairs = np.zeros((7, 7), int)
    np.add.at(pairs, (previous, order), 1)
    np.testing.assert_array_equal(pairs, 2*(1-np.eye(7)))
    assert order[-1] == 6 and lengths.sum() == I.LENGTH
    np.testing.assert_array_equal(np.bincount(order, weights=lengths), [6857]*6+[6858])
    ends = lengths.cumsum()
    assert set(ends) <= set(I.TICKS)
    assert set((ends-lengths+384)[lengths>384]) <= set(I.TICKS)
    assert sorted(set(I.TICKS)) == list(I.TICKS)


def test_letter_orbits_and_conflict_positions():
    first = I.boards(I.SEED, 60)
    pages = I.pages(first)
    np.testing.assert_array_equal(pages[:, 0], first)
    np.testing.assert_array_equal(pages[::5, 1], np.roll(first[::5], 1, axis=1))
    d, f, g = (rule.substitute(np.arange(16), 1) for rule in (I.cross_data, I.F, I.G))
    assert (d != g).sum() == (d != f).sum() == 3
    assert (f != g).sum() == 6
    for i, successor in [(1, d), (3, f), (4, g)]:
        np.testing.assert_array_equal(pages[i::5, 1], successor[first[i::5]])


def test_promotion_inherited_at_seven_excludes_first_32_new_steps():
    eye = np.eye(6, dtype=np.float32)
    old = dict(sums=90*eye[None], counts=np.full((1, 6), 100),
               mapping=np.array([[5, 0, 1, 2, 3, 4]], np.uint8),
               high=np.array([[0, 100, 100, 100, 100, 100]]),
               chosen=np.r_[2, [5]*472], writes=np.full(441, 4), age=[441],
               flags=[25], pending_flags=[32], work=25*eye[5:6], pending=32*eye[5:6])
    router = R.Router(old)
    for tick in range(1, 15):
        result = router.observe(eye[5], True)
        assert result.promoted == (tick == 7)
        assert result.writes == 4
    assert router.guard.counts[5] == 132
    assert router.observe(np.zeros(6), True).writes == 5
    assert router.guard.age == 0 and router.guard.counts[5] == 132
    assert not router.guard.work.any() and not router.guard.pending.any()


@pytest.mark.parametrize("keep", [False, True])
def test_promotion_stores_correct_moments_without_mutating_other_values(keep):
    s = T.Session.__new__(T.Session)
    s.keep, s.resident = keep, [4]
    b = s.bank = SimpleNamespace(values=torch.zeros((5, 15808)), moments=torch.zeros((1, 2, 15808)),
                                 steps=torch.tensor([0.]))
    assert s.check_storage() == 573696
    latest = {4: 0}
    for t, writer in enumerate((0, 1, 2, 3, 1, 4, 4), 1):
        before = list(s.resident)
        s.active, s.evicted = writer, 5
        s.pending = (torch.full((15808,), float(t)), torch.full((2, 15808), float(t)), torch.tensor(float(t)))
        s.promote()
        latest[writer] = t
        expected = [j for j in before if j != writer] + [writer] if keep else [writer]
        assert s.resident == expected
        assert s.evicted == (5 if keep or before == [writer] else before[0])
        assert b.steps.tolist() == [latest[j] for j in expected]
        assert all((b.moments[i] == latest[j]).all() for i, j in enumerate(expected))
        assert all((b.values[j] == k).all() for j, k in latest.items())
    assert s.check_storage() == (1079552 if keep else 573696)


def test_mixed_and_inherited_updates_excluded_from_confirmation_time():
    flags = V.labels_by_time(np.r_[[2]*48, [3]*32])
    assert np.array_equal(np.flatnonzero(flags), np.r_[31:48, 79])
    # The first promotion refers only to old G. The next one confirms the first seven new ticks.
    prior = np.full(441, 4, np.uint8)
    writes = np.r_[np.full(39, 4), 5, np.full(64, 2)].astype(np.uint8)
    promotions = np.isin(np.arange(1, 105), [7, 39, 104])
    status, when = V.confirmations(writes, prior, promotions)
    assert (when[:7] == 39).all() and not when[7:40].any()
    assert (when[40:72] == 104).all() and (status[72:] == V.H.LIVE).all()
    assert V.delay(when > 0) == 1 and V.delay(when > 104) is None
    promotions[-1] = False
    with pytest.raises(AssertionError):
        V.confirmations(writes, prior, promotions)
