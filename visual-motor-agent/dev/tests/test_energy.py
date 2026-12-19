"""Task 00217. Decisions precede updates, with no world identity or resets."""
import numpy as np
import pytest

from energy import Budget


def batch(a=10, b=1000):
    return np.tile(np.array([a, b], np.int64), (8, 1))


def feed(budget, count, errors=None):
    if errors is None:
        errors = batch()
    for _ in range(count):
        choice, action = budget.choose(errors)
    return choice, action


@pytest.mark.parametrize("name", list("ABCDEF"))
def test_withdrawal(name):
    p = Budget(name, 12000 + 31 + 501)
    feed(p, 501)
    for e in (batch(5, 6), batch(), batch(9, 9), batch(12, 10)):
        got, code = p.choose(e)
        np.testing.assert_array_equal(got, e.argmin(1))
        assert code == 0


def test_joint_start_end():
    p = Budget("C", 24000)
    for i in range(501):
        got, code = p.choose(batch())
        assert np.all(got == (2 if i < 500 else 0))
        assert code == (3 if i < 500 else 0)


@pytest.mark.parametrize("name", list("BDEF"))
def test_exact_timeout_and_second_burst(name):
    p = Budget(name, 24000)
    for _ in range(2):
        for i in range(600):
            got, code = p.choose(batch())
            assert got[0] == code == int(i >= 500)
            assert not got[1:].any()


def test_stop_on_first_natural_win():
    p = Budget("B", 24000)
    feed(p, 512)
    got, code = p.choose(batch(4, 3))
    assert code == 4 and got[0] == 1
    got, code = p.choose(batch())
    assert code == 0 and got[0] == 0


@pytest.mark.parametrize("name", list("ADE"))
def test_fatigue_exact_threshold(name):
    p = Budget(name, 24000)
    feed(p, 35)
    assert p.debt.tolist() == [256, 0]
    assert not p.choose(batch(10, 20))[0].any()
    assert p.choose(batch(10, 19))[0].all()
    assert p.debt.tolist() == [248, 8]


def test_protection_by_replay_only():
    p = Budget("E", 24000)
    feed(p, 400)
    replay = batch()
    replay[1] = replay[1, ::-1].copy()
    feed(p, 70, replay)
    feed(p, 30)
    assert p.choose(batch())[1] == 5
    assert p.choose(batch())[1] == 1


def test_surprise_onset_excludes_current():
    p = Budget("F", 24000)
    feed(p, 100)
    assert p.choose(batch(20))[1] == 0
    assert p.choose(batch(21))[1] == 2
    assert p.choose(batch())[1] == 2
    assert p.choose(batch(10, 5))[1] == 4


def test_budget_never_overflows_on_byte_maximum():
    p = Budget("A", 24000)
    feed(p, 32)
    x = 255**2 * 8 * 64**2
    assert p.choose(batch(x, x))[0].all()
