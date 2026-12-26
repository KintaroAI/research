"""Task 487. Tied ranks, disconnected cells, legal neighbors and strict detours."""
import numpy as np
import pytest

import navprobe_verify as verify


def test_descending_ranks_and_exact_ties():
    x = np.array([10., 1., 1., -3.])
    np.testing.assert_array_equal(verify.centered(x), [1.5, 0., 0., -1.5])
    assert verify.spearman(x, -x) == -1
    with pytest.raises(ValueError, match='Undefined'):
        verify.spearman(x, np.ones(4))


def test_reachability_and_detour_from_the_corner():
    # Cell 1 is a dead end towards goal 3. Cell 35 is open, but inaccessible.
    blocked = sum(1 << c for c in (2, 7, 29, 34))
    starts = np.array([[0, 3, blocked]], np.int64)
    ids, states, distance = verify.positions(starts)
    assert states[:, 0].tolist() == [c for c in range(36) if c not in (2, 7, 29, 34, 35)]
    index, legal = verify.neighbors(states, ids)
    assert set(states[index[0, legal[0]], 0]) == {1, 6}
    assert distance[0] == 7
    assert not legal[1, 3] and not legal[1, 1]
    # Placing codes along the shortest-distance axis gives perfect ordering.
    codes = np.stack((distance, np.ones(len(ids))), axis=1)
    values = verify.measurements(starts, ids, states, distance, codes)
    assert values['useful'] and values['spearman']['l2'] == 1
    assert values['groups']['detour']['n'] >= 1
    assert values['groups']['detour']['manhattan'] == 0
    assert values['groups']['far']['l2'] == 1


def test_choice_ties_are_fractional_and_near_ties_are_not():
    # Two legal ways out of cell 0. The closer-looking one is a dead end.
    table = np.array([[0, 1, 2, 0], [0, 1, 1, 1], [0, 2, 2, 2]])
    legal = table != np.arange(3)[:, None]
    metrics = dict(oracle=np.array([5, 4, 6]), manhattan=np.array([3, 4, 2]),
                   l2=np.array([0., 1., 1.]), cosine=np.array([0., 1., np.nextafter(1., 2.)]))
    groups = verify.choices(table, legal, metrics)
    for row in groups.values():
        assert row == dict(n=1, oracle=1., manhattan=0., l2=.5, cosine=1., uniform=.5)
