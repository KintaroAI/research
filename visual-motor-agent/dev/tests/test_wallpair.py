"""Check interventions on walls, unchanged results, labels and repeats."""
import numpy as np

from pair_stream import render
from paired_train import valid_targets
from paired_check import readout
from wallpair_eval import repeats, matched
from wallpair_train import generate, join, walls


def test_no_boundary_counted_as_wall():
    assert walls(0, 0) == []
    assert walls(0, 1 << 1 | 1 << 6) == [1, 3]
    assert walls(35, 1 << 29) == [0]


def test_wall_repeats_are_within_a_game_and_need_a_next_decision():
    start = np.array([[0, 35, 2], [0, 35, 2]])
    actions = np.array([[3, 3, 2, 3], [3, 0, 3, 3]])
    after = np.repeat(start[:, None], 4, axis=1)
    pred = after.reshape(-1, 3).copy()
    pred[-1, 0] = -1
    r = repeats(start, after, actions, pred)
    assert r == dict(games=2, opportunities=4, same=2, result_correct=1, terminal=2, last16=0)


def test_more_walls_are_real_stationary_training_labels_with_history():
    data = generate((26, 19, 4569711892), 180)
    assert data['forced'].any()
    assert (data['explore'][data['forced']]).all()
    film = render(data)
    np.testing.assert_array_equal(film[::2][data['forced']], film[1::2][data['forced']])
    middle = 56
    prev = {k: a[middle-16:middle] for k,a in data.items() if k != 'forced'}
    suffix = {k: a[middle:] for k,a in data.items()}
    full = join(prev, suffix)
    flags = valid_targets(full['explore'], full['hit'])
    np.testing.assert_array_equal(flags, readout(data['explore'], data['hit'])[middle-16:])
    issued = data['forced'][middle-4:-4]
    assert issued.any() and flags[issued, 1, 0].all() and not flags[issued, 0, :].any()
    np.testing.assert_array_equal(render(full), film[2*(middle-16):])


def test_paired_flips():
    b = np.array([1, 0, 0, 1, 0], bool)
    a = np.array([1, 1, 1, 0, 0], bool)
    assert matched(b, a) == dict(gain=2, lost=1, both=1, neither=1)
