import itertools
import numpy as np

import paired_train
from paired_check import readout, segment
from paired_response import response
from pair_stream import generate, render


def test_lagged_update_replay_includes_the_visible_command_and_no_reset_labels():
    d = generate(80, 46701, .2)
    exact = readout(d['explore'], d['hit'])
    np.testing.assert_array_equal(paired_train.valid_targets(d['explore'], d['hit']), exact)
    pixels, flags = segment(d, 13, 31)
    np.testing.assert_array_equal(pixels, render(d)[26:120])
    np.testing.assert_array_equal(flags, exact[13:44])
    assert exact.shape == (64, 2, 8)
    assert exact[:, :, 0].any(1).all()
    assert d['hit'].any() and d['explore'].any()


def test_wrong_command_expectation_matches_all_44_derangements():
    start = np.array([[0, 35, 0]])
    teacher = np.array([3])
    truth = np.array([0, 6, 0, 1, 0])
    guess = np.repeat(start[:, None], 5, axis=1)
    for accurate in (True, False):
        if accurate:
            guess[0, :, 0] = truth
        else:
            guess[0, :, 0] = 0
        report = response(start, teacher, guess)
        permutations = [p for p in itertools.permutations(range(5)) if all(a != b for a, b in enumerate(p))]
        assert len(permutations) == 44
        expected = np.mean([(guess[0, list(p), 0] == truth).sum() for p in permutations])
        assert report['expected_wrong_command'] == expected
        assert report['all_five'] == int(accurate)
        assert report['alternate_moves'] == [int(accurate), 1]
        assert report['legal_pairs'] == [int(accurate), 1]
        assert report['changed_pairs'] == [7 if accurate else 0, 7]


def test_live_click_and_padding_are_excluded():
    import mazecursor as maze
    from paired_response import feedback
    state = np.array([[0, 1, 8]])
    after = np.array([[[1, 1, 8], [1, 1, 8], [1, 1, 8], [-1, -1, -1]]])
    live = np.tile(maze.frame((1, 1, 8)), (1, 4, 1, 1))
    live[0, 0] = maze.frame(state[0])
    data = dict(actions=np.array([[3, 0, 4, -1]]), after=after, hit=np.array([3]), live=live)
    stats = feedback(state, data)
    assert stats['first'] == dict(n=1, exact=0, moves=1, moves_exact=0, moves_copied=1, scene=1)
    assert stats['later'] == dict(n=1, exact=1, moves=0, moves_exact=0, moves_copied=0, scene=1)
