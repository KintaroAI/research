"""Task 469. Check script validity, raw feedback, true early stops and score denominators."""
import hashlib

import numpy as np
import pytest

import longdream as ld
import longdream_scores as scores
import mazecursor as maze
import paired_eval
import square_world

LAMP = np.full((8, 8), 225, np.uint8)


def sample(starts, steps):
    starts = np.asarray(starts, np.int64)
    images = np.stack([maze.frame(s, 4, LAMP) for s in starts])
    lights = square_world.lights(len(starts)*steps, 12)[:, 0].reshape(len(starts), steps, 8, 8)
    return dict(starts=starts, history=np.repeat(images[:, None], 24, axis=1), lights=lights)


def test_frozen_command_lists_hit_only_real_walls_and_use_the_original_teacher():
    p, timing = ld.scripts()
    assert timing == dict(shifted_starts=31, early=43, late=2, on_time=2259)
    for i, start in enumerate(p["starts"]):
        c, g, mask = map(int, start)
        path = maze.optimal_path(c, g, mask)
        assert p["walk"][i, :len(path)].tolist() == [a for _, a in path]
        old = None
        for j, a in enumerate(p["walk"][i]):
            assert 0 <= a < 4
            nxt = maze.move(c, a, mask)
            assert nxt != c
            if j >= len(path) and nxt == old:
                assert set(maze.move(c, x, mask) for x in range(4)) <= {old, c}
            old, c = c, nxt
        c = int(start[0])
        hits = []
        for j, a in enumerate(p["wall"][i], start=1):
            assert 0 <= a < 4 and maze.ADJ[c][a] != c
            if mask & (1 << maze.ADJ[c][a]):
                hits.append(j)
            else:
                c = maze.ADJ[c][a]
        assert len(hits) == 8
        delta = np.abs(np.array(hits)-np.arange(4, 33, 4))
        assert delta.max() <= 1 and p["shifted"][i] == delta.any()
    with pytest.raises(ValueError, match="No feasible sequence"):
        ld.script((0, 35, 0), True)


def test_fixed_commands_never_correct_a_corrupted_predicted_board():
    p = sample([(1, 5, 1)], 2)
    original = p["history"].copy()
    seen = []
    unreadable = np.arange(4096, dtype=np.uint8).reshape(1, 64, 64)

    def predict(batch):
        seen.append(batch.copy())
        return unreadable

    # A fixed walk needs no access to simulator coordinates.
    r = ld.rollout(None, p["history"], p["lights"], predict, np.array([[3, 2]], np.int8))
    assert len(seen) == 2
    np.testing.assert_array_equal(p["history"], original)
    np.testing.assert_array_equal(seen[0][0, -1], maze.frame(p["starts"][0], 3, p["lights"][0, 0]))
    np.testing.assert_array_equal(seen[1][0, :-3], original[0, 3:])
    np.testing.assert_array_equal(seen[1][0, -3], seen[0][0, -1])
    for j, a in enumerate((3, 2)):
        frame = seen[1][0, j-2]
        np.testing.assert_array_equal(frame[16:], unreadable[0, 16:])
        np.testing.assert_array_equal(frame[:16], maze.frame(p["starts"][0], a, p["lights"][0, j])[:16])
        np.testing.assert_array_equal(r["results"][0, j], unreadable[0])
    assert r["history_sha256"] == hashlib.sha256(np.concatenate(seen)).hexdigest()


def test_first_four_match_vm452_by_command_and_pixel():
    p = sample([(1, 5, 1), (1, 29, 1)], 4)
    p["teacher"] = np.full((2, 4), 3, np.int8)

    def predict(batch):
        return np.bitwise_xor(batch[:, -1], np.roll(batch[:, -2], 1, axis=1))

    def forecast(batch):
        return np.repeat(predict(batch)[:, None], 8, axis=1)

    opening = paired_eval.openings(p, forecast)
    for autonomous in (False, True):
        old = paired_eval.imagine(p, opening, forecast, autonomous=autonomous)
        now = ld.rollout(p["starts"], p["history"], p["lights"], predict,
                         None if autonomous else p["teacher"])
        np.testing.assert_array_equal(now["results"], old["free" if autonomous else "dream"])
        if autonomous:
            np.testing.assert_array_equal(now["policy"], old["free_policy"])


def test_true_click_stops_even_when_dream_is_wrong_and_imaginary_click_does_not_stop():
    p = sample([(1, 2, 1), (1, 5, 1)], 4)
    seen = []

    def predict(batch):
        t = len(seen)//2
        policy = len(seen) % 2 == 0
        seen.append(batch.copy())
        if policy:
            return np.tile(maze.frame((2, 2, 1), 3 if t == 0 else 4, LAMP), (len(batch), 1, 1))
        # The first agent never sees itself reach the goal. The second sees a false arrival.
        wrong = [maze.frame((1, 2, 1), 3, LAMP), maze.frame((5, 5, 1), 3, LAMP)]
        return np.stack(wrong[-len(batch):])

    rows = ld.rollout(**p, predict=predict)
    np.testing.assert_array_equal(rows["actions"], [[3, 4, -1, -1], [3, 4, 4, 4]])
    assert [len(b) for b in seen] == [2, 2, 2, 2, 1, 1, 1, 1]
    assert not rows["policy"][0, 2:].any() and not rows["results"][0, 2:].any()
    digest = hashlib.sha256()
    for batch in seen:
        digest.update(batch)
    assert rows["history_sha256"] == digest.hexdigest()
    rows.update(scores.outcomes(p["starts"], rows["actions"], rows["results"]))
    np.testing.assert_array_equal(rows["hit"], [2, 0])
    np.testing.assert_array_equal(rows["scored"][0], [True, False, False, False])
    assert (rows["decoded"][0, 2:] == -1).all()
    s = scores.summary(p["starts"], rows)
    assert s["count"] == [2, 1, 1, 1] and s["clicks"] == [0, 1, 0, 0]
    assert s["totals"]["decisions"] == 6 and s["totals"]["scored"] == 5
    assert s["totals"]["shortest"] == 1 and s["totals"]["clean_clicks"] == 0
    assert s["horizon"]["4"]["finished"] == 1 and s["totals"]["missed"] == 3


def test_earlier_completion_stalls_and_per_step_recovery_are_distinct():
    p = sample([(1, 4, 1)]*4, 4)
    # Shortest finish on decision four, repeated stalls, two legal moves, four legal moves.
    a = np.array([[3, 3, 3, 4], [0, 2, 4, 0], [3, 0, 2, 2], [3, 3, 3, 3]], np.int8)
    cells = [[2, 3, 4, 4], [1, 1, 1, 1], [2, 2, 1, 1], [2, 3, 4, 5]]
    frames = np.stack([[maze.frame((c, 4, 1), cmd, LAMP) for c, cmd in zip(path, commands)]
                       for path, commands in zip(cells, a)])
    frames[0, 3] = 0  # Unknowable reset board, excluded.
    frames[2, 1] = frames[2, 2]  # Wrong on an edge, then right again.
    rows = dict(actions=a, **scores.outcomes(p["starts"], a, frames))
    s = scores.summary(p["starts"], rows)
    assert s["exact"] == [4, 3, 4, 3] and s["prefix"] == [4, 3, 3, 2]
    assert s["first_error"] == [0, 1, 0, 0] and s["totals"]["first_edge"] == 1
    assert s["totals"]["wall"] == 2 and s["totals"]["edge"] == 3
    assert s["totals"]["missed"] == 1 and s["totals"]["stalls"] == 6
    assert s["horizon"]["4"] == dict(eligible=3, exact=3, prefix=2, finished=1, clean_finishes=1,
                                      all_moved=1, all_moved_prefix=1, half_moved=2, half_moved_prefix=1,
                                      no_moves=1, no_moves_prefix=1)


def test_paired_gains_and_losses_require_identical_fixed_scripts():
    def rows(exact):
        return dict(actions=np.ones((3, 2), np.int8), scored=np.ones((3, 2), bool),
                    after=np.ones((3, 2, 3), np.int64), exact=np.array(exact, bool))

    a = rows([[1, 1], [0, 1], [1, 0]])
    b = rows([[0, 1], [1, 1], [1, 1]])
    s = scores.paired(a, b)
    assert s["exact"] == dict(both=[1, 2], gained=[1, 1], lost=[1, 0], neither=[0, 0])
    assert s["prefix"] == dict(both=[1, 0], gained=[1, 2], lost=[1, 1], neither=[0, 0])
    b["actions"][0, 1] = 3
    with pytest.raises(AssertionError):
        scores.paired(a, b)
    b["actions"][0, 1] = 1
    b["scored"][0, 1] = False
    with pytest.raises(ValueError, match="Unmatched decisions"):
        scores.paired(a, b)
