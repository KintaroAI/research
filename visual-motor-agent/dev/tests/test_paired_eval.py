"""Task 00467. Causal command insertion, raw feedback and complete-board scoring."""
import hashlib

import numpy as np

import eight
import mazecursor as maze
import paired_eval as ev
import square_world as strip


START = (1, 29, (1 << 35) | (1 << 30) | 1)
TEACHER = [3]*4+[1]*4


def data(n=1):
    lamps = strip.lights(n*11, 37)[:, 0].reshape(n, 11, 8, 8)
    histories = np.stack([[maze.frame(START, 4, l[0])]*24 for l in lamps])
    histories[:, :-1, 60, 60] = np.arange(23)
    return dict(starts=np.tile(np.array(START, np.int64), (n, 1)),
                teacher=np.tile(np.array(TEACHER, np.int8), (n, 1)), history=histories,
                future=np.tile(np.array([(c, *START[1:]) for c in (2, 3, 4, 5, 11, 17, 23, 29)]),
                               (n, 1, 1)), lights=lamps[:, 1:])


def answer(c, a):
    return maze.frame((c, *START[1:]), a, np.full((8, 8), 225, np.uint8))


def correct(n):
    policy = np.stack([answer(1, 3), answer(2, 3)]*4)
    # U and L are blocked by the boundary and a wall. Click misses.
    results = np.stack([answer(c, a) for a, c in enumerate((1, 7, 1, 2, 1))])
    return dict(policy=np.tile(policy, (n, 1, 1, 1)),
                inserted=np.tile(results[:, None], (n, 1, 8, 1, 1)))


def test_five_fresh_inputs_differ_only_on_final_lamp():
    p, seen = data(), []
    history = p["history"].copy()

    def predict(batch):
        seen.append(batch.copy())
        return np.repeat(batch[:, -1:], 8, axis=1)

    rows = ev.openings(p, predict)
    assert rows["inserted"].shape == (1, 5, 8, 64, 64)
    assert len(seen) == 6
    np.testing.assert_array_equal(seen[0], history)
    np.testing.assert_array_equal(p["history"], history)
    for a, issued in enumerate(seen[1:]):
        np.testing.assert_array_equal(issued[:, :-1], history[:, 1:])
        np.testing.assert_array_equal(issued[0, -1], maze.frame(START, a, p["lights"][0, 0]))


def test_true_consequences_and_controls_count_commands_separately():
    p, rows = data(), correct(1)
    result = ev.interventions(p, rows)
    assert result["policy"] == dict(teacher=1, optimal=1, changed=1, misses=0, blocked=0, exact=1, joint=1)
    assert result["joint_five"] == result["command_five"] == result["all_five"] == 1
    groups = result["inserted"]
    assert groups["all"] == dict(count=5, exact=5, cursor=5, goal=5, walls=5, command=5,
                                  joint=5, copy=3, fixed=1)
    assert groups["changed"]["copy"] == 0 and groups["changed"]["count"] == 2
    assert groups["blocked"]["count"] == 2 and groups["misses"]["count"] == 1
    assert groups["teacher"] == groups["R"] == groups["own"]
    assert groups["other"]["count"] == 4
    rows["inserted"][0, 3, 0] = answer(2, 1)  # Right board, wrong command.
    different = ev.interventions(p, rows)
    assert different["all_five"] == 1 and different["joint_five"] == different["command_five"] == 0
    assert different["inserted"]["R"]["exact"] == 1 and different["inserted"]["R"]["joint"] == 0
    rows["inserted"][0, 3, 0] = answer(1, 3)  # Right command, unchanged board.
    assert ev.interventions(p, rows)["all_five"] == 0


def test_dream_feedback_keeps_uninterpretable_pixels_and_replaces_the_whole_strip():
    p, rows = data(), correct(1)
    # No real future boards or outcome simulator are supplied.
    del p["future"], p["starts"]
    impossible = np.arange(4096, dtype=np.uint8).reshape(64, 64)
    rows["inserted"][0, 3, 0] = impossible
    seen = []

    def predict(batch):
        seen.append(batch.copy())
        return np.tile(answer(1, 2), (len(batch), 8, 1, 1))

    result = ev.imagine(p, rows, predict, autonomous=False)
    assert len(seen) == 3
    np.testing.assert_array_equal(result["dream"][0, 0], impossible)
    first, second = p["lights"][0, :2]
    np.testing.assert_array_equal(seen[0][0, :-3], p["history"][0, 3:])
    np.testing.assert_array_equal(seen[0][0, -3], maze.frame(START, 3, first))
    for k, lamp in ((-2, first), (-1, second)):
        np.testing.assert_array_equal(seen[0][0, k, 16:], impossible[16:])
        np.testing.assert_array_equal(seen[0][0, k, :16], maze.frame(START, 3, lamp)[:16])
    seen.clear()
    del p["teacher"]
    free = ev.imagine(p, rows, predict, autonomous=True)
    assert len(seen) == 6
    assert eight.actions(free["free_policy"]).tolist() == [[3, 2, 2, 2]]
    np.testing.assert_array_equal(seen[0][0, -1, 16:], impossible[16:])
    np.testing.assert_array_equal(seen[1][0, -1, 16:], impossible[16:])
    np.testing.assert_array_equal(seen[1][0, -1, :16], maze.frame(START, 2, second)[:16])


def test_prior_path_allows_another_shortest_route_and_keeps_prefix_failures():
    p = data()
    moves = np.ones((1, 4), np.int8)
    images = np.stack([answer(c, 1) for c in (7, 13, 19, 25)])[None]
    images[0, 1] = answer(7, 1)
    s = ev.path(p, moves, images)
    assert s["optimal_prefix"] == [1]*4 and s["teacher_prefix"] == [0]*4
    assert s["exact"] == [1, 0, 1, 1] and s["joint_prefix"] == [1, 0, 0, 0]


def test_live_replans_from_real_boards_and_excludes_terminal_outcome():
    p, rows = data(2), correct(2)
    rows["policy"][1, 0] = answer(1, 2)
    actions = np.array([TEACHER+[4, -1], [2, 4]+TEACHER], np.int8)
    # Both players reach the goal. Only the first has a decision left to click.
    positions = [[2, 3, 4, 5, 11, 17, 23, 29, 29], [1, 1, 2, 3, 4, 5, 11, 17, 23, 29]]
    expected = p["history"].copy()
    inputs, replies = [], []
    for t in range(10):
        ids = np.flatnonzero(actions[:, t] >= 0)
        inputs.append(expected[ids].copy())
        old = np.stack([maze.frame((1 if not t else positions[i][t-1], *START[1:]),
                                   actions[i, t], p["lights"][i, t]) for i in ids])
        issued = np.concatenate((expected[ids, 1:], old[:, None]), 1)
        inputs.append(issued)
        new = np.stack([maze.frame((positions[i][t], *START[1:]), actions[i, t], p["lights"][i, t])
                        for i in ids])
        expected[ids] = np.concatenate((issued[:, 1:], new[:, None]), 1)
        if t:
            # Supply a stale predicted outcome. It must never become the next observation.
            replies += [old, np.stack([answer(1, actions[i, t]) for i in ids])]
    seen = []

    def predict(batch):
        seen.append(batch.copy())
        return np.repeat(replies[len(seen)-1][:, None], 8, axis=1)

    live = ev.navigate(p, rows, predict)
    for want, got in zip(inputs[2:], seen, strict=True):
        np.testing.assert_array_equal(want, got)
    assert str(live["history_sha256"]) == hashlib.sha256(b"".join(x.tobytes() for x in inputs)).hexdigest()
    assert live["hit"].tolist() == [9, 0]
    np.testing.assert_array_equal(live["actions"], actions)
    assert not live["live"][0, -1].any()
    stats = ev.play(p, live)
    assert stats == dict(clicks=1, reached=2, shortest=1, excess=0, eight=1, decisions=19, blocked=1,
                         misses=1, stalls=2, stalled=1, optimal=17, scored=18, exact=3, changed=16,
                         changed_exact=1, blocked_exact=1, command=18, joint=3)


def test_complete_evaluation_of_a_constant_click_predictor():
    p = data()
    rows = ev.forecasts(p, lambda images: np.tile(answer(1, 4), (len(images), 8, 1, 1)))
    summary = ev.score(p, rows, 0)
    assert summary["tick"] == 0 and summary["games"] == 1
    assert summary["inserted"]["all"]["exact"] == 3 and summary["all_five"] == 0
    assert summary["prior"]["optimal"] == [0]*4 and summary["free"]["exact_prefix"] == [1]*4
    assert summary["dream"]["exact_prefix"] == [0]*4
    assert summary["play"]["clicks"] == 0 and summary["play"]["misses"] == 10
