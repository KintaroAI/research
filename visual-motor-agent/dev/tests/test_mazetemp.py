"""Task 00464. Score units, inverse CDF boundaries, rendering and shared prefix replay."""
import random

import numpy as np
import pytest
import torch

import mazecursor as maze
import mazetemp as temp
import mazetemp_eval as evaluate
import square_world as strip


def test_action_units_ties_and_right_boundary():
    equal = np.full((4, 5), 43, np.uint16)
    draws = np.array([.5, 0., .2, .99999])
    assert temp.choose(equal, np.array([0., .01, .01, .01]), draws).tolist() == [0, 0, 1, 4]
    x = np.array([[0, 0, 0, 0, temp.SCALE]], np.uint16)
    assert temp.choose(x, np.ones(1), np.array([.2])).item() == 1
    assert temp.choose(x, np.array([.01]), np.array([.2])).item() == 4
    with pytest.raises(ValueError):
        temp.choose(x, -np.ones(1), np.array([.2]))


def test_matched_layouts_and_rendering():
    data = temp.layouts(random.Random(4), set(), 12)
    assert len(set(data["starts"][:, 2])) == 12
    assert data["confirm"].tolist() == [False, False, True, True]*3
    np.testing.assert_array_equal(data["starts"], data["past"][:, -1])
    lights = strip.lights(12, 58)[:, 0]
    a = np.arange(12) % 5
    rendered = evaluate.render(data["starts"], a, lights)
    for i, state in enumerate(data["starts"]):
        np.testing.assert_array_equal(rendered[i], maze.frame(state, a[i], lights[i]))
    totals = evaluate.intensities(torch.from_numpy(rendered)).numpy()
    np.testing.assert_array_equal(totals.argmax(1), a)


def test_simulator_walls_edges_click():
    cur = np.array([0, 5, 19, 19, 35, 10])
    goals = np.array([7, 11, 19, 20, 23, 25])
    masks = np.full(6, 1 << 11)
    a = np.array([0, 3, 4, 4, 1, 3])
    post, hit = evaluate.step(cur, goals, masks, a)
    assert post.tolist() == [0, 5, 19, 19, 35, 10] and hit.tolist() == [0, 0, 1, 0, 0, 0]


def test_branching_matches_individual_replay():
    # Scores depend on recent observations. A wrong shared history changes the scores.
    starts = np.array([[0, 1, 1 << 35], [35, 30, 1 << 33]], dtype=np.int64)
    rng = np.random.default_rng(411)
    lights = strip.lights(112, 5)[:, 0].reshape(2, 56, 8, 8)
    data = dict(starts=starts, lights=lights, uniform=rng.random((2, 32)))
    opening = np.stack([[maze.frame(s)]*24 for s in starts])

    def scores(h):
        return ((h[:, -4:, 4:12, 8:56].sum((1, 2, 3))[:, None] * np.arange(1, 6, dtype=np.uint64)
                 + np.array([0, 0, 0, 900, 400], dtype=np.uint64)) % 1000 + 4000).astype(np.uint16)

    class Reader:
        history = opening.copy()

        def read(self):
            return scores(self.history)

        def advance(self, parents, feedback):
            self.history = np.concatenate((self.history[parents, 1:], feedback[:, None]), axis=1)

    result = evaluate.empty(2)
    evaluate.play(Reader(), data, result)
    for k, temperature in enumerate(temp.TEMPS.values()):
        for i, (c, g, mask) in enumerate(starts):
            images = list(opening[i])
            for t in range(32):
                score = scores(np.stack(images)[None])[0]
                np.testing.assert_array_equal(score, result["totals"][k, i, t])
                if temperature:
                    p = np.exp(score/temp.SCALE/temperature)
                    a = (p.cumsum()/p.sum()).searchsorted(data["uniform"][i, t], side="right")
                else:
                    a = score.argmax()
                c = maze.move(c, a, mask)
                assert result["actions"][k, i, t] == a and result["after"][k, i, t] == c
                if c == g and a == 4:
                    assert result["hit"][k, i] == t+1
                    assert (result["actions"][k, i, t+1:] == -1).all()
                    break
                images.append(maze.frame((c, g, mask), a, lights[i, 24+t]))
            else:
                assert result["hit"][k, i] == 0
