"""Task 00422. Cross-check starts, demonstrations, pixel votes and deployed paths on CPU."""
import numpy as np
import pytest

import cursor_check as check
import cursor_eval as evaluator
import cursor_train
import cursor_world as world


def test_sequence_and_matched_sets():
    assert cursor_train.SAVES == check.SAVES
    starts, legal = check.trials()
    np.testing.assert_array_equal(starts, evaluator.trials())
    np.testing.assert_array_equal(legal, world.layouts()[1])
    assert len(legal) == 672
    check.check_layouts(starts)
    starts[[180, 181]] = starts[[181, 180]]
    with pytest.raises(ValueError, match="matched"):
        check.check_layouts(starts)
    starts[180] = starts[0]
    with pytest.raises(ValueError, match="overlapping"):
        check.check_layouts(starts)


def test_holdout_spawns_and_resets():
    starts, legal = check.trials()
    rows = world.demonstrations(500, 42203)
    exposed = check.demonstration(rows, 42203, starts, legal)
    assert exposed.tolist() == [((rows[:, :2] == p).all(1)).sum() for p in starts[180:360, :2]]
    with pytest.raises(ValueError, match="seeded"):
        check.demonstration(rows, 42202, starts, legal)
    bad = rows.copy()
    bad[7, 3] ^= 1
    with pytest.raises(ValueError, match="reset"):
        check.demonstration(bad, 42203, starts, legal)
    # A second successful click still causes a spawn just before the next reset.
    j = np.flatnonzero(rows[:, 0] == rows[:, 1])[1]
    bad = rows.copy()
    bad[j, 2] = starts[:180][starts[:180, 0] == bad[j, 0]][0, 1]
    with pytest.raises(ValueError, match="Held-out"):
        check.demonstration(bad, 42203, starts, legal)


def test_four_votes_full_alphabet_tie_and_normalized_cutoff():
    tiles = world.glyphs(16)
    answers = check.decode(np.repeat(tiles[:, None], 4, axis=1))
    assert answers.tobytes().decode() == "".join(c if c in "UDLRC" else "?" for c in world.ALPHABET)
    a, b = (tiles[world.ALPHABET.index(c)] for c in "CG")
    tie = a.copy()
    diff = np.flatnonzero((a != b).ravel())
    tie.flat[diff] = np.tile([123, 124], len(diff)//2)
    table = np.array([[a, a, a, b], [a, a, b, b], [a, a, tie, tie],
                      [a, a, a, a], [a, a, a, a]])
    paper = np.count_nonzero(a == 22)
    threshold = int(np.sqrt(256*203**2/(25*paper)))
    for row, delta in zip(table[-2:], (threshold, threshold+1)):
        row[row == 22] += delta
    np.testing.assert_array_equal(check.decode(table), np.array(list("C??C?"), "S1"))
    with pytest.raises(ValueError, match="layout"):
        check.decode(table[:, :3])


def test_deadlines_command_only_and_history():
    images = check.render()
    np.testing.assert_array_equal(images, world.boards())
    starts = np.array([[0, 1, 2], [0, 7, 1], [3, 4, 5], [0, 6, 0], [0, 0, -1]], np.int16)
    paths = ["?"*10+"RC"+"C"*10+"RC", "DRCUC", "U"*11+"R", "DC"+"?"*12, "C"]
    step = iter(range(24))

    def predict(histories):
        j = next(step)
        frames = np.full((len(histories), 8, 64, 64), 253, np.uint8)
        for i, letter in enumerate(p[j] for p in paths if len(p) > j):
            # The apparent outcome is deliberately wrong. A three-vote command
            # must cause a clean four-frame acknowledgement on the true board.
            frames[i, :3, :16, :16] = check.SIGNALS[ord(letter)]
            frames[i, 3:, :16, :16] = world.TILES["L"]
        return frames

    saved = evaluator.rollout(starts, predict, examples=(1, 3))
    result = check.simulate(starts, saved["glyphs"], images)
    for key in result:
        np.testing.assert_array_equal(result[key], saved[key])
    assert result["hit"].tolist() == [[12, 24], [3, 5], [0, 0], [2, 0], [1, 0]]
    metrics = check.score(starts[:4], *(result[k][:4] for k in ("actions", "boards", "hit")))
    assert metrics == dict(n=4, readable=3, teacher=1, closer=2, reached=4, hit=3, shortest=2,
                           excess=10, second=2, second_shortest=1, second_excess=10,
                           moves=55, unreadable=22)


def test_full_recount_from_saved_tiles_rejects_corruption():
    starts, _ = check.trials()
    images = check.render()

    def predict(history):
        frames = np.zeros((len(history), 8, 64, 64), np.uint8)
        frames[:, :4, :16, :16] = world.TILES["C"]
        return frames

    saved = evaluator.rollout(starts, predict)
    scores = check.recount(saved, starts, images)
    assert scores == evaluator.scores(saved)
    assert scores["click"] == dict(n=36, hit=36, unreadable=0)
    assert scores["held"]["hit"] == 0 and scores["seen"]["moves"] == 12*180
    bad = dict(saved, history_sha256=np.array("0"*64))
    with pytest.raises(ValueError, match="history_sha256"):
        check.recount(bad, starts, images)
    saved["glyphs"][5, 3, :3] = world.TILES["U"]
    with pytest.raises(ValueError, match="actions"):
        check.recount(saved, starts, images)
