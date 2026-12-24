"""Matched practice must differ from the old histories only at the gray tile."""
import numpy as np

import cursor_train
import cursor_world
import cursorblock_world as block
import cursorpractice_scores as scores
from cursorpractice_train import placements, render
import square_train
import square_world


def test_preserve_history_except_obstacle():
    teach = cursor_world.demonstrations(95, 43201)
    tiles = placements(teach)
    labels = cursor_train.windows(teach)
    masks = square_world.lights(len(teach), square_world.LIGHT_SEED)
    clips, indices = render(teach, tiles, labels, masks)
    old = square_train.render(square_world.boards().reshape(-1, 64, 64), labels[:, 6], masks)
    originals = square_train.indices(labels)
    for i, row in enumerate(teach):
        cursor, goal, after, fresh = map(int, row)
        b, end = tiles[i]
        if i and not fresh:
            assert tiles[i-1, 1] == b
        if fresh:
            assert np.all(indices[i, :6] == 2*len(teach)+i)
            if i:
                assert tiles[i-1, 1] != b
        assert (b != end) == (cursor == goal)
        assert b not in block.reserved(goal)
        assert end not in block.reserved(after)
        assert b not in {c for c, _ in cursor_world.path(cursor, goal)}
        original = old[originals[i]]
        new = clips[indices[i]]
        changed = original != new
        assert (changed.sum((2, 3)) == 49).all()
        assert (original[changed] == 37).all() and (new[changed] == block.GRAY).all()


def test_directions_require_both_placements():
    trials = block.trials()
    boards = np.zeros((360, 2, 3), np.int16)
    boards[:72, 1, 0] = trials[:72, 2].reshape(-1, 2)[:, ::-1].reshape(-1)
    boards[0, 1, 0] = trials[0, 0]
    hit = np.full(360, 3, np.int16)
    hit[0], hit[2] = 0, 5
    result = scores.paired(trials, boards, hit)
    assert result["UL"] == dict(first=8, three=8)
    assert sum(x["three"] for x in result.values()) == 34


def test_absolute_tolerance_and_gain_are_both_required():
    def outcome(current, prior):
        initial = dict(paired=dict(three=2), clear=dict(hit=current), prior_clear=dict(hit=prior),
                       practice_gain=dict(gained=current-prior, lost=0))
        late = dict(paired=dict(three=18), held=dict(second=144))
        return scores.decision({arm: dict(scores={"0": initial, "75000": late, "100000": late})
                                for arm in block.ARMS})
    assert outcome(144, 126)["visual_tolerance"]
    assert not outcome(143, 120)["visual_tolerance"]
    assert not outcome(160, 143)["visual_tolerance"]
