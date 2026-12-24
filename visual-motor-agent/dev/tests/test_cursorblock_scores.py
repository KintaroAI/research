import numpy as np
import pytest

import cursorblock_scores as s


def example():
    # First goal blocked on the right. Move down, across and click. Then time out on a block.
    actions = np.frombuffer(b"RDRRC"+b"U"*12+b"L", dtype="S1")
    before = np.array([[0, 8, 1], [0, 8, 1], [6, 8, 1], [7, 8, 1], [8, 8, 1]] +
                      [[8, 4, 2]]*12 + [[35, 9, 21]], np.uint8)
    after = np.roll(before, -1, axis=0)
    after[-2] = before[-2]
    after[-1] = [34, 9, 21]
    reset = np.zeros(len(before), bool)
    reset[[0, -1]] = True
    proposals = actions.copy()
    proposals[1] = b"R"
    return dict(before=before, after=after, reset=reset, actions=actions, proposed=proposals,
                familiarity=np.zeros((len(before), 5)), repeated=np.all(before == after, axis=1))


def test_timeouts_and_clicks():
    flags = s.events(example())
    sums = {k: int(v.sum()) for k, v in flags.items()}
    assert sums["starts"] == 3 and sums["goals"] == 2
    assert sums["hits"] == sums["recovered"] == sums["assisted_hits"] == 1
    assert sums["collided"] == 2 and sums["collisions"] == 13
    assert sums["after_collision"] == 12 and sums["move_after"] == sums["change_after"] == 1
    assert sums["timeouts"] == 1 and sums["overrides"] == 1
    assert sums["wall"] == sums["collision_free"] == 0
    assert sums["on_route"] == sums["on_route_hits"] == 1


def test_reserved_layout_rejected():
    data = example()
    data["after"][-1] = 34, 9, 8
    with pytest.raises(ValueError, match="Reserved"):
        s.events(data)


def test_threshold_requires_both_late_tests():
    def row(paired, retained):
        return dict(paired=dict(three=paired), held=dict(second=retained))

    def scores(paired, late):
        return dict(scores={"0": row(0, 180), "75000": row(paired, 144), "100000": row(18, late)})

    arms = dict(Ordinary=scores(17, 144), Explorer=scores(18, 143))
    result = s.decide(arms)
    assert not any(a["both"] for a in result["arms"].values())
    assert result["arms"]["Explorer"]["anticipates"]
    assert result["arms"]["Ordinary"]["retained"]
    assert not result["explorer_margin"]
