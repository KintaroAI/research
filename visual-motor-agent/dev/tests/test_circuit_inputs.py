"""The first transition counts, and each world keeps its own time."""
from collections import Counter

import numpy as np
import pytest

import circuit_inputs as C


def test_circuit_includes_predecessor_and_all_sixty_changes():
    order = C.schedule()
    assert order.dtype == np.uint8 and order.shape == (60,)
    assert order[:10].tolist() == [1, 2, 4, 0, 1, 3, 0, 1, 2, 4]
    assert order[-1] == 4 and len(order)*C.PERIOD == C.SAVES[-1] == C.LENGTH
    edges = Counter(zip([4, *order[:-1]], order, strict=True))
    assert edges == {(i, j): 3 for i in range(5) for j in range(5) if i != j}
    assert C.WORLDS == ("A", "Discs", "D", "E", "Breakout")


def test_prefix_phases_and_chronological_motion():
    order = np.array([2, 3, 1, 0, 4, 1, 3, 4, 0, 2], np.uint8)
    period = 13
    first = C.boards(C.SEED, 6)
    phases = np.arange(6, dtype=np.uint8)
    images = C.cross_data.render(C.R.pages(first))
    prefix = np.arange(31*64*64, dtype=np.uint8).reshape(31, 64, 64)
    discs = np.broadcast_to(np.arange(26, dtype=np.uint8)[:, None, None], (26, 64, 64))
    court = discs+100
    hits = np.arange(26) % 3 == 1
    frames, record = C.assemble(prefix, order, period, first, phases, images, discs, court, hits)
    labels = np.repeat(order, period)
    np.testing.assert_array_equal(record["labels"], labels, strict=True)
    np.testing.assert_array_equal(frames[:31], prefix, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 1], discs, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 4], court, strict=True)
    np.testing.assert_array_equal(record["success"][labels == 4], hits, strict=True)
    assert not record["success"][labels != 4].any()
    for visit, board in ((0, 1), (1, 2), (3, 0), (6, 5), (8, 3), (9, 4)):
        offsets = np.arange(period)
        expected = images[board, (offsets+board)//7]
        np.testing.assert_array_equal(frames[31+visit*period+offsets], expected, strict=True)


@pytest.mark.parametrize("world", ["court", "discs"])
def test_motion_preserves_observe_then_zero_action_order(monkeypatch, world):
    class Simulator:
        moment = 0

        def observe(self):
            return {"image": np.full((1, 64, 64, 1), self.moment, np.uint8)}

        def step(self, action):
            assert action.shape == (1, 3) and not action.any()
            self.moment += 1
            return self.observe(), None, None, {"success": [self.moment == 3]}

    def spawn(n, config, seed):
        assert n == 1 and seed == 353
        return Simulator()

    monkeypatch.setattr(C.tapes, "make_world", spawn)
    frames, hits = C.motion(world, 8)
    np.testing.assert_array_equal(frames[:, 0, 0], np.arange(8))
    np.testing.assert_array_equal(hits, (np.arange(8) == 3) & (world == "court"))
