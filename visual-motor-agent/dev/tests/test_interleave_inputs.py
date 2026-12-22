"""Task 00348. Audit pairing, transition balance and the continuous motion tape."""
import numpy as np
import pytest

import interleave_inputs as I


def test_shuffled_pairs_and_jitter_length_balance():
    fixed, fixed_length = I.schedule("Fixed")
    order, duration = I.schedule("Shuffled")
    jitter_order, varied = I.schedule("Jitter")
    np.testing.assert_array_equal(fixed, np.tile(np.arange(4), (12, 1)))
    np.testing.assert_array_equal(duration, fixed_length, strict=True)
    np.testing.assert_array_equal(order, jitter_order, strict=True)
    np.testing.assert_array_equal(np.sort(order, axis=1), fixed)
    assert order.dtype == np.uint8 and varied.dtype == np.int64
    assert (duration == 1000).all() and (varied.sum(1) == 4000).all()
    assert order[0].tolist() == [3, 2, 1, 0]
    assert varied[0].tolist() == [2000, 96, 504, 1400]
    flat = order.ravel()
    pairs = np.bincount(4*flat[:-1]+flat[1:], minlength=16).reshape(4, 4)
    assert not pairs.diagonal().any()
    assert sorted(pairs[pairs > 0]) == [3]+[4]*11
    for square, lengths in zip(np.split(order, 3), np.split(varied, 3), strict=True):
        for world in range(4):
            assert sorted(lengths[square == world]) == list(I.LENGTHS)
            assert sorted(np.where(square == world)[1]) == [0, 1, 2, 3]
        assert (lengths == lengths[:1]).all()
    assert all(len(set(x)) == 3 for x in varied[::4].T)
    assert I.SAVES[-1] == I.LENGTH == varied.sum() and 16000 in I.SAVES
    with pytest.raises(ValueError, match="Unknown"):
        I.schedule("Other")


def test_rearranging_visits_keeps_the_board_and_motion_chronology():
    first = I.boards(I.SEED, 6)
    phases = np.arange(6, dtype=np.uint8)
    images = I.cross_data.render(I.R.pages(first))
    tape = np.broadcast_to(np.arange(200, 226, dtype=np.uint8)[:, None, None], (26, 64, 64))
    order = np.array([[3, 2, 1, 0], [1, 3, 0, 2]], np.uint8)
    lengths = np.array([[11, 15, 10, 22], [16, 20, 19, 24]])
    frames, meta = I.assemble(order, lengths, first, phases, images, tape)
    assert not frames[:31].any() and frames.dtype == np.uint8
    labels = np.repeat(order.ravel(), lengths.ravel())
    np.testing.assert_array_equal(meta["labels"], labels, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 1], tape, strict=True)
    starts = np.r_[31, 31+np.cumsum(lengths.ravel())[:-1]]
    for j, board_id in [(0, 2), (1, 1), (3, 0), (5, 5), (6, 3), (7, 4)]:
        n = lengths.ravel()[j]
        offset = starts[j]
        ids = (np.arange(n)+board_id)//7
        np.testing.assert_array_equal(frames[offset:offset+n], images[board_id, ids])


def test_motion_observes_once_then_advances_with_null_actions(monkeypatch):
    class Motion:
        t = -1

        def observe(self):
            assert self.t == -1
            self.t = 0
            return self.image()

        def step(self, action):
            assert self.t >= 0 and action.shape == (1, 3) and not action.any()
            self.t += 1
            return self.image(), None, None, None

        def image(self):
            return {"image": np.full((1, 64, 64, 1), self.t, np.uint8)}

    def simulator(n, config, seed):
        assert n == 1 and seed == 348
        return Motion()

    monkeypatch.setattr(I.tapes, "make_world", simulator)
    np.testing.assert_array_equal(I.motion(8)[:, 0, 0], np.arange(8))
