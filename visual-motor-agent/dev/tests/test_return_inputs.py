"""Task 00342. Check handoff alignment, letter cadence and uninterrupted motion."""
import numpy as np
import pytest

import return_inputs as I


def test_letter_cycles_are_separate_and_complete():
    start = I.boards(342, 6)
    cycle = I.pages(start)
    for i, board in enumerate(start):
        current = board
        for page in cycle[i]:
            np.testing.assert_array_equal(page, current)
            current = (np.roll(current, 1) if i % 3 == 0 else
                       I.cross_data.substitute(current, 1) if i % 3 == 1 else
                       I.E.substitute(current, 1))
        np.testing.assert_array_equal(current, board)
    with pytest.raises(ValueError, match="starting boards"):
        I.pages(start[:4])


def test_prior_and_open_substitution_phases_are_not_new_boards():
    for old in (I.shift_check.grids()[0], I.boards(333, 1)[0]):
        first = I.boards(342, 3)
        first[0] = I.E.substitute(old, 9)
        with pytest.raises(ValueError, match="Repeated board"):
            I.validate(I.pages(first))


def test_four_visits_with_carried_history_and_no_motion_restart(tmp_path, monkeypatch):
    prior = np.lib.format.open_memmap(tmp_path/"frames.npy", mode="w+", dtype=np.uint8,
                                      shape=(48031, 64, 64))
    prior[-31:] = np.arange(31)[:, None, None]
    monkeypatch.setattr(I, "verify", lambda path, digest: path)
    monkeypatch.setattr(I, "validate", lambda _: None)
    monkeypatch.setattr(I, "BLOCKS", 2)
    monkeypatch.setattr(I, "LENGTH", 8000)

    class Motion:
        t = -1

        def observe(self):
            assert self.t == -1
            self.t = 0
            return self.image()

        def step(self, action):
            np.testing.assert_array_equal(action, np.zeros((1, 3)))
            self.t += 1
            return self.image(), None, None, None

        def image(self):
            return {"image": np.full((1, 64, 64, 1), self.t % 251, np.uint8)}

    motion = Motion()
    monkeypatch.setattr(I.tapes, "make_world", lambda n, config, seed: motion)
    frames, info = I.continuation(tmp_path)
    assert frames.shape == (8031, 64, 64) and motion.t == 1999
    np.testing.assert_array_equal(frames[:31], prior[-31:])
    np.testing.assert_array_equal(info["labels"], np.repeat([0, 1, 2, 3]*2, 1000))
    np.testing.assert_array_equal(frames[31:][info["labels"] == 1, 0, 0], np.arange(2000) % 251)
    for i, visit in enumerate([0, 2, 3, 4, 6, 7]):
        board = np.random.default_rng([342, i, 0]).permutation(16)
        phase = np.random.default_rng([342, i, 1]).integers(7)
        np.testing.assert_array_equal(info["boards"][i], board)
        assert info["phase"][i] == phase
        for t in (0, 6-phase, 7-phase, 112, 999):
            move = (t+phase)//7
            page = (np.roll(board, move) if visit % 4 == 0 else
                    I.cross_data.substitute(board, move) if visit % 4 == 2 else
                    I.E.substitute(board, move))
            np.testing.assert_array_equal(frames[31+visit*1000+t], I.cross_data.render(page))


def test_visit_boundaries_have_scored_checkpoints():
    assert I.SAVES == I.CHECKPOINTS == (0, 500, 1000, 2000, 3000, 6000, 12000, 24000,
                                        28000, 32000, 36000, 40000, 44000, 48000)
    assert I.LENGTH == I.SAVES[-1] == 12*4*1000
