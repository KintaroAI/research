"""Task 00406. Small CPU checks for fresh boards, true motion and open input exclusions."""
import numpy as np
import pytest

import tencontest_inputs as tape


def test_visits_and_counts():
    assert tape.ORDER == ("Discs", "Breakout", "A")
    assert (tape.TICKS, tape.VISITS, tape.VISIT) == (1000000, 500, 2000)
    assert [len(range(i, tape.VISITS, 3))*tape.VISIT for i in range(3)] == [
        334000, 334000, 332000]


def test_boards_change_every_500_ticks_and_rotate_every_seven():
    visits = np.empty((2, tape.VISIT, 64, 64), np.uint8)
    meta = tape.letters(visits)
    assert (meta["boards"], meta["open_boards"]) == (8, 128)
    for i, clip in enumerate(visits.reshape(8, 500, 64, 64)):
        page = tape.X.grid("A", tape.FIRST+i)
        for t in (0, 6, 7, 112, 499):
            np.testing.assert_array_equal(clip[t], tape.X.render(np.roll(page, t//7)))
    boards = np.stack([tape.X.grid("A", tape.FIRST+j) for j in range(664)])
    tape.check_pages(boards, tape.X.exam("A")["history"][0, :, -1])
    with pytest.raises(ValueError, match="Overlapping"):
        tape.check_pages(boards, np.roll(boards[91:92], 9, axis=1))


@pytest.mark.parametrize("name", ["discs", "court"])
def test_small_batch_matches_world_through_last_step(name):
    settings = tape.cadence_tape.environments()[name]
    actual = np.empty((2, 9, 64, 64), np.uint8)
    tape.simulate(actual, settings, tape.SEED)
    w = tape.make_world(2, tape.make_config(settings, auto_reset=True), seed=tape.SEED)
    expected = [w.observe()["image"][..., 0]]
    for _ in range(8):
        expected.append(w.step(np.zeros((2, 3)))[0]["image"][..., 0])
    np.testing.assert_array_equal(actual, np.stack(expected, axis=1))


def test_excludes_whole_visits_on_exact_input_match_and_redraws_only_those(monkeypatch):
    target = np.empty((3, 26, 1, 1), np.uint8)
    source = np.arange(target.size, dtype=np.uint8).reshape(target.shape)
    histories = np.stack((source[0, :24], source[1, 1:25], source[2, 2:]))
    histories[1, -1] = 255  # same first 23 frames but different last image
    assert tape.overlaps(source, histories) == [(0, 0, 0), (2, 2, 2)]

    def draw(batch, env, seed):
        if seed == tape.SEED:
            batch[:] = source
        else:
            batch[:] = np.array([215, 216], np.uint8)[:, None, None, None]

    monkeypatch.setattr(tape, "simulate", draw)
    result = tape.motion(target, {}, histories, [1001])
    assert [b["visits"] for b in result["batches"]] == [[0, 1, 2], [0, 2]]
    np.testing.assert_array_equal(target[1], source[1])
    assert (target[0] == 215).all() and (target[2] == 216).all()
    assert not tape.overlaps(target, histories)
    with pytest.raises(ValueError, match="fresh"):
        tape.motion(target, {}, histories, [tape.SEED])
