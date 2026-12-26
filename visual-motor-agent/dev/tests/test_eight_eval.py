"""Open forecasts, causal feedback and the two different definitions of a valid horizon."""
import numpy as np
import pytest

import cursor_world
import cursorblock_world
import eight
import eight_eval as ev


@pytest.fixture(scope="module")
def data():
    return ev.probes()


def test_starts_and_context(data):
    clear = data["starts"][ev.CLEAR]
    np.testing.assert_array_equal(clear[:, :2], cursor_world.splits()["held"][:, :2])
    np.testing.assert_array_equal(data["starts"][ev.WARM], clear)
    np.testing.assert_array_equal(data["lights"][ev.WARM], data["lights"][ev.CLEAR])
    np.testing.assert_array_equal(data["starts"][ev.DETOUR], cursorblock_world.trials()[72:216])
    np.testing.assert_array_equal(data["previous"][:, -1], clear)
    assert (data["prior_actions"][:, -1] == 4).all()
    history = ev.initial_history(data)
    assert history.shape == (504, 24, 64, 64)
    assert (history[:324] == history[:324, :1]).all()
    np.testing.assert_array_equal(eight.actions(history[ev.WARM]), data["prior_actions"])
    np.testing.assert_array_equal(ev.decode(history[ev.WARM]), data["previous"][:, 1:])


def test_legal_paths(data):
    prior, actions = data["previous"], data["prior_actions"]
    boards = np.concatenate((prior, data["future"]), axis=1)
    moves = np.concatenate((actions, data["teacher"]), axis=1)
    for row, keys in zip(boards, moves, strict=True):
        for (c, g, b), (dest, goal, block), a in zip(row[:-1], row[1:], keys, strict=True):
            key = cursor_world.teacher(c, g)
            assert cursor_world.COMMANDS[a] == key
            assert cursor_world.move(c, key) == dest
            assert block not in (dest, goal)
            assert (goal != g) == (block != b) == (key == "C")


def test_individual_frames_and_click_boundary(data):
    target, goal, teacher = data["target"], data["future"], data["teacher"]
    np.testing.assert_array_equal(ev.decode(target), goal)
    np.testing.assert_array_equal(eight.actions(target), teacher)
    metrics = ev.horizon(ev.decode(target), goal, teacher, teacher)
    assert metrics["boards"] == metrics["joint_prefix"] == [180, 161, 126, 98, 69, 34, 15, 5]
    assert metrics["commands"] == metrics["command_prefix"] == [180, 180, 161, 126, 98, 69, 34, 15]
    bad = teacher.copy()
    bad[teacher == 4] = 0
    row = ev.horizon(goal, goal, bad, teacher)
    assert row["correct"] == metrics["boards"]
    unchanged = np.repeat(data["starts"][ev.CLEAR, None], 8, axis=1)
    assert ev.horizon(unchanged, goal, teacher, teacher)["exact"] == [0]*8


def test_template_reader_rejects_missing_and_extra_cursors(data):
    frame = data["target"][:1].copy()
    c, g, b = data["future"][0, 0]
    old = cursorblock_world.draw(c, g, b)
    blank = cursorblock_world.draw((c+1) % 36, g, b)
    y, x = 17+8*(c//6), 9+8*(c % 6)
    frame[0, 0, y:y+7, x:x+7] = blank[y:y+7, x:x+7]
    assert ev.decode(frame)[0, 0, 0] == -1
    frame[0, 0] = old
    new = next(i for i in range(36) if i not in (c, g, b))
    y, x = 17+8*(new//6), 9+8*(new % 6)
    extra = cursorblock_world.draw(new, g, b)
    frame[0, 0, y:y+7, x:x+7] = extra[y:y+7, x:x+7]
    assert ev.decode(frame)[0, 0, 0] == -2


def test_simulation_and_prefix():
    starts = np.array([[0, 1, 6], [0, 6, 1]], dtype=np.int16)
    actions = np.array([[3, 4, 1], [3, 4, 1]], dtype=np.int8)
    states = ev.simulation(starts, actions)
    assert states[:, :, 0].tolist() == [[1, -1, -1], [0, 0, 6]]
    guessed = states.copy()
    guessed[1, 0, 0] = -1
    row = ev.horizon(guessed, states)
    assert row["boards"] == [2, 1, 1]
    assert row["exact"] == [1, 1, 1]
    assert row["prefix"] == [1, 0, 0]


def test_only_first_command_leads_to_real_feedback():
    starts = np.array([[0, 1, 6], [0, 6, 1]], np.int16)
    history = np.repeat(np.stack([cursorblock_world.draw(*s) for s in starts])[:, None], 24, 1)
    lights = np.full((2, 3, 8, 8), 225, np.uint8)
    seen = []

    def predict(images):
        seen.append(images.copy())
        result = np.zeros((len(images), 8, 64, 64), np.uint8)
        # A stale state and contradictory later commands should never enter the next observation.
        result[:, 1:, 4:12, 8:16] = 255
        x = [38, 48, 18][len(seen)-1]
        result[:, 0, 4:12, x:x+8] = 225
        return result

    rows = ev.rollout(starts, history, lights, predict, np.arange(2))
    assert rows["hit"].tolist() == [2, 0]
    assert rows["actions"].tolist() == [[3, 4, -1], [3, 4, 1]]
    assert rows["boards"][1, :, 0].tolist() == [0, 0, 0, 6]
    assert [len(x) for x in seen] == [2, 2, 1]
    np.testing.assert_array_equal(seen[1][:, :-1], seen[0][:, 1:])
    np.testing.assert_array_equal(seen[1][0, -1], eight.frame((1, 1, 6), 3, lights[0, 0]))
    np.testing.assert_array_equal(seen[2][0, -1], eight.frame((0, 6, 1), 4, lights[1, 1]))


def test_exposure_separates_partial_state_matches(data):
    starts = data["starts"]
    before = starts[:1].copy()
    before[0, 2] = (before[0, 2]+1) % 36
    result = ev.exposure(starts, before, before)["clear"]["all"]
    assert result["seen_starts"] == 0 and result["seen_cursor_target"] == 1
    result = ev.exposure(starts, before, starts[:1])["clear"]["all"]
    assert result["seen_starts"] == result["seen_target_block"] == 1
