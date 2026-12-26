"""Tasks 00474–00477. Replay rulings, attempted movements and pre-command success."""
import numpy as np
import pytest

import mazeplan as planner
import mazeplan_verify as audit


def test_veto_uses_runner_up_once_and_never_rejects_unknown_or_click():
    path = np.arange(5, dtype=np.int8)[:, None]
    cursor = np.full_like(path, 17)
    goal = np.full_like(path, 19)
    for choice, expected in ((17, 0), (-3, 1), (-2, 1), (-1, 1), (18, 1)):
        cursor[1, 0] = choice
        assert audit.select("veto", [5, 7, 5, 4, 2], path, cursor, goal, 17, 19) == expected
    assert audit.select("veto", [3, 3, 3, 3, 4], path, cursor, goal, 17, 19) == 4
    assert audit.select("five", [3, 2, 1, 4, 0], path, cursor, goal, 17, 17) == 4


def test_click_reads_previous_frame_and_ignores_the_rest():
    assert audit.progress([4, 4, 1, 1], [10, -1, -1, -1], [10, -1, -1, -1], 0, 10) == (2, 1, 0)
    assert audit.progress([2, 4], [-2, 8], [-2, 8], 3, 4) == (3, 1, 1)
    assert audit.progress([1, 0, 2], [8, 8, -1], [7, 7, 7], 2, 7) == (4, 1, 1)


@pytest.mark.parametrize("arm", ["five", "four", "eight", "value"])
def test_scalar_dream_ranking_matches_batched_choice_with_ties(arm):
    rng = np.random.default_rng(474)
    depth = audit.HORIZON[arm]
    shape = (128, 5, depth)
    paths = rng.integers(5, size=shape, dtype=np.int8)
    paths[:, :, 0] = np.arange(5)
    cursor, goal = rng.integers(-3, 5, size=(2, *shape), dtype=np.int8)
    starts = rng.integers(5, size=(len(paths), 3))
    lamps = rng.integers(3, size=shape[:2])
    pixels = np.zeros((len(paths), 64, 64), np.uint8)
    for j in range(5):
        pixels[:, 4, 8+10*j] = lamps[:, j]
    values = rng.integers(3, size=shape[:2]).astype(np.float32) if arm == "value" else None
    expected = planner.choose(pixels, starts, paths, cursor, goal, values)
    for i, (cell, target, _) in enumerate(starts):
        v = None if values is None else values[i]
        assert expected[i] == audit.select(arm, lamps[i], paths[i], cursor[i], goal[i], cell, target, v)


def test_edges_walls_timeouts_repeated_contacts_and_padding():
    start = np.array([[0, 1, 0], [0, 6, 2], [35, 34, 0]], np.int64)
    actions = np.full((3, 32), -1, np.int8)
    actions[0, :2] = [3, 4]
    actions[1] = 3
    actions[2, :4] = [4, 3, 2, 4]
    after, hit, wall = audit.simulator(start, actions)
    assert wall.sum() == 32 and hit.tolist() == [2, 0, 4]
    assert np.all(after[0, 2:] == -1)
    before = np.column_stack((start[:, None], after[:, :-1]))
    active = actions >= 0
    commands = actions[active]
    rows = dict(actions=actions, hit=hit, after=after)
    for key, states in (("policy", before), ("results", after)):
        rows[key] = np.zeros((*active.shape, 64, 64), np.uint8)
        rows[key][active] = audit.game.render(states[active], commands, audit.check.lights(len(commands), 475))
    used = audit.uses("greedy", actions, actions)
    for name, fill, values in (("branches", -1, commands), ("cursors", -9, after[active][:, 0]),
                               ("goals", -9, after[active][:, 1])):
        rows[name] = np.full((*used.shape, 1), fill, np.int8)
        rows[name][used] = values[:, None]
    audit.layout("greedy", rows, 3, 32)
    _, greedy, selected = audit.choices("greedy", rows, before)
    decoded = audit.audit_results(rows)
    distances = audit.game.distances(start)
    result, _ = audit.summary(rows, before, decoded, wall, greedy, selected, distances, np.ones(3))
    assert result == planner.score(dict(starts=start), rows)[0]
    assert result["repeats"] == 31 and result["timed_out_stuck"] == 1
    assert result["edge"] == result["miss"] == result["shortest"] == 1
    assert result["exact"] == result["scored"] == 36
    assert result["predicted_clicks"] == result["realized_clicks"] == 2
    rows["goals"][0, 2, 0, 0] = 4
    with pytest.raises(ValueError, match="unused branch"):
        audit.choices("greedy", rows, before)
    actions[0, 2] = 3
    with pytest.raises(ValueError, match="after successful"):
        audit.simulator(start, actions)


def test_history_ends_at_actual_previous_result_and_preserves_raw_imagined_pixels():
    rng = np.random.default_rng(476)
    past = rng.integers(256, size=(1, 24, 64, 64), dtype=np.uint8)
    lamps = audit.check.lights(20, 476).reshape(1, 20, 8, 8)
    data = dict(history=past, lights=lamps)
    actions = np.arange(20, dtype=np.int8)[None] % 4
    start = np.array([[15, 17, 0]], np.int64)
    after, _, _ = audit.simulator(start, actions)
    before = np.column_stack((start[:, None], after[:, :-1]))
    history = past.copy()
    for t in range(20):
        prefix = audit.histories(data, actions, before, after, [0], [t])
        audit.exact(prefix, history, "history")
        for states in (before, after):
            frame = audit.game.render(states[:, t], actions[:, t], lamps[:, t])
            history = planner.append(history, frame)
    result = audit.push(past, past[:, 0], actions[:, 0], lamps[:, 0])
    reference = planner.append(past, planner.light(past[:, 0], actions[:, 0], lamps[:, 0]))
    audit.exact(result, reference, "raw feedback")


def test_direction_of_paired_changes():
    earlier = dict(solved=np.array([True, True, False, False, True]))
    later = dict(solved=np.array([False, True, True, False, False]))
    assert audit.paired(earlier, later) == dict(solved=dict(gained=1, lost=2))
