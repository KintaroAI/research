"""Tasks 482–483. Counterfactual queries and doubling the sampling frequency."""
import hashlib

import numpy as np
import pytest

import boardqueries_verify as audit
import mazecursor as maze


def example():
    lights = maze.strip.lights(32, 48201)[:, 0]
    plan = {"lights": lights[None]}
    steps = np.array([29, 30, 31])
    old = np.array([[12, 30, 1 << 13], [6, 30, 1 << 13], [0, 30, 1 << 13]])
    moves = np.array([0, 0, 3], np.int8)
    forced = np.array([3, 0, 3], np.int8)
    data = dict(before=old, actions=moves, game=np.zeros(3, int), step=steps,
                timeout=np.array([False, False, True]))
    after = old.copy()
    after[:, 0] = [12, 0, 1]
    film = [maze.frame(old[0])]*24
    commands, targets, hashes = [], [], []
    for i, (a, b) in enumerate(zip(moves, forced, strict=True)):
        lamp = lights[steps[i]]
        commands.append(maze.frame(old[i], b, lamp))
        targets.append(maze.frame(after[i], b, lamp))
        past = np.stack(film[-23:]+[commands[-1]])
        hashes.append(hashlib.sha256(past.tobytes()).hexdigest())
        actual = old[i+1] if i < 2 else (30, 12, 0)
        film.extend([maze.frame(old[i], a, lamp), maze.frame(actual, a, lamp)])
    data["outcome"] = np.stack(targets)
    queries = dict(before=old.copy(), after=after, command=np.stack(commands), target=np.stack(targets),
                   ticks=np.arange(1, 4), direction=forced.copy(), input_sha256=np.array(hashes, "S64"),
                   forecast=np.stack(targets), mse=np.zeros(3, np.float32))
    return plan, data, np.stack(film), queries, forced


def test_query_at_deadline_preserves_old_board_and_lamp():
    plan, data, film, saved, a = example()
    assert audit.queries(plan, data, film, saved, a) == (3, 2, 1)
    saved["target"][-1] = film[-1]
    with pytest.raises(ValueError, match="Simulated target"):
        audit.queries(plan, data, film, saved, a)


def test_comparison_for_duplicates_only():
    plan, data, film, saved, a = example()
    data["outcome"][0, 17, 7] = 233
    audit.queries(plan, data, film, saved, a)
    data["outcome"][1, 17, 7] = 233
    with pytest.raises(ValueError, match="duplicate"):
        audit.queries(plan, data, film, saved, a)


def test_hypothetical_command_must_not_enter_observed_frames():
    plan, data, film, saved, a = example()
    film[24] = saved["command"][0]
    with pytest.raises(ValueError, match="Alternate input"):
        audit.queries(plan, data, film, saved, a)


def test_rounding_interval_ignores_command_pixels_and_detects_invalid_mse():
    targets = np.zeros((2, 64, 64), np.uint8)
    image = np.zeros_like(targets)
    image[:, :16] = 255
    image[1, 16:] = 255
    low, high = audit.bounds(image, targets)
    np.testing.assert_allclose(low, [0., (254.5/255)**2])
    np.testing.assert_allclose(high, [(.5/255)**2, 1.])
    audit.check_mse(image, targets, np.array([0., 1.], np.float32))
    with pytest.raises(ValueError, match="rounded board"):
        audit.check_mse(image, targets, np.array([.25, 1.], np.float32))


def test_unrounded_float32_mse_lies_in_bounds():
    rng = np.random.default_rng(48202)
    target = rng.integers(256, size=(129, 64, 64), dtype=np.uint8)
    real = rng.random(target.shape, dtype=np.float32)
    mse = ((real[:, 16:]-target[:, 16:].astype(np.float32)/255)**2).mean(axis=(1, 2))
    audit.check_mse(np.rint(255*real).astype(np.uint8), target, mse)


def test_doubled_schedule_preserves_every_vm467_direction():
    base = audit.random_play.schedule()
    original = base.copy()
    updated = audit.doubled(base)
    np.testing.assert_array_equal(original, base)
    assert (updated[:12000] == -1).all()
    keep = original >= 0
    np.testing.assert_array_equal(updated[keep], original[keep])
    added = ~keep & (updated >= 0)
    np.testing.assert_array_equal(added.reshape(5, -1).sum(1), [0, 600, 600, 600, 600])
    np.testing.assert_array_equal(np.bincount(updated[added]), [605, 603, 579, 613])
    np.testing.assert_array_equal(np.flatnonzero(added)[::600]+1, [12032, 24008, 36005, 48002])


def test_different_original_draw_is_rejected():
    old = audit.random_play.schedule()
    i = np.flatnonzero(old >= 0)[0]
    old[i] = (old[i]+1) % 4
    with pytest.raises(ValueError, match="Original query schedule"):
        audit.doubled(old)


def test_split_counts_use_each_observed_board_and_keep_duplicate_queries():
    _, data, _, saved, _ = example()
    original = np.full(60000, -1, np.int8)
    saved["ticks"] = np.array([12032, 24500, 59400])
    ids = saved["ticks"]-1
    saved["direction"] = original.copy()
    saved["direction"][ids] = [3, 0, 3]
    original[ids[1:]] = [0, 3]
    actions = np.zeros(60000, np.int8)
    actions[ids] = data["actions"]
    life = dict(actions=actions, hit=np.zeros(60000, bool), timeout=np.arange(60000) == ids[-1])
    saved["forecast"][1] = 0
    counts = audit.coverage(life, saved, original)
    assert [s["n"] for s in counts["periods"]] == [1, 1, 0, 1]
    assert counts["extra"]["wall_correct"] == counts["extra"]["n"] == 1
    assert counts["original"]["duplicate"] == counts["original"]["n"] == 2
    assert counts["original"]["live_reset"] == counts["original"]["correct"] == 1
    for key, total in counts["total"].items():
        assert counts["original"][key]+counts["extra"][key] == total
