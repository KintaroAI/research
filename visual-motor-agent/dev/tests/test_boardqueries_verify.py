"""Task 482. Counterfactual queries never write live history, including at a reset."""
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
