"""CPU-only counterexamples for task 00437. These use no trained weights."""
import json

import numpy as np
import pytest

import cursorblock_audit as audit
import cursorblock_verify as check
import cursorblock_world as world
import cursorfade_verify


def commands(sequence):
    return np.eye(5)[["UDLRC".index(c) for c in sequence]]


def test_layout_inventory_and_independent_rendering():
    images = audit.Table()
    assert len(check.RESERVED) == 72
    assert set(map(tuple, world.trials()[:, 1:])) == check.RESERVED
    for c in range(36):
        choices = check.pools(c)
        for branch in (0, 1):
            assert choices[branch] == list(world.options(c)[branch])
            assert not check.RESERVED.intersection(choices[branch])
    for c, g, b in world.trials():
        np.testing.assert_array_equal(images[c, g, b], world.draw(c, g, b), strict=True)
    with pytest.raises(ValueError, match="board"):
        images[1, 2, 1]


def test_blocked_action_consumes_turn_then_explorer_acts():
    # The seeded first target starts at 4 with goal 24 and blocker 6.
    scores = commands("DLLLLL")
    scores[-1, 1] = .8
    ordinary = check.trajectory(scores, "Ordinary")
    explorer = check.trajectory(scores, "Explorer")
    for data in (ordinary, explorer):
        assert data["before"][0].tolist() == [4, 24, 6]
        assert data["before"][4].tolist() == data["after"][4].tolist() == [7, 24, 6]
        assert data["repeated"][4]
        assert data["proposed"][5] == b"L"
        assert data["familiarity"][5, 2] == 1+2**(-1/4)
    assert ordinary["actions"][5] == b"L" and ordinary["repeated"][5]
    assert explorer["actions"][5] == b"D" and not explorer["repeated"][5]
    assert check.paired(ordinary, explorer, (), ()) == 6
    explorer["familiarity"][5, 2] = 0
    with pytest.raises(ValueError, match="familiarity"):
        check.paired(ordinary, explorer, (), ())


def test_deadline_click_preserves_context_and_changes_target_and_obstacle():
    # Up at the top edge costs a decision. Click on decision 12 is still valid.
    data = check.trajectory(commands("UUUDDDDLLLLCR"), "Ordinary")
    assert data["before"][11].tolist() == [24, 24, 6]
    c, g, b = data["after"][11]
    assert c == 24 and g != 24 and b != 6
    np.testing.assert_array_equal(data["before"][12], data["after"][11])
    assert not data["reset"][12] and not data["familiarity"][12].any()
    table, lights = audit.Table(), check.lights(13)
    np.testing.assert_array_equal(lights, world.squares.lights(13, world.LIGHT_SEED), strict=True)
    clip = audit.window(13, table, data["before"], data["after"], data["reset"],
                        None, data["actions"], lights)
    np.testing.assert_array_equal(clip[16:20], world.signal(24, 24, 6, "C", lights[11]))
    np.testing.assert_array_equal(clip[20:24], np.tile(world.draw(c, g, b), (4, 1, 1)))
    miss = check.trajectory(commands("UUUDDDDLLLLUR"), "Ordinary")
    assert miss["after"][11].tolist() == [18, 24, 6] and miss["reset"][12]
    clip = audit.window(13, table, miss["before"], miss["after"], miss["reset"],
                        None, miss["actions"], lights)
    np.testing.assert_array_equal(clip[:24], np.tile(world.draw(*miss["before"][12]), (24, 1, 1)))


@pytest.mark.parametrize("field", ["familiarity", "actions", "update", "after", "errors"])
def test_stream_rejects_fabricated_records(field, monkeypatch):
    monkeypatch.setattr(check, "END", 13)
    scores = np.zeros((13, 5), np.float32)
    data = check.trajectory(scores, "Explorer")
    data.update(squares=np.broadcast_to(scores[:, None, :, None, None], (13, 4, 5, 8, 8)),
                errors=np.full((13, 3), .1, np.float32))
    signals = check.lights(13)
    check.stream(data, "Explorer", signals)
    assert data["actions"].tobytes() == b"?"*13
    assert data["reset"][12]
    if field == "actions":
        data[field][0] = b"R"
    elif field == "errors":
        data[field][0, 1] = 0
    elif field == "update":
        data[field][1] = False
    else:
        data[field][1, 0] += 1
    with pytest.raises(ValueError, match="Pixel MSE" if field == "errors" else field):
        check.stream(data, "Explorer", signals)


def test_optimizer_clock_and_starting_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "WIDTH", 2)
    monkeypatch.setattr(cursorfade_verify, "WIDTH", 2)
    (tmp_path/"weights").mkdir()
    (tmp_path/"optimizer").mkdir()
    for t in check.TICKS:
        w = np.full(2, t, np.float32)
        np.save(tmp_path/f"weights/{t}.npy", w)
        (tmp_path/f"state_{t}.json").write_text(json.dumps(dict(tick=t, sha256=check.digest(w))))
    for t in check.OPTIMIZER:
        w = np.full(2, t, np.float32)
        np.savez(tmp_path/f"optimizer/{t}.npz", weights=w, m=w, v=w, steps=np.int64(100000+t))
    info = dict(number=422, arm="Ordinary", lr=3.e-6, updates=100000, clock=200000, device="4090",
                ticks=list(check.TICKS), parent=check.PARENT, vision=check.V.shared_vision.SHA256,
                seed=43701, light_seed=43702, alpha=0., half_life=4)
    (tmp_path/"info.json").write_text(json.dumps(info))
    initial = dict(weights=np.zeros(2, np.float32))
    check.snapshots(tmp_path, "Ordinary", initial)
    with pytest.raises(ValueError, match="initial weights"):
        check.snapshots(tmp_path, "Ordinary", dict(weights=np.ones(2, np.float32)))
    np.savez(tmp_path/"optimizer/100000.npz", weights=w, m=w, v=w, steps=np.int64(100000))
    with pytest.raises(ValueError, match="clock"):
        check.snapshots(tmp_path, "Ordinary", initial)
