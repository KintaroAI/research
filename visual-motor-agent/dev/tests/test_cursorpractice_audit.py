"""CPU counterexamples for the task 00438 demonstration audit."""
import json

import numpy as np
import pytest

import cursorpractice_audit as audit
import cursorpractice_train as trainer


# Two complete teacher episodes with a click followed by a history reset.
ROWS = np.array([[1, 3, 3, 1], [2, 3, 3, 0], [3, 3, 4, 0], [3, 4, 4, 0],
                 [4, 4, 34, 0], [1, 2, 2, 1], [2, 2, 14, 0], [2, 14, 14, 0],
                 [8, 14, 14, 0], [14, 14, 12, 0]], dtype=np.uint8)


def test_route_edges_reservations_and_replacements():
    # 5 to 12 goes left to 0 and then down. Cell 13 is held out, 31 was the old block.
    assert set(audit.choices(5, 12, 31)) == set(range(36))-{0, 1, 2, 3, 4, 5, 6, 12, 13, 18, 31}
    tiles = audit.blocks(ROWS)
    np.testing.assert_array_equal(tiles, trainer.placements(ROWS), strict=True)
    assert (tiles[:, 0] != tiles[:, 1]).tolist() == (ROWS[:, 0] == ROWS[:, 1]).tolist()
    assert (tiles[1:, 0] != tiles[:-1, 1]).tolist() == ROWS[1:, 3].astype(bool).tolist()


def test_replay_decodes_click_reset_and_all_clip_groups():
    tiles = audit.blocks(ROWS)
    n = len(ROWS)
    lights = trainer.squares.lights(n, 42601)
    original = trainer.windows(ROWS)
    clips, ids = trainer.render(ROWS, tiles, original, lights)
    np.testing.assert_array_equal(audit.indices(ROWS[:, 3]), ids, strict=True)
    assert ids[0].tolist() == [20]*6+[0, 10]
    assert ids[3].tolist() == [0, 10, 1, 11, 2, 12, 3, 13]
    assert ids[5].tolist() == [25]*6+[5, 15]
    ticks = tuple(range(1, n+1))
    checksum, windows = audit.pixels(ROWS, tiles, lights, ids, ticks, batch=3)
    assert checksum == audit.digest(clips)
    for t in ticks:
        expected = clips[ids[t-1]].reshape(32, 64, 64)
        np.testing.assert_array_equal(windows[t], expected, strict=True)
    # A corrupted unlit board which did not occur as reset padding must still alter the hash.
    assert not (ids == 2*n+1).any()
    clips[2*n+1, 0, 0, 0] += 1
    assert checksum != audit.digest(clips)


@pytest.mark.parametrize("row,column,bad", [(0, 0, 1), (0, 0, 9), (0, 1, 2), (4, 1, 35)])
def test_overlap_or_reserved_even_on_terminal_outcome(row, column, bad):
    tiles = audit.blocks(ROWS)
    # The terminal outcome target 34 also reserves its neighbor 35.
    tiles[row, column] = bad
    with pytest.raises(ValueError, match="reserved"):
        audit.pixels(ROWS, tiles, audit.S.lights(len(ROWS)), audit.indices(ROWS[:, 3]), (1,))


def test_metadata_rejects_wrong_lights_or_missing_boundary_snapshot(tmp_path):
    info = dict(number=423, parent=audit.PARENT, vision=audit.V.shared_vision.SHA256,
                seed=43801, light_seed=42601, updates=100000, lr=3.e-5, width=audit.WIDTH,
                saves=list(audit.SAVES), device="4090")
    path = tmp_path/"info.json"
    for name, suffix in (("weights", "npy"), ("optimizer", "npz")):
        (tmp_path/name).mkdir()
        for t in audit.SAVES:
            (tmp_path/name/f"{t}.{suffix}").touch()
    path.write_text(json.dumps(info))
    assert audit.records(tmp_path, "4090") == info
    path.write_text(json.dumps(dict(info, light_seed=0)))
    with pytest.raises(ValueError, match="settings"):
        audit.records(tmp_path, "4090")
    path.write_text(json.dumps(info))
    (tmp_path/"optimizer/99999.npz").unlink()
    with pytest.raises(ValueError, match="snapshot"):
        audit.records(tmp_path, "4090")
