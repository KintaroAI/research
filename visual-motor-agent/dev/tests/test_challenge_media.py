"""Task 00233. Match activity to training, then freeze the teams for the crossings."""
import numpy as np
from PIL import ImageColor
import pytest

import challenge_media as C


def fixture(root):
    base = np.array([[0], [500]])
    starts = (base+np.arange(469)).ravel()
    origin = (base+np.arange(23, 488, 16)).ravel()[1:]
    ids = np.tile(np.uint8([7, 8, 9, 0]), (59, 1))
    ids[0] = [4, 8, 9, 7]
    ids[1] = [7, 8, 9, 1]
    ids[2:] = [7, 8, 1, 9]
    # At trial one ID 4 wins but the outsider is even better.
    # At trial two ID 9 is worst but its challenger is worse still.
    errors = np.tile(np.float32([.1, .2, .3, .25]), (59, 1))
    errors[:2, 3] = [.01, .4]
    after = np.vstack((ids[1:, :3], ids[-1, :3]))
    swaps = np.full(59, -1, np.int8)
    swaps[:2] = [0, 2]
    teams = np.tile(np.uint8([7, 8, 1]), (938, 1))
    teams[:17] = [4, 8, 9]
    teams[17:33] = [7, 8, 9]
    np.savez(root / "training_1000.npz", starts=starts, ids=teams)
    np.savez(root / "contests_1000.npz", origin=origin, ids=ids, errors=errors, after=after, swap=swaps)
    return starts, teams


def test_decisions_do_not_leak_and_swaps_wait_for_the_update(tmp_path):
    starts, teams = fixture(tmp_path)
    first, last = C.episodes(tmp_path, 1000)
    assert (first.active[:31] == -1).all()
    assert first.verdict.tolist() == list(range(47, 500, 16))
    assert first.winner[:2].tolist() == [4, 7]
    assert first.out[:3].tolist() == [4, 9, -1]
    assert (first.pending[:39] == -1).all() and (first.pending[39:48] == 7).all()
    assert (first.pending[48:55] == -1).all()
    assert first.active[47:49].tolist() == [[4, 8, 9], [7, 8, 9]]
    assert first.active[63:65].tolist() == [[7, 8, 9], [7, 8, 1]]
    assert (last.active[:32] == first.active[-1]).all()
    assert last.verdict[0] == 31 and (last.pending[23:32] == 9).all()
    teams[16] = teams[17]
    np.savez(tmp_path / "training_1000.npz", starts=starts, ids=teams)
    with pytest.raises(AssertionError):
        C.episodes(tmp_path, 1000)


def test_lights_match_current_roles_and_history(tmp_path):
    fixture(tmp_path)
    views = C.episodes(tmp_path, 1000)
    frames = np.broadcast_to(np.arange(49, dtype=np.uint8)[:, None, None], (49, 64, 64))
    indices = np.arange(20)
    for t, frame in enumerate(C.replay(frames, views, 0, 1000)):
        assert frame[270, 175, 1] == t
        for x, view in zip(C.COLUMNS, views):
            target = np.tile(ImageColor.getrgb(C.CARD), (20, 1))
            for i, color in zip((*view.active[t], view.pending[t]), C.COLORS):
                if i >= 0:
                    target[i] = ImageColor.getrgb(color)
                    np.testing.assert_array_equal(frame[631+14*i, x+t], target[i])
            np.testing.assert_array_equal(frame[172+62*(indices//5), x+9+62*(indices%5)], target)


def test_inconsistent_team_metadata_is_rejected(tmp_path):
    folder = tmp_path / "Warm_s1"
    folder.mkdir()
    (folder / "verify_60000.json").write_text('{"active":{"0":[1,2,3]}}')
    runs = {"Warm_s1": {"teams": {"0": [2, 1, 3]}}}
    with pytest.raises(ValueError, match="active trio"):
        C.forecasts(tmp_path, runs, None, 0)
