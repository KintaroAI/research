import numpy as np
import pytest

import freshfive
import liveonce
import oncefresh


def test_exact_policies_on_third_recording():
    for key in ("ARMS", "Router", "SAVES", "FULL", "decisions", "STRIDE"):
        assert getattr(liveonce, key) is getattr(oncefresh, key)
    for key in ("SEED", "FRAMES", "STREAM"):
        assert getattr(freshfive, key) == getattr(oncefresh, key)


def test_quarter_prefix_control(tmp_path):
    sparse, dense = [tmp_path/x for x in ("sparse", "dense")]
    for root, second in [(sparse, 5), (dense, 2)]:
        folder = root/"Quarter"
        folder.mkdir(parents=True)
        np.save(folder/"live.npy", np.array([1, 2]))
        np.savez(folder/"training.npz", writes=[2, second], chosen=[2], active=[0],
                 losses=[0.01], scores=[[1.0]*5])
    np.save(dense/"Quarter"/"live.npy", np.array([0, 2]))
    with pytest.raises(AssertionError):
        oncefresh.compare(sparse, dense)
    np.save(dense/"Quarter"/"live.npy", np.array([1, 3]))
    oncefresh.compare(sparse, dense)
    assert (sparse/"prefix.json").exists()
