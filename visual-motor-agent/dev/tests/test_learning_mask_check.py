import numpy as np
import pytest

import learning_mask as M
import learning_mask_check as K


def test_permutation_is_shared_across_recent_and_replay():
    world = np.broadcast_to(np.arange(200)[:, None] % 2, (200, 8))
    pure = np.ones_like(world, bool)
    reverse = 1 - world
    assert K.decision("Cold", reverse, world, pure)["specialized"]
    assert not K.decision("Warm", reverse, world, pure)["specialized"]
    reverse[:, 0] = world[:, 0]
    assert not K.decision("Cold", reverse, world, pure)["specialized"]


def test_no_pooling_and_inclusive_limits():
    world = np.broadcast_to(np.arange(200)[:, None] % 2, (200, 8))
    pure = np.ones_like(world, bool)
    choices = world.copy()
    choices[:10:2, 0] = 1
    assert K.decision("Warm", choices, world, pure)["specialized"]
    choices[10, 0] = 1
    assert not K.decision("Warm", choices, world, pure)["specialized"]
    choices[:] = 0
    choices[:2] = 1
    assert K.decision("Cold", choices, world, pure)["monopoly"]
    choices[2, 0] = 1
    assert not K.decision("Cold", choices, world, pure)["monopoly"]
    with pytest.raises(ValueError, match="Missing pure"):
        K.decision("Cold", choices, world, world == 1)


@pytest.mark.parametrize("seed", (1, 2))
def test_counts_use_time_of_update_and_visits(seed):
    origins = M.schedule(seed, 24000)
    world = M.labels(seed, origins)
    choice = world.copy()
    choice[:-12000] = 0
    # Every mixed example in the late window takes the opposite path.
    recent = origins[-12000:]
    mixed = recent//2000 != (recent+31)//2000
    choice[-12000:][mixed] ^= 1
    error = np.zeros((*origins.shape, 2), np.int64)
    stats = K.summarize("Warm", choice, error, origins, world)
    assert stats["specialized"]
    # In the first five switches all windows went to A. Every entry into B was wrong.
    assert stats["newest"]["mixed_wrong"] == (6 + (3 if seed == 1 else 2))*31
    assert stats["newest"]["mixed"] == 11*31
    assert stats["replay"]["mixed_wrong"] >= int(mixed[:, 1:].sum())
    assert stats["last_n"] == 12000*8
    assert sum(row["n"] for row in stats["last_pure"]) == stats["last_n"] - mixed.sum()
    assert sum(row["n"] for row in stats["visits"]) == choice.size
    assert sum(row["pure_n"] for row in stats["visits"]) == 12*1969
    assert sum(row["newest_a"]+row["replay_a"] for row in stats["visits"]) == int((choice == 0).sum())
    assert all(row["world"] == (j+seed-1) % 2 for j, row in enumerate(stats["visits"]))
