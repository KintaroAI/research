import hashlib
from types import SimpleNamespace
import numpy as np
import pytest
import torch

import no_replay_verify as V


def test_restart_includes_moments_and_inherited_clock():
    bank = SimpleNamespace(rows=torch.zeros(1, 3, 6), steps=torch.zeros(1),
                           opt=SimpleNamespace(param_groups=[{"lr": 3.e-5}]))
    trainer = SimpleNamespace(bank=bank)
    state = dict(tick=240000, updates=1125600, weights=torch.arange(6).float(),
                 moments=torch.arange(12).float().reshape(2, 6))
    V.restart(trainer, state, 240000)
    assert torch.equal(bank.rows[0, 0], state["weights"])
    assert torch.equal(bank.rows[0, 1:], state["moments"])
    assert bank.steps.item() == 1125600
    assert bank.opt.param_groups[0]["lr"] == 7.5e-6
    with pytest.raises(ValueError, match="clock"):
        V.restart(trainer, dict(state, updates=225120), 240000)
    with pytest.raises(ValueError, match="nonterminal"):
        V.restart(trainer, state, 1000000)


def test_reference_obeys_episode_boundaries_and_checks_image_identity():
    images = np.arange(8, dtype=np.uint8)
    digest = np.frombuffer(hashlib.sha256(images).digest(), np.uint8)
    trace = dict(sha256=np.stack((digest, digest)), starts=np.r_[0:469, 500:969],
                 losses=np.arange(938*2).reshape(-1, 2))
    np.testing.assert_array_equal(V.reference(trace, 1, images), trace["losses"][469:])
    with pytest.raises(AssertionError):
        V.reference(trace, 1, images+1)
    trace["starts"][469] -= 31
    with pytest.raises(AssertionError):
        V.reference(trace, 1, images)
