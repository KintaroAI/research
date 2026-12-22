import pytest
import torch
from torch.nn import functional as F

import reserve_probe as P
from shift_data import LETTERS, render


def images(positive):
    ids = torch.where(positive, LETTERS.index("m"), LETTERS.index("n"))
    return torch.from_numpy(render(ids.numpy()))[:, None].expand(-1, 8, -1, -1)


def test_m_and_n_are_read_from_the_rendered_targets_only():
    targets = (torch.arange(16)[None, :] + torch.arange(4)[:, None]) % 3 == 0
    pixels = images(targets).clone()
    pixels[:, :6] = 0
    assert torch.equal(P.labels(pixels), targets)
    pixels[2, 6, 0, 0] ^= 1
    with pytest.raises(ValueError):
        P.labels(pixels)


def test_uses_marker_and_two_cues_for_early_state_across_left_padding():
    model = P.Loop("Budget", "cpu")
    rng = torch.Generator().manual_seed(20)
    z = torch.randn(4, 19, 16, 64, generator=rng)
    lengths = torch.tensor([6, 7, 11, 19])
    early, final = P.states(model, z, lengths)
    for i, length in enumerate(lengths.tolist()):
        clips = z[i:i+1, -length:]
        for state, n in ((early, 3), (final, length)):
            expected = model.remember(clips[:, :n], torch.tensor([n]), False)[0]
            torch.testing.assert_close(state[i], expected[0])
    # Distractor changes cannot affect the earlier state.
    z[:, -3:] *= -1
    other, last = P.states(model, z, lengths)
    assert torch.equal(early, other) and not torch.equal(final, last)


def test_two_independent_ridge_probes_with_one_fit_across_positions(monkeypatch):
    rng = torch.Generator().manual_seed(42)
    model = P.Loop("Budget", "cpu")
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(6, 11, 16, 64, generator=rng)
    lengths = torch.tensor([6, 6, 7, 7, 11, 11])
    positive = torch.rand(6, 16, generator=rng) > .3
    monkeypatch.setattr(P, "BATCH", 2)
    coef = P.fit(model, dict(z=x, length=lengths, pixels=images(positive)))
    assert coef.shape == (2, 33) and coef.dtype == torch.float64
    # Compare pooled sufficient statistics with an augmented least-squares fit.
    target = torch.cat((2.*positive.flatten().double()-1., torch.zeros(32)))
    for h, w in zip(P.states(model, x, lengths), coef, strict=True):
        features = (1.5*F.layer_norm(h, (32,))).flatten(0, 1).double()
        augmented = torch.cat((F.pad(features, (0, 1), value=1), torch.eye(32, 33)))
        reference = torch.linalg.lstsq(augmented, target).solution
        torch.testing.assert_close(w, reference, rtol=1.e-9, atol=1.e-10)
    for k, v in model.state_dict().items():
        assert torch.equal(v, initial[k])


def test_score_requires_both_cue_orders_and_distinguishes_raw_state_identity():
    weights = torch.zeros(33, dtype=torch.float64)
    weights[0] = 1.
    h = torch.zeros(4, 16, 32)
    h[::2, :, 0] = 1.
    h[1::2, :, 0] = -1.
    h[1, 0] = h[0, 0]  # One pair gets the same answer twice.
    truth = torch.tensor([P.M, P.N, P.M, P.N])[:, None].expand(4, 16)
    row = P.score(weights, h, torch.zeros_like(h), truth)
    assert (row["hits"], row["n"], row["pct"]) == (31, 32, 100*31/32)
    assert row["N"]["mean_l2"] == 2*31/32
    assert row["N"]["identical"] == 1 and row["N"]["fraction_identical"] == 1/32
    assert row["R"]["identical"] == 32 and row["R"]["normalized_l2"] == 0
    with pytest.raises(ValueError):
        P.score(weights, h, h, torch.full_like(truth, P.M))
