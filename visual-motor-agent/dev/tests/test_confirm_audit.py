"""Independent checks of paired and glyph errors under isolated reversals."""
import numpy as np
import pytest

import confirm_audit as A
import confirm_scores as C
from shift_data import render


def test_exact_open_noise_and_block_interiors():
    flips = A.confirm_data.test_noise()
    A.check_noise(flips)
    assert not flips[:3328].any() and not flips[6400:].any()
    for block in flips[3328:6400].reshape(12, 256):
        for part in np.split(block, (40, 120, 176)):
            assert part.sum() == part[8:-8].sum() == 1
    flips[3328] = True
    with pytest.raises(ValueError, match="perturbations"):
        A.check_noise(flips)


def test_outcome_cannot_affect_its_own_selection():
    flips = A.confirm_data.test_noise()
    first = np.flatnonzero(flips)[0]
    clean = {key: np.zeros(s, np.uint8) for key, s in A.A.SHAPES.items()}
    noisy = {key: v.copy() for key, v in clean.items()}
    route = np.full(7936, -1, np.int8)
    alternate = route.copy()
    alternate[first] = 0
    with pytest.raises(ValueError, match="Future feedback"):
        A.check_shared(clean, noisy, route, alternate, flips)
    alternate[first] = -1
    alternate[first+1] = 0
    noisy["R"][first+1-3328] = 3
    A.check_shared(clean, noisy, route, alternate, flips)
    noisy["R"][first-3328] = 4
    with pytest.raises(ValueError, match="Same route"):
        A.check_shared(clean, noisy, route, alternate, flips)


def test_original_rule_is_scored_even_at_reversals(monkeypatch):
    ids = np.broadcast_to(np.arange(1536)[:, None] % 2, (1536, 16))
    pages = dict(R=render(ids), N=render(1-ids), S=render(ids+2))
    truth = {k: A.read(pages[k]) for k in pages}
    monkeypatch.setattr(C.S, "targets", lambda: truth)
    monkeypatch.setattr(C.P, "score", lambda _: {"counts": {}})
    monkeypatch.setattr(A.H, "recount", lambda p, y: {"counts": {}})
    r, n = A.confirm_data.test_noise()[3328:6400].reshape(2, 1536)
    pages["R"][r] = render(1-ids[r])
    pages["N"][n] = render(ids[n])
    expected = A.scores(pages, truth | dict(A=None, D=None, O=None))
    assert expected == C.score(pages | dict(A=None, D=None, O=None, Discs=None))
    for key in ("R", "N"):
        assert expected["glyphs"]["counts"][key] == dict(hits=24192, n=24576)
        assert expected["counts"][key] == dict(hits=11904, n=12288)
