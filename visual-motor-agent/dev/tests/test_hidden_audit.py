"""Task 00286. CPU checks of default paths and independent score reconstruction."""
import numpy as np
import pytest

import hidden_audit as H
import hidden_scores as S
from shift_data import render


def fixture_paths():
    original = {k: np.zeros(s, np.uint8) for k, s in H.A.SHAPES.items()}
    original["N"][:] = 1
    current = {k: x.copy() for k, x in original.items()}
    current["N"][:] = 0
    return original, current, np.full(7936, -1, dtype=np.int8)


def test_shared_opening_defaults_and_r_changes():
    old, current, slots = fixture_paths()
    H.check_paths("Hidden_0", slots, current, old)
    with pytest.raises(ValueError, match="default N"):
        H.check_paths("Visible_0", slots, current, old)
    slots[3328] = 0
    current["R"][0] = 4
    with pytest.raises(ValueError, match="at zero"):
        H.check_paths("Hidden_0", slots, current, old)
    hist, changed = H.check_paths("Hidden_6000", slots, current, old)
    assert changed == 1 and hist["R"] == (1535, 1, 0)
    with pytest.raises(ValueError, match="fixed choices"):
        H.check_paths("HiddenFixed_6000", slots, current, old)
    slots[4864] = 0
    with pytest.raises(ValueError, match="fixed images"):
        H.check_paths("HiddenFixed_6000", slots, current, old)
    current["N"][0] = 4
    H.check_paths("HiddenFixed_6000", slots, current, old)


def test_all_protected_tasks_keep_scored_pixels_after_a_wrong_selection():
    old, current, slots = fixture_paths()
    slots[:3328] = 3
    for k in H.OLDER:
        current[k].flat[-1] = 5
        with pytest.raises(ValueError, match="protected "+k):
            H.check_paths("Hidden_6000", slots, current, old)
        current[k].flat[-1] = 0
    slots[1] = 2
    with pytest.raises(ValueError, match="slot choices"):
        H.check_paths("Hidden_6000", slots, current, old)


def test_independent_interior_recount(monkeypatch):
    ids = np.broadcast_to(np.arange(1536)[:, None] % 2, (1536, 16))
    pages = dict(R=render(ids), N=render(1-ids), S=render(ids+2))
    labels = {k: H.read(x) for k, x in pages.items()}
    monkeypatch.setattr(S.S, "targets", lambda: labels)
    monkeypatch.setattr(S.P, "score", lambda _: {"counts": {}})
    monkeypatch.setattr(H, "recount", lambda p, y: {"counts": {}})
    pages["N"][41] = pages["N"][40]
    pages["S"][-1, -16:, -16:] = pages["S"][-2, -16:, -16:]
    result = H.scores(pages, labels | dict(A=None, D=None, O=None))
    assert result == S.score(pages | dict(A=None, D=None, O=None, Discs=None))
    assert result["counts"]["all"]["hits"] == 12271
    assert result["interior"]["counts"]["all"]["hits"] == 11903
