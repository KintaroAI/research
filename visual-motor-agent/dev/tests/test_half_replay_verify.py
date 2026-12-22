import pytest

import half_replay_verify as verify
from revisit_train import schedule


def test_every_reminder_and_first_new_letter_episode_is_checked():
    stream, saves = schedule("HalfReplay")
    trials = list(verify.samples())
    assert [start*500 for start, _ in trials] == saves[:-1]
    assert trials[0] == (0, [("A", 1920)])
    for start, episodes in trials[1:]:
        assert episodes == stream[start:start+2]
        assert [kind for kind, _ in episodes] == ["Discs", "A"]
    assert sum(len(eps) for _, eps in trials) == 49
    assert trials[-1][1][-1] == ("A", 3840)


def test_bad_reference_visit_fails(monkeypatch):
    full = verify.plan()
    full[80] = ("A", 2000)
    monkeypatch.setattr(verify, "plan", lambda: full)
    with pytest.raises(ValueError, match="reference visit"):
        list(verify.samples())
