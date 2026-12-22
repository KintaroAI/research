from types import SimpleNamespace

import numpy as np
import pytest
import torch

from firstfour_eval import compare
from firstfour_route import DISCARDED, IDLE, LIVE, STORED, confirmations, gate
from firstfour_train import First
from guard_route import Guard


def guard():
    g = Guard(np.zeros((2, 3), np.float32), np.zeros(2, np.int64), np.zeros(2, np.int64))
    g.next_first = 4
    return g


def test_guard_only_adds_the_four_earliest_vectors_at_age_36():
    g = guard()
    for t in range(1, 69):
        assert g.observe(1, t, t <= 6) == (t in (36, 68))
        expected = 0 if t < 36 else 4 if t < 68 else 36
        assert g.counts[1] == expected and g.high[1] == min(6, expected)
        assert (g.sums[1] == sum(range(1, expected+1))).all()


def test_no_key_leak_at_35_or_change_of_writer():
    g = guard()
    for _ in range(35):
        assert not g.observe(1, 17., True)
    for _ in range(36):
        g.observe(0, 2., False)
    assert g.counts.tolist() == [4, 0] and not g.high.any()
    assert (g.sums[0] == 8.).all() and not g.sums[1].any()


def test_join_and_switch_preserve_attribution():
    prior = np.full(441, 4, np.uint8)
    writes = np.array([4]*7+[IDLE]+[1]*35+[IDLE]+[2]*68, np.uint8)
    promoted = np.zeros(len(writes), bool)
    promoted[[6, 44+35, 44+67]] = True
    status, when = confirmations(writes, prior, promoted)
    assert (status[:7] == DISCARDED).all() and (status[8:43] == DISCARDED).all()
    assert (status[44:80] == STORED).all() and (status[80:] == LIVE).all()
    assert not when[:44].any() and (when[44:48] == 80).all() and (when[48:80] == 112).all()
    promoted[42] = True
    with pytest.raises(AssertionError):
        confirmations(writes, prior, promoted)


@pytest.mark.parametrize("error", ["mixed", "wrong key", "wrong writer"])
def test_gate_rejects_mixed_or_wrong_sources(error):
    start = 0 if error == "mixed" else 31
    writes = np.array([IDLE]*start+[1]*36, np.uint8)
    data = dict(writes=writes, promoted=np.arange(len(writes)) == len(writes)-1,
                incorporated=np.isin(np.arange(len(writes)), np.arange(start, start+4)),
                chosen=np.full(len(writes), 3 if error == "wrong key" else 2))
    stream = dict(labels=np.full(len(writes), 3 if error == "wrong writer" else 2))
    with pytest.raises(ValueError, match="Unsafe"):
        gate(data, np.array([IDLE], np.uint8), stream)


def test_one_history_moves_only_on_confirmation():
    s = First.__new__(First)
    s.keep, s.replace, s.resident = False, True, [4]
    s.active, s.run, s.rate_log, s.ledger, s.value_hashes = IDLE, 0, [], [], []
    s.bank = SimpleNamespace(values=torch.zeros(5, 3), moments=torch.ones(1, 2, 3),
                             steps=torch.tensor([100.]))
    s.live = SimpleNamespace(private=torch.empty(3), moments=torch.empty(2, 3),
                             clock=torch.empty(()), live=torch.zeros(3), ids=torch.arange(3),
                             use_rate=lambda lr: None)
    s.pending = [torch.zeros(3), torch.zeros(2, 3), torch.tensor(0.)]
    for t in range(1, 69):
        s.switch(1)
        s.live.clock.add_(1)
        s.live.private.fill_(t)
        s.live.moments.fill_(t)
        s.updated(t)
        assert s.resident == ([4] if t < 36 else [1])
        if t >= 36:
            step = 4 if t < 68 else 36
            assert s.bank.steps.item() == step
            assert (s.bank.values[1] == step).all() and (s.bank.moments == step).all()
    assert [t for t, _, _ in s.ledger] == [4, 36, 68]
    assert all(s.rate_log)


def test_confirmation_alone_does_not_imply_benefit():
    cases = [dict(kept=4, changed=True, survived=True, change=0., visit=j, world=str(j),
                  start=j, end=j+96, next_entry=j+100) for j in range(5)]
    result = compare(cases, cases)
    assert result["timing"] and not result["benefit_screen"]
    gains = [dict(r, change=dx) for r, dx in zip(cases, [0, 0, 0, 3, 3], strict=True)]
    assert not compare(gains, cases)["benefit_screen"]
    gains[1]["change"] = 1.
    assert compare(gains, cases)["benefit_screen"]
    gains[0]["survived"] = False
    assert not compare(gains, cases)["timing"]
