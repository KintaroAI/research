"""Behavioral checks for task 00233."""
import json

import numpy as np
import pytest
import torch
from torch import nn

import challenge_bank as B
import challenge_training as A


def test_challenger_benches_the_best_directly():
    ids = [7, 1, 3, 14]
    rule = B.Policy(1)
    assert rule.verdict(ids, [.4, .1, .12, .08]) == ([14, 3, 7], 0)
    assert rule.verdict(ids, [.4, .1, .12, .11]) == ([1, 3, 7], -1)
    assert rule.verdict(ids, [.4, .1, .12, .50]) == ([1, 3, 14], 2)
    assert rule.verdict(ids, [.4, .1, .12, .4]) == ([1, 3, 7], -1)
    assert rule.verdict(ids, [.4, .1, .12, .1]) == ([1, 3, 7], -1)
    assert rule.verdict(ids, [.1, .1, .1, .1]) == ([1, 3, 7], -1)
    assert B.selection(np.ones(20)) == [0, 1, 19]


def test_unseen_outsiders_without_replacement_and_reset():
    for seed in (1, 2):
        rule = B.Policy(seed)
        active = [0, 8, 9]
        draws = [rule.outsider(active) for _ in range(17)]
        assert sorted(draws+active) == list(range(20))
        outsider = rule.outsider(active)
        assert len(rule.queue) == 16
        after, _ = rule.verdict([*active, outsider], [.1, .2, .3, .4])
        assert not rule.queue and after == [0, 8, outsider]
        assert 9 in [rule.outsider(after) for _ in range(17)]


@pytest.mark.parametrize("control", [True, False])
def test_independent_audit_rejects_wrong_replacement(control):
    policy = B.Policy(1)
    team = first = [2, 5, 17]
    events = [True, True, False, True, False]
    data = {k: [] for k in ("ids", "errors", "swap", "after")}
    for j, event in enumerate(events):
        ids = team+[policy.outsider(team)]
        scores = [.1, .4, .3, [.01, .11, .22, .1, .5][j]]
        team, slot = policy.verdict(ids, scores, intervention=event if control else None)
        for k, value in zip(data, (ids, scores, slot, team)):
            data[k].append(value)
    data = {k: np.array(v) for k, v in data.items()}
    schedule = np.array(events) if control else None
    A.rankings(1, first, data, schedule)
    data["after"][0, 0] = 21
    with pytest.raises(ValueError, match="incorrect new ranks"):
        A.rankings(1, first, data, schedule)


def test_outgoing_team_receives_the_verdict_window():
    starts = np.arange(35)
    data = dict(origin=np.array([39, 55]), after=np.array([[5, 6, 7], [8, 9, 10]]))
    selected = np.array([1, 2, 3])
    ids = np.array([[1, 2, 3]]*17+[[5, 6, 7]]*16+[[8, 9, 10]]*2)
    A.team_trace(selected, data, starts, ids)
    ids[16] = ids[17]
    with pytest.raises(AssertionError):
        A.team_trace(selected, data, starts, ids)


def test_control_uses_matching_schedule_only(tmp_path):
    path = tmp_path/"metrics.jsonl"
    two = [dict(tick=1000, swaps=[False]*59), dict(tick=2000, swaps=[True]*60)]
    path.write_text("".join(json.dumps(x)+"\n" for x in two))
    events = B.Events(tmp_path)
    assert list(events.block(0)) == [False]*59
    assert list(events.block(1000)) == [True]*60
    with pytest.raises(ValueError):
        B.Events(tmp_path).block(1000)


class IdentityCodec:
    @staticmethod
    def codes(frames):
        return frames.float().reshape(len(frames), -1, 4, 64, 64)/255.

    @staticmethod
    def paint(codes):
        return codes.flatten(1, 2)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.level = nn.Parameter(torch.tensor([.3]))

    def ahead_block(self, past):
        return self.level.view(1, 1, 1, 1, 1)*past[:, -2:]


def test_probe_is_read_only_and_adam_clocks_follow_ids():
    template = Tiny()
    bank = B.M.Bank(template, 20, 3)
    bank.rows[:, 0, 0] = torch.arange(20)/20
    trainer = B.Trainer(IdentityCodec(), template, bank, graph=False)
    episode = torch.ones((1, 64, 64, 64), dtype=torch.uint8)*255
    before = bank.rows.clone()
    probe = trainer.predict(episode[:, :24], torch.tensor([0, 2, 9, 13]))
    torch.testing.assert_close(probe[:, 0, 1, 1], torch.tensor([1., 1.1, 1.45, 1.65]))
    with pytest.raises(ValueError):
        trainer.predict(episode[:, :32], torch.tensor([0, 2, 9, 13]))
    assert torch.equal(bank.rows, before)
    active = [1, 2, 9]
    trainer.ids.copy_(torch.tensor(active))
    trainer.step(episode[:, :32])
    assert torch.equal(bank.rows[13], before[13])
    assert torch.nonzero(bank.steps).flatten().tolist() == active
    for i in active:
        assert torch.all(bank.rows[i, :, 0] != before[i, :, 0])
    old = bank.rows.clone()
    trainer.ids.copy_(torch.tensor([13, 2, 9]))
    trainer.step(episode[:, 1:33])
    assert torch.equal(bank.rows[1], old[1])
    assert bank.steps[[1, 2, 9, 13]].tolist() == [1., 2., 2., 1.]
