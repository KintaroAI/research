"""Task 490. Check action ties, click budget, claim timing and belief costs."""
import numpy as np
import pytest
import torch

from navplan_verify import costs, paired, play, recount


def tiny():
    states = np.array([[0, 1, 0], [1, 1, 0], [6, 1, 0]], np.int64)
    return dict(states=states, starts=states[:1], maze=np.zeros(3, int), truth=np.array([1, 0, 2]),
                next=np.array([[0, 2, 0, 1], [1, 1, 0, 1], [0, 2, 2, 2]]))


def test_click_consumes_one_step_and_stalls_timeout():
    data = tiny()
    result, flags, rows = play(data, np.array([3, 2, 0]))
    assert result == dict(solved=1, shortest=1, stalls=0, decisions=2, timeouts=0)
    assert rows['actions'][0, :3].tolist() == [3, 4, -1]
    assert rows['played'][0, :4].tolist() == [0, 1, 1, -1]
    result, failed, _ = play(data, np.array([0, 2, 0]))
    assert result == dict(solved=0, shortest=0, stalls=32, decisions=32, timeouts=1)
    assert paired(failed, flags)['shortest']['gained'] == 1


def test_action_ties_and_claimed_step_include_unused_states_but_exclude_goal():
    data = tiny()
    plan = np.array([[3, 2], [0, 0], [0, 3]], np.int8)
    _, _, rows = play(data, plan[:, 0])
    rows.update(plan=plan, arrival=np.array([2, 1, 2]),
                cost=np.array([[3, 3, 3, 2], [1, 1, 1, 1], [2, 2, 2, 2]], np.float32))
    result, _ = recount(data, rows)
    assert result['claims'] == dict(claimed=2, true=1, false=1)
    rows['plan'][2, 0] = 1
    with pytest.raises(ValueError, match='First direction'):
        recount(data, rows)


def test_earliest_success_beats_final_cost():
    # A first action of 3 brings us to the target. Two other commands can reach it in two.
    def head(position):
        logits = torch.full((len(position), 36), -100.)
        logits[torch.arange(len(position)), (position-3).abs().long()] = 100
        return logits

    assert costs(torch.add, head, torch.tensor([0.]), 1).tolist() == [[4, 3, 2, 1]]
    assert costs(torch.add, head, torch.tensor([0.]), 2).tolist() == [[2, 2, 2, 1]]
