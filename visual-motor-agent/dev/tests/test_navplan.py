import numpy as np
import torch

from navplan import search, execute
from navprobe import table


def test_first_claim_is_absorbing():
    # Reaching 9 requires 0 then 3. A later state has already moved away.
    def transition(s, a):
        return s*5+a[:, None]+1
    def estimate(z):
        prob = torch.full((len(z), 36), -100.)
        prob[:, 2] = 0
        prob[z[:, 0] == 9, 0] = 100.
        return prob
    # Root zero, 0 then 3 gives 1 then 9.
    result = search(transition, estimate, torch.zeros(1, 1), 4)
    assert result['arrival'].item() == 2
    assert result['plan'].tolist() == [[0, 3, 0, 0]]
    assert result['cost'].min().item() == 2


def test_click_and_deadlock():
    data = table(np.array([[0, 2, 0], [5, 1, 0]]))
    row = execute(data, np.full(len(data['truth']), 3, np.int8))
    assert row['hit'].tolist() == [3, 0]
    assert row['actions'][0, :4].tolist() == [3, 3, 4, -1]
    assert row['played'][0, 3] == row['played'][0, 2]
    assert (row['actions'][1] == 3).all()
