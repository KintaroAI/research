import numpy as np
import torch

from navvalue import Value, evaluate
from navprobe import table


def test_uniform_cost():
    net = Value(8)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
    torch.testing.assert_close(net.cost(torch.zeros(2, 64, 4, 4)), torch.full((2,), 17.5))


def test_oracle_is_upper_bound():
    data = table(np.array([[1, 5, (1 << 3) | (1 << 7) | (1 << 8)]]))
    data.update(codes=np.eye(len(data['states'])), values=data['truth'])
    _, result = evaluate(data, 0.)
    assert result['mae']['value'] == 0
    assert result['paired']['worse'] == 0 and result['paired']['better'] > 0
    assert result['groups']['detour']['value'] == 1
