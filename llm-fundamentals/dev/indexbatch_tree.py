"""F426. Parallelize independent partitions of a balanced frozen-key tree by depth."""
import numpy as np
import torch

import prekey_index
import scale_index

ARMS = ('Grouped', 'Time', 'Host', 'Batch', 'Two')
BATCHED = {'Host': ('cpu', 5), 'Batch': ('cuda', 5), 'Two': ('cuda', 2)}


def seeds(x):
    """F339 starts opposite the group mean and then opposite the first key."""
    def least(v):
        score = torch.bmm(x, v.unsqueeze(-1)).squeeze(-1)
        index = score.argmin(1)[:, None, None].expand(-1, 1, x.shape[2])
        return x.gather(1, index).squeeze(1)

    a = least(x.mean(1))
    return a - least(a)


def halves(x, rounds):
    """Each row group has its own projection and its own two updated centers."""
    g, width, channels = x.shape
    assert width % 2 == 0 and rounds > 0
    direction = seeds(x)
    for i in range(rounds):
        projection = torch.bmm(x, direction.unsqueeze(-1)).squeeze(-1)
        order = torch.argsort(projection, dim=1, descending=True, stable=True)
        if i + 1 < rounds:
            grouped = x.gather(1, order.unsqueeze(-1).expand(-1, -1, channels))
            center = grouped.reshape(g, 2, width//2, channels).mean(2)
            length = torch.linalg.vector_norm(center, dim=-1, keepdim=True)
            center = center / torch.where(length > 0, length, 1.)
            direction = center[:, 0] - center[:, 1]
    return order


def place(unit, device, rounds):
    assert unit.dtype == np.float64 and unit.ndim == 2
    levels = scale_index.height(len(unit))
    keys = torch.as_tensor(unit, device=device)
    indices = torch.arange(len(unit), device=device)
    for d in range(levels):
        # Sorting by physical ID before the projection gives stable tie breaks.
        ids = indices.reshape(1 << d, -1).sort(dim=1).values
        x = keys.index_select(0, ids.flatten()).view(*ids.shape, keys.shape[1])
        indices = ids.gather(1, halves(x, rounds))
    return indices.reshape(-1, 3).to(device='cpu', dtype=torch.int32).numpy()


def build(keys, device, rounds):
    """Keep FP16 storage and CPU summary construction common to all methods."""
    unit = prekey_index.unit(keys)
    layout = place(unit, device, rounds)
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(len(unit)))
    _, summary = scale_index.construct(unit[layout.ravel()], 'Order')
    return layout, summary
