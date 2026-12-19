"""Exercise task 00210 verification with small independent event and weight fixtures."""
import json

import numpy as np
import pytest
import torch

import cadence as C
from returns_check import check_history, check_weights


@pytest.mark.parametrize("seed,block", [(1, 2000), (2, 100)])
def test_history(tmp_path, seed, block):
    rows, log = [], []
    for t, (domain, local) in enumerate(C.plan(block, seed, length=2000), 1):
        if local >= 31:
            rows.append((domain, local+1, 0, 0))
        if t % 1000 == 0:
            log.append(dict(step=t, updates=len(rows), time=t/100., peak_bytes=100,
                            losses=[1., 2., .2], reward=0, control=0))
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in log))
    path = tmp_path / "events.npy"
    np.save(path, np.array(rows, dtype="i4"))
    assert check_history(tmp_path, block, seed, 4000) == 3938
    rows[0], rows[-1] = rows[-1], rows[0]
    np.save(path, np.array(rows, dtype="i4"))
    with pytest.raises(AssertionError):
        check_history(tmp_path, block, seed, 4000)


def test_overlap_and_final_state(tmp_path):
    model = torch.nn.Linear(2, 3)
    model.cfg = dict(n=1)
    views = ["Live", "H1000"]
    val = torch.cat([p.detach().flatten() for p in model.parameters()])
    avg = C.Averages(model, False, halves=(1000,))
    for folder in ("run", "ref"):
        for view in views:
            (tmp_path / folder / view).mkdir(parents=True)
    avg.live.add_(1)
    avg.advance()
    for folder in ("run", "ref"):
        avg.write(tmp_path / folder, 240000)
    trained = dict(averages=avg.values, state=model.state_dict())
    initial = torch.nn.Linear(2, 3)
    initial.cfg = model.cfg
    C.vector_to_parameters(val, initial.parameters())
    def verify():
        return check_weights(tmp_path / "run", initial, views, [240000], trained, tmp_path / "ref")
    assert verify() == 2
    previous = avg.live.clone()
    avg.live.add_(.01)
    avg.write(tmp_path / "ref", 240000)
    with pytest.raises(ValueError, match="different from vm-00193"):
        verify()
    avg.live.copy_(previous)
    avg.write(tmp_path / "ref", 240000)
    trained["averages"]["H1000"].add_(1)
    with pytest.raises(ValueError, match="wrong final weights"):
        verify()
