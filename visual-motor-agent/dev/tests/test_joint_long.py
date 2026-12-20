"""Task 00218. Check boundary indexing, expected prefixes and archived choices."""
from pathlib import Path

import numpy as np
import pytest

import joint_long as J
import learning_mask as M
import learning_mask_eval as L


@pytest.mark.parametrize("seed", [1, 2])
def test_unbroken_history(seed):
    draws = M.schedule(seed, J.RESUME + 32)
    np.testing.assert_array_equal(draws[:J.ROWS], M.schedule(seed, J.RESUME))
    assert draws[J.ROWS, 0] + 32 == J.RESUME + 1
    assert draws[J.ROWS, 1:].min() < J.ROWS
    assert M.labels(seed, draws)[J.ROWS, 0] == seed-1
    assert M.labels(seed, draws)[J.ROWS-1, 0] == 2-seed
    assert M.checkpoints("Long") == (158000, 160000, 198000, 200000, 238000, 240000)
    for r in ["C", "Known"]:
        run = f"Long{r}_s{seed}"
        root = "j" if r == "C" else "k"
        assert J.source(run, Path("j"), Path("k")) == Path(root) / f"Cold{r}_s{seed}"
        for step in M.checkpoints("Long"):
            end, last = L.phase(run, step)
            assert last == ("court", "discs")[(step//2000 + seed) % 2]
            assert end == step + step % 4000


@pytest.mark.parametrize("rule", ["C", "Known"])
def test_history_includes_joint_and_switch(rule):
    draws = M.schedule(1, 2100)
    error = np.ones((*draws.shape, 2), np.int64)
    choice = M.labels(1, draws)
    if rule == "C":
        choice[:] = 0
        choice[:500] = 2
    record = dict(starts=draws.copy(), error=error, choice=choice,
                  action=np.where(np.arange(len(draws)) < 500, 3, 0))
    J.verify_history(record, draws, rule, 1)
    record["choice"][500, 0] = 2
    with pytest.raises(AssertionError):
        J.verify_history(record, draws, rule, 1)
    record["choice"][500, 0] = 0
    record["starts"][-1, 4] += 1
    with pytest.raises(AssertionError):
        J.verify_history(record, draws, rule, 1)
