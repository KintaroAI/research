import numpy as np
import pytest

from flatstrip_failures import failures


def test_nested_layouts_and_recoveries():
    starts = np.tile([8, 30, -1], (73, 1))
    starts[72, 2] = 22
    actions = np.full(73, b"D")
    original = np.zeros((73, 4, 36), int)
    original[:, :, 8], original[:, :, 30], original[72, :, 22] = 1, 2, 4
    changed = original.copy()
    changed[72, 2:, 22] = 1
    correct = np.ones((5, 73), bool)
    correct[1, 0] = False
    correct[3:, 72] = False
    first, last = failures(starts, actions, correct, original, changed)
    assert first["layout"] == last["layout"] == 1
    assert not first["final_changes"] and first["first"] == 2
    assert last["obstacles"] == [22] and last["passes_wrong"] == 2
    assert last["final_changes"] == [dict(cell=22, original="block", final=["block"]*2+["cursor"]*2)]
    with pytest.raises(ValueError):
        failures(starts, actions, correct, original, original)
