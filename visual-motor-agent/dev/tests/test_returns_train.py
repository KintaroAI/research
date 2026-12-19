"""Check the intervention on the trainable model and the task 00210 schedules."""
import copy
from unittest.mock import patch

import numpy as np
import pytest
import torch

import cadence as C
import cadence_tape as T
import returns_plan as P
import returns_train as R


def model():
    return C.L.Model(dict(C.MODEL, code=4, depth=2, d_model=16, layers=2, heads=2))


@pytest.mark.parametrize("arm,block", [("Return", 2000), ("Feedback", 2000),
                                     ("B100", 100), ("B250", 250), ("B500", 500), ("B1000", 1000)])
def test_train_contract(tmp_path, arm, block):
    with patch.object(C, "life") as train:
        R.train(tmp_path, arm, 2)
    options = train.call_args.kwargs
    assert options["block"] == block
    assert options["limit"] == (1000000 if arm == "Return" else 240000)
    assert options["tape_length"] == 500000
    assert options["feedback"] == ((3000, 7000) if arm == "Feedback" else None)
    assert options["halves"] == ((3000,) if arm == "Feedback" else (1000, 2000, 3000, 4000, 7000))
    steps = C.checkpoints(block, options["ends"])
    assert len(set(steps)) == (16 if arm == "Return" else 6)
    assert steps[-1] == options["limit"]
    assert steps[:6] == (160000-block, 160000, 200000-block, 200000, 240000-block, 240000)
    assert all(end % (2*block) == 0 for end in steps[1::2])
    assert P.views(arm) == ("Live", *(f"H{h}" for h in options["halves"]))


def test_feedback_changes_trainable_storage_without_changing_adam_state():
    torch.manual_seed(123)
    live = model()
    shadow = copy.deepcopy(live)
    tr = C.Trainer(live, "Feedback", False, halves=(3000,), feedback=(3000, 7000))
    ref = C.Trainer(shadow, "Return", False, halves=P.HALVES)
    slow = tr.average.live.double()
    for _ in range(3):
        batch = torch.randint(256, tr.batch.shape, dtype=torch.uint8)
        assert torch.equal(tr.step(batch), ref.step(batch))
        provisional = ref.average.live.double()
        slow = slow + (provisional - slow) * (1 - 2**(-1/3000))
        final = slow + (provisional - slow) * 2**(-1/7000)
        torch.testing.assert_close(tr.average.values["H3000"], slow, atol=1e-13, rtol=0)
        assert torch.equal(tr.average.values["H3000"], ref.average.values["H3000"])
        assert torch.equal(C.parameters_to_vector(live.parameters()), final.float())
        assert not torch.equal(tr.average.live, ref.average.live)
        for opt, direct in zip(tr.opts, ref.opts, strict=True):
            torch.testing.assert_close(opt.state_dict(), direct.state_dict(), atol=0, rtol=0)
        ref.average.live.copy_(tr.average.live)


def test_extended_tape_validation(tmp_path):
    T.prepare(tmp_path, "court", 1, 60)
    frames, starts, _, _ = T.load(tmp_path, "court", 1, length=60)
    assert len(frames) == 60 and len(starts) == 29
    with pytest.raises(ValueError):
        T.load(tmp_path, "court", 1)
    data = tmp_path / "tapes/court_s1/starts.npy"
    bad = np.load(data)
    bad[0, 1] = 1
    np.save(data, bad)
    with pytest.raises(ValueError):
        T.load(tmp_path, "court", 1, length=60)


def test_unmatched_slow_copy_rejected():
    with pytest.raises(ValueError):
        C.Averages(model(), False, halves=(1000,), feedback=(3000, 7000))
