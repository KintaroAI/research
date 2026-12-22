from types import SimpleNamespace

import numpy as np
import pytest
import torch

import seventh_inputs as I
import seventh_route as R
from seventh_train import Session


def prior():
    b = np.eye(5, dtype=np.float32)
    return dict(sums=90*b[None], counts=np.full((1, 5), 100),
                high=np.array([[0, 100, 100, 100, 100]]),
                mapping=np.array([[4, 0, 1, 2, 3]], np.uint8),
                chosen=np.array([0]+[4]*293), writes=np.full(262, 3), age=[262],
                work=6*b[4:5], pending=32*b[4:5], flags=[6], pending_flags=[32])


def test_distinct_conflicts():
    f, g = (x.exam()["future"][:, :, 6] for x in (I.F, I))
    d = I.cross_data.exam("D")["future"][:, :, 6]
    assert ((d != f) & (d != g)).sum() == 0
    assert (f != g).sum() == 5376
    assert (d != g).sum() == 2688
    assert len(np.unique(I.substitute(0, np.arange(16)))) == 16


def test_carry_prior_block_and_no_negative_wrap(monkeypatch):
    x = np.eye(5)[4]
    monkeypatch.setattr(R.R, "batches", lambda clips, n: [(0, np.tile(x, (n, 1)))])
    data = R.advance(None, np.ones(30, bool), prior(), False, (0, 26, 30))
    assert data["promoted"].sum() == 1 and data["promoted"][25]
    assert not data["incorporated"].any()
    assert data["counts"][1, 4] == 132 and data["age"][-1] == 292
    assert (data["writes"] == 3).all()


@pytest.mark.parametrize("trade", [False, True])
def test_refusal_code_and_recruitment_precision(monkeypatch, trade):
    router = R.Router(prior(), trade)
    monkeypatch.setattr(R, "proposal", lambda s, *args:
                        (R.R.REFUSE if len(s) == 5 else 5, .8, .9, False))
    x = np.eye(5, dtype=np.float64)[2]
    for _ in range(31):
        assert router.observe(x, True).writes == 5
    d = router.observe(x, True)
    b = router.guard
    assert b.sums.dtype == np.float32
    if trade:
        assert d.split and router.parent == 1 and d.writes == 4
        assert b.counts[-1] == 1 and b.age == 1
        for _ in range(63):
            d = router.observe(x, True)
        assert d.promoted and b.counts[-1] == b.high[-1] == 32
        np.testing.assert_array_equal(b.sums[-1], 32*x)
    else:
        assert d.writes == 5 and not d.split and b.age == 0
        np.testing.assert_array_equal(b.sums, prior()["sums"][0])


def test_interruptions_clear_busy_and_idle_sums(monkeypatch):
    router = R.Router(prior(), True)
    monkeypatch.setattr(R, "proposal", lambda *args: (R.R.REFUSE, 0., .9, False))
    x = np.eye(5)[2]
    for _ in range(31):
        router.observe(x, True)
    assert router.waiting == 31 and not router.guard.pending.any()
    router.observe(x, False)
    assert router.waiting == 0 and not router.guard.work.any()
    for i in range(32):
        last = router.observe(x*(-1)**i, True)
    assert last.rejected and not last.split
    assert router.waiting == 0 and not router.guard.work.any()


@pytest.mark.parametrize("parent, resident, moment", [(1, 3, 11), (2, 4, 7)])
def test_reclaim_storage_and_preserve_old_values(parent, resident, moment):
    session = Session.__new__(Session)
    values = torch.arange(4*15808, dtype=torch.float32).reshape(4, -1)
    moments = torch.tensor([7., 11.])[:, None, None].repeat(1, 2, 15808)
    b = session.bank = SimpleNamespace(values=values, moments=moments, steps=torch.tensor([7., 11.]))
    session.active, session.resident = R.IDLE, [2, 3]
    assert session.check_storage() == 620544
    session.recruit(parent)
    assert session.check_storage() == 573696 and session.resident == [resident]
    assert b.moments.untyped_storage().nbytes() == b.moments.nbytes
    assert b.steps.item() == moment and (b.moments == moment).all()
    assert torch.equal(b.values[:4], values) and torch.equal(b.values[-1], values[parent])
    session.active = 4
    session.evicted = R.IDLE
    session.pending = [torch.ones_like(b.values[0]), torch.ones_like(b.moments[0]), torch.tensor(32.)]
    session.promote()
    assert session.resident == [4] and session.evicted == (3 if parent == 1 else R.IDLE)
    assert torch.equal(b.values[:4], values) and (b.values[-1] == 1).all()
