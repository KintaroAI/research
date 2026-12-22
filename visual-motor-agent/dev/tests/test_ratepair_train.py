import hashlib
from types import SimpleNamespace

import pytest
import torch

import ratepair_train as P


def session(cls=P.Matched):
    s = cls.__new__(cls)
    s.keep, s.replace = True, True
    s.resident, s.active, s.run = [4, 1], P.IDLE, 0
    s.cold_rate, s.cold, s.rate_log = False, False, []
    s.bank = SimpleNamespace(values=torch.zeros(5, 15808), moments=torch.ones(2, 2, 15808),
                             steps=torch.tensor([128., 32.]))
    s.live = SimpleNamespace(private=torch.empty(15808), moments=torch.empty(2, 15808),
                             clock=torch.empty(()), live=torch.zeros(15808),
                             ids=torch.arange(15808), rates=[])
    s.live.use_rate = s.live.rates.append
    s.pending = [torch.full((15808,), 2.), torch.full((2, 15808), 3.), torch.tensor(160.)]
    s.value_hashes, s.ledger = [], []
    return s


def test_older_retained_writer_loads_moments_at_reduced_rate():
    s = session()
    s.switch(4)
    assert not s.cold and s.cold_rate
    assert s.live.clock.item() == 128 and (s.live.moments == 1).all()
    assert s.live.rates == [P.COLD]
    assert s.rate_log == [True]


def test_promotion_does_not_change_rate_until_next_run():
    s = session()
    s.switch(4)
    s.promote()
    s.switch(4)
    assert s.resident == [1, 4] and s.rate_log == [True, True]
    s.switch(P.IDLE)
    s.switch(4)
    assert not s.cold and not s.cold_rate and s.live.clock.item() == 160
    assert (s.live.moments == 3).all() and s.live.rates[-1] == P.C.LR
    assert s.rate_log == [True, True, False, False]


def test_unconfirmed_writer_does_not_own_the_next_rate():
    s = session()
    s.switch(2)
    assert s.cold and s.cold_rate
    assert s.live.clock.item() == 0 and not s.live.moments.any()
    s.switch(1)
    assert not s.cold and not s.cold_rate and s.resident == [4, 1]
    assert s.rate_log == [True, False]


def test_keep_default_still_uses_full_rate_for_old_resident():
    old = session(P.B.Session)
    old.switch(4)
    assert old.live.rates == [P.C.LR]
    old.switch(P.IDLE)
    old.switch(2)
    assert old.rate_log == [False, False, True]


def test_changed_baseline_bytes_are_rejected(tmp_path, monkeypatch):
    key = "data.npy"
    f = tmp_path / key
    f.write_bytes(b"valid")
    digest = hashlib.sha256(f.read_bytes()).hexdigest()
    check = tmp_path / "SHA256RESULT"
    check.write_text(f"{digest}  {key}\n")
    monkeypatch.setattr(P, "MANIFEST", hashlib.sha256(check.read_bytes()).hexdigest())
    assert P.verified(tmp_path, key) == f
    f.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong input"):
        P.verified(tmp_path, key)
