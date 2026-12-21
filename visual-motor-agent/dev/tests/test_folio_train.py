"""Task 00239. Page geometry and the evaluation split are part of the treatment."""
import hashlib
import numpy as np
import pytest
import torch

import folio_data as D
import folio_train as T
from printed_read import read
from world.printed_world import BLANK, render


def test_page_layout_and_char_prefix():
    sequence = np.arange(32, dtype=np.uint8)
    full = D.pages(sequence)
    partial = render(sequence, D.CELL)
    np.testing.assert_array_equal(full, partial[15::16])
    got, clear = read(np.repeat(full, 16, axis=0), np.arange(32), D.CELL)
    np.testing.assert_array_equal(got, sequence)
    assert clear.all()
    for ids in [sequence[:0], sequence[:15], sequence.astype(float), sequence+BLANK]:
        with pytest.raises(ValueError):
            D.pages(ids)


def use_split(monkeypatch):
    val = np.random.default_rng(239).integers(0, BLANK, 111540, dtype=np.uint8)
    train = np.random.default_rng(1239).integers(0, BLANK, 1003854, dtype=np.uint8)
    monkeypatch.setattr(D, "read_corpus", lambda split, path: {"train": train, "val": val}[split])
    return train, val


def test_same_validation_continuation_and_no_lookahead(monkeypatch):
    _, val = use_split(monkeypatch)
    a, b = (D.exam(arm) for arm in D.ARMS)
    for k in ("starts", "last", "recordings"):
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(a["truth"][:, :, 0], b["truth"][:, :2].reshape(512, 32))
    assert set(a["recordings"]) == {1001, 3001, 3002, 3003}
    np.testing.assert_array_equal(np.bincount(a["cells"][:, 0, 0]), np.full(16, 32))
    for x in (a, b):
        for h in (0, 7, 15, 31):
            w = x["truth"].shape[-1]
            ans, clear = read(np.repeat(x["future"][:, h], w, 0), x["cells"][:, h].ravel(), 16)
            np.testing.assert_array_equal(ans, x["truth"][:, h].ravel())
            assert clear.all()
    for arm, data in zip(D.ARMS, (a, b)):
        start = data["starts"][0]
        saved = val[start:start+512].copy()
        val[start:start+512] = (saved+1) % BLANK
        changed = D.exam(arm)
        val[start:start+512] = saved
        np.testing.assert_array_equal(data["history"][0], changed["history"][0])
        assert (data["truth"][0] != changed["truth"][0]).all()


def test_episode_boundaries(monkeypatch):
    train, _ = use_split(monkeypatch)
    for arm, w in D.WIDTH.items():
        first = next(D.episodes(arm))
        assert first.shape == (500, 64, 64)
        ids, clear = read(first, np.arange(500) if w == 1 else np.zeros(500, int), 16)
        np.testing.assert_array_equal(ids, train[200000:200000+500*w:w])
        assert clear.all()


def test_restore_rejects_incorrect_clock(tmp_path, monkeypatch):
    model = torch.nn.Linear(3, 2)
    monkeypatch.setattr(T, "initial", lambda *_: (None, model))
    weights = torch.arange(8, dtype=torch.float32)
    ckpt = dict(**T.metadata("Page", 3000), weights=weights, moments=torch.zeros(2, 8),
                input_sha256=hashlib.sha256(b"test").hexdigest())
    (tmp_path/"Page").mkdir()
    path = tmp_path/"Page/3000.pt"
    torch.save(ckpt, path)
    _, net = T.restore(tmp_path, "Page", 3000, None, "cpu")
    torch.testing.assert_close(T.M.flat(net.parameters()), weights)
    for key, bad in [("updates", 1), ("arm", "Char"), ("base_sha256", ""), ("weights", weights[1:])]:
        torch.save({**ckpt, key: bad}, path)
        with pytest.raises(ValueError):
            T.restore(tmp_path, "Page", 3000, None, "cpu")
    with pytest.raises(ValueError):
        T.metadata("Char", 2999)
