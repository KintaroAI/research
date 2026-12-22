"""CPU checks for the vm-00269 calibration bank and one-shot retrieval."""
import io

import numpy as np
import pytest
import torch

import start_bank as B


def test_history_selection_matches_previous_shuffle_and_discards_futures(monkeypatch):
    # Compare the sampled rows to the original training iterators. Keep
    # unselected rows as IDs to avoid rasterizing all 42,000 windows.
    rows = list(B.histories())
    order = torch.randperm(42000, generator=torch.Generator().manual_seed(281))
    assert [meta["index"] for _, meta in rows] == order[:128].tolist()
    assert len({x[:4].tobytes() for x, _ in rows}) == 89
    monkeypatch.setattr(B.P.X, "render", lambda ids: ids)
    monkeypatch.setattr(B.L, "render", lambda ids: ids)
    found = []
    offset = 0
    for kind in ("A", "D", "O", "R"):
        start = 0
        for batch in B.L.train(kind):
            for i, (history, meta) in enumerate(rows):
                row = int(order[i])-offset
                if start <= row < start+len(batch):
                    found.append(i)
                    assert meta == dict(kind=kind, row=row, index=int(order[i]), position=i)
                    ref = B.render(batch[row-start, :-8])
                    np.testing.assert_array_equal(history, ref, strict=True)
            start += len(batch)
        offset += start
    assert sorted(found) == list(range(128))


def first_batch():
    length = torch.tensor([2, 3, 6, 5])
    z = torch.full((4, 6, 16, 64), torch.nan)
    for i, n in enumerate(length.tolist()):
        # Only the valid suffix is finite. Its mean is 1, 3, 5 or 7.
        z[i, 7-n:] = 1+2*i
    return dict(length=length, z=z)


def test_query_excludes_padding_and_marker_and_weights_windows_equally():
    x = first_batch()
    x["z"][0, -1, 0, 5] += 64
    expected = torch.full((64,), 4., dtype=torch.float64)
    expected[5] += 1
    assert torch.equal(B.query(x), expected)
    x["length"][1] = 1
    with pytest.raises(ValueError):
        B.query(x)


class Codec:
    def codes(self, x):
        # The first clip has a scalar code equal to its mean intensity.
        means = x.float().view(1, -1, 4, 64, 64).mean((2, 3, 4))
        return means[..., None, None, None].expand(-1, -1, 64, 4, 4)


class Model:
    ticks = torch.arange(25)

    def remember(self, opening, length, off):
        assert opening.shape == (1, 1, 16, 64) and length.tolist() == [1] and off
        return opening[:, 0, :, :32], None


def history(marker, *values):
    return np.repeat(np.array([marker, *values], dtype=np.uint8), 4)[:, None, None] * np.ones(
        (1, 64, 64), dtype=np.uint8)


def test_groups_by_pixels_not_codes_and_matches_nearest_mean(monkeypatch):
    other = history(10, 5)
    other[:2], other[2:4] = 9, 11  # Same mean code as 10, distinct raw opening.
    rows = [(history(10, 2), dict(row=9)), (other, dict(row=1)),
            (history(10, 6, 6, 6), dict(row=8)), (history(30, 3), dict(row=0))]
    monkeypatch.setattr(B, "histories", lambda: iter(rows))
    x = first_batch()
    bank = B.build(Model(), Codec(), x)
    assert bank["counts"].tolist() == [2, 1, 1]
    assert bank["states"].shape == (3, 16, 32)
    assert bank["states"][:, 0, 0].tolist() == [10., 10., 30.]
    assert len(set(bank["opening_sha256"])) == 3
    assert bank["sources"] == [[rows[0][1], rows[2][1]], [rows[1][1]], [rows[3][1]]]
    assert bank["signatures"][:, 0].tolist() == [4., 5., 3.]
    assert bank["distances"].tolist() == [0., 1., 1.]
    assert bank["selected"] == 0
    # Increase the query by 0.5 for a tie, then another 0.5 to prefer a singleton.
    x["z"] += .5
    assert B.build(Model(), Codec(), x)["selected"] == 0
    x["z"] += .5
    assert B.build(Model(), Codec(), x)["selected"] == 1
    stream = io.BytesIO()
    torch.save(bank, stream)
    stream.seek(0)
    restored = torch.load(stream, map_location="cpu", weights_only=True)
    assert restored["sources"] == bank["sources"]
    assert torch.equal(restored["states"], bank["states"])


def test_selection_uses_rms_and_rejects_invalid_signatures(monkeypatch):
    monkeypatch.setattr(B, "histories", lambda: iter([(history(10, 4), {})]))
    x = first_batch()
    x["z"][0, -1, :, 0] += 32
    assert B.build(Model(), Codec(), x)["distances"].tolist() == [1.]
    x["z"][0, -1, :, 0] = torch.nan
    with pytest.raises(ValueError, match="Invalid calibration"):
        B.build(Model(), Codec(), x)
