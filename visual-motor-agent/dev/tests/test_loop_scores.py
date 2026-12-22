"""Task 00281. Order pairing, gap boundaries and archive publication."""
import json

import numpy as np
import pytest

import cross_data
import loop_scores as L


def _pages(monkeypatch):
    ids = np.broadcast_to((np.arange(1536) % 2)[:, None], (1536, 16))
    r, n = cross_data.render(ids), cross_data.render(1-ids)
    expected = {"R": L.S._truth(r), "N": L.S._truth(n)}
    monkeypatch.setattr(L, "targets", lambda: expected)
    return r, n


def test_both_requires_same_cell_and_pair_across_markers(monkeypatch):
    r, n = _pages(monkeypatch)
    # Two misses at different locations in gap 3, one shared miss in gap 4.
    r[0, :16, :16] = r[1, :16, :16]
    n[255, -16:, -16:] = n[254, -16:, -16:]
    r[256, :16, :16] = r[257, :16, :16]
    n[257, :16, :16] = n[256, :16, :16]
    row = L.recall(r, n)
    assert row["counts"] == dict(R=dict(hits=12286, n=12288), N=dict(hits=12286, n=12288),
                                 both=dict(hits=12285, n=12288))
    assert row["both"] == 100*12285/12288
    gaps = row["gaps"]
    assert list(gaps) == ["3", "4", "6", "8", "12", "16"]
    assert gaps["3"]["counts"]["both"] == dict(hits=2046, n=2048)
    assert gaps["4"]["both"] == 100*2047/2048
    assert all(gaps[g]["both"] == 100 for g in ("6", "8", "12", "16"))


def test_repeated_orders_and_marker_blind_predictions(monkeypatch):
    r, n = _pages(monkeypatch)
    repeated = L.recall(np.repeat(r[::2], 2, axis=0), n)
    assert repeated["R"] == repeated["both"] == 0 and repeated["N"] == 100
    common = L.recall(r, r)
    assert common["R"] == 100 and common["N"] == common["both"] == 0
    with pytest.raises(ValueError, match="R forecasts"):
        L.recall(r[:-1], n)
    with pytest.raises(ValueError, match="N forecasts"):
        L.recall(r, n.astype(np.int16))


def test_real_rendered_labels_and_gap_order():
    import loop_data

    r, n = (np.concatenate([future[:, 6].copy() for _, future in loop_data.test(k)])
            for k in ("R", "N"))
    row = L.recall(r, n)
    assert row["R"] == row["N"] == row["both"] == 100
    np.testing.assert_array_equal(r[::2], n[1::2])
    r[-256:] = n[-256:]
    row = L.recall(r, n)
    assert row["R"] == row["both"] == 100*5/6
    assert row["gaps"]["16"]["both"] == 0
    assert row["gaps"]["12"]["both"] == 100


def test_combined_scores_and_control(monkeypatch):
    r, n = _pages(monkeypatch)
    old = {k: dict(hits=h, n=m) for k, (h, m) in L.ORIGINAL.items()}
    old["order"] = dict(hits=0, n=4096)
    monkeypatch.setattr(L.S, "score", lambda p: L.S._rates(old))
    monkeypatch.setattr(L.S, "order_score", lambda x: 0.)
    pages = dict(A=None, D=None, O=np.arange(512), Discs=None, R=r, N=n)
    row = L.score(pages)
    assert row["both"] == 100 and row["Discs"] == 100*1049/2048
    assert set(row["counts"]) == {*old, "R", "N", "both"}
    assert set(row) == {*row["counts"], "gaps", "counts"}
    monkeypatch.setattr(L.S, "order_score", lambda x: 1.)
    with pytest.raises(ValueError, match="Identical order"):
        L.score(pages)
    del pages["O"]
    with pytest.raises(ValueError, match="predictions"):
        L.score(pages)


def test_sorted_recount_and_wrong_fork(tmp_path, monkeypatch):
    folder = tmp_path/"pages"
    folder.mkdir()
    for i, key in enumerate(("Original", "Z", "A")):
        np.savez(folder/(key+".npz"), change=i)

    def score(pages):
        counts = {k: dict(hits=h, n=n) for k,(h,n) in L.ORIGINAL.items()}
        counts["D"]["hits"] += int(pages["change"])
        return L.S._rates(counts)

    monkeypatch.setattr(L, "score", score)
    first = L.tables(tmp_path)
    assert list(first) == ["Original", "A", "Z"]
    dest = tmp_path/"summary.json"
    assert L.tables(tmp_path) == first == json.loads(dest.read_text())
    np.savez(folder/"Z.npz", change=3)
    with pytest.raises(ValueError, match="Different archived"):
        L.tables(tmp_path)
    np.savez(folder/"Original.npz", change=1)
    with pytest.raises(ValueError, match="Original D"):
        L.tables(tmp_path)
    assert json.loads(dest.read_text()) == first
