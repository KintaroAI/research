"""Readout invariants for the two frozen-state diagnostics."""
from pathlib import Path

import torch

import reset_probe as Q
from shift_data import render


def histories():
    model = Q.Loop("Budget", "cpu").eval()
    rng = torch.Generator().manual_seed(82)
    length = torch.tensor([6, 6, 7, 7, 9, 9, 11, 11])
    z = torch.randn(8, 11, 16, 64, generator=rng)
    start = z.size(1)-length
    z[torch.arange(11) < start[:, None]] = 0
    marker, familiar = torch.randn(2, 16, 64, generator=rng)
    z[torch.arange(8), start] = marker
    old = z.clone()
    old[torch.arange(8), start] = familiar
    donor = model.remember(familiar[None, None], torch.tensor([1]), False)[0][0]
    key = dict(code=marker, enabled=True, threshold=.01)
    # Build only training labels. Opposite answers in adjacent rows.
    even = torch.randint(2, (4, 16), generator=rng)
    ids = torch.stack((even, 1-even), 1).flatten(0, 1)
    pixels = torch.from_numpy(render((12+ids).numpy()))[:, None].expand(-1, 8, -1, -1)
    return model, dict(z=z, length=length, pixels=pixels), old, key, donor


def test_donor_emulates_only_the_familiar_first_clip():
    model, batch, old, key, donor = histories()
    z, length = batch["z"], batch["length"]
    treated = Q.states(model, z, length, key, donor)
    expected = Q.P.states(model, old, length)
    for actual, ref in zip(treated, expected, strict=True):
        torch.testing.assert_close(actual, ref)
    for source in (z, old):
        off = Q.states(model, source, length, dict(key, enabled=False), donor)
        for actual, ref in zip(off, Q.P.states(model, source, length), strict=True):
            torch.testing.assert_close(actual, ref)
    unchanged = Q.states(model, old, length, key, donor)
    for actual, ref in zip(unchanged, expected, strict=True):
        torch.testing.assert_close(actual, ref)


def test_train_only_ridge_uses_reset_at_both_measurement_times(monkeypatch):
    model, train, old, key, donor = histories()
    monkeypatch.setattr(Q.P, "BATCH", 3)
    base = Q.P.fit(model, train)
    off = Q.fit(model, train, dict(key, enabled=False), donor)
    torch.testing.assert_close(base, off)
    expected = Q.P.fit(model, dict(train, z=old))
    actual = Q.fit(model, train, key, donor)
    torch.testing.assert_close(actual, expected, rtol=1.e-4, atol=1.e-5)
    assert (actual-base).abs().amax(1).min() > .001


def test_order_accuracy_and_distance_between_markers():
    coef = torch.zeros(33, dtype=torch.float64)
    coef[0] = 1.
    h = torch.zeros(6, 16, 32)
    h[:, :, 0] = torch.tensor([1., -1., -1., 1., 1., 1.])[:, None]
    truth = torch.tensor([Q.P.M, Q.P.N]*3)[:, None].expand(6, 16)
    familiar = h.clone()
    familiar[::2, :, 1] = 4.
    row = Q.score(coef, h, familiar, truth)
    assert row["hits"] == row["correct"] == row["same"] == row["reversed"] == 16
    assert row["n"] == 48 and row["individual_hits"] == 48
    assert row["individual_n"] == 96 and row["individual_pct"] == 50.
    assert row["matched"]["identical"] == 48 and row["matched"]["mean_l2"] == 2.
    assert row["N"]["identical"] == 16 and row["R"]["identical"] == 0


def test_both_fits_finish_before_opening_any_test_inputs(monkeypatch):
    model, train, old, key, donor = histories()
    saved = dict(name="Budget", rows=42000, model=model.state_dict())
    records = {"Budget.pt": saved, "key.pt": key, "donor.pt": donor, "train_N.pt": train,
               "test_R.pt": dict(z=old, length=train["length"]),
               "test_N.pt": dict(z=train["z"], length=train["length"])}
    fits = []
    for module in (Q.P, Q):
        def tracked(*args, original=module.fit):
            w = original(*args)
            fits.append(w)
            return w
        monkeypatch.setattr(module, "fit", tracked)

    def load(path, **kwargs):
        if path.name.startswith("test_"):
            assert len(fits) == 2
        return records[path.name]

    def labels():
        assert len(fits) == 2
        return {"N": torch.where(Q.P.labels(train["pixels"]), Q.P.M, Q.P.N).numpy()}

    monkeypatch.setattr(Q, "COUNTS", {"N": 8})
    monkeypatch.setattr(Q, "GAPS", (3, 4, 6, 8))
    monkeypatch.setattr(Q, "ROWS", 2)
    monkeypatch.setattr(Q, "targets", labels)
    monkeypatch.setattr(Q.torch, "load", load)
    monkeypatch.setattr(Q, "archive", lambda *args: None)
    rows = Q.probe(Path("."), Path("."), Path("."))
    assert set(rows) == {"Base", "Reset"}
    for stage in Q.P.STAGES:
        assert rows["Base"][stage]["n"] == rows["Reset"][stage]["n"] == 64
        assert rows["Base"][stage]["R"] == rows["Reset"][stage]["R"]
        assert rows["Reset"][stage]["matched"]["mean_l2"] < 1.e-5
