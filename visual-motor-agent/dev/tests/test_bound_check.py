"""Check center-dependent thresholds, refusal, provisional handoff and decision criteria."""
import numpy as np
import pytest

import bound_check as B


def test_only_unusual_mature_slots_raise_the_minimum_similarity():
    x = np.array([.6, .8])
    for size in (31, 32):
        for unusual in (False, True):
            for adaptive in (False, True):
                n = np.array([size])
                center = np.array([[.75*size, 0.]])
                slot, sim, bound = B.admit(x, unusual, center, n, n*unusual, 0, adaptive)
                mature = adaptive and unusual and size >= 32
                assert bound == (.75 if mature else .5)
                assert slot == (255 if mature else 0) and sim == pytest.approx(.6)
    assert B.admit(x, True, center, n, n*0, 0, True) == (255, -1., .5)


def test_admission_uses_best_slot_before_previous_preference():
    x = np.array([1., 0.])
    n = np.array([100, 100])
    directions = np.array([[.80, .60], [.78, np.sqrt(1-.78**2)]])
    sums = directions*np.array([[75], [98]])
    slot, score, bound = B.admit(x, True, sums, n, n, 1, True)
    assert slot == 1 and bound == .75 and score == pytest.approx(.8)
    sums = directions*np.array([[85], [70]])
    assert B.admit(x, True, sums, n, n, 1, True)[0] == 255


def opening():
    return dict(chosen=np.ones(31, np.uint8), counts=np.array([[32, 32, 32]]),
                high=np.array([[0, 32, 0]]), sums=np.array([[[32., 0.], [24., 0.], [32., 0.]]]))


def test_fixed_accepts_while_radius_refuses_and_spare_waits_for_32():
    old = opening()
    x = np.tile([.6, .8], (34, 1))
    flags = np.ones(34, bool)
    ticks = (0, 31, 32, 34)
    fixed, radius, spare = (B.route(x, flags, old, ticks, arm) for arm in B.ARMS)
    assert np.all(fixed["chosen"] == 1)
    assert np.all(radius["chosen"] == 255)
    assert np.all(spare["chosen"] == 3)
    assert np.all(radius["counts"] == 32)
    np.testing.assert_array_equal(spare["counts"][:, 3], [0, 0, 1, 3])
    np.testing.assert_array_equal(spare["sums"][2, 3], x[31])
    assert spare["requests"].sum() == 32 and spare["held"].sum() == 31
    assert np.all(spare["threshold"][:32] == .75) and np.all(spare["threshold"][32:] == .5)


def test_admission_breaks_pending_request_and_training_run():
    old = opening()
    x = np.tile([.6, .8], (64, 1))
    x[31] = [1., 0.]
    rec = B.route(x, np.ones(64, bool), old, (0, 63, 64), "Spare")
    written = B.Q.writes(old["chosen"], rec["chosen"], 4)
    assert (written[:-1] == 4).all() and written[-1] == 3
    np.testing.assert_array_equal(rec["counts"][:, 3], [0, 0, 1])
    assert B.R.recruitment(rec, written)["uncommitted"] == 31


def static(accepted):
    rows = {}
    for w, n in (("D", 17579), ("A", 17616), ("Discs", 7504), ("E", 47969)):
        hits = accepted if w == "E" else n
        rows[w] = dict(total=n, Radius=dict(accepted=hits, fraction=hits/n, pct=100*hits/n))
    return rows


def test_diagnostic_admission_uses_all_four_worlds_and_exact_denominators():
    assert all(B.diagnostic(static(479), "Radius").values())
    assert not B.diagnostic(static(480), "Radius")["E"]
    rows = static(0)
    rows["A"]["total"] -= 1
    with pytest.raises(ValueError):
        B.diagnostic(rows, "Radius")


def summary(arm, final_e=60, first_e=5, updates=60, forced=83):
    ticks = (0, 500, 3000, 6000)
    n = 4 if arm == "Spare" else 3
    states = {t: (np.zeros((n, 2)), None, np.zeros(n)) for t in ticks}
    rows = {}
    for t, e in zip(ticks, (0, 0, first_e, final_e), strict=True):
        rows[str(t)] = dict(Key=dict(pct=dict(E=e, D=83, joint=60, Discs=45)),
                            Second=dict(pct=dict(D=85 if t == 0 else forced)))
    chosen = np.full(6000, 255, np.uint8)
    chosen[:updates+31] = n-1
    rec = dict(chosen=chosen, requests=np.zeros(6000, bool), held=np.zeros(6000, bool),
               counts=np.zeros((4, n), int))
    if n == 4:
        rec["requests"][:32] = True
        rec["held"][:31] = True
    written = B.Q.writes(np.zeros(31, np.uint8), chosen, n)
    return B.summarize(arm, rows, states, rec, written, ticks, static(0))


def test_retention_and_acquisition_are_separate():
    report = summary("Radius")
    assert report["selective"] and report["retained"] and not report["acquired"]
    assert not summary("Radius", updates=61)["selective"]
    assert not summary("Radius", forced=82.99)["selective"]
    assert summary("Radius", final_e=80)["acquired"]


def test_spare_gate_can_trigger_at_3k_or_on_lower_e_floor_at_6k():
    assert summary("Spare")["proceed"]
    assert not summary("Spare", final_e=59.99)["proceed"]
    early = summary("Spare", first_e=80, final_e=0)
    assert early["proceed"] and not early["sustained"]
