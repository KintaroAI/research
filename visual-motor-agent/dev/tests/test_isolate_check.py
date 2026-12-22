"""Task 00368. Distinguish acceleration on novel motion from known-key similarity."""
import numpy as np

import isolate_check as I


def bank():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 0, 64, 64]], np.int64),
                mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))


def test_nearest_low_key_can_veto_the_exception():
    b = bank()
    x = np.tile([1., 0, 0, 0, 0, 0], (32, 1))
    assert I.exception(x, b["sums"][0], b["counts"][0]) == (1., False)
    b["counts"][0, 0] = 0
    assert I.exception(x, b["sums"][0], b["counts"][0]) == (0., True)


def test_cap_on_cosine_and_minimum_length():
    x = np.zeros((32, 6))
    x[:, 4] = 1
    s = np.array([[1., 1., 1., 0., 1., 0.]], np.float32)
    counts = np.array([1])
    assert I.exception(x, s, counts) == (.5, False)
    s[0, 4] = 0.
    x[:8, 4] = -1.
    assert I.exception(x, s, counts) == (0., True)
    x[8, 4] = -1.
    assert I.exception(x, s, counts) == (0., False)
    x[:16, 4] = -1.
    assert I.exception(x, s, counts) == (0., False)


def test_cosine_below_half_still_needs_double_margin():
    s = np.array([[1., 1., 1., 1., 1., 1.]], np.float32)
    x = np.eye(6)[[4]*28+[4]*4]
    x[:4] *= -1
    cosine, isolated = I.exception(x, s, np.array([1]))
    assert np.isclose(cosine, 1/np.sqrt(6)) and not isolated


def test_isolation_can_precede_a_strict_success():
    samples = np.eye(6)[[4, 5]*16+[5]*32]
    flags = np.ones(len(samples), bool)
    strict, _ = I.M.route(samples, flags, bank(), (0, 32, 64))
    r, tests = I.M.route(samples, flags, bank(), (0, 32, 64), I.exception)
    assert I.M.C.release(strict) == 64 and I.M.C.release(r) == 32
    assert len(tests) == 1 and tests[0]["isolated"] and not tests[0]["rejected"]
    assert r["writes"][31] == 0 and r["cosine"][31] == 0.
    assert (r["cosine"][32:] == -1).all()


def test_prior_decision_path_stops_at_first_divergence():
    previous = bank()
    previous["mapping"][0] = [3, 0, 1, 2]
    previous.update(requests=np.ones(64, bool), split=np.zeros(64, bool),
                    agreement=np.full(64, -1.), required=np.full(64, -1.),
                    chosen=np.full(64, I.Q.REFUSE, np.uint8))
    x = np.eye(6)[[4, 5]*32]
    previous["agreement"][31] = float(np.linalg.norm(np.array([16., 16.], np.float32)))/32
    previous["required"][31] = 1.
    rows = I.replay_control(previous, x, np.ones(64, bool))
    assert len(rows) == 1 and rows[0]["accepted"] and not rows[0]["original"]
