"""Task 473. Check Discs registration, edge weighting, frame changes and detector eligibility."""
import numpy as np
import pytest

import cross_discs
import wandiscs_scores as scores
import width_eval
import wm_measures as wm


@pytest.mark.parametrize("size", scores.SIZES)
def test_pool_preserves_boundaries_and_rounds_once(size):
    f = size//64
    rng = np.random.default_rng(473)
    images = rng.integers(256, size=(5, 2, size, size), dtype=np.uint8)
    if f % 2 == 0:
        # Adjacent pixel footprints centered on 0.5 and 1.5.
        images[:, :, :f, :f] = 0
        images[:, :, :f, f:2*f] = 1
        images[:, :, :f//2, :2*f] += 1
    expected = sum(images[:, :, i::f, j::f].astype(float) for i, j in np.ndindex(f, f))/f**2
    np.testing.assert_array_equal(scores.pool(images, size), np.rint(expected).astype(np.uint8), strict=True)


def test_edge_endpoint_weighting_and_contrast_agree_with_vm221():
    reference = np.zeros((3, 32, 64, 64), np.uint8)
    reference[..., 1, 1] = 32
    reference[..., -1, -1] = 31
    inverted = 255-reference
    raw = scores.image_errors(reference, inverted)
    assert (raw["pairs"] == 4).all()
    for tail, width in ((True, 8), (False, 32)):
        measured = scores.errors(raw, slice(None), tail)
        assert measured["contrast_pct"] == -100
        assert measured["edge_pixels"] == 2*4*width*3
        x, y = (frames[:, -width:].reshape(-1, 64, 64) for frames in (reference, inverted))
        for key, expected in width_eval.edge_counts(x, y).items():
            assert measured[key] == expected


def test_motion_counts_the_join_and_copy_predicts_zero_change():
    ref = np.zeros((1, 32, 64, 64), np.uint8)
    ref[..., :32, :] = 255
    ref[:, 24:] = 255-ref[:, 24:]
    # A bad reconstruction on s alone affects the very first tail change.
    guess = ref.copy()
    guess[:, 23] = ref[:, 24]
    raw = scores.image_errors(ref, guess)
    tail = scores.errors(raw, slice(None), True)
    assert tail["mae"] == 0 and tail["transitions"] == 8
    assert tail["motion_mae"] == 255/8 and tail["motion_sse"] == 255**2*4096
    assert scores.errors(raw, slice(None), False)["transitions"] == 31
    previous = np.concatenate((ref[:, :1], ref[:, :-1]), axis=1)
    copy = scores.image_errors(ref, previous, stationary=True)
    assert scores.errors(copy, slice(None), True)["motion_sse"] == 255**2*4096
    assert scores.errors(scores.image_errors(ref, previous), slice(None), True)["motion_sse"] == 2*255**2*4096
    assert scores.image_errors(ref, ref)["motion_sse"].sum() == 0


def test_two_pixel_limit_missing_and_noneligible_objects_are_separate():
    found = np.ones((3, 1, 4), bool)
    eligible = np.ones_like(found)
    shifts = np.zeros((*found.shape, 2), np.int8)
    eligible[0] = False  # No objects, no complete clip credit.
    eligible[1, 0, 1] = False
    found[1, 0, 1] = False
    shifts[2, 0, 0] = (-2, 0)
    shifts[2, 0, 1] = (1, 2)
    found[2, 0, 2] = False  # A zero displacement with no gain is a miss.
    stats = scores.visibility(shifts, found, eligible)
    assert stats["food"] == dict(n=3, hits=2, exact=1, far=1, misses=0, held=2/3, centered=1/3, lost=0.)
    assert stats["poison"] == dict(n=4, hits=3, exact=3, far=0, misses=1, held=.75, centered=.75, lost=.25)
    assert stats["all_held"] == stats["all_exact"] == 1


def test_macro_averages_recordings_not_detections():
    film = np.zeros((4, 32, 64, 64), np.uint8)
    film[:, :, ::2] = 255
    pred = film.copy()
    pred[0] = 255-film[0]
    row = scores.image_errors(film, pred)
    good = np.ones((4, 8, 4), bool)
    good[0, :, 1] = False
    row["found"] = good.copy()
    row["found"][1:] = False
    row["shifts"] = np.zeros((*good.shape, 2), np.int8)
    stats = scores.summarize(row, good, np.arange(4)*256, 192)
    assert stats["tail"]["food"]["held"] == 1/7
    assert stats["macro"]["tail"]["food"]["held"] == .25
    assert stats["tail"]["rmse"] == 127.5
    assert stats["macro"]["tail"]["rmse"] == 63.75
    assert stats["recordings"]["1001"]["all"]["contrast_pct"] == -100
    assert stats["latent_shape"] == [16, 9, 24, 24] and stats["latent_values"] == 82944


def test_register_open_frames_with_standard_discs_reader():
    indices = np.array([2, 253], np.int64)
    exam, e, s = cross_discs._recording(cross_discs.OPEN[0])
    frames = exam.frames[e[indices, None], s[indices, None]+np.arange(-24, 9)]
    cases = dict(clean=dict(pooled=frames[:, 1:]), copy=dict(pooled=frames[:, :-1]))
    eligible = scores.locations(frames, indices, cases)
    for case in cases.values():
        dist, found, kinds = wm.read_things(exam, e[indices], s[indices], case["pooled"][:, -8:])
        order = [j for kind in cross_discs.KINDS for j, k in enumerate(kinds) if k == kind]
        np.testing.assert_array_equal(eligible, np.isfinite(dist[order]).transpose(1, 2, 0))
        np.testing.assert_array_equal(case["found"], found[order].transpose(1, 2, 0))
        np.testing.assert_allclose(np.linalg.norm(case["shifts"], axis=-1), dist[order].transpose(1, 2, 0))
    assert scores.visibility(cases["clean"]["shifts"], cases["clean"]["found"], eligible)["all_held"] == 2
    with pytest.raises(AssertionError):
        scores.locations(frames[:, ::-1], indices, cases)
