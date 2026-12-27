"""Task 495. Reject uncentered cues, altered initial losses and mismatched references."""
import numpy as np
import pytest

import navcenter_verify as verify


def path():
    raw = np.array([[225, 225, 48, 48, 48], [48, 48, 225, 225, 48]])/255
    levels = raw.astype(np.float32)
    centered = levels-levels.mean(axis=-1, keepdims=True)
    cfg = dict(raw_context=levels.tolist(), context=centered.tolist())
    weights = np.zeros((2001, 5, 4, 4), np.float32)
    weights[50:, 2, 2, 3] = 3
    weights[75:, 3, 3, 2] = 3
    scores = np.eye(4, dtype=np.float32)+np.einsum('ml,tlij->tmij', centered, weights)
    rows = dict(weights=weights, matrices=scores, terms=np.ones(2000, np.float32),
                train_context=centered[1].copy())
    old = dict(terms=rows['terms'].copy())
    return rows, old, raw, cfg, weights[-1].copy()


def test_all_five_lamps_define_both_contexts_and_roundoff_is_allowed():
    rows, old, raw, cfg, last = path()
    expected = verify.contexts(raw, cfg, rows['train_context'])
    np.testing.assert_allclose(expected[:, 4], (48-594/5)/255)
    np.testing.assert_allclose(expected.sum(axis=1), 0, atol=1e-14)
    choices = verify.training_path(rows, old, raw, cfg, last)
    np.testing.assert_array_equal(choices[50, 1], [0, 1, 3, 3])
    np.testing.assert_array_equal(choices[-1], verify.equal.CORRECT)


def test_omitting_click_even_with_matching_train_and_test_is_invalid():
    rows, _, raw, cfg, _ = path()
    wrong = raw-raw[:, :4].mean(1, keepdims=True)
    cfg['context'] = wrong.tolist()
    with pytest.raises(AssertionError):
        verify.contexts(raw, cfg, wrong[1].astype(np.float32))


def test_training_cue_must_match_centered_b_not_a():
    rows, _, raw, cfg, _ = path()
    with pytest.raises(AssertionError):
        verify.contexts(raw, cfg, np.array(cfg['context'][0], np.float32))


def test_only_first_loss_must_match_the_control():
    rows, old, raw, cfg, last = path()
    old['terms'][1] = 4
    verify.training_path(rows, old, raw, cfg, last)
    old['terms'][0] = 4
    with pytest.raises(ValueError, match='first loss'):
        verify.training_path(rows, old, raw, cfg, last)


def test_unchanged_choice_does_not_excuse_an_incorrect_score():
    rows, old, raw, cfg, last = path()
    rows['matrices'][687, 1, 3, 2] += .05
    with pytest.raises(AssertionError):
        verify.training_path(rows, old, raw, cfg, last)


def test_one_different_reference_plan_is_detected(tmp_path):
    old = tmp_path/'old'
    new = tmp_path/'new'
    for parent in (old, new):
        (parent/'baseline/plans').mkdir(parents=True)
        for name in ('train', 'state', 'baseline/A', 'baseline/B', 'baseline/plans/A', 'baseline/plans/B'):
            np.savez(parent/(name+'.npz'), plan=np.arange(4))
    verify.match_files(new, lambda name: old/name)
    np.savez(new/'baseline/plans/A.npz', plan=np.array([0, 1, 3, 2]))
    with pytest.raises(ValueError, match='vm479 baseline/plans/A'):
        verify.match_files(new, lambda name: old/name)
