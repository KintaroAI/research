"""Task 00316. Check timeline placement, sample selection and paired marks."""
import hashlib

import numpy as np
import pytest

import window_media as M


def test_probe_timelines_align_short_and_full_targets():
    frames = np.arange(1,33)
    context,target = zip(*[(frames[a:b],frames[b:c]) for a,b,c in M.WINDOWS])
    np.testing.assert_array_equal(context[0],np.arange(1,17))
    np.testing.assert_array_equal(target[0],np.arange(17,25))
    np.testing.assert_array_equal(context[1],np.arange(9,25))
    np.testing.assert_array_equal(context[2],np.arange(1,25))
    np.testing.assert_array_equal(target[1],np.arange(25,33))
    np.testing.assert_array_equal(target[1],target[2])


def test_first_a_per_phase_is_in_start_order_and_first_d_is_last():
    offset = np.arange(1632)%7
    offset[672:679] = np.arange(6,-1,-1)
    assert list(M.first_examples(offset))==[678,677,676,675,674,673,672,0]
    offset[672:1152] = 0
    with pytest.raises(ValueError):
        list(M.first_examples(offset))


def test_visible_example_matches_all_32_frames():
    actual = M.cross_data.render(M.cross_data.episode("A",11008)[2:34])
    digest = np.frombuffer(hashlib.sha256(actual).digest(),np.uint8)
    frames,world,local = M.example(680,2,digest)
    np.testing.assert_array_equal(actual,frames)
    assert world=="A" and local==8
    with pytest.raises(AssertionError):
        M.example(680,1,digest)
    with pytest.raises(ValueError):
        M.example(192,1,digest)


def test_counts_include_both_d_visits_without_repeating_orders():
    flags = np.zeros((1632,3),bool)
    flags[:192,0] = True
    flags[1152:,2] = True
    flags[192:672,1] = True
    rows = dict(M.mark_rows(flags,np.arange(1632)%7))
    assert sum(len(r) for name,r in rows.items() if "start" in name)==480
    np.testing.assert_array_equal(rows["All A"].sum(0),0)
    np.testing.assert_array_equal(rows["All D"].sum(0),[192,0,480])
    np.testing.assert_array_equal(rows["All Discs"].sum(0),[0,480,0])


def test_paired_counts_distinguish_equal_totals_from_same_examples():
    flags = np.array([[1,0,0],[1,1,0],[0,1,0],[0,0,1]],bool)
    np.testing.assert_array_equal(M.changed(flags),[[1,1],[1,2]])


def test_replay_shows_all_eight_samples_without_skips(monkeypatch):
    monkeypatch.setattr(M,"live",lambda v:v)
    monkeypatch.setattr(M,"distribution",lambda rows:"frequencies")
    monkeypatch.setattr(M,"summary",lambda report:"results")
    frames = list(M.scenes(None,None,range(8)))
    assert [p for p,_ in frames]==[*range(8),"frequencies","results"]
    assert sum(n for _,n in frames)<55*M.FPS
