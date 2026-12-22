"""Task 00320. Check paired counts, first-board replay and post-hoc writer mapping."""
import hashlib

import numpy as np
import pytest

import tempo_media as M


def test_false_marks_and_misses_are_counted_before_ordering():
    flags = np.zeros((2,8,3*M.N),bool)
    flags[:,:,M.N:2*M.N] = True
    flags[1,4,[3,5,2*M.N]] = True
    flags[1,4,M.N] = False
    counts = M.mark_counts(flags)
    assert counts.sum()==4
    np.testing.assert_array_equal(counts[1,4],[2,1,1])


def test_sample_checks_every_frame_including_last_in_a_jitter_case():
    board = np.arange(16,dtype=np.uint8)
    schedule = np.array([5,7,9,7,5,9,5,7],np.uint8)
    age = np.uint8(4)
    expected = np.repeat(np.arange(len(schedule)),schedule)[4:42]
    frames = M.cross_data.render(np.stack([np.roll(board,i) for i in expected]))
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    actual,steps = M.example(board,schedule,age,digest)
    np.testing.assert_array_equal(actual,frames)
    np.testing.assert_array_equal(steps,expected)
    with pytest.raises(AssertionError):
        M.example(board,schedule,age-1,digest)


def test_all_conditions_and_offsets_appear_once():
    assert [i for _,group in M.GROUPS for i in group]==list(range(len(M.CONDITIONS)))
    assert list(map(len,[s for _,s in M.GROUPS]))==[8,6,8,7]
    assert M.HEADS==("0","1","2","3","4","5","6","Vote")


def test_first_board_location_and_writer_label_use_actual_mapping():
    mapping = np.array([1,2,0])
    writers = np.empty((29,6,8,3*M.N),np.uint8)
    results = []
    for i in range(29):
        ordered = []
        for j,order in enumerate(M.ORDERS):
            ids = np.concatenate([M.BLOCKS[k] for k in order])
            writers[i,j] = mapping[ids//M.N]
            writers[i,j,7,ids==0] = mapping[1]
            ordered.append([dict(mapping=mapping,correct=[M.N-int(k==7),M.N,M.N],passed=True) for k in range(8)])
        results.append(ordered)
    report = dict(results=results,passes={m:[48,126] for m in M.METHODS},
                  errors={m:[48,126] if m=="Seven" else [0,0] for m in M.METHODS})
    errors,passes,views = M.outcomes(report,writers)
    np.testing.assert_array_equal(errors[:,7],6)
    np.testing.assert_array_equal(passes,6)
    np.testing.assert_array_equal(views[:,:7],0)
    np.testing.assert_array_equal(views[:,7],1)
    report["errors"]["Seven"][0] -= 1
    with pytest.raises(AssertionError):
        M.outcomes(report,writers)


def test_movie_shows_all_schedules_in_order_and_both_count_grids(monkeypatch):
    monkeypatch.setattr(M,"live",lambda data,i:i)
    monkeypatch.setattr(M,"grid",lambda data,assignment:"after" if assignment else "before")
    monkeypatch.setattr(M,"orders",lambda data:"orders")
    monkeypatch.setattr(M,"overview",lambda data:"summary")
    pages = list(M.scenes(None))
    assert [p for p,n in pages]==[*range(29),"before","after","orders","summary"]
    assert sum(n for p,n in pages)<55*M.FPS


def test_first_three_a_slots_follow_the_visit_order():
    rows = [[dict(passed=True)] for _ in M.ORDERS]
    paths = []
    for order in M.ORDERS:
        ids = np.concatenate([M.BLOCKS[k] for k in order])
        paths.append(ids%3)
    result = M.random_orders(np.array(paths),rows)
    for _,counts,early,_ in result:
        np.testing.assert_array_equal(early,[1,2,3])
        np.testing.assert_array_equal(counts[0],[38,37,37])
