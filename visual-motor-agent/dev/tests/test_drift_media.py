"""Check time offsets, remapping, overlapping starts and clock comparisons."""
from types import SimpleNamespace

import numpy as np

import drift_media as M


def test_real_probe_starts_six_frames_after_each_view_and_wraps():
    loss = np.arange(62)
    ids = np.full(62,-1)
    ids[[57,58,0]] = [1,1,0]
    views,live,adjusted = M.observed(57,loss,ids,np.array([201,202]))
    assert len(views)==62-37
    np.testing.assert_array_equal(live,np.arange(1,26))
    np.testing.assert_array_equal(adjusted[:6],[202,202,3,4,5,201])
    np.testing.assert_array_equal(views[:6],[1,1,-1,-1,-1,0])


def test_first_pure_32_can_still_have_mixed_frame_history():
    raw = dict(labels=np.repeat([2,0],[50,50]),pace=np.zeros(100,int))
    labels,_,pure = M.ordered(raw,0)
    full = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,38),axis=1)==0
    ticks = np.arange(38,101)
    np.testing.assert_array_equal(ticks[pure&~full],np.arange(82,88))
    predicted = labels[37:].copy()
    predicted[ticks==82] = 2
    np.testing.assert_array_equal(M.misses(M.table(labels,pure,predicted)),[1,0,0])
    np.testing.assert_array_equal(M.misses(M.table(labels,full,predicted)),[0,0,0])


def test_pool_errors_and_keep_worst_individual_accuracy_and_streak():
    orders = []
    for i in range(3):
        row = dict(pure=[[100-i,0,i],[0,30,0],[0,0,60]],
                   pure38=np.eye(3,dtype=int),mixed=[[0,1,0],[1,0,0],[0,0,1]],
                   open=[20,10-i,30],pace=[[i],[-1],[0,31,32]],passed=i==0,
                   false_recovery=i,longest=i)
        orders.append(SimpleNamespace(rows=[row],sizes=np.array([20,10,30])))
    stats = M.summarize(orders,0)
    np.testing.assert_array_equal(stats.by_world,[3,0,0])
    np.testing.assert_array_equal(stats.by_start,[0,1,2])
    assert (stats.full,stats.mixed,stats.streak,stats.false)==(0,6,2,3)
    assert stats.opened==.8 and stats.pure_floor==.98
    assert M.timely(stats.pace[2])=="6/9"


def test_paired_excerpts_and_duration(monkeypatch):
    orders = {}
    for i,t in enumerate((555,548,501)):
        labels = np.repeat([2,0,2],[t-1,56,48000-t-55])
        orders["Regular",i] = SimpleNamespace(labels=labels)
    monkeypatch.setattr(M,"sample",lambda data,i,t,title:(i,t))
    monkeypatch.setattr(M,"table_page",lambda data,detail:detail)
    pages,holds = zip(*M.scenes(SimpleNamespace(orders=orders)))
    assert (0,38) in pages and (0,555) in pages and (0,611) in pages
    assert (1,548) in pages and (2,501) in pages and (0,47501) in pages
    assert (0,2532) in pages and (0,2538) in pages
    assert sum(holds)<55*M.FPS


def test_render_uses_the_read_data_for_chart_and_video(monkeypatch,tmp_path):
    labels = np.repeat([2,0],[120,50])
    data = SimpleNamespace(orders={("Regular",0):SimpleNamespace(labels=labels)})
    page = M.Page()
    frames = []

    def video(*args,**kwargs):
        while True:
            frames.append(len((yield)))

    monkeypatch.setattr(M,"read",lambda out,prior:data)
    monkeypatch.setattr(M,"table_page",lambda study,detail:page)
    monkeypatch.setattr(M,"sample",lambda study,i,t,title:page)
    monkeypatch.setattr(M,"scenes",lambda study:[(page,2)] if study is data else [])
    monkeypatch.setattr(M.imageio_ffmpeg,"write_frames",video)
    M.render(tmp_path,tmp_path)
    assert frames==[3*M.SIZE[0]*M.SIZE[1]]*2
    assert (tmp_path/"images"/"accuracy.png").stat().st_size<200000
