"""Independent interval, loss and hardware accounting checks for F232."""
from math import log

import numpy as np
import torch

from forest_attention import cover
from forest_cache import Store

T = 8192
B = 128


def layout(device):
    """Feed exact integer labels through actual pages. Bypass query projection."""
    rows = torch.arange(T, device=device, dtype=torch.float32)
    for w in (1,1,1,4):
        cache = Store(w, T//B, rows)
        for j in range(T//B):
            count = cache.begin(True)
            slot = cache.pages.live[j+1][0]
            assert int(cache.index.item()) == slot*B
            cache.kv[slot].copy_(rows[B*j:B*(j+1),None,None,None])
            cache.bias[slot].zero_()
            n = max(0, j-w)
            expected = [1 << i for i,_ in cover(n, 'Recent')] + [1]*(j+1-n)
            begin = 0
            assert len(expected) == count
            assert sorted(p for p,_ in cache.pages.live.values()) == list(range(count))
            for end, width in zip(sorted(cache.pages.live), expected, strict=True):
                page, size = cache.pages.live[end]
                assert end-begin == width == size and begin % width == 0
                raw = rows[begin*B:end*B].view(B,width).mean(1)
                assert torch.equal(cache.kv[page], raw[:,None,None,None].expand_as(cache.kv[page]))
                assert torch.equal(cache.bias[page], torch.full_like(raw, log(width)))
                begin = end
            assert begin == j+1
            yield 0


def counters(arm, work):
    pages, events, legal, padded = [], [], 0, 0
    for w in (1,1,1,4):
        row = []
        prev = 0
        for j in range(T//B):
            n = max(0, j-w) if arm == 'Recent' else 0
            groups = cover(n, 'Recent')
            active = j+1-n+len(groups)
            # Exactly one page is added per block before merging.
            row.append([active, prev+1-active])
            prev = active
            padded += active*B*B
            for r in range(1,B+1):
                legal += B*(active-1)+r
        pages.append(max(n for n,_ in row))
        events.append(row)
    assert work['pages'] == pages
    assert work['events'] == events
    assert work['merges'] == [sum(m for _,m in row) for row in events]
    assert work['legal'] == legal and work['padded'] == padded
    assert work['kv'] == sum(pages)*B*256*2*4
    assert work['bias'] == sum(pages)*B*4
    assert work['graphs'] == len(set(zip(*[[n for n,_ in row] for row in events])))
    assert max(m for row in events for _, m in row) <= 1


def check_scores(actual, reference, y, rec):
    """Independent FP64 log-sum-exp and direct per-byte distances on CPU."""
    assert actual.shape == reference.shape == (T,256)
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    for a, k in ((actual,'stream'),(reference,'parallel')):
        z = a.astype(np.float64)
        nll = np.logaddexp.reduce(z,axis=1) - z[np.arange(T),y]
        assert abs(nll.mean()/log(2)-rec[k]) <= 1e-10
    err = np.abs(actual.astype(np.float64)-reference).max(1)
    assert rec['max'] == err.max() and rec['boundary'] == err[::B].max()
    assert rec['changed'] == int(np.sum(np.argmax(actual,1)!=np.argmax(reference,1)))


def check_clock(clock):
    for i, trial in enumerate(clock['trials']):
        assert trial['arm'] == ('Dense','Recent','Recent','Dense')[i%4]
        assert 0 < trial['seconds'] < 360
        assert len(trial['blocks_ms']) == T//B
        assert 0 < min(trial['blocks_ms']) <= max(trial['blocks_ms']) < 360000
    assert len(clock['trials']) == 12
    metrics = clock['summary']
    for arm in ('Dense', 'Recent'):
        us = sorted(r['seconds']*1e6/T for r in clock['trials'] if r['arm']==arm)
        assert abs(metrics[arm]['us']-(us[2]+us[3])/2)<1e-9
    assert metrics['gain'] == metrics['Dense']['us']/metrics['Recent']['us']
