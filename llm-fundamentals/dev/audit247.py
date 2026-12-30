"""F247. Check immutable page contents, chronological reads and timing reductions."""
from itertools import permutations
from statistics import median

import numpy as np
import torch

import audit232
import audit236
import online_paths as online
import path_attention as path

B, T = 128, 8192
ARMS = ('Dense','Recent','Key4')


def raw(z, end, width):
    x = z[(end-width)*B:end*B, :, 1:]
    return x.unflatten(0, (B, width)).double().mean(1).float()


def inspect(cache, z, j):
    """Verify every live page and every archived child against original positions."""
    remote = max(0, j-4)
    expected = [((i+1) << level, 1 << level) for level, i in path.tree.cover(remote, 'Recent')]
    expected += [(i+1, 1) for i in range(remote, j+1)]
    assert sorted(cache.pages.live)==[e for e, _ in expected]
    codes = cache.codes.tolist()
    for end, width in expected:
        slot, w = cache.pages.live[end]
        assert w==width
        if width>1:
            assert codes[slot]==(cache.blocks+end)//width-1
        torch.testing.assert_close(cache.kv[slot], raw(z, end, width), rtol=1e-5, atol=1e-6)
    for code in cache.retired:
        width = cache.blocks >> (code.bit_length()-1)
        end = (code+1)*width-cache.blocks
        assert 0<end<=remote
        torch.testing.assert_close(cache.archive[code], raw(z, end, width), rtol=1e-5, atol=1e-6)
    assert len(cache.retired)==2*(remote-remote.bit_length())


def synthetic(device):
    gen = torch.Generator().manual_seed(247)
    z = torch.randn((T, 4, 3, 64), generator=gen).to(device)
    src = z.cpu().numpy()
    models = [online.Reader(4, T//B, z, search) for search in (False, True)]
    rows = []
    direct, effect = [], []
    for j in range(T//B):
        for bank in models:
            n = bank.begin(True)
            slot = bank.pages.live[j+1][0]
            bank.kv[slot].copy_(z[j*B:(j+1)*B, :, 1:])
            bank.bias[slot].zero_()
        inspect(models[1], z, j)
        rows.append(0)
        if j not in (7, 13, 22, 36, 50, 63):
            continue
        q = (j+1)*B-1
        store = path.Archive(z[None], [0], [q])
        outputs = []
        for arm, bank in zip(('Base','Key4'), models, strict=True):
            _, a, l = store.read(arm)
            ref = audit236.direct(src, q, a.cpu().numpy(), l.cpu().numpy())
            got = bank.read(z[q:q+1], n)[0].cpu().numpy()
            direct.append(float(np.max(abs(ref-got))))
            outputs.append(got)
        effect.append(float(np.max(abs(outputs[1]-outputs[0]))))
    return dict(addresses=rows, direct=direct, opening=effect)


def verify_clock(rows, result):
    assert [tuple(r['order']) for r in rows]==list(permutations(ARMS))
    for a in ARMS:
        times = [trial['seconds'][a] for trial in rows]
        assert 0<min(times)<=max(times)<300
        s = result[a]
        assert abs(s['us']-median(times)*1e6/T)<1e-8
        for b in ARMS:
            gain = median(row['seconds'][b]/row['seconds'][a] for row in rows)
            assert abs(gain-s['relative'][b])<1e-9


def recount(s):
    for a, record in s['quality'].items():
        counts = record['counts']
        audit232.counters('Recent' if a=='Key4' else a, counts)
        assert counts['archive']==(32*2**20 if a=='Key4' else 0)
        assert counts['stored']==(2*counts['merges'][3] if a=='Key4' else 0)
        assert len(record['outliers'])==record['exceptions']
    verify_clock(s['trials'], s['timing'])
    assert s['speed']==(s['timing']['Key4']['relative']['Dense']>=1.25)
    assert s['fidelity']==all(r['exceptions']<=(8 if a=='Key4' else 0)
                              and abs(r['stream']-r['parallel'])<=.0001
                              for a, r in s['quality'].items())
