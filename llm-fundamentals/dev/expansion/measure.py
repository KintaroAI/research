"""Measure the three intermediate predictions before reconciling shared positions."""
import hashlib

import numpy as np
import torch

from .base import (amp, binary, cosine, decode, encode, gpu, host, leaves, recover,
                   role_counts, splice)
from .parent import MASKS, overlap


def reconcile(logits, audit=False):
    p = logits.float().softmax(-1)
    left, right = overlap(p)
    top = p.argmax(-1)
    fused = torch.cat([top[:, 0, :4], ((left + right)*.5).argmax(-1), top[:, 2, 4:]], 1)
    if audit:
        # Independently sum contributions into each absolute position.
        votes = torch.zeros((len(p), 16, p.size(-1)), device=p.device)
        for i in range(3):
            votes[:, 4*i:4*i+8].add_(p[:, i])
        assert torch.equal(votes.argmax(-1), fused)
    return top, fused


@torch.no_grad()
def reconstruction(codec, values, audit=False):
    ids, merged = [], []
    for part in values.split(128):
        with amp():
            logits = codec.read(part.flatten(0, 1)).reshape(len(part), 3, 8, -1)
        pred, fused = reconcile(logits, audit)
        ids.append(pred)
        merged.append(fused)
    return host(torch.cat(ids)).astype('<u2'), host(torch.cat(merged)).astype('<u2')


def counts(row, variant):
    x, restored = row['x'], row['ids']
    exact = restored == np.lib.stride_tricks.sliding_window_view(x, 8, axis=1)[:, ::4]
    windows = exact.all(2)
    same = row['consensus'] == x
    whole = same.all(1)
    both = exact[:, :-1, 4:] & exact[:, 1:, :4]
    clash = restored[:, :-1, 4:] != restored[:, 1:, :4]
    covered = slice(4 if variant == 'left' else 0, 12 if variant == 'right' else 16)
    observed = same[:, covered]
    score = dict(n=len(x), tokens=int(same.sum()), passage=int(whole.sum()),
                 windows=windows.sum(0).tolist(), triple=int(windows.all(1).sum()),
                 both=int(both.sum()), clash=int(clash.sum()), wrong=int((~both & ~clash).sum()),
                 observed=int(observed.sum()), covered=int(observed.all(1).sum()),
                 guess=int(same.sum()-observed.sum()))
    if 'prediction' in row:
        right = (row['prediction'] == row['y']).all(1)
        fam = whole & (row['family'] < 2)
        score.update(roles=role_counts(row, restored[:, 1], row['prediction']),
                     familiar_exact_passage=int(fam.sum()), familiar_both=int((fam & right).sum()))
    if 'seen' in row:
        for key in ('seen', 'seen_mid'):
            mask = row[key].astype(bool)
            score[key] = dict(n=int(mask.sum()), passage=int((mask & whole).sum()),
                              middle=int((mask & windows[:, 1]).sum()))
    return score


def fixture():
    x = np.arange(64).reshape(4, 16)
    ids = np.stack([x[:, i:i+8] for i in (0, 4, 8)], axis=1).copy()
    ids[1, 1, 0] = ids[1, 0, 4] = 99
    ids[2, 1, 5] = 99
    ids[3, 0, 1] = 99
    text = x.copy()
    text[1, 4] = text[3, 1] = 99
    row = dict(ids=ids, x=x, consensus=text)
    return counts(row, 'left') == dict(n=4, tokens=62, passage=2, windows=[2, 2, 4],
            triple=1, both=30, clash=1, wrong=1, observed=47, covered=3, guess=15)


@torch.no_grad()
def transmit_packet(packet):
    """Reopening from bytes keeps the entire experiment independent of writer state."""
    assert packet.dtype == torch.float16 and packet.shape[1:] == (2, 256)
    raw = host(packet.contiguous()).tobytes()
    assert len(raw) == 1024*len(packet)
    value = torch.from_numpy(np.frombuffer(raw, dtype='<f2').reshape(-1, 2, 256).copy()).cuda()
    return value, hashlib.sha256(raw).hexdigest()


@torch.no_grad()
def predict(codec, network, original, variant, arm):
    if arm == 'original':
        return original, None
    if arm in ('native', 'rewrite'):
        packet, digest = transmit_packet(binary(codec, original[:, [0, 2]]))
        ends = recover(codec, packet)
        if arm == 'native':
            inner = splice(ends)
        else:
            inner = encode(codec, decode(codec, ends).flatten(1)[:, 4:12])
        return torch.stack([ends[:, 0], inner, ends[:, 1]], 1), digest
    mask = torch.full((len(original),), MASKS[variant], dtype=torch.long, device='cuda')
    with amp():
        packet, digest = transmit_packet(network.pack(codec, original, mask))
        return network.expand(codec, packet), digest


@torch.no_grad()
def evaluate(codec, probe, net, panel, variant, arm, audit=False):
    original = encode(codec, leaves(gpu(panel['x'])))
    values, packet = predict(codec, net, original, variant, arm)
    assert torch.isfinite(values).all() and torch.equal(values.half().float(), values)
    ids, merged = reconstruction(codec, values, audit)
    row = dict(panel, ids=ids, consensus=merged)
    if 'y' in panel:
        row['prediction'] = host(probe.predict(values[:, 1])).astype('u1')
    positive = cosine(values, original)
    other = torch.maximum(cosine(values, original.roll(1, 1)), cosine(values, original.roll(-1, 1)))
    margin = positive - other
    row.update(similarity=host(positive), margin=host(margin))
    scores = counts(row, variant)
    scores.update(packet=packet, similarity=positive.double().mean(0).tolist(),
                  margin=margin.double().mean(0).tolist(), preferred=(margin>0).sum(0).tolist())
    return scores, row


def checkpoint(out, name, row, audit):
    path = out/(name+'.npz')
    if not audit:
        np.savez_compressed(path, **row)
        return
    with np.load(path) as saved:
        assert set(saved) == set(row)
        for k in saved:
            np.testing.assert_array_equal(saved[k], row[k], err_msg=f'{name}/{k}')


def summary(name, score):
    n = score['n']
    f = score.get('roles', {}).get('familiar')
    print(name, 'text %.3f middle %.3f triple %.3f covered %.3f' %
          (score['passage']/n, score['windows'][1]/n, score['triple']/n, score['covered']/n),
          'roles %.3f' % (f['exact']/f['n']) if f else '')
