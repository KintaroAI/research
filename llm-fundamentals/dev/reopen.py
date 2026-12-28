"""F141. Monitor one active predictor and let paused competitors rejoin causally."""
from pathlib import Path
from time import perf_counter_ns as clock
import json
import os
import sys

import numpy as np
import torch

import sparse_return as sr

METHODS = ('Always', 'Second', 'Error', 'Confidence')


def calibrate(loss, entropy):
    """Per-reader raw cutoffs. Compare against either signal in its original units."""
    assert loss.shape == entropy.shape == (64, 128, 2)

    def mean_window(x, width, start):
        sums = np.insert(x.cumsum(1, dtype=float), 0, 0, axis=1)
        return (sums[:, start+width:start+width+96] - sums[:, start:start+96]) / width

    signals = np.stack([mean_window(loss, 32, 0), mean_window(entropy, 16, 17)], axis=-1)
    m = signals.mean((0, 1))
    s = signals.std((0, 1), ddof=1)
    assert np.isfinite(signals).all() and (s > 0).all()
    peaks = ((signals-m)/s).max(axis=1)
    rules = {}
    for method, alert in [('Error', peaks[..., 0]), ('Confidence', peaks.max(axis=-1))]:
        cut = np.sort(alert, axis=0)[-19:-17].mean(0)
        np.testing.assert_array_equal((alert > cut).sum(0), [18, 18])
        rules[method] = m + cut[:, None]*s
    return rules


def uncertainty(logp):
    return -(logp.exp()*logp).sum(dim=-1)


def catch_up(cache, row, end, loss, entropy):
    """Replay only tokens between the cached position and the present, never the next target."""
    start = cache.end
    if start == 0:
        logp = cache.predict(row[:end])
    else:
        # F116 uses a single new query against an existing cache.
        logp = torch.cat([cache.predict(row[i:i+1]) for i in range(start, end)])
    loss[start:end] = -logp.gather(1, row[start+1:end+1, None]).flatten().numpy()
    if entropy is not None:
        entropy[start:end] = uncertainty(logp).numpy()


@torch.inference_mode()
def continuous(nets, row, busy, threshold, confidence):
    costs = np.empty((2, 128), float)
    entropy = np.empty((2, 128), float) if confidence else [None, None]
    caches = [None, None]
    solo = busy
    caches[solo] = sr.Cache(nets[solo])
    catch_up(caches[solo], row, 32, costs[solo], entropy[solo])
    emitted = np.empty(96, np.float32)
    routes = np.empty(96, np.int8)
    dual = False
    ready = 32
    for t in range(32, 128):
        # The current distribution can trigger help before its target is revealed.
        other = 1-solo
        pred = [None, None]
        token = row[t:t+1]
        pred[solo] = caches[solo].predict(token)[0]
        if confidence:
            entropy[solo, t] = uncertainty(pred[solo]).item()
        if not dual and t >= ready:
            alert = costs[solo, t-32:t].mean() > threshold[solo, 0]
            if confidence:
                alert |= entropy[solo, t-15:t+1].mean() > threshold[solo, 1]
            if alert:
                if caches[other] is None:
                    caches[other] = sr.Cache(nets[other])
                catch_up(caches[other], row, t, costs[other], entropy[other])
                leader = int(costs[:, t-32:t].sum(1).argmin())
                dual = True
                left = right = 0.
        if dual:
            pred[other] = caches[other].predict(token)[0]
            if confidence:
                entropy[other, t] = uncertainty(pred[other]).item()
            base = np.logaddexp(left, right)
            mixture = torch.logaddexp(pred[0]+(left-base), pred[1]+(right-base))
        routes[t-32] = 2 if dual else solo
        target = int(row[t+1])
        costs[solo, t] = -pred[solo][target].item()
        if dual:
            costs[other, t] = -pred[other][target].item()
            emitted[t-32] = -mixture[target].item()
            left -= costs[0, t]
            right -= costs[1, t]
            if (right-left if leader else left-right) >= 8*sr.LOG:
                solo = leader
                dual = False
                ready = t + 17
        else:
            emitted[t-32] = costs[solo, t]
    shared = np.flatnonzero(routes == 2)
    assert sum(c.end for c in caches if c) == 128 + (33+shared[-1] if shared.size else 0)
    return emitted, routes


def forecast(nets, row, rule, method):
    if method in ('Error', 'Confidence'):
        return continuous(nets, row, rule['busy'], rule[method], method == 'Confidence')
    loss, (prefixes, shared, final) = sr.forecast(
        nets, row, rule['busy'], rule['cutoff'], method, rule['late_cutoff'])
    offset = 32 if prefixes == 3 else 0
    route = np.full(96, final, np.int8)
    route[:offset] = rule['busy']
    route[offset:offset+shared] = 2
    return loss, route


def benchmark(nets, row, rule, offset):
    elapsed = np.empty((4, 4), np.int64)
    emissions = np.empty((4, 96), np.float32)
    routes = np.empty((4, 96), np.int8)
    for r in range(4):
        for shift in range(4):
            j = (offset+r+shift) % 4
            start = clock()
            result, route = forecast(nets, row, rule, METHODS[j])
            elapsed[r, j] = clock()-start
            if r == 0:
                emissions[j], routes[j] = result, route
            else:
                assert np.array_equal(result, emissions[j]) and np.array_equal(route, routes[j])
    return elapsed, emissions, routes


@torch.inference_mode()
def probe(nets, row):
    """Separate no-update, no-cache splice from the current pre-update weights."""
    losses, entropy = [], []
    for net in nets:
        logits = net.eval()(row[None, :-1])[0]
        losses.append(sr.job.te.losses(logits, row[1:]).numpy())
        entropy.append(uncertainty(logits[0].log_softmax(-1)).numpy())
    return np.stack(losses, 1), np.stack(entropy, 1)


def entropy_hook(storage, k):
    def record(net, args, result):
        if net.training:
            logp = result[0][0].detach().log_softmax(-1)
            storage[:, k] = uncertainty(logp).numpy()
    return record


def run(rows, sibling, start, timed, offset, dest, save_end):
    saved, stamp, original = start
    rule = original.copy()
    learner = sr.restore_pair(saved, stamp)
    raw = np.empty((320, 128, 2), np.float32)
    entropy = np.full_like(raw, np.nan)
    updates = np.empty(320, np.uint8)
    elapsed = np.empty((9, 4, 4), np.int64)
    emitted = np.empty((9, 4, 96), np.float32)
    routes = np.empty((9, 4, 96), np.int8)
    scratch = np.empty((128, 2), np.float32)
    handles = [net.register_forward_hook(entropy_hook(scratch, k))
               for k, net in enumerate(learner[0])]
    training = 0
    first = timed[-1]
    assert rows.shape == (320, 129)
    for t, row in enumerate(torch.tensor(rows, dtype=torch.long)):
        if t == 64:
            rule.update(calibrate(raw[:64], entropy[:64]))
        if t == first:
            splice = torch.cat((row[:65], torch.tensor(sibling[t, 65:], dtype=torch.long)))
            splice_raw, splice_entropy = probe(learner[0], splice)
        for i in np.flatnonzero(timed == t):
            for net in learner[0]:
                net.eval()
            elapsed[i], emitted[i], routes[i] = benchmark(learner[0], row, rule, offset+i)
        scratch.fill(np.nan)
        before = clock()
        raw[t], updates[t] = sr.job.step(learner, row, 'Winner', None, None)
        training += clock()-before
        entropy[t] = scratch
    for handle in handles:
        handle.remove()
    for x in (raw, entropy, splice_raw, splice_entropy, emitted):
        assert np.isfinite(x).all() and x.min() >= 0
    assert (elapsed > 0).all()
    np.testing.assert_array_equal(updates, raw.sum(1, dtype=float).argmin(1))
    end = sr.job.model_state(*learner)
    final = sr.fingerprint(end)
    assert final['steps'] == (np.array(stamp['steps'])+np.bincount(updates, minlength=2)).tolist()
    if save_end:
        torch.save(end, dest.with_suffix('.pt'))
    np.savez(dest, raw=raw, entropy=entropy, updates=updates, timed=timed, elapsed=elapsed,
             emitted=emitted, routes=routes, initial=json.dumps(stamp), final=json.dumps(final),
             busy=rule['busy'], cutoff=rule['cutoff'], late_cutoff=rule['late_cutoff'],
             train_ns=training, splice_raw=splice_raw, splice_entropy=splice_entropy)
    return raw, entropy, updates


def indices(e, first):
    uniform = np.random.default_rng(1412900+e).integers(0, 32, 8)
    return np.r_[64 + 32*np.arange(8) + uniform, first]


def worker(core, episodes, live, out, second):
    os.sched_setaffinity(0, {core})
    sr.job.te.configure()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(out/'data.npz') as z:
        streams = {lane:z[lane] for lane in 'AB'}
    with np.load(out/'schedule.npz') as z:
        first = z['changed'].argmax(1)
    for index, e in enumerate(episodes):
        start = sr.opening(live, e//8, second=True)
        if index == 0:
            nets = sr.restore_pair(*start[:2])[0]
            for net in nets:
                net.eval()
            warm = dict(busy=0, cutoff=0., late_cutoff=0.,
                        Error=np.zeros((2,2)), Confidence=np.zeros((2,2)))
            benchmark(nets, torch.arange(129)%26 + 97, warm, 0)
            del nets
        timed = indices(e, first[e])
        results = [run(streams[lane][e], streams[other][e], start, timed, e,
                       out/f'{e:02}{lane}.npz', e%8 == 0)
                   for lane,other in ('AB','BA')]
        for x,y in zip(*results, strict=True):
            np.testing.assert_array_equal(x[:first[e]], y[:first[e]])
        print('Episode', e, 'verified shared history', first[e], 'core', core, flush=True)


if __name__ == '__main__':
    sr.main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), second=True, run_worker=worker)
