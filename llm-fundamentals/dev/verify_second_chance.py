"""Read-only F140 audit. Run once per output, then --compare OUT REPEAT.

Only the open split and training streams enter the source check. This imports
earlier audits, never F140 data generation, training, dispatch or scoring code.
"""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev
import sys

import numpy as np
import torch

from verify_protect import Model, archive, digest, fingerprint, identical, load, read, sample
from verify_sparse_return import (BOOK, F128, F133, LOG, ROOT, SEEDS, SHARDS, STRATA,
                                  STREAMS, close, fragments, historical, normalize, pinned,
                                  replay as first_invitation)

F135 = '71d80210bd1c8de99f50b4fa46f6e6ac4c86b40162ca66a383c2df760e6150fc'
F139 = '32693e584b5f750fc559832b770b030b8bfaefbde251c5bd962bf5738a152056'
STORIES = {17: SHARDS[17], 18: 'd394383809d3797922580c65446e69b2eb53483f881a88feb00932321e19259c'}
ALWAYS, PREFIX, INVITE, SECOND, BLIND, BUSY, QUIET = range(7)


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def candidates(tree, meta):
    """Include every rejected draw. The last one in each list must be accepted."""
    base = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data'
    random = rng(1402701)
    target = 96*320 + meta['rejected']['stories']
    stories = []
    for shard, pin in STORIES.items():
        if len(stories) == target:
            break
        for i, record in enumerate(json.loads(pinned(base/f'data{shard}.json', pin))):
            if record['source'] != 'GPT-3.5':
                continue
            row = normalize(record['story'])
            if len(row) >= 129:
                j = int(random.integers(0, len(row)-129, endpoint=True))
                stories.append(((shard, i, j), row[j:j+129]))
                if len(stories) == target:
                    break
    assert len(stories) == target
    order = np.arange(96*320)
    random.shuffle(order)
    book = pinned(tree/'pg100.txt', BOOK).decode()
    text = normalize(book[book.index('From fairest creatures'):book.index('*** END OF THE PROJECT')])
    starts = np.arange(0, len(text)-128, 129)
    rng(1402702).shuffle(starts)
    count = 768 + meta['rejected']['plays']
    assert count <= len(starts)
    plays = [(int(i), text[i:i+129]) for i in starts[:count]]
    assert meta['sources'] == dict(F128=F128, F133=F133, F139=F139, book=BOOK,
                                   body=sha256(text).hexdigest(),
                                   shards={str(k): STORIES[k] for (k, _, _), _ in stories})
    return stories, order, plays


def exclusions(live, prior, pairs, old):
    yield from historical(live, prior, pairs)
    pins = json.loads(pinned(old/'data.json', F139))['sha256']
    with np.load(old/'data.npz') as data:
        for lane in 'AB':
            rows = data[lane]
            assert rows.shape == (96,320,129) and rows.dtype == np.uint8
            assert digest(rows) == pins[lane]
            yield rows.reshape(-1,129)


def material(live, out, tree, prior, pairs, old):
    meta = read(out/'data.json')
    d, s = archive(out/'data.npz'), archive(out/'schedule.npz')
    assert set(d) == {'A','B'} and set(s) == {'changed','play_A','stories','plays'}
    assert meta['sha256'] == {k:digest(v) for k,v in (d | s).items()}
    assert meta['seeds'] == dict(stories=1402701, plays=1402702, first_schedule=1402800)
    assert meta['accepted'] == dict(stories=96*320, plays=768)
    stories, order, plays = candidates(tree, meta)
    # Track only 48-byte spans present in a candidate while scanning old data.
    terms = set()
    for _, row in stories + plays:
        terms.update(fragments(row))
    blocked = set()
    for batch in exclusions(live, prior, pairs, old):
        for row in map(bytes, batch):
            blocked.update(terms.intersection(fragments(row)))
    del terms

    def accepted(items, n):
        addresses, rows = [], []
        for pos, (address, row) in enumerate(items):
            spans = fragments(row)
            if blocked.isdisjoint(spans):
                blocked.update(spans)
                addresses.append(address)
                rows.append(row)
                if len(rows) == n:
                    assert pos == len(items)-1
                    return np.asarray(addresses,np.int32), np.frombuffer(b''.join(rows),np.uint8).reshape(n,129)
        raise AssertionError('Missing disjoint rows')

    locations, plain = accepted(stories, 96*320)
    offsets, rare = accepted(plays, 768)
    identical(locations[order].reshape(96,320,3), s['stories'], 'story addresses')
    identical(offsets.reshape(96,8), s['plays'], 'play addresses')
    controls = plain[order].reshape(96,320,129)
    assert s['play_A'].dtype == s['changed'].dtype == bool
    assert s['play_A'].shape == (96,) and s['changed'].shape == (96,320)
    np.testing.assert_array_equal(s['changed'], np.any(d['A'] != d['B'], axis=2))
    for e in range(96):
        random = rng(1402800+e)
        slots = np.arange(64,320,32) + random.integers(0,32,8)
        lane = 'A' if random.integers(2) else 'B'
        assert (lane == 'A') == s['play_A'][e]
        np.testing.assert_array_equal(slots, np.flatnonzero(s['changed'][e]))
        for name in 'AB':
            rows = controls[e].copy()
            if name == lane:
                rows[slots] = rare[8*e:8*e+8]
            identical(rows, d[name][e], (e,name))
    print('Verified source draws, F128, F133, F135 and F139 exclusions, lane assignments and 768 substitutions.')
    return controls, s


def opening(live, pins, i, inputs, losses):
    folder = Path(f'{i:02}/0{2+i%2}/Fresh/Twice')

    def source(name):
        path = folder/name
        return pinned(live/path, pins[path])

    checkpoint = load(BytesIO(source('16384.pt')))
    state = fingerprint(checkpoint)
    assert state == json.loads(source('state.json'))['fingerprints']['16384']
    assert len(checkpoint) == 2 and state['models'][0] != state['models'][1]
    data = archive(BytesIO(source('trace.npz')))
    history = data['online'][-1024:].astype(float)
    assert history.shape == (1024,128,2) and np.isfinite(history).all() and history.min() >= 0
    writes = history.sum(1).argmin(1)
    np.testing.assert_array_equal(writes, data['updates'][-1024:])
    busy = int(np.bincount(writes).argmax())
    cutoffs = []
    for start in (0,32):
        x = [math.fsum(row)/(32*LOG) for row in history[:,start:start+32,busy]]
        cutoffs.append(fmean(x)+stdev(x))
    for j, c in enumerate(checkpoint):
        model = Model(200,0).eval()
        model.load_state_dict(c['model'])
        sample(model, inputs, losses[:,:,j], (i,j))
    return state, busy, cutoffs


def replay(raw, busy, cutoffs):
    """Replay every character and the counterfactual late call on every initial skip."""
    costs, original = first_invitation(raw, busy, cutoffs[0])
    skipped = original[:,INVITE,0] == 1
    middle = raw[:,32:64].sum(1,dtype=float)
    pick = middle.argmin(1)
    late = skipped & (middle[:,busy] > 32*LOG*cutoffs[1])
    # For the blind control preserve Invite wherever it called. On a skip,
    # preserve the first 32 suffix predictions and restart with uniform shares.
    forced = costs[:,:,INVITE].copy()
    shared = np.zeros(len(raw),int)
    active = skipped.copy()
    evidence = np.zeros((len(raw),2))
    index = np.arange(len(raw))
    for t in range(64,128):
        losses = raw[:,t].astype(float)
        shared += active
        before = np.logaddexp(-evidence[:,0], -evidence[:,1])
        evidence += losses
        mix = before - np.logaddexp(-evidence[:,0], -evidence[:,1])
        forced[skipped,t-32] = np.where(active, mix, losses[index,pick])[skipped]
        if t < 127:
            lead = evidence[index,1-pick] - evidence[index,pick]
            active &= lead < 8*LOG
    decisions = np.concatenate((original, original[:,INVITE:INVITE+1]), axis=1)
    decisions[late,SECOND,0] = 3
    decisions[late,SECOND,1] = shared[late]
    decisions[late,SECOND,2] = np.where(active,2,pick)[late]
    second = np.where(late[:,None], forced, costs[:,:,INVITE])
    emitted = np.concatenate((costs[:,:,:3], second[:,:,None]),axis=2)
    # Store the forced-call outcome in the Blind slot until all 16 lanes are known.
    bpc = np.column_stack((emitted.mean(1), forced.mean(1), costs[:,:,3:].mean(1)))/LOG
    work = 32*decisions[:,:,0] + 96 + decisions[:,:,1]
    forecasts = np.column_stack((work, np.where(skipped,192+shared,work[:,INVITE]),
                                  np.full((len(raw),2),128))).astype(float)
    scores = dict(bpc=bpc, forecasts=forecasts, call=32*(decisions[:,SECOND,0]-1),
                  shared=decisions[:,SECOND,1], winner=decisions[:,PREFIX,2], late_winner=pick)
    return scores, decisions, emitted


def trajectory(z, e, initial, busy, cutoffs, first):
    raw, writes = z['raw'], z['updates']
    assert raw.dtype == np.float32 and raw.shape == (320,128,2)
    assert np.isfinite(raw).all() and raw.min() >= 0 and int(z['train_ns']) > 0
    assert int(z['busy']) == busy and json.loads(str(z['initial'])) == initial
    np.testing.assert_allclose([z['cutoff'], z['late_cutoff']],cutoffs,rtol=0,atol=1e-12)
    assert writes.dtype == np.uint8 and writes.shape == (320,)
    np.testing.assert_array_equal(writes, raw.sum(1,dtype=float).argmin(1))
    end = json.loads(str(z['final']))
    for j in range(2):
        count = int((writes==j).sum())
        assert end['steps'][j] == initial['steps'][j]+count
        for k in ('models','optimizers'):
            assert re.fullmatch('[0-9a-f]{64}', end[k][j])
            assert (end[k][j] != initial[k][j]) == bool(count)
    timed = np.append(np.arange(64,320,32)+rng(1402900+e).integers(0,32,8),first)
    np.testing.assert_array_equal(z['timed'],timed)
    assert z['elapsed'].shape == (9,4,4) and z['elapsed'].dtype == np.int64 and z['elapsed'].min() > 0
    assert z['decisions'].shape == (9,4,3) and z['decisions'].dtype == np.int64
    assert z['emitted'].shape == (9,4,96) and z['emitted'].dtype == np.float32
    scores, choices, emitted = replay(raw, busy, cutoffs)
    np.testing.assert_array_equal(z['decisions'],choices[timed])
    # A late call may not change even one bit of a prediction already issued.
    late = choices[timed,SECOND,0] == 3
    identical(z['emitted'][late,SECOND,:32],z['emitted'][late,INVITE,:32],(e,'late prefix'))
    expected = emitted[timed].transpose(0,2,1)
    np.testing.assert_allclose(z['emitted'],expected,rtol=0,atol=3e-4,equal_nan=False)
    return dict(scores, raw=raw, quiet=writes!=busy, elapsed=z['elapsed'],
                error=float(np.max(np.abs(z['emitted']-expected))))


def check_blind(t, lanes, scores):
    """Every initially skipped passage in this pair has the same marginal chance."""
    calls = np.concatenate([lane['call'][64:] for lane in lanes])
    n = int(np.count_nonzero(calls != 32))
    p = int(np.count_nonzero(calls == 64))/n if n else 0.
    close(scores['blind_p'][t],p)
    for i, lane in enumerate(lanes):
        idx = (8*t+i//2,i%2)
        for k in ('bpc','forecasts'):
            values = lane[k]
            values[:,BLIND] = p*values[:,BLIND] + (1-p)*values[:,INVITE]
            close(scores[k][idx], values)
        for k in ('call','shared','winner','late_winner'):
            np.testing.assert_array_equal(scores[k][idx], lane[k])
    return p


def episode(sparse, plain, changed):
    returns = np.flatnonzero(changed)
    engaged = np.arange(64,320)
    groups = dict(First=(sparse,returns[:1]), Later=(sparse,returns[1:]),
                  Story=(sparse,engaged[~changed[64:]]), Plain=(plain,engaged))
    result = dict(curve=sparse['bpc'][returns], wins=sparse['quiet'][returns], calls={}, bill={})
    for k,(data,ix) in groups.items():
        result[k] = data['bpc'][ix]
        result['calls'][k] = np.bincount(data['call'][ix]//32,minlength=3)
    for k, data in [('Plain',plain),('Sparse',sparse)]:
        result['bill'][k] = data['forecasts'][64:].sum(0)
        result[k+'_ns'] = data['elapsed'][:8]
        result['First_ns' if k=='Sparse' else 'Matched_ns'] = data['elapsed'][8]
    result['matched'] = result['Story'] - plain['bpc'][groups['Story'][1]]
    return result


def check_group(record, episodes):
    assert record['n'] == len(episodes)
    for k in STRATA:
        rows = np.concatenate([data[k] for data in episodes])
        close(record[k],rows.mean(0))
        close(record['worst'][k],np.max(rows-rows[:,:1],axis=0))
        np.testing.assert_array_equal(record['calls'][k],sum(data['calls'][k] for data in episodes))
    close(record['curve'],np.mean([data['curve'] for data in episodes],axis=0))
    np.testing.assert_array_equal(record['wins'],sum(data['wins'] for data in episodes))
    for k in STREAMS:
        bill = sum(data['bill'][k] for data in episodes)
        assert bill[ALWAYS] == 256*256*len(episodes)
        close(record['saved'][k],1-bill/bill[ALWAYS])


def timings(data, episodes):
    for name in (*STREAMS,'First','Matched'):
        times = np.stack([item[name+'_ns'] for item in episodes]).reshape(-1,4,4)
        assert times.shape[0] == (768 if name in STREAMS else 96)
        means = times.mean((0,1))/1e6
        close(data[name]['ms'],means)
        close(data[name]['saved'],1-means/means[ALWAYS])
        close(data[name]['rounds'],times.mean(axis=0)/1e6)
        print(name, 'mean ms', means.round(4), 'saving', np.round(1-means/means[ALWAYS],5))


def gates(summary):
    groups, timing = summary['groups'], summary['timing']
    result = {}
    for j,rule in enumerate(('Prefix','Invite','Second'),1):
        tests = dict(
            quality=all(groups[k][s][j]-groups[k][s][ALWAYS] <= .03 for k in SEEDS for s in STRATA),
            work=all(groups[k]['saved'][s][j] >= .35 for k in SEEDS for s in STREAMS),
            time=all(timing[k]['saved'][j] >= .10 for k in STREAMS),
            challenge=all(groups[k]['First'][BUSY]-groups[k]['First'][ALWAYS] > .03 for k in SEEDS))
        tests['pass'] = all(tests.values())
        result[rule] = tests
    assert result == summary['decision']
    pooled = groups['all']
    first = pooled['First']
    returned = [x+7*y for x,y in zip(first,pooled['Later'],strict=True)]
    rescue = dict(tested=pooled['calls']['First'][1] < 96,
                  first=first[SECOND] < min(first[INVITE],first[BLIND]),
                  all=returned[SECOND] < min(returned[INVITE],returned[BLIND]))
    rescue['pass'] = all(rescue.values())
    assert rescue == summary['rescue']
    return result


def audit(live, out, tree=ROOT/'exp_00101', prior=ROOT/'exp_00128/001_first',
          pairs=ROOT/'exp_00133/001_quiet', old=ROOT/'exp_00139/001_return'):
    controls, schedule = material(live,out,tree,prior,pairs,old)
    manifest = pinned(live.parent/'results.sha256',F135)
    pins = {Path(path):pin for pin,path in (line.split(maxsplit=1) for line in manifest.decode().splitlines())}
    scores = archive(out/'scores.npz')
    summary = read(out/'summary.json')
    for key in ('bpc','forecasts'):
        assert scores[key].shape == (96,2,320,7) and scores[key].dtype == np.float64
    for key in ('call','shared','winner','late_winner'):
        assert scores[key].shape == (96,2,320) and scores[key].dtype.kind in 'iu'
    assert scores['blind_p'].shape == (12,) and scores['blind_p'].dtype == np.float64
    groups = {'2702':[], '2703':[], 'all':[]}
    worst = 0.
    sampled = np.zeros(3,dtype=int)
    train_ns = 0
    for t in range(12):
        test = f'trial{t:02}'
        groups[test] = []
        batch = range(8*t,8*t+8)
        traces = [archive(out/f'{e:02}{lane}.npz') for e in batch for lane in 'AB']
        losses = np.stack([z['raw'][0] for z in traces[::2]])
        start = opening(live,pins,t,controls[8*t:8*t+8,0],losses)
        lanes = []
        for i,z in enumerate(traces):
            e, name = 8*t+i//2, 'AB'[i%2]
            if e%8 == 0:
                assert fingerprint(load(out/f'{e:02}{name}.pt')) == json.loads(str(z['final']))
            first = int(np.flatnonzero(schedule['changed'][e])[0])
            lane = trajectory(z,e,*start,first)
            worst = max(worst,lane['error'])
            sampled += np.bincount(z['decisions'][:,SECOND,0]-1,minlength=3)
            train_ns += int(z['train_ns'])
            if name == 'B':
                for key in ('raw','quiet','bpc','forecasts','call','shared','winner','late_winner'):
                    identical(lanes[-1][key][:first],lane[key][:first],(e,key))
            lanes.append(lane)
        p = check_blind(t,lanes,scores)
        close(summary['blind_p'][t],p)
        for i,e in enumerate(batch):
            a,b = lanes[2*i:2*i+2]
            sparse,plain = (a,b) if schedule['play_A'][e] else (b,a)
            item = episode(sparse,plain,schedule['changed'][e])
            for key in ('all', SEEDS[t%2], test):
                groups[key].append(item)
        print(test,'opening, eight matched continuations and cached forecasts verified, Blind p',p)
    for k,episodes in groups.items():
        record = summary['groups'][k]
        check_group(record,episodes)
        if k in SEEDS:
            values = np.asarray(record['First'])
            print(k,'First, excess vs Always',(values-values[ALWAYS]).round(6))
    close(summary['train_ms'],train_ns/61_440/1e6)
    timings(summary['timing'],groups['all'])
    verdict = gates(summary)
    matched = np.concatenate([ep['matched'] for ep in groups['all']])
    assert matched.shape == (23808,7)
    assert sampled.sum() == 96*2*9
    print('Sampled Second dispatches (never, early, late)',sampled)
    print('Matched stories, mean mixed minus plain bpc',matched.mean(0))
    print('Verified all 61,440 update recipients, 24 endpoint states, 6,912 sampled forecasts of 96 targets, max difference',worst,'nats')
    print(verdict,'Rescue',summary['rescue'])


def compare(a,b):
    """Only measured time and machine metadata may differ between verified runs."""
    for name in ('data.npz','schedule.npz','scores.npz'):
        assert not (a/name).samefile(b/name)
        x,y = archive(a/name),archive(b/name)
        assert set(x) == set(y)
        for field in x:
            identical(x[field],y[field],(name,field))
    assert read(a/'data.json') == read(b/'data.json')
    for e in range(96):
        for lane in 'AB':
            name = f'{e:02}{lane}.npz'
            assert not (a/name).samefile(b/name)
            if e%8 == 0:
                checkpoint = f'{e:02}{lane}.pt'
                assert not (a/checkpoint).samefile(b/checkpoint)
                assert fingerprint(load(a/checkpoint)) == fingerprint(load(b/checkpoint))
            x,y = archive(a/name),archive(b/name)
            assert set(x) == set(y)
            for field in set(x)-{'train_ns','elapsed'}:
                identical(x[field],y[field],(name,field))
    u,v = read(a/'summary.json'),read(b/'summary.json')
    for key in ('groups','blind_p','rescue'):
        assert u[key] == v[key], key
    eligible = {}
    for root,report in ((a,u),(b,v)):
        decision = gates(report)
        print(root,decision)
        for k,row in decision.items():
            eligible[k] = eligible.get(k,True) and row['pass']
    print('Matched both data streams, all raw losses, writes, final digests, sampled forecasts and scores.')
    print('Pass on both runs',eligible,'Rescue',u['rescue'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    if sys.argv[1] == '--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        audit(*map(Path,sys.argv[1:]))
