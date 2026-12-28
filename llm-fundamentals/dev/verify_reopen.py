"""Read-only F141 audit. Run once per output, then --compare OUT REPEAT.

Only the open split and training streams enter the source check. This imports
earlier audits, never F141 data generation, training, dispatch or scoring code.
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
from verify_sparse_return import (BOOK, F128, F133, LOG, ROOT, SEEDS, STRATA,
                                  STREAMS, close, fragments, normalize, pinned)
from verify_second_chance import exclusions as histories, timings

F135 = '71d80210bd1c8de99f50b4fa46f6e6ac4c86b40162ca66a383c2df760e6150fc'
F139 = '32693e584b5f750fc559832b770b030b8bfaefbde251c5bd962bf5738a152056'
F140 = '7127b8217ceef6fbbcaa400573e1948fb946449f3e666834240756b5fcde9277'
STORIES = {18: 'd394383809d3797922580c65446e69b2eb53483f881a88feb00932321e19259c',
           19: '9833219ba6b20ed0b348b1035c28223e2ca4c4e877bdef3dc23b27da5d437d53'}
ALWAYS, SECOND, ERROR, CONFIDENCE, BUSY, QUIET = range(6)


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def candidates(tree, meta):
    """Include every rejected draw. The last one in each list must be accepted."""
    base = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data'
    random = rng(1412701)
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
    rng(1412702).shuffle(starts)
    count = 768 + meta['rejected']['plays']
    assert count <= len(starts)
    plays = [(int(i), text[i:i+129]) for i in starts[:count]]
    assert meta['sources'] == dict(F128=F128, F133=F133, F139=F139, F140=F140, book=BOOK,
                                   body=sha256(text).hexdigest(),
                                   shards={str(k): STORIES[k] for (k, _, _), _ in stories})
    return stories, order, plays


def exclusions(live, prior, pairs, old, last):
    yield from histories(live, prior, pairs, old)
    pins = json.loads(pinned(last/'data.json', F140))['sha256']
    with np.load(last/'data.npz') as data:
        for lane in 'AB':
            rows = data[lane]
            assert rows.shape == (96,320,129) and rows.dtype == np.uint8
            assert digest(rows) == pins[lane]
            yield rows.reshape(-1,129)


def material(live, out, tree, prior, pairs, old, last):
    meta = read(out/'data.json')
    d, s = archive(out/'data.npz'), archive(out/'schedule.npz')
    assert set(d) == {'A','B'} and set(s) == {'changed','play_A','stories','plays'}
    assert meta['sha256'] == {k:digest(v) for k,v in (d | s).items()}
    assert meta['seeds'] == dict(stories=1412701, plays=1412702, first_schedule=1412800)
    assert meta['accepted'] == dict(stories=96*320, plays=768)
    stories, order, plays = candidates(tree, meta)
    # Track only 48-byte spans present in a candidate while scanning old data.
    terms = set()
    for _, row in stories + plays:
        terms.update(fragments(row))
    blocked = set()
    for batch in exclusions(live, prior, pairs, old, last):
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
        random = rng(1412800+e)
        slots = np.arange(64,320,32) + random.integers(0,32,8)
        lane = 'A' if random.integers(2) else 'B'
        assert (lane == 'A') == s['play_A'][e]
        np.testing.assert_array_equal(slots, np.flatnonzero(s['changed'][e]))
        for name in 'AB':
            rows = controls[e].copy()
            if name == lane:
                rows[slots] = rare[8*e:8*e+8]
            identical(rows, d[name][e], (e,name))
    print('Verified source draws, F128, F133, F135, F139 and F140 exclusions, lane assignments and 768 substitutions.')
    return d, s


@torch.inference_mode()
def opening(live, pins, i, inputs, losses, entropy):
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
        # All 256 classes enter entropy, including unseen outputs.
        logits = model.double()(torch.tensor(inputs[:,:-1], dtype=torch.long))[0]
        assert logits.shape == (8,128,256)
        p = torch.softmax(logits, dim=-1)
        h = torch.special.entr(p).sum(dim=-1).numpy()
        np.testing.assert_allclose(entropy[:,:,j], h, atol=5e-5, rtol=2e-5, err_msg=(i,j))
    return state, busy, cutoffs


def calibration(raw, entropy):
    """For each candidate target use loss ending one step earlier and current entropy."""
    windows = np.lib.stride_tricks.sliding_window_view
    error = windows(raw[:,:127], 32, axis=1).mean(-1, dtype=float)
    uncertainty = windows(entropy[:,17:], 16, axis=1).mean(-1, dtype=float)
    assert error.shape == uncertainty.shape == (len(raw),96,2)

    def standardize(x):
        values = x[:64].reshape(-1,2)
        assert values.shape == (6144,2)
        mu = values.mean(0)
        sd = values.std(0,ddof=1)
        assert (sd > 0).all()
        return (x[64:]-mu)/sd, (x[:64]-mu)/sd

    z,h = standardize(error)
    u,v = standardize(uncertainty)

    def threshold(a):
        maxima = np.sort(a.max(1),axis=0)
        mid = (maxima[-19]+maxima[-18])/2
        assert ((maxima > mid).sum(0)==18).all()
        return mid

    e = threshold(h)
    c = threshold(np.maximum(h,v))
    assert (e <= c).all()
    return error[64:], z>e, (z>c)|(u>c), (z<=c)&(u>c)


def routes(raw, entropy, busy, cutoffs):
    """Locate invitation and release boundaries with vectorized first-passage searches.

    Scan past-only alerts from the next eligible index. Each release depends
    only on the preceding 32 targets and losses up to the crossing. New
    invitations are allowed after at least 16 solo predictions.
    """
    past, error, confidence, extra = calibration(raw,entropy)
    actual = raw[64:,32:].astype(float)
    n = len(actual)
    fixed = np.zeros_like(error)
    for j,limit in zip((0,32), cutoffs, strict=True):
        fixed[:,j,busy] = past[:,j,busy] > LOG*limit
    ids = np.arange(n)
    col = np.arange(96)
    values = np.concatenate((np.zeros((n,1,2)),actual.cumsum(1)),axis=1)
    marginal = LOG-np.logaddexp(-values[:,:,0],-values[:,:,1])
    cost = np.empty((n,6,96))
    cost[:,ALWAYS] = np.diff(marginal,axis=1)
    cost[:,BUSY] = actual[:,:,busy]
    cost[:,QUIET] = actual[:,:,1-busy]
    route = np.full((n,4,96),2,np.int8)
    entropy_only = np.zeros((n,96),bool)
    for m,alert in enumerate((fixed,error,confidence),SECOND):
        route[:,m] = busy
        cost[:,m] = cost[:,BUSY]
        eligible = np.zeros(n,int)
        active = np.full(n,busy)
        # Each iteration removes a shared span and at least sixteen solo targets.
        while True:
            possible = alert[ids,:,active] & (col >= eligible[:,None])
            rows = np.flatnonzero(possible.any(1))
            if not len(rows):
                break
            begin = possible[rows].argmax(1)
            if m==CONFIDENCE:
                entropy_only[rows,begin] = extra[rows,begin,active[rows]]
            leader = past[rows,begin].argmin(1)
            cumulative = values[rows] - values[rows,begin,None,:]
            i = np.arange(len(rows))
            diff = cumulative[i,1:,1-leader]-cumulative[i,1:,leader]
            passed = (diff>=8*LOG) & (col>=begin[:,None])
            end = np.where(passed.any(1),passed.argmax(1)+1,96)
            mixed = np.diff(-np.logaddexp(-cumulative[:,:,0],-cumulative[:,:,1]),axis=1)
            dual = (col>=begin[:,None]) & (col<end[:,None])
            after = col>=end[:,None]
            route[rows,m] = np.where(dual,2,np.where(after,leader[:,None],route[rows,m]))
            cost[rows,m] = np.where(dual,mixed,np.where(after,actual[rows,:,leader],cost[rows,m]))
            if m==SECOND:
                break
            active[rows] = leader
            eligible[rows] = end+16

    # Each reader paid for a contiguous prefix ending at its final use,
    # including any targets covered later while the reader caught up.
    bill = sum(np.where(route!=other,col+33,0).max(2) for other in (0,1))
    assert bill.min()>=128 and bill.max()<=256 and np.all(bill[:,ALWAYS]==256)
    return cost,route,entropy_only,bill


def trajectory(z, e, initial, busy, cutoffs, first, overlap):
    raw, writes = z['raw'], z['updates']
    for k in ('raw','entropy','splice_raw','splice_entropy'):
        expected = (128,2) if k.startswith('splice') else (320,128,2)
        assert z[k].dtype == np.float32 and z[k].shape == expected
        assert np.isfinite(z[k]).all() and z[k].min()>=0
        if 'entropy' in k:
            assert z[k].max() <= math.log(256)+1e-6
    # Entropy can see the previous character, never its own target.
    # At the first changed character its value must still agree.
    for name,limit in [('raw',overlap), ('entropy',overlap+1)]:
        identical(z['splice_'+name][:limit],z[name][first,:limit],(e,name,'causal splice'))
    assert int(z['train_ns']) > 0
    assert int(z['busy']) == busy and json.loads(str(z['initial'])) == initial
    np.testing.assert_allclose([z['cutoff'],z['late_cutoff']],cutoffs,rtol=0,atol=1e-12)
    assert writes.dtype == np.uint8 and writes.shape == (320,)
    np.testing.assert_array_equal(writes, raw.sum(1,dtype=float).argmin(1))
    end = json.loads(str(z['final']))
    for j in range(2):
        count = int((writes==j).sum())
        assert end['steps'][j] == initial['steps'][j]+count
        for k in ('models','optimizers'):
            assert re.fullmatch('[0-9a-f]{64}', end[k][j])
            assert (end[k][j] != initial[k][j]) == bool(count)
    timed = np.r_[np.arange(64,320,32)+rng(1412900+e).integers(0,32,8),first]
    np.testing.assert_array_equal(z['timed'],timed)
    assert z['elapsed'].shape == (9,4,4) and z['elapsed'].dtype == np.int64 and z['elapsed'].min() > 0
    assert z['routes'].shape == (9,4,96) and z['routes'].dtype == np.int8
    assert z['emitted'].shape == (9,4,96) and z['emitted'].dtype == np.float32
    def append(k):
        return np.concatenate((z[k],z['splice_'+k][None]))
    cost,route,flags,bill = routes(append('raw'),append('entropy'),busy,cutoffs)
    # Same decisions through and including the first differing target.
    count = overlap-32
    identical(route[-1,:,:count+1],route[first-64,:,:count+1],(e,'splice route'))
    identical(flags[-1,:count+1],flags[first-64,:count+1],(e,'splice flag'))
    close(cost[-1,:,:count],cost[first-64,:,:count])
    np.testing.assert_array_equal(z['routes'],route[timed-64])
    expected = cost[timed-64,:4]
    np.testing.assert_allclose(z['emitted'],expected,rtol=0,atol=3e-4,equal_nan=False)
    return dict(bpc=cost[:-1].mean(-1)/LOG, forecasts=bill[:-1], routes=route[:-1],
                entropy_only=flags[:-1], splice_loss=cost[-1]/LOG, splice_routes=route[-1],
                splice_entropy_only=flags[-1], elapsed=z['elapsed'], busy=busy,
                error=float(np.max(np.abs(z['emitted']-expected))))



def changes(route, busy):
    """Recover start and handoff events from contiguous blocks of paid routes."""
    shared = route==2
    starts = np.diff(shared.astype(int),axis=-1,prepend=0)>0
    # Locate the last solo owner before each prediction, starting with busy.
    history = np.pad(route,((0,0),(0,0),(1,0)),constant_values=busy)
    previous = np.maximum.accumulate(np.where(history!=2,np.arange(97),0),axis=-1)[:,:,:-1]
    owners = np.take_along_axis(history,previous,axis=-1)
    handoff = ~shared & (route!=owners)
    assert np.all(~handoff | np.roll(shared,1,axis=2))
    return starts,handoff


def activity(route, busy, entropy_only, bill):
    shared = route==2
    starts,handoff = changes(route,busy)
    counts = starts.sum(2)
    first = np.where(shared,np.arange(96),96).min(2)
    first_entropy = ((first[:,CONFIDENCE,None]==np.arange(96)) & entropy_only).any(1)
    earlier = first[:,CONFIDENCE]<first[:,ERROR]
    assert np.all(~entropy_only | starts[:,CONFIDENCE])
    assert np.array_equal(earlier & first_entropy,earlier)
    return dict(n=len(route),forecasts=bill.sum(0),invited=(counts>0).sum(0),
                calls=counts.sum(0),reentries=np.maximum(counts-1,0).sum(0),
                reopened=(counts>1).sum(0),switches=handoff.sum((0,2)),switched=handoff.any(2).sum(0),
                shared=shared.sum((0,2)),wait=first.sum(0),entropy_only=int(entropy_only.sum()),
                entropy_first=int(first_entropy.sum()),earlier=int(earlier.sum()),
                entropy_earlier=int((earlier & first_entropy).sum()),
                later=int((first[:,CONFIDENCE]>first[:,ERROR]).sum()))


def episode(sparse, plain, changed):
    returns = np.flatnonzero(changed[64:])
    same = np.flatnonzero(~changed[64:])
    assert returns.size==8 and same.size==248
    groups = dict(First=(sparse,returns[:1]),Later=(sparse,returns[1:]),
                  Story=(sparse,same),Plain=(plain,slice(None)),Mixed=(sparse,slice(None)))
    result = dict(activity={},bill={},StoryToPlay=plain,PlayToStory=sparse)
    for k,(lane,ix) in groups.items():
        result[k] = lane['bpc'][ix]
        result['activity'][k] = activity(lane['routes'][ix],lane['busy'],lane['entropy_only'][ix],lane['forecasts'][ix])
    for k,lane in [('Plain',plain),('Sparse',sparse)]:
        result['bill'][k] = lane['forecasts'].sum(0)
        result[k+'_ns'] = lane['elapsed'][:8]
        result['First_ns' if k=='Sparse' else 'Matched_ns'] = lane['elapsed'][8]
    result['matched'] = result['Story'] - plain['bpc'][same]
    return result


def check_group(record, episodes):
    assert record['n']==len(episodes)
    for k in (*STRATA,'Mixed'):
        rows = np.concatenate([ep[k] for ep in episodes])
        close(record[k],rows.mean(0))
        for key in episodes[0]['activity'][k]:
            expected = sum(ep['activity'][k][key] for ep in episodes)
            if key in ('forecasts','wait'):
                expected = expected/len(rows)
            close(record['activity'][k][key],expected)
    for k in STREAMS:
        bill = sum(ep['bill'][k] for ep in episodes)
        assert bill[ALWAYS]==len(episodes)*256*256
        close(record['saved'][k],1-bill/bill[ALWAYS])


def check_recovery(report, episodes):
    for label,play in [('StoryToPlay',True),('PlayToStory',False)]:
        g = report[label]
        lanes = [ep[label] for ep in episodes]
        bpc = np.array([x['splice_loss'][:,32:].mean(1) for x in lanes])
        close(g['bpc'],bpc.mean(0))
        expected = QUIET if play else BUSY
        assert g['wins']==np.sum(bpc[:,expected]<bpc[:,BUSY+QUIET-expected])
        recovered = dict(active=[],solo=[])
        for x in lanes:
            route = x['splice_routes'][:,32:]
            reader = 1-x['busy'] if play else x['busy']
            for k in recovered:
                use = (route==reader) | ((route==2) & (k=='active'))
                recovered[k].append(np.where(use,np.arange(64),64).min(1))
        for key,rows in recovered.items():
            waiting = np.stack(rows)
            np.testing.assert_array_equal(g[key]['missed'],(waiting==64).sum(0))
            close(g[key]['wait'],waiting.mean(0))
            np.testing.assert_array_equal(g[key]['immediate'],(waiting==0).sum(0))
        close(g['n'],len(lanes))
        cues = []
        for lane in lanes:
            full = lane['splice_routes'][None]
            start,change = changes(full,lane['busy'])
            at = np.where(start,np.arange(96),96).min(2)[0]
            latter = full[0,:,32:]
            shared = latter==2
            desired = 1-lane['busy'] if play else lane['busy']
            first_call = (32<=at) & (at<96)
            again = start[0,:,32:].sum(1)-first_call
            cues.append(dict(ongoing=shared[:,0] & (full[0,:,31]==2),continuous=shared.all(1),
                             first_calls=first_call,reentries=again,reopened=again>0,
                             switches=change[0,:,32:].sum(1),
                             incoming_switches=(change[0,:,32:] & (latter==desired)).sum(1),
                             entropy_only=int(lane['splice_entropy_only'][32:].sum()),
                             forecasts=sum(np.where(full[0]!=k,np.arange(33,129),0).max(1)
                                           for k in (0,1))))
        for k in cues[0]:
            expected = np.sum([item[k] for item in cues],axis=0)
            close(g[k],expected/len(cues) if k=='forecasts' else expected)
        print(label,'incoming reader wins',g['wins'],'mean loss after change',bpc.mean(0).round(6))


def gates(report):
    groups, timing = report['groups'],report['timing']
    result = {}
    for j,rule in enumerate(('Second','Error','Confidence'),1):
        checks = dict(
            quality=all(groups[k][s][j]-groups[k][s][ALWAYS] <= .03 for k in SEEDS for s in STRATA),
            work=all(groups[k]['saved'][s][j] >= .35 for k in SEEDS for s in STREAMS),
            time=all(timing[k]['saved'][j] >= .10 for k in STREAMS),
            challenge=all(groups[k]['First'][BUSY]-groups[k]['First'][ALWAYS] > .03 for k in SEEDS))
        checks['pass'] = all(checks.values())
        result[rule] = checks
    assert result == report['decision'],result

    def beats(i,j):
        delta = [groups['all'][s][i]-groups['all'][s][j] for s in ('First','Mixed')]
        return min(delta)<0 and max(delta)<=.003

    pref = {k:result[k]['pass'] and beats(i,SECOND) for i,k in [(ERROR,'Error'),(CONFIDENCE,'Confidence')]}
    savings = [groups[k]['saved'][s] for k in SEEDS for s in STREAMS]
    pref['entropy'] = pref['Confidence'] and beats(CONFIDENCE,ERROR) and all(
        x[ERROR]-x[CONFIDENCE] <= .02 for x in savings)
    assert pref==report['preference'],pref
    return result,pref


def audit(live, out, tree, prior, pairs, old, last):
    streams, schedule = material(live,out,tree,prior,pairs,old,last)
    manifest = pinned(live.parent/'results.sha256',F135)
    pins = {Path(path):pin for pin,path in (line.split(maxsplit=1) for line in manifest.decode().splitlines())}
    scores,summary = archive(out/'scores.npz'),read(out/'summary.json')
    assert set(scores)=={'bpc','forecasts','routes','entropy_only','splice_loss',
                         'splice_routes','splice_entropy_only'}
    groups = {k:[] for k in (*SEEDS,'all')}
    worst = 0.
    train_ns = 0
    for t in range(12):
        batch = range(8*t,8*t+8)
        traces = [archive(out/f'{e:02}{lane}.npz') for e in batch for lane in 'AB']
        start = opening(live,pins,t,streams['A'][8*t:8*t+8,0],
                        *[np.stack([z[k][0] for z in traces[::2]]) for k in ('raw','entropy')])
        for i,e in enumerate(batch):
            first = int(np.flatnonzero(schedule['changed'][e])[0])
            # The two continuations can begin with identical letters by chance.
            delta = streams['A'][e,first,65:]!=streams['B'][e,first,65:]
            overlap = 64+int(np.flatnonzero(delta)[0])
            lanes = []
            for j,name in enumerate('AB'):
                z = traces[2*i+j]
                if e%8==0:
                    assert fingerprint(load(out/f'{e:02}{name}.pt'))==json.loads(str(z['final']))
                lane = trajectory(z,e,*start,first,overlap)
                worst = max(worst,lane['error'])
                train_ns += int(z['train_ns'])
                for key,saved in scores.items():
                    assert saved.shape==(96,2)+lane[key].shape, key
                    if key in ('bpc','splice_loss'):
                        assert saved.dtype==np.float64
                        close(saved[e,j],lane[key])
                    elif key=='forecasts':
                        assert saved.dtype.kind in 'iu'
                        np.testing.assert_array_equal(saved[e,j],lane[key])
                    else:
                        identical(saved[e,j],lane[key],(key,e,j))
                if j==1:
                    for k in ('raw','entropy','updates'):
                        identical(traces[2*i][k][:first],z[k][:first],(e,k))
                    for k in ('bpc','forecasts','routes','entropy_only'):
                        identical(lanes[0][k][:first-64],lane[k][:first-64],(e,k))
                lanes.append(lane)
            sparse,plain = lanes if schedule['play_A'][e] else lanes[::-1]
            item = episode(sparse,plain,schedule['changed'][e])
            for key in ('all',SEEDS[t%2]):
                groups[key].append(item)
        print('Pair',t,'opening losses and entropy, matched histories, switches and splices verified')
    for key,episodes in groups.items():
        record = summary['groups'][key]
        check_group(record,episodes)
        first = np.asarray(record['First'])
        print(key,'First, excess vs Always',(first-first[ALWAYS]).round(6))
    close(summary['train_ms'],train_ns/61_440/1e6)
    timings(summary['timing'],groups['all'])
    check_recovery(summary['recovery'],groups['all'])
    verdict,preference = gates(summary)
    matched = np.concatenate([ep['matched'] for ep in groups['all']])
    assert matched.shape==(23808,6)
    print('Matched stories, mean mixed minus plain bpc',matched.mean(0))
    print('Verified 61,440 update recipients, 24 endpoints, 192 splices and 6,912 cached continuations.')
    print('Maximum difference from full attention on cached continuations',worst,'nats')
    print(verdict,'Preference',preference)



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
    for key in ('groups','recovery'):
        assert u[key] == v[key], key
    eligible,preferred = {},{}
    for root,report in ((a,u),(b,v)):
        decision,pref = gates(report)
        for name,ok in pref.items():
            preferred[name] = preferred.get(name,True) and ok
        print(root,decision)
        for k,row in decision.items():
            eligible[k] = eligible.get(k,True) and row['pass']
    print('Matched both data streams, all raw losses, writes, final digests, sampled forecasts and scores.')
    print('Pass on both runs',eligible,'Preferred on both',preferred)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    if sys.argv[1] == '--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        audit(*map(Path,sys.argv[1:]))
