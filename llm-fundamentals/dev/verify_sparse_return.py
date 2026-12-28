"""F139. Read-only check of both live histories, the sampled decoders and the decision.

Run on each output separately before comparing them. Only read training passages
and the established open split. No F139 training, generation or scoring imports.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev
import sys

import numpy as np
import torch

from verify_protect import Model, archive, digest, fingerprint, identical, load, read, sample

LOG = math.log(2)
SEEDS = ('2702', '2703')
STRATA = ('First', 'Later', 'Story', 'Plain')
STREAMS = ('Plain', 'Sparse')
ROOT = Path.home()/'data/research/llm-fundamentals'
F128 = '33b5d0b962f261643d4fdfa033bd45ac9223f12149cdef2543217c555ff6db58'
F133 = 'f77ac015bb685f93c4758b6fd0c7b0b00d84fb92ea4941b426b4790ff94273a3'
BOOK = 'eb61e33cab23dbe712ad57091ded6c7292ba91ac3bb2764f51a3223ec0068fe5'
SHARDS = {16: '8c0cdcb2a12095ec92af107e4cf812a2d05fdc0145dca6c95ba44b4177fa3d57',
          17: 'daedfc6a899da434010856a43f1b2ab5847489c67584d7dfa41096f692abb4cb'}


def pinned(path, pin):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == pin, path
    return data


def normalize(s):
    return re.sub('[^a-z]+', ' ', s.lower()).strip().encode('ascii')


def fragments(row):
    return {row[end-48:end] for end in range(48, 130)}


def candidates(tree, skipped):
    """Recover every candidate, including those rejected before the final draw."""
    base = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data'
    rng = np.random.Generator(np.random.PCG64(1392701))
    target = 96*320 + skipped['stories']
    stories = []
    for shard, pin in SHARDS.items():
        if len(stories) == target:
            break
        for index, record in enumerate(json.loads(pinned(base/f'data{shard}.json', pin))):
            if record['source'] == 'GPT-3.5':
                s = normalize(record['story'])
                if len(s) >= 129:
                    j = int(rng.integers(0, len(s)-129, endpoint=True))
                    stories.append(((shard,index,j), s[j:j+129]))
                    if len(stories) == target:
                        break
    assert len(stories) == target
    order = np.arange(96*320)
    rng.shuffle(order)
    text = pinned(tree/'pg100.txt', BOOK).decode()
    text = normalize(text[text.index('From fairest creatures'):text.index('*** END OF THE PROJECT')])
    starts = np.arange(0, len(text)-128, 129)
    np.random.Generator(np.random.PCG64(1392702)).shuffle(starts)
    plays = [(int(i), text[i:i+129]) for i in starts[:768+skipped['plays']]]
    return stories, order, plays


def historical(live, prior, pairs):
    hashes = json.loads(pinned(prior/'data.json', F128))['sha256']
    old = archive(prior/'data.npz')
    assert {k:digest(v) for k,v in old.items()} == hashes
    for key in ('tests','pretrain','Control','Fresh'):
        yield old[key]
    expected = sorted(map(bytes, old['Fresh'][np.any(old['Fresh'] != old['Control'], axis=1)]))
    assert len(expected) == 2048
    pins = json.loads(pinned(pairs/'data.json', F133))['hashes']
    for i in range(12):
        key = f'{i:02}'
        ordinary = np.load(pairs/(key+'-Plain.npy'))
        assert digest(ordinary) == pins[key+'-Plain']
        fitted = archive(live/key/'data.npz')
        assert digest(fitted['Fresh']) == pins[key+'-Gradual']
        identical(fitted['tests'], old['tests'], 'open tests')
        assert sorted(map(bytes, fitted['Fresh'][np.any(ordinary != fitted['Fresh'],axis=1)])) == expected
        yield ordinary


def material(live, out, tree, prior, pairs):
    meta = read(out/'data.json')
    d, s = archive(out/'data.npz'), archive(out/'schedule.npz')
    assert set(d) == {'A','B'} and set(s) == {'changed','play_A','stories','plays'}
    assert meta['sha256'] == {k:digest(v) for k,v in (d | s).items()}
    stories, order, plays = candidates(tree, meta['rejected'])
    # Index candidates, then scan old material. Within-row repetition is allowed.
    terms = set()
    for _, row in stories + plays:
        terms.update(fragments(row))
    blocked = set()
    for batch in historical(live, prior, pairs):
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
                    return np.asarray(addresses,np.int32), np.frombuffer(b''.join(rows), np.uint8).reshape(n,129)
        raise AssertionError('Missing disjoint rows')

    locations, plain = accepted(stories, 96*320)
    offsets, rare = accepted(plays, 768)
    identical(locations[order].reshape(96,320,3),s['stories'],'story addresses')
    identical(offsets.reshape(96,8),s['plays'],'play addresses')
    controls = plain[order].reshape(96,320,129)
    assert s['play_A'].dtype == s['changed'].dtype == bool
    assert s['play_A'].shape == (96,) and s['changed'].shape == (96,320)
    for e in range(96):
        rng = np.random.Generator(np.random.PCG64(1392800+e))
        slots = np.arange(64,320,32) + rng.integers(0,32,8)
        lane = 'A' if rng.integers(2) else 'B'
        assert (lane=='A') == s['play_A'][e]
        np.testing.assert_array_equal(slots, np.flatnonzero(s['changed'][e]))
        for l in 'AB':
            rows = controls[e].copy()
            if lane == l:
                rows[slots] = rare[8*e:8*e+8]
            identical(rows, d[l][e], (e,l))
    print('Verified all source draws, exclusions, lane assignments and 768 substitutions.')
    return controls, s


def opening(live, i, inputs, losses):
    folder = live/f'{i:02}'/f'0{2+i%2}'/'Fresh/Twice'
    checkpoint = load(folder/'16384.pt')
    state = fingerprint(checkpoint)
    assert state == read(folder/'state.json')['fingerprints']['16384']
    data = archive(folder/'trace.npz')
    history = data['online'][-1024:].astype(float)
    assert history.shape == (1024,128,2) and np.isfinite(history).all() and history.min() >= 0
    writes = history.sum(1).argmin(1)
    np.testing.assert_array_equal(writes, data['updates'][-1024:])
    busy = int(np.bincount(writes).argmax())
    x = [math.fsum(row)/(32*LOG) for row in history[:,:32,busy]]
    for j, c in enumerate(checkpoint):
        model = Model(200,0).eval()
        model.load_state_dict(c['model'])
        sample(model, inputs, losses[:,:,j], (i,j))
    return state, busy, fmean(x)+stdev(x)


def replay(raw, busy, cutoff):
    """Simulate one character at a time on a batch of independent passages."""
    n = len(raw)
    prefix = raw[:,:32].sum(1, dtype=float)
    pick = prefix.argmin(1)
    called = prefix[:,busy]/(32*LOG) > cutoff
    final = np.where(called, 2, busy)
    shared = np.zeros(n, int)
    seconds = np.zeros((n,2))
    costs = np.zeros((n,96,5))
    index = np.arange(n)
    for t, actual in enumerate(raw[:,32:].astype(float).transpose(1,0,2)):
        active = final == 2
        shared += active
        # The predictive loss is the increment in the negative log evidence.
        evidence = np.logaddexp(-seconds[:,0],-seconds[:,1])
        seconds += actual
        mixture = evidence - np.logaddexp(-seconds[:,0],-seconds[:,1])
        costs[:,t,0] = mixture
        costs[:,t,1] = actual[index,pick]
        costs[:,t,2] = np.where(active, mixture, np.where(final==0,actual[:,0],actual[:,1]))
        costs[:,t,3] = actual[:,busy]
        costs[:,t,4] = actual[:,1-busy]
        lead = seconds[index,1-pick]-seconds[index,pick]
        if t < 95:
            release = active & (lead >= 8*LOG)
            final[release] = pick[release]
    decisions = np.empty((n,3,3), np.int64)
    decisions[:,0] = (2,96,2)
    decisions[:,1] = np.stack((np.full(n,2), np.zeros(n,int), pick),axis=1)
    decisions[:,2] = np.stack((1+called,shared,final),axis=1)
    return costs, decisions


def trajectory(z, e, initial, busy, cutoff, first):
    raw, writes = z['raw'], z['updates']
    assert raw.dtype == np.float32 and raw.shape == (320,128,2)
    assert np.isfinite(raw).all() and raw.min() >= 0 and int(z['train_ns']) > 0
    assert int(z['busy']) == busy and abs(float(z['cutoff'])-cutoff) < 1e-12
    assert json.loads(str(z['initial'])) == initial
    assert writes.dtype == np.uint8 and writes.shape == (320,)
    np.testing.assert_array_equal(writes, raw.sum(1,dtype=float).argmin(1))
    end = json.loads(str(z['final']))
    for j in range(2):
        count = int((writes==j).sum())
        assert end['steps'][j] == initial['steps'][j]+count
        for k in ('models','optimizers'):
            assert re.fullmatch('[0-9a-f]{64}', end[k][j])
            assert (end[k][j] != initial[k][j]) == bool(count)
    rng = np.random.Generator(np.random.PCG64(1392900+e))
    timed = np.append(np.arange(64,320,32)+rng.integers(0,32,8),first)
    np.testing.assert_array_equal(z['timed'],timed)
    assert z['elapsed'].shape == (9,3,3) and z['elapsed'].dtype == np.int64 and z['elapsed'].min() > 0
    losses, choices = replay(raw, busy, cutoff)
    np.testing.assert_array_equal(z['decisions'],choices[timed])
    expected = losses[timed,:,:3].transpose(0,2,1)
    np.testing.assert_allclose(z['emitted'],expected,rtol=0,atol=3e-4)
    return losses.mean(1)/LOG, choices, float(np.max(np.abs(z['emitted']-expected)))


def close(actual, expected):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-10)


def check_group(record, episodes):
    """Index by actual differences, before pooling by return rank, condition or seed."""
    assert record['n'] == len(episodes)
    means = {}
    for k in STRATA:
        rows = np.concatenate([data[k] for data in episodes])
        means[k] = rows.mean(0)
        close(record[k], means[k])
        close(record['worst'][k],np.max(rows-rows[:,:1],axis=0))
        assert record['calls'][k] == sum(data['calls'][k] for data in episodes)
    close(record['curve'], np.mean([data['curve'] for data in episodes],axis=0))
    np.testing.assert_array_equal(record['wins'], np.sum([data['wins'] for data in episodes],axis=0))
    for k in STREAMS:
        bill = np.sum([data['bill'][k] for data in episodes],axis=0)
        assert bill[0] == 256*256*len(episodes)
        close(record['saved'][k],1-bill/bill[0])
    return means


def episode(sparse, plain, changed):
    returns = np.flatnonzero(changed)
    engaged = np.arange(64,320)
    groups = dict(First=(sparse,returns[:1]), Later=(sparse,returns[1:]),
                  Story=(sparse,engaged[~changed[64:]]), Plain=(plain,engaged))
    result = dict(curve=sparse['scores'][returns], wins=sparse['quiet'][returns], calls={}, bill={})
    for k,(data,ix) in groups.items():
        result[k] = data['scores'][ix]
        result['calls'][k] = int(np.sum(data['choices'][ix,2,0]==2))
    for k, data in [('Plain',plain),('Sparse',sparse)]:
        # One or two 32-character prefixes. Every suffix starts with at least one reader.
        prefix_count, shared, _ = data['choices'][64:].transpose(2,0,1)
        result['bill'][k] = (32*prefix_count+96+shared).sum(0)
        result[k+'_ns'] = data['elapsed'][:8]
        result['First_ns' if k=='Sparse' else 'Matched_ns'] = data['elapsed'][8]
    return result


def timings(data, episodes):
    for name in (*STREAMS,'First','Matched'):
        times = np.stack([item[name+'_ns'] for item in episodes]).reshape(-1,3,3)
        assert times.shape[0] == (768 if name in STREAMS else 96)
        rows = data[name]
        means = times.mean((0,1))/1e6
        close(rows['ms'],means)
        close(rows['saved'],1-means/means[0])
        close(rows['rounds'],times.mean(axis=0)/1e6)
        print(name, 'mean ms', means.round(4), 'saving', np.round(1-means/means[0],5))


def gates(groups, timing):
    result = {}
    for j,rule in enumerate(('Prefix','Invite'),1):
        tests = dict(
            quality=all(groups[k][s][j]-groups[k][s][0] <= .03 for k in SEEDS for s in STRATA),
            work=all(groups[k]['saved'][s][j] >= .35 for k in SEEDS for s in STREAMS),
            time=all(timing[k]['saved'][j] >= .10 for k in STREAMS),
            challenge=all(groups[k]['First'][3]-groups[k]['First'][0] > .03 for k in SEEDS))
        tests['pass'] = all(tests.values())
        result[rule] = tests
    return result


def audit(live, out, tree=ROOT/'exp_00101', prior=ROOT/'exp_00128/001_first',
          pairs=ROOT/'exp_00133/001_quiet'):
    controls, schedule = material(live,out,tree,prior,pairs)
    scores = archive(out/'scores.npz')
    summary = read(out/'summary.json')
    assert scores['bpc'].dtype == np.float64 and scores['bpc'].shape == (96,2,320,5)
    for key in ('calls','winner','shared'):
        assert scores[key].shape == (96,2,320) and scores[key].dtype.kind in 'iu'
    groups = {'2702':[], '2703':[], 'all':[]}
    worst = 0.
    train_ns = 0
    for t in range(12):
        test = f'trial{t:02}'
        groups[test] = []
        batch = range(8*t,8*t+8)
        initial_rows = []
        for e in batch:
            with np.load(out/f'{e:02}A.npz') as z:
                initial_rows.append(z['raw'][0])
        first_losses = np.stack(initial_rows)
        state,busy,cutoff = opening(live,t,controls[8*t:8*t+8,0],first_losses)
        for e in batch:
            changed = schedule['changed'][e]
            first = int(np.flatnonzero(changed)[0])
            lanes = []
            for j,name in enumerate('AB'):
                z = archive(out/f'{e:02}{name}.npz')
                if e%8 == 0:
                    endpoint = load(out/f'{e:02}{name}.pt')
                    assert fingerprint(endpoint) == json.loads(str(z['final']))
                bpc,decisions,error = trajectory(z,e,state,busy,cutoff,first)
                worst = max(worst,error)
                train_ns += int(z['train_ns'])
                close(scores['bpc'][e,j],bpc)
                for k,expected in [('winner',decisions[:,1,2]), ('calls',decisions[:,2,0]),
                                   ('shared',decisions[:,2,1])]:
                    np.testing.assert_array_equal(scores[k][e,j],expected)
                lanes.append(dict(raw=z['raw'], quiet=z['updates']!=busy, elapsed=z['elapsed'],
                                  scores=bpc, choices=decisions))
            for key in ('raw','quiet','scores','choices'):
                identical(lanes[0][key][:first],lanes[1][key][:first],(e,key))
            sparse = int(not schedule['play_A'][e])
            item = episode(lanes[sparse],lanes[1-sparse],changed)
            for key in ('all', SEEDS[t%2], test):
                groups[key].append(item)
        print(test, 'opening, eight matched continuations, updates and cached forecasts verified')
    for k,episodes in groups.items():
        means = check_group(summary['groups'][k],episodes)
        if k in SEEDS:
            print(k,'First, excess vs Always', (means['First']-means['First'][0]).round(6))
    close(summary['train_ms'],train_ns/61_440/1e6)
    timings(summary['timing'],groups['all'])
    verdict = gates(summary['groups'], summary['timing'])
    assert summary['decision'] == verdict
    print('Verified all 61,440 update recipients, 24 endpoint states, 5,184 sampled forecasts of 96 targets, max difference',worst,'nats')
    print(verdict)


def compare(a,b):
    """The two verified runs must agree apart from measured time and machine metadata."""
    for item in ('data.npz','schedule.npz','scores.npz'):
        assert not (a/item).samefile(b/item)
        x,y = archive(a/item),archive(b/item)
        assert set(x) == set(y)
        for field in x:
            identical(x[field],y[field],(item,field))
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
    assert u['groups'] == v['groups']
    eligible = {}
    ordering = {}
    for root,report in ((a,u),(b,v)):
        decision = gates(report['groups'],report['timing'])
        assert report['decision'] == decision
        print(root,decision)
        for k,row in decision.items():
            eligible[k] = eligible.get(k, True) and row['pass']
        for k in STREAMS:
            p,i = report['timing'][k]['ms'][1:]
            ordering.setdefault(k,[]).append('Prefix' if p < i else 'Invite' if p > i else 'tie')
    print('Matched both data streams, all raw losses, writes, final digests, sampled forecasts and scores.')
    print('Pass on both runs',eligible,'Faster per condition',ordering)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    if sys.argv[1] == '--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        audit(*map(Path,sys.argv[1:]))
