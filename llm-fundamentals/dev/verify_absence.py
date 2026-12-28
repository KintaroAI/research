"""Independent F109 audit. Read-only, including on a partial segment archive.

CPU checks every passage, choice, clock, state digest and reported metric, plus
sampled forecasts. Add --device cuda --order SG on the original visible GPU to
recompute every frozen probe for one order. --compare takes two output roots.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

import matched_text as mt
import tiny_experts as te
from verify_flexible import rebuild
from verify_learning import FIXED, MANIFEST, manifest

POLICIES = ('Free', 'Table')
DEVICES = {'SG':'NVIDIA GeForce RTX 3090', 'GS':'NVIDIA GeForce RTX 4090'}
PROBES = (0, 64, 256, 1024, 4096, 16384, 65536)
ENDS = (*PROBES[:4], *range(4096, 65537, 4096))
GROUPS = ('S','Sio','G','Gio','end-S','end-G','H')
CUTS = (0,512,1024,1536,2048,2304,2560,3072)
# Pins the seven F107 input hashes, two source hashes, data hashes and seed.
METADATA = '15e882329f6177aaa085458c51a1047284280d72ef2c3c25f4cd1fe704b0fcdd'
LOG2 = math.log(2)


def read(path):
    return json.loads(path.read_bytes())


def equal(observed, expected, key='report'):
    if isinstance(expected, dict):
        assert observed.keys() == expected.keys(), (key, observed.keys() ^ expected.keys())
        for k, value in expected.items():
            equal(observed[k], value, key+'/'+k)
    elif isinstance(expected, list):
        np.testing.assert_allclose(observed, expected, atol=1e-10, rtol=0, equal_nan=False, err_msg=key)
    elif isinstance(expected, (float, np.floating)):
        assert abs(observed-expected) < 1e-10, (key, observed, expected)
    else:
        assert observed == expected, (key, observed, expected)


def history(tree, fixed, base):
    """Reconstruct the earlier text, including original forms of exchanged windows."""
    manifest(tree, MANIFEST, ['data.npz'])
    manifest(fixed, FIXED, ['data.npz'])
    swap = bytes.maketrans(b'io', b'oi')
    with np.load(tree/'data.npz') as a, np.load(fixed/'data.npz') as b, np.load(base/'data.npz') as c:
        first, probes, labels = a['train'], a['test'], a['labels']
        current, retained = c['train'], c['test']
        blobs = [first.tobytes(), probes.tobytes(), b['test'].tobytes(), retained.tobytes(),
                 current.tobytes(), current[c['labels'] % 2 == 1].tobytes().translate(swap)]
        for i in (0,1):
            blobs.append(first[labels == 2*i].tobytes()
                         + first[labels == 2*i+1].tobytes().translate(swap)
                         + probes[i*512:i*512+256].tobytes())
    train, reserve, _ = mt.corpora()
    for source in 'SG':
        blobs.extend((train[source], reserve[source]))
    raw = mt.read('S')
    old = mt.normalize(raw[:9*len(raw)//10].decode())
    blobs += [old[mt.TRAIN:mt.TRAIN+1024*129], mt.stories('data03',5000)['G'][:1024*129]]
    seen = set()
    for blob in blobs:
        seen.update(blob[i:i+48] for i in range(len(blob)-47))
    return first, retained, seen


def inputs(tree, fixed, base, out):
    assert sha256((out/'data.json').read_bytes()).hexdigest() == METADATA
    meta = read(out/'data.json')
    for path, digest in meta['base'].items():
        assert sha256((base/path).read_bytes()).hexdigest() == digest, path
    first, prior, seen = history(tree, fixed, base)
    with np.load(out/'data.npz') as z:
        train, test, offsets = z['train'], z['test'], z['offsets']
        assert {k:sha256(z[k].tobytes()).hexdigest() for k in z.files} == meta['hashes']
    assert train.dtype == test.dtype == np.uint8 and offsets.dtype == np.int32
    assert train.shape == (65536,129) and test.shape == (3072,129) and offsets.shape == (66048,3)
    np.testing.assert_array_equal(prior, test[:2560])
    # Regenerate draws and the shuffle, checking every accepted and rejected window.
    rng = np.random.default_rng(2941)
    chosen, rejected = [], 0
    for shard in (4,5):
        raw = mt.FILES['data03'][0].with_name(f'data{shard:02}.json').read_bytes()
        assert sha256(raw).hexdigest() == meta['sources'][str(shard)]
        for pos, entry in enumerate(json.loads(raw)):
            if entry['source'] != 'GPT-3.5':
                continue
            text = re.sub('[^a-z]+', ' ', entry['story'].lower()).strip().encode()
            if len(text) < 129:
                continue
            start = int(rng.integers(len(text)-128))
            row = text[start:start+129]
            if any(row[i:i+48] in seen for i in range(82)):
                rejected += 1
            else:
                chosen.append(((shard,pos,start),row))
                seen.update(row[i:i+48] for i in range(82))
            if len(chosen) == 66048:
                break
    assert rejected == meta['rejected'] and len(chosen) == 66048
    shuffled = [chosen[i] for i in rng.permutation(len(chosen))]
    np.testing.assert_array_equal(offsets, [k for k,_ in shuffled])
    assert train.tobytes()+test[2560:].tobytes() == b''.join(v for _,v in shuffled)
    print('Verified all 66,048 H excerpts,', rejected, 'exclusions, positions and six old probes')
    return first, train, test, meta['hashes']


def selection(tree, fixed, folder, first, stream, test):
    """Use F102's independent byte-keyed count tables and percentile interpolation."""
    order = folder.name
    manifest(tree, MANIFEST, [order+'/frozen.npz'])
    manifest(fixed, FIXED, [order+'.npz'])
    with np.load(fixed/(order+'.npz')) as old, np.load(folder/'table.npz') as log:
        lookups = {k:old[k] for k in ('bi','tri','cutoffs')}
        lookups['table'] = np.vstack([log['train'], log['test']])
        scores, cuts = rebuild(tree/order, first, np.vstack([stream,test]), lookups)
    threshold = cuts[0,0]
    # 0 or 1 means the preferred pair, -1 means both pairs compete.
    mode = (scores[:,1] < scores[:,0]).astype(int)
    mode[np.abs(scores[:,0]-scores[:,1]) <= threshold] = -1
    return threshold, mode[:65536], mode[65536:]


def identify(state):
    stamp = dict(steps=[], models=[], optimizers=[])
    assert len(state) == 4
    for child in state:
        opt, weights, step = child['opt'], child['model'], child['step']
        assert len(weights) == len(opt['state'])
        assert sum(v.numel() for v in weights.values()) == 562176
        assert len(opt['param_groups']) == 1
        group = opt['param_groups'][0]
        assert group['lr'] == .0001 and group['betas'] == (.9,.99) and not group['weight_decay']
        h = sha256()
        for name, tensor in weights.items():
            assert np.isfinite(tensor.numpy()).all()
            h.update(name.encode())
            h.update(tensor.numpy().tobytes())
        stamp['models'].append(h.hexdigest())
        h = sha256(repr(opt['param_groups']).encode())
        for item in opt['state'].values():
            assert set(item) == {'step','exp_avg','exp_avg_sq'} and item['step'].item() == step
            for tensor in item.values():
                assert np.isfinite(tensor.numpy()).all()
                h.update(tensor.numpy().tobytes())
        stamp['optimizers'].append(h.hexdigest())
        stamp['steps'].append(step)
    return stamp


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def check_stamp(current, before, count):
    np.testing.assert_array_equal(current['steps'], np.add(before['steps'],count))
    for name in ('models','optimizers'):
        for i,n in enumerate(count):
            assert (before[name][i] == current[name][i]) == (n == 0), (name,i,n)


def bits(raw):
    return np.mean(raw, axis=-1, dtype=np.float64) / LOG2


@torch.inference_mode()
def cpu_sample(net, rows, actual):
    logits = net(torch.tensor(rows[:,:-1],dtype=torch.long))[0].double()
    expected = (torch.logsumexp(logits,-1) - logits.gather(
        2,torch.tensor(rows[:,1:,None],dtype=torch.long)).squeeze(-1)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=5e-5)
    for start, stop in ((0,32),(32,128)):
        err = bits(expected[:,start:stop]-actual[:,start:stop])
        assert np.max(np.abs(err)) < 5e-6, np.max(np.abs(err))


@torch.inference_mode()
def forecasts(state, test, raw, device):
    ids = np.array(CUTS[:-1])+17
    net = te.Model(200,0).eval()
    if device.type == 'cuda':
        full = te.Model(200,0).eval().to(device)
        rows = torch.tensor(test, device=device, dtype=torch.long)
    for j, child in enumerate(state):
        net.load_state_dict(child['model'])
        cpu_sample(net, test[ids], raw[ids,:,j])
        if device.type == 'cuda':
            full.load_state_dict(child['model'])
            costs = []
            for batch in rows.split(32):
                logits = full(batch[:,:-1])[0].flatten(0,1)
                costs.append(torch.nn.functional.cross_entropy(
                    logits, batch[:,1:].reshape(-1), reduction='none').view(-1,128))
            np.testing.assert_array_equal(torch.cat(costs).cpu().numpy(),raw[:,:,j])


def decide(score, mode):
    idx = np.arange(len(score))
    first = (score[:,1] < score[:,0]).astype(int)
    second = 2+(score[:,3] < score[:,2]).astype(int)
    free = np.where(score[idx,first] <= score[idx,second], first, second)
    restricted = np.where(mode < 0, free, np.where(mode == 0, first, second))
    return {'Free':free, 'Table':restricted}


def online(path, arm, prior, rows, mode, recorded, logs):
    """Reconstruct eligibility independently. Check the first winner before its update."""
    with np.load(path/(arm+'.npz')) as z:
        prefix, loss, seconds = z['prefix'], z['loss'], z['seconds']
        who = z['winner']
    n = len(rows)
    assert who.shape == (n,) and who.dtype.kind in 'iu'
    assert prefix.shape == (n,4,32) and loss.shape == (n,128)
    assert prefix.dtype == loss.dtype == np.float32 and np.isfinite(loss).all() and loss.min() >= 0
    assert seconds.shape == (n//64,) and np.isfinite(seconds).all() and seconds.min() > 0
    active = np.ones((n,4),bool)
    if arm == 'Table':
        active[mode == 0, 2:] = False
        active[mode == 1, :2] = False
    assert np.isfinite(prefix[active]).all() and prefix[active].min() >= 0
    assert np.isposinf(prefix[~active]).all()
    chosen = decide(bits(prefix), mode)[arm]
    np.testing.assert_array_equal(who,chosen)
    diff = bits(prefix[np.arange(n),chosen])-bits(loss[:,:32])
    assert abs(diff).max() < .000005, abs(diff).max()
    net = te.Model(200,0).eval()
    net.load_state_dict(prior[chosen[0]]['model'])
    cpu_sample(net, rows[:1], loss[:1])
    counts = np.bincount(chosen,minlength=4)
    bpc = bits(loss[:,32:])
    equal(recorded['stream'],float(bpc.mean()),'Segment BPC')
    equal(recorded['seconds'], math.fsum(seconds),'Segment seconds')
    np.testing.assert_array_equal(counts,recorded['counts'])
    logs['bpc'].extend(bpc)
    logs['updates'] += counts
    logs['prefixes'] += int(active.sum())
    logs['seconds'].extend(seconds)
    return chosen, counts


def cumulative(log, n):
    assert len(log['bpc']) == n == sum(log['updates'])
    total = log['prefixes']
    return dict(bpc=math.fsum(log['bpc'])/n, seconds=math.fsum(log['seconds']),
                updates=log['updates'].tolist(), candidates=total/n,
                prefixes=total, forward_targets=32*total+128*n)


def probe(raw, mode, anchors):
    # Scores [passage, child, target]. Use original child IDs on the later suffixes.
    scores = raw.transpose(0,2,1)
    which = decide(bits(scores[:,:,:32]),mode)
    continuation = bits(scores[:,:,32:])
    result = {}
    for rule, now in which.items():
        result[rule] = {}
        original, baseline = anchors.setdefault(rule,(now,continuation))
        for key,lo,hi in zip(GROUPS,CUTS,CUTS[1:]):
            rows = np.arange(lo,hi)
            base = baseline[rows,original[rows]].mean()
            fixed = continuation[rows,original[rows]].mean()
            cost = continuation[rows,now[rows]].mean()
            result[rule][key] = dict(
                bpc=cost, delta=cost-base, fixed_delta=fixed-base, winner_effect=cost-fixed,
                changed=int(np.sum(now[rows] != original[rows])),
                selected=[int(np.sum(now[rows] == j)) for j in range(4)],
                child_bpc=[continuation[rows,j].mean() for j in range(4)])
    return result


def verdict(tests, stream):
    result = {}
    relative = {}
    free = tests['Free']['Free']
    for rule in POLICIES:
        own = tests[rule][rule]
        worst = float(max(own[k]['delta'] for k in GROUPS if k != 'H'))
        better = bool(-own['H']['delta'] >= .03)
        retained = bool(worst <= .03)
        result[rule] = dict(worst=worst, acquire=better, retain=retained, overall=better and retained)
        relative[rule] = all(tests['Table'][rule][k]['bpc'] <= free[k]['bpc']+.03 for k in GROUPS)
    budget = stream['Table']['prefixes'] <= 3.2*sum(stream['Table']['updates'])
    competitive = stream['Table']['bpc'] <= stream['Free']['bpc']+.03
    close = budget and competitive and all(relative.values())
    return dict(**result, budget=budget, online=competitive, relative=relative,
                relative_pass=close, cheaper_alternative=close and result['Table']['overall'])


def initial_check(raw, previous, mode, record):
    a, b = raw[:2560].transpose(0,2,1), previous.transpose(0,2,1)
    largest = np.abs(bits(a)-bits(b)).max()*LOG2
    assert largest <= .000005
    equal(record['max_initial_difference'],largest, 'F107 end vs F109 start')
    old, new = (decide(bits(x[:,:,:32]),mode[:2560]) for x in (b,a))
    for rule in POLICIES:
        np.testing.assert_array_equal(old[rule], new[rule])


def provenance(info, order, hashes, limit):
    assert info['data'] == hashes and info['order'] == order
    assert info['seed'] == 2701 and info['gpu'] == DEVICES[order]
    equal(info['cutoff'], limit, 'F102 selector cutoff')
    assert {'absence_train.py','absence_text.py','learning_routes.py','tiny_experts.py'} <= info['code'].keys()
    for name, expected in info['code'].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == expected, name


def audit(tree, fixed, base, folder, inputs, until, device):
    first, train, test, hashes = inputs
    order = folder.name
    limit, selected, mode = selection(tree, fixed, folder, first, train, test)
    cost = {k:2+2*np.mean(mode[i:j] < 0) for k,i,j in zip(GROUPS,CUTS,CUTS[1:])}
    initial = read(base/order/'summary.json')['arms']['Table']['checkpoints']['4096']
    model = load(base/order/'Table.pt')
    assert identify(model) == initial
    with np.load(base/order/'Table.npz') as z:
        prior = z['test'][-1]
    previous = dict.fromkeys(POLICIES,model)
    stamps = dict.fromkeys(POLICIES,initial)
    logs = {a:dict(bpc=[],seconds=[],updates=np.zeros(4,int),prefixes=0) for a in POLICIES}
    start = changed = 0
    points, anchors = {}, {}
    origin = read(folder/'00000'/'state.json')['provenance']
    provenance(origin,order,hashes,limit)
    if device.type == 'cuda':
        assert torch.cuda.get_device_name(device) == origin['gpu'], 'Use the original GPU for this order'
    for end in ENDS:
        if end > until:
            break
        path = folder/f'{end:05}'
        info = read(path/'state.json')
        assert info['end'] == end and set(info['arms']) == set(POLICIES)
        assert {**info['provenance'],'source':origin['source']} == origin
        choices, tests, stream = {}, {}, {}
        for arm in POLICIES:
            record = info['arms'][arm]
            state = load(path/(arm+'.pt'))
            for child, start_child in zip(state,model,strict=True):
                assert child['opt']['param_groups'] == start_child['opt']['param_groups']
            stamp = identify(state)
            assert stamp == record['fingerprints'], (path, arm, 'checkpoint')
            if end:
                winners, counts = online(path, arm, previous[arm], train[start:end],
                                          selected[start:end], record, logs[arm])
                choices[arm] = winners
                check_stamp(stamp, stamps[arm], counts)
                if end in PROBES:
                    stream[arm] = cumulative(logs[arm],end)
            else:
                assert stamp == initial
            previous[arm], stamps[arm] = state, stamp
            if end in PROBES:
                raw = np.load(path/(arm+'-test.npy'))
                assert raw.shape == (3072,128,4) and raw.dtype == np.float32
                assert np.isfinite(raw).all() and raw.min() >= 0
                if not end:
                    initial_check(raw,prior,mode,record)
                    if arm == 'Free':
                        first_raw = raw
                    else:
                        np.testing.assert_array_equal(raw,first_raw)
                forecasts(state,test,raw,device)
                tests[arm] = probe(raw,mode,anchors)
        if end:
            changed += int(sum(choices['Table'] != choices['Free']))
        if end in PROBES:
            record = points[str(end)] = dict(test=tests, stream=stream, different=changed)
            if end:
                record['checks'] = verdict(tests,stream)
            print(order, end, 'different updates', changed, 'checks', record.get('checks',{}))
        start = end
    assert start == until
    print(order, 'verified segment ends', ENDS.index(until)+1, 'online decisions', 2*until,
          'CPU probe targets', len(points)*2*7*128*4, 'CPU first-row targets', ENDS.index(until)*2*128,
          'GPU probe targets', len(points)*2*3072*128*4 if device.type == 'cuda' else 0)
    return dict(cutoff=limit, test_cost=cost, points=points)


def strip_times(obj):
    if isinstance(obj, dict):
        return {k:strip_times(v) for k,v in obj.items() if k not in ('seconds','source')}
    return obj


def compare(roots, orders, until):
    """All non-timing results must match. A new git HEAD may have identical runner sources."""
    original, repeat = roots
    assert original.resolve() != repeat.resolve()
    assert (original/'data.json').read_bytes() == (repeat/'data.json').read_bytes()

    def arrays(a,b,key):
        with np.load(a/key) as left, np.load(b/key) as right:
            assert set(left.files) == set(right.files)
            for field in left.files:
                if field != 'seconds':
                    np.testing.assert_array_equal(left[field],right[field],strict=True,err_msg=str(a/key))

    arrays(original,repeat,'data.npz')
    for order in orders:
        arrays(original/order,repeat/order,'table.npz')
        for end in ENDS:
            if end > until:
                break
            paths = [root/order/f'{end:05}' for root in roots]
            info = [read(path/'state.json') for path in paths]
            assert strip_times(info[0]) == strip_times(info[1]), (order,end,'state')
            for arm in POLICIES:
                for path, record in zip(paths,info):
                    assert identify(load(path/(arm+'.pt'))) == record['arms'][arm]['fingerprints']
                if end:
                    arrays(*paths,arm+'.npz')
                if end in PROBES:
                    a,b = [np.load(path/(arm+'-test.npy')) for path in paths]
                    np.testing.assert_array_equal(a,b,strict=True)
        if until == PROBES[-1]:
            a,b = [read(root/'summary.json')[order] for root in roots]
            assert strip_times(a) == strip_times(b), (order,'scores')
        print(order, 'matched all inputs, tables, state digests, choices and losses through',until)
    if until == PROBES[-1]:
        print('All scores, costs and decisions match. Wall times and git revision excluded.')


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--compare',action='store_true',help='Compare OUT and REPEAT')
    parser.add_argument('--device',default='cpu',help='cpu for samples only or cuda for full probes')
    parser.add_argument('--order',choices=DEVICES,help='Limit to one order')
    parser.add_argument('--until',type=int,choices=ENDS,default=65536,help='Audit a completed segment')
    args = parser.parse_args()
    orders = [args.order] if args.order else list(DEVICES)
    torch.set_num_threads(2)
    if args.compare:
        if len(args.paths) != 2:
            parser.error('Use --compare OUT REPEAT')
        compare(args.paths,orders,args.until)
        return
    if len(args.paths) != 4:
        parser.error('Supply TREE FIXED BASE OUT')
    tree, fixed, base, out = args.paths
    device = torch.device(args.device)
    if device.type == 'cuda':
        te.configure()
        if not args.order and (device.index is not None or torch.cuda.device_count() != 2):
            parser.error('Select --order and its original GPU, or expose both GPUs with --device cuda')
    elif device.type != 'cpu':
        parser.error('Use cpu or cuda')
    data = inputs(tree,fixed,base,out)
    summary = read(out/'summary.json') if args.until == 65536 else None
    passes = []
    for i,order in enumerate(orders):
        use = torch.device('cuda',i) if device.type == 'cuda' and not args.order else device
        report = audit(tree,fixed,base,out/order,data,args.until,use)
        if summary is not None:
            equal(summary[order],report,order)
            passes.append(report['points']['65536']['checks']['cheaper_alternative'])
            print(order,'all reported fields independently matched')
    if len(passes) == 2:
        print('Table qualifies in both orders',all(passes))
    elif summary is None:
        print('Partial audit only. No final decision or summary comparison.')


if __name__ == '__main__':
    main()
