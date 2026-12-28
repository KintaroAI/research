"""Independent, read-only F111 audit. No fitting or scoring code is imported.

BASE OUT checks every F109 Table and F111 stream, state and score. CPU checks
the first update input of each segment and samples all probe groups. Add
--device cuda to recompute all probes on SG (cuda:0) and GS (cuda:1).
--challenger F110 also matches the archived F110 choices and metrics.
OUT REPEAT --compare compares complete runs without needing the base archive.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

import tiny_experts as te
import verify_absence as va

ORDERS = ('SG', 'GS')
ARMS = ('Most', 'Least')
METHODS = ('Original', 'Current', 'Retrospective', 'Alone', 'Replace', 'Add')
PROBES = va.PROBES[1:]
GROUPS = {g:slice(a,b) for g,a,b in zip(va.GROUPS, va.CUTS[:-1], va.CUTS[1:], strict=True)}
# F109 selector scores and cutoff, both anchor states and frozen probes,
# and all prefix, winner and pre-update loss arrays for the shared 64 rows.
ANCHOR = {'SG':'3d09aec85ed10086d1b9c473e6817040c7d281758f9b2ff8595563c36ebffa58',
          'GS':'01d37e0447adae96e25a5276854ad18aed9da19ca81305bcb65338e67ef34dd2'}


def data(base):
    assert sha256((base/'data.json').read_bytes()).hexdigest() == va.METADATA
    hashes = va.read(base/'data.json')['hashes']
    with np.load(base/'data.npz') as z:
        assert {k:sha256(z[k].tobytes()).hexdigest() for k in z.files} == hashes
        train, test = z['train'], z['test']
        assert z['offsets'].shape == (66048,3) and z['offsets'].dtype == np.int32
    assert train.shape == (65536,129) and test.shape == (3072,129)
    assert train.dtype == test.dtype == np.uint8
    return train, test, hashes


def loss(path, shape):
    raw = np.load(path)
    assert raw.shape == shape and raw.dtype == np.float32, path
    assert np.isfinite(raw).all() and raw.min() >= 0, path
    return raw


def modes(values, cutoff):
    assert values.dtype == np.float64 and values.shape[1] == 2
    assert np.isfinite(values).all() and cutoff > 0
    diff = values[:,0] - values[:,1]
    return np.where(diff > cutoff, 1, np.where(diff < -cutoff, 0, -1))


def select(counts):
    assert len(counts) == 4 and sum(counts) == 64 and min(counts) >= 0
    return dict(Most=max(range(4), key=counts.__getitem__),
                Least=min(range(4), key=counts.__getitem__))


def controls(folder, report, train, test, hashes, device):
    """Audit F109 Table, including online decisions, then freeze its references."""
    order = folder.name
    origin = va.read(folder/'00000/state.json')['provenance']
    cutoff = origin['cutoff']
    va.provenance(origin, order, hashes, report['cutoff'])
    if device.type == 'cuda':
        assert torch.cuda.get_device_name(device) == va.DEVICES[order]
    anchor = sha256()
    with np.load(folder/'table.npz') as z:
        for name, rows in (('train',train), ('test',test)):
            assert z[name].shape == (len(rows),2)
            anchor.update(z[name].tobytes())
        active, table = (modes(z[name],cutoff) for name in ('train','test'))
    va.equal(report['test_cost'], {k:2+2*np.mean(table[s]<0) for k,s in GROUPS.items()})
    logs = dict(bpc=[], seconds=[], updates=np.zeros(4,int), prefixes=0)
    frozen, anchors, online = {}, {}, {}
    start = 0
    for n in va.ENDS:
        path = folder/f'{n:05}'
        info = va.read(path/'state.json')
        assert info['end'] == n and va.strip_times(info['provenance']) == va.strip_times(origin)
        record = info['arms']['Table']
        state = va.load(path/'Table.pt')
        stamp = va.identify(state)
        assert stamp == record['fingerprints'], path
        if n:
            _, counts = va.online(path,'Table',prior,train[start:n],active[start:n],record,logs)
            va.check_stamp(stamp, before, counts)
            for left, right in zip(prior,state,strict=True):
                assert left['opt']['param_groups'] == right['opt']['param_groups']
        if n in va.PROBES:
            ref = report['points'][str(n)]
            raw = frozen[n] = loss(path/'Table-test.npy',(3072,128,4))
            va.forecasts(state,test,raw,device)
            va.equal(ref['test']['Table'],va.probe(raw,table,anchors),str(path))
            if n:
                online[n] = va.cumulative(logs,n)
                va.equal(ref['stream']['Table'],online[n],str(path))
            if n in (0,64):
                anchor.update(json.dumps([cutoff,stamp],sort_keys=True).encode())
                anchor.update(raw.tobytes())
        if n == 64:
            with np.load(path/'Table.npz') as z:
                for key in ('prefix','winner','loss'):
                    anchor.update(z[key].tobytes())
            assert anchor.hexdigest() == ANCHOR[order], (order,'F109 anchor')
            chosen = select(counts)
            branch = stamp
        start, prior, before = n, state, stamp
    print(order,'verified F109 Table and first 64 shared examples',chosen)
    return table, frozen, online, chosen, branch, origin


def identify(state):
    """Digest a single saved child. Validate the parameter and moment order too."""
    assert len(state) == 1
    child = state[0]
    assert set(child) == {'model','opt','step'}
    weights, opt, step = child['model'], child['opt'], child['step']
    assert type(step) is int and step > 0 and sum(x.numel() for x in weights.values()) == 562176
    assert len(opt['param_groups']) == 1
    assert list(opt['state']) == opt['param_groups'][0]['params'] == list(range(len(weights)))
    model, optimizer = sha256(), sha256(repr(opt['param_groups']).encode())
    for (name,weight), item in zip(weights.items(),opt['state'].values(),strict=True):
        assert weight.dtype == torch.float32 and np.isfinite(weight.numpy()).all()
        model.update(name.encode())
        model.update(weight.numpy().tobytes())
        assert item.keys() == {'step','exp_avg','exp_avg_sq'} and item['step'].item() == step
        assert item['exp_avg'].shape == item['exp_avg_sq'].shape == weight.shape
        for tensor in item.values():
            assert tensor.dtype == torch.float32 and np.isfinite(tensor.numpy()).all()
            optimizer.update(tensor.numpy().tobytes())
    return dict(steps=[step],models=[model.hexdigest()],optimizers=[optimizer.hexdigest()])


def provenance(info, source, chosen):
    assert re.fullmatch('[0-9a-f]{40}',info['source'])
    expected = {k:v for k,v in source.items() if k not in ('cutoff','code','source')}
    assert {k:v for k,v in info.items() if k not in ('code','source')} == dict(expected,chosen=chosen)
    shared = source['code'].keys()-{'absence_train.py','absence_text.py'}
    assert shared.union({'one_learner.py'}) <= info['code'].keys()
    for name, digest in info['code'].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest, name
    return info['code']


def replay(old, current, single, table, child):
    """First rank the originals. Challenge their winner or the best remaining original."""
    n = len(table)
    pre, now, solo = (x[:,:32].sum(1,dtype=np.float64) for x in (old,current,single))
    ids = np.empty((6,n),np.uint8)
    costs = np.empty((6,n),int)
    options = {-1:(0,1,2,3), 0:(0,1), 1:(2,3)}
    for i, mode in enumerate(table):
        eligible = options[mode]
        others = [j for j in eligible if j != child]
        first = min(eligible,key=pre[i].__getitem__)
        moving = min(eligible,key=now[i].__getitem__)
        other = min(others,key=pre[i].__getitem__)
        retro = 5 if now[i,child] < pre[i,first] else first
        replace = 4 if solo[i] < pre[i,other] else other
        add = 4 if solo[i] < pre[i,first] else first
        ids[:,i] = first, moving+6, retro, 4, replace, add
        k = len(eligible)
        costs[:,i] = k, k, k+1, 1, len(others)+1, k+1
    # The first 32 targets never enter the measured loss.
    suffix = {j:old[:,32:,j] for j in range(4)}
    suffix.update({j+6:current[:,32:,j] for j in range(4)})
    suffix.update({4:single[:,32:], 5:current[:,32:,child]})
    bpc = np.empty_like(ids,dtype=float)
    for code, raw in suffix.items():
        methods, rows = np.where(ids == code)
        bpc[methods,rows] = va.bits(raw[rows])
    return dict(zip(METHODS,zip(ids,bpc,costs),strict=True))


def summarize(result, child):
    original, base, _ = result['Original']
    moving = result['Current'][1]
    output = {}
    for method,(ids,bpc,calls) in result.items():
        copy = (ids == 4) | (ids == 5)
        parent = np.where(copy,child,np.where(ids >= 6,ids.astype(int)-6,ids))
        groups = {}
        for key,s in GROUPS.items():
            change = bpc[s]-base[s]
            groups[key] = dict(
                bpc=math.fsum(bpc[s])/len(change), delta=math.fsum(change)/len(change),
                vs_current=math.fsum(bpc[s]-moving[s])/len(change),
                helped=np.count_nonzero(change<0), hurt=np.count_nonzero(change>0),
                copy=np.count_nonzero(copy[s]), changed=np.count_nonzero(parent[s]!=original[s]),
                candidates=int(sum(calls[s]))/len(change))
        worst = max(va.GROUPS[:-1],key=lambda k:groups[k]['delta'])
        checks = dict(acquire=-groups['H']['delta'] >= .03,
                      retain=all(groups[k]['delta'] <= .03 for k in va.GROUPS[:-1]),
                      near_current=groups['H']['vs_current'] <= .03)
        output[method] = dict(groups=groups,worst=worst,checks=checks,passed=all(checks.values()),
                              prefixes=int(sum(calls)))
    return output


def challenger(control, case, arm, n, child, replayed, summary):
    """Translate F111 codes to F110's shared 0..7 numbering."""
    report, archive = control
    point = report['cases'][case][str(n)]['methods']
    choices = archive[case][report['steps'].index(n)]
    for key, name in (('Original','Original'),('Current','Current'),('Retrospective',arm)):
        ids = replayed[key][0].copy()
        if key == 'Current':
            ids -= 2
        if key == 'Retrospective':
            ids[ids==5] = 4+child
        np.testing.assert_array_equal(choices[report['methods'].index(name)],ids,strict=True)
        ref, rec = point[name], summary[key]
        assert ref['prefixes'] == rec['prefixes'] and ref['passed'] == rec['passed']
        assert ref['forward_targets'] == 32*rec['prefixes']+128*len(ids)
        assert ref['worst'] == rec['worst']
        for k,s in GROUPS.items():
            item = rec['groups'][k]
            va.equal(ref['groups'][k],dict(loss=item['bpc'],delta=item['delta'],
                vs_current=item['vs_current'], helped=item['helped'],hurt=item['hurt'],
                candidates=item['candidates'],switched=item['changed'],
                later=int(sum((ids[s]>=4).tolist())),selected=np.bincount(ids[s],minlength=8).tolist()))


def tests(order, n, arm, child, table, old, current, single, answers, control):
    result = {}
    if n == 64:
        np.testing.assert_array_equal(single,current[:,:,child],strict=True)
    for rule, mode in (('Table',table),('Free',np.full_like(table,-1))):
        observed = replay(old,current,single,mode,child)
        stats = result[rule] = summarize(observed,child)
        for key, raw, offset in (('Original',old,0), ('Current',current,6)):
            # Match the same passage in F109, including the exact child.
            expected = va.decide(raw[:,:32].sum(1,dtype=np.float64),table)[rule]
            ids, bpc, _ = observed[key]
            np.testing.assert_array_equal(ids,expected+offset)
            np.testing.assert_array_equal(bpc,va.bits(raw[np.arange(len(ids)),32:,expected]))
        if n == 64:
            assert stats['Add'] == stats['Retrospective']
        if control:
            challenger(control,f'{order}_Table_{rule}',arm,n,child,observed,stats)
        for method,(ids,bpc,_) in observed.items():
            key = f'{rule}_{arm}_{n}_{method}'
            np.testing.assert_array_equal(answers.pop(key+'_who'),ids,strict=True,err_msg=key)
            saved = answers.pop(key+'_loss')
            assert saved.dtype == np.float64 and saved.shape == (3072,)
            np.testing.assert_allclose(saved,bpc,rtol=0,atol=1e-12,equal_nan=False,err_msg=key)
    return result


@torch.inference_mode()
def child_forecasts(state, test, probe, device):
    """Use double precision for the independent CPU reference. Keep exact GPU checks."""
    assert len(state) == 1
    ids = np.array(va.CUTS[:-1])+17
    net = te.Model(200,0).eval()
    net.load_state_dict(state[0]['model'])
    va.cpu_sample(net.double(), test[ids], probe[ids])
    if device.type == 'cuda':
        net = net.float().to(device)
        data = torch.as_tensor(test, device=device, dtype=torch.long)
        for start in range(0,len(test),32):
            batch = data[start:start+32]
            logits = net(batch[:,:-1])[0].flatten(0,1)
            loss = torch.nn.functional.cross_entropy(
                logits, batch[:,1:].reshape(-1), reduction='none').view(-1,128)
            np.testing.assert_array_equal(loss.cpu().numpy(),probe[start:start+32],strict=True)


def audit(folder, inputs, reference, device, control):
    order = folder.name
    train, test, _ = inputs
    table, frozen, online, chosen, branch, source = reference
    first = online[64]
    with np.load(folder/'answers.npz') as z:
        answers = {k:z[k] for k in z.files}
    points = {str(n):{} for n in PROBES}
    deps = None
    for arm,j in chosen.items():
        start = 64
        before = {k:[v[j]] for k,v in branch.items()}
        elapsed, totals = [], [64*first['bpc']]
        for n in va.ENDS[1:]:
            path = folder/f'{n:05}'
            info = va.read(path/'state.json')
            assert info['end'] == n and info['arms'].keys() == set(ARMS)
            code = provenance(info['provenance'],source,chosen)
            assert deps is None or deps == code
            deps = code
            record = info['arms'][arm]
            state = va.load(path/(arm+'.pt'))
            stamp = identify(state)
            assert stamp == record['fingerprints'], (path,arm)
            va.check_stamp(stamp,before,[n-start])
            if n == 64:
                assert set(record) == {'fingerprints'}
            else:
                assert set(record) == {'fingerprints','seconds','stream'}
                assert prior[0]['opt']['param_groups'] == state[0]['opt']['param_groups']
                raw = loss(path/(arm+'.npy'),(n-start,128))
                net = te.Model(200,0).eval()
                net.load_state_dict(prior[0]['model'])
                va.cpu_sample(net.double(),train[start:start+1],raw[:1])
                totals.append(math.fsum(va.bits(raw[:,32:])))
                va.equal(record['stream'],totals[-1]/(n-start),str(path))
                assert 0 < record['seconds'] < math.inf
                elapsed.append(record['seconds'])
            if n in PROBES:
                probe = loss(path/(arm+'-test.npy'),(3072,128))
                child_forecasts(state,test,probe,device)
                stats = tests(order,n,arm,j,table,frozen[0],frozen[n],probe,answers,control)
                bpc = math.fsum(totals)/n
                gap = bpc-online[n]['bpc']
                points[str(n)][arm] = dict(online=bpc, vs_current=gap, seconds=math.fsum(elapsed),
                    forward_targets=first['forward_targets']+(n-64)*128, tests=stats,
                    online_pass=gap <= .03, overall=gap <= .03 and stats['Table']['Add']['passed'])
            start, prior, before = n, state, stamp
    assert not answers, answers.keys()
    early = points['1024']
    final = [points['65536'][arm]['tests']['Table']['Add']['groups']['H']['bpc'] for arm in ARMS]
    return dict(selected=chosen, first_prefixes=first['prefixes'], points=points,
                early_gap=early['Most']['online']-early['Least']['online'], final_gap=final[0]-final[1])


def verdict(reports):
    early = max(reports[o]['early_gap'] for o in ORDERS) < 0
    lasting = early and max(reports[o]['final_gap'] for o in ORDERS) <= -.03
    qualified = {arm:all(reports[o]['points']['65536'][arm]['overall'] for o in ORDERS)
                 for arm in ARMS}
    return dict(early=early,lasting=lasting,**qualified)


def compare(left, right):
    assert left.resolve() != right.resolve()
    for order in ORDERS:
        paths = (left/order,right/order)
        for n in va.ENDS[1:]:
            dirs = [p/f'{n:05}' for p in paths]
            a,b = [va.strip_times(va.read(d/'state.json')) for d in dirs]
            assert a == b and a['end'] == n, (order,n)
            for arm in ARMS:
                for d in dirs:
                    assert identify(va.load(d/(arm+'.pt'))) == a['arms'][arm]['fingerprints']
                for suffix,expected in (('.npy',n>64),('-test.npy',n in PROBES)):
                    arrays = [d/(arm+suffix) for d in dirs]
                    assert all(p.exists()==expected for p in arrays)
                    if expected:
                        np.testing.assert_array_equal(*map(np.load,arrays),strict=True,err_msg=str(arrays[0]))
        with np.load(paths[0]/'answers.npz') as a, np.load(paths[1]/'answers.npz') as b:
            keys = {f'{r}_{arm}_{n}_{m}_{v}' for r in va.POLICIES for arm in ARMS for n in PROBES
                    for m in METHODS for v in ('who','loss')}
            assert set(a.files) == set(b.files) == keys
            for k in keys:
                np.testing.assert_array_equal(a[k],b[k],strict=True,err_msg=k)
        print(order,'all forecast arrays, choices, scores and checkpoint fingerprints match')
    a,b = [va.strip_times(va.read(p/'summary.json')) for p in (left,right)]
    assert a == b, 'Only seconds and git revisions may differ'
    print('Matched summaries and decisions excluding wall times and git revisions')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path,help='F109 archive or first F111 output for --compare')
    parser.add_argument('out',type=Path,help='F111 output or independent repeat for --compare')
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--challenger',type=Path,help='Optional F110 archive')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.compare:
        if args.challenger or args.device != 'cpu':
            parser.error('Use OUT REPEAT --compare on its own')
        compare(args.base,args.out)
        return
    if args.device == 'cuda':
        te.configure()
    control = None
    if args.challenger:
        with np.load(args.challenger/'choices.npz') as z:
            control = va.read(args.challenger/'summary.json'), {k:z[k] for k in z.files}
    inputs = data(args.base)
    source = va.read(args.base/'summary.json')
    summary = va.read(args.out/'summary.json')
    reports = {}
    for i,order in enumerate(ORDERS):
        device = torch.device('cuda',i) if args.device == 'cuda' else torch.device('cpu')
        reference = controls(args.base/order,source[order],*inputs,device)
        reports[order] = audit(args.out/order,inputs,reference,device,control)
        va.equal(summary[order],reports[order],order)
        checked = 'all frozen forecasts' if device.type == 'cuda' else 'sampled frozen forecasts'
        print(order,device,'verified both trajectories,',checked, 'and every choice, cost and score')
    reports['decision'] = verdict(reports)
    va.equal(summary,reports)
    print('F110 controls', 'archive matched' if control else 'rebuilt from F109')
    print('Verified F111 decisions',reports['decision'])


if __name__ == '__main__':
    main()
