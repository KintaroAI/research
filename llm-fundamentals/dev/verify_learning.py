"""F107 audit. Rebuild passages, assign every winner and rescore every checkpoint.

This program reads no F107 runner or scorer functions. It uses the separate
F102 selector reconstruction and checks the saved learners on CPU and GPU.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

import matched_text as mt
import tiny_experts as te
from verify_flexible import MANIFEST, close, rebuild, spot_check

FIXED = '783cfb740380aef9ee475f735fe93956d04ec99d8ff6af9db05616d8f9f4af68'
ARMS = ('Free', 'Table', 'Lag')
POINTS = (0, 128, 512, 1024, 2048, 4096)
NEW = ('S', 'Sio', 'G', 'Gio')
GROUPS = {key:slice(i*512, (i+1)*512) for i, key in enumerate(NEW)}
GROUPS.update({'new':slice(2048), 'end-S':slice(2048, 2304), 'end-G':slice(2304, 2560)})
SWAP = bytes.maketrans(b'io', b'oi')


def manifest(base, key, names):
    raw = (base/'SHA256SUMS').read_bytes()
    assert sha256(raw).hexdigest() == key
    expected = {Path(p):h for h,p in (r.split() for r in raw.decode().splitlines())}
    for name in names:
        assert sha256((base/name).read_bytes()).hexdigest() == expected[Path(name)]


def check_text(tree, fixed, out):
    manifest(tree, MANIFEST, ['data.npz', 'pg100.txt'])
    manifest(fixed, FIXED, ['data.npz'])
    with np.load(tree/'data.npz') as a, np.load(fixed/'data.npz') as b:
        train, first, second = a['train'], a['test'], b['test']
    with np.load(out/'data.npz') as a:
        stream, labels, test, order = a['train'], a['labels'], a['test'], a['permutation']
        meta = json.loads((out/'data.json').read_text())
        assert all(sha256(a[k].tobytes()).hexdigest() == v for k, v in meta['hashes'].items())
    assert stream.shape == (4096,129) and test.shape == (2560,129)
    np.testing.assert_array_equal(np.sort(order), np.arange(4096))
    np.testing.assert_array_equal(labels, np.repeat(np.arange(4),1024)[order])
    np.testing.assert_array_equal(test[-512:], first[-512:])
    np.testing.assert_array_equal(test[-512:], second[-512:])

    def letters(text):
        return re.sub('[^a-z]+', ' ', text.lower()).strip().encode()

    book = (tree/'pg100.txt').read_text()
    book = letters(book[book.index('From fairest creatures'):book.index('*** END OF THE PROJECT')])
    records = json.loads(mt.read('data03'))
    s, g = meta['S']['starts'], meta['G']['starts']
    assert len(set(s)) == len(set(i for i, _ in g)) == len(s) == len(g) == 2560
    assert all(pos >= 0 and pos % 129 == 0 for pos in s)
    assert all(i >= 60000 and records[i]['source'] == 'GPT-4' and pos >= 0 for i, pos in g)
    plain = [[book[pos:pos+129] for pos in s],
             [letters(records[i]['story'])[pos:pos+129] for i, pos in g]]
    practice, held = [], []
    seen = set()
    for source in plain:
        practice.extend(source[:1024])
        practice.extend(x.translate(SWAP) for x in source[1024:2048])
        held.extend(source[2048:])
        held.extend(x.translate(SWAP) for x in source[2048:])
        for row in source:
            assert len(row) == 129
            parts = {row[i:i+48] for i in range(82)}
            parts.update(x.translate(SWAP) for x in list(parts))
            assert seen.isdisjoint(parts)
            seen.update(parts)
    assert stream.tobytes() == b''.join(practice[i] for i in order)
    assert test[:2048].tobytes() == b''.join(held)
    old_train, old_probes, _ = mt.corpora()
    old = [letters(mt.read('S').decode()), old_train['G'], old_probes['G'],
           mt.stories('data03', 5000)['G'][:1024*129], train.tobytes(),
           first.tobytes(), second.tobytes()]
    for text in old:
        assert seen.isdisjoint(text[i:i+48] for i in range(len(text)-47))
    print('Verified 5,120 base passages, both spellings, prior exclusions, labels and original probes')
    return train, stream, labels, test, meta['hashes']


@torch.inference_mode()
def check_state(path, checkpoint, test, saved):
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert len(state) == 4
    spot_check(path, test, saved)
    net = te.Model(200, 0).eval().cuda()
    rows = torch.tensor(test, dtype=torch.long, device='cuda')
    for i, entry in enumerate(state):
        opt = entry['opt']
        clock = checkpoint['steps'][i]
        assert clock == entry['step'] and all(g['lr'] == .0001 for g in opt['param_groups'])
        assert len(opt['state']) == len(entry['model'])
        h = sha256(repr(opt['param_groups']).encode())
        for buffers in opt['state'].values():
            assert buffers['step'].item() == clock
            for v in buffers.values():
                h.update(v.numpy().tobytes())
        assert h.hexdigest() == checkpoint['optimizers'][i]
        net.load_state_dict(entry['model'])
        assert te.model_hash(net) == checkpoint['models'][i]
        scores = []
        for b in rows.split(32):
            logits = net(b[:, :-1])[0].reshape(-1, 256)
            scores.append(torch.nn.functional.cross_entropy(
                logits, b[:, 1:].reshape(-1), reduction='none').view(-1,128))
        np.testing.assert_array_equal(torch.cat(scores).cpu().numpy(), saved[:, :, i])


def bits(cost):
    return cost.astype(float).sum(-1) / (cost.shape[-1]*math.log(2))


def online(arm, trace, scores, meta, labels, parent, table, limit):
    candidate, full = trace['prefix'], trace['loss']
    assert full.shape == (4096,128) and candidate.shape == (4096,4,32)
    assert np.isfinite(full).all() and full.min() >= 0
    winners, opened, last = [], 0, False
    for row, (left, right) in zip(candidate, table, strict=True):
        now = abs(left-right) <= limit
        invite = {'Free':True, 'Table':now, 'Lag':last}[arm]
        opened += int(invite)
        last = now
        active = range(4) if invite else ((0,1) if left <= right else (2,3))
        for j, cost in enumerate(row):
            if j in active:
                assert np.isfinite(cost).all() and cost.min() >= 0
            else:
                assert np.isposinf(cost).all()
        winners.append(min(active, key=lambda j:math.fsum(row[j])))
    winners = np.array(winners)
    np.testing.assert_array_equal(winners, trace['winner'])
    prefix_error = bits(candidate[np.arange(4096), winners])-bits(full[:, :32])
    assert abs(prefix_error).max() < .000005
    close(abs(prefix_error).max(), scores['max_prefix_error'], 'Prefix recomputation')
    bpc = bits(full[:, 32:])
    close(bpc.mean(), scores['bpc'], 'Stream')
    assert scores['opened'] == opened and scores['forecasts'] == 8192+2*opened
    assert scores['forward_targets'] == scores['forecasts']*32+4096*128
    assert scores['candidates'] == scores['forecasts']/4096
    seconds = meta['block_seconds']
    assert len(seconds) == 32 and all(math.isfinite(t) and t > 0 for t in seconds)
    close(math.fsum(seconds[1:]), scores['seconds'], 'Training time')
    np.testing.assert_array_equal(np.bincount(winners, minlength=4), scores['updates'])
    for i, case in enumerate(NEW):
        close(scores['conditions'][case], bpc[labels == i].mean(), case)
        np.testing.assert_array_equal(scores['updates_by_case'][case],
                                      np.bincount(winners[labels == i], minlength=4))
    assert meta['checkpoints']['0'] == parent
    for step in POINTS[1:]:
        close(bpc[:step].mean(), scores['by_step'][str(step)], 'Pre-update to date')
        counts = np.bincount(winners[:step], minlength=4)
        np.testing.assert_array_equal(meta['checkpoints'][str(step)]['steps'], parent['steps']+counts)
    return winners, bpc.mean()


def reroute(raw, table, limit):
    # Select the best sibling in each pair first. Break an exact tie in favor of S.
    prefix = bits(raw[:, :32].transpose(0,2,1))
    suffix = bits(raw[:, 32:].transpose(0,2,1))
    rows = np.arange(len(raw))
    left, right = prefix[:, :2].argmin(1), 2+prefix[:, 2:].argmin(1)
    default = np.where(table[:, 0] <= table[:, 1], left, right)
    free = np.where(prefix[rows, left] <= prefix[rows, right], left, right)
    chosen = np.where(abs(table[:, 0]-table[:, 1]) <= limit, free, default)
    return (free, chosen), (suffix[rows, free], suffix[rows, chosen])


def verify_intervals(effects, claimed):
    weights = np.zeros((4000, 1024), dtype=float)
    rng = np.random.default_rng(2938)
    for row in weights:
        for idx in (0, 512):
            row[idx:idx+512] = np.bincount(rng.integers(512, size=512), minlength=512)
    for name, values in effects.items():
        s, si, g, gi = np.split(values[:2048], 4)
        means = weights @ np.r_[s+si, g+gi] / 2048
        close(np.percentile(means, [2.5,97.5]), claimed[name], name+' interval')


def probe(arms, check, table, limit, frozen):
    predictions = {}
    for arm, raw in arms.items():
        (f,t), (fc,tc) = reroute(raw, table, limit)
        predictions[arm] = fc, tc
        row = check['matrix'][arm]
        for group, idx in GROUPS.items():
            for rule, loss in [('Free',fc), ('Table',tc)]:
                close(loss[idx].mean(), row[rule][group], 'Probe loss')
                if group in frozen:
                    close(loss[idx].mean()-frozen[group], check['retention'][arm][rule][group], group)
            delta = tc[idx]-fc[idx]
            assert row['access'][group] == dict(changed=(f[idx] != t[idx]).sum(),
                                                better=(delta < 0).sum(), worse=(delta > 0).sum())
    ff, ft = predictions['Free']
    tf, tt = predictions['Table']
    effects = dict(training=tf-ff, total=tt-ff, access=tt-tf, training_table=tt-ft, free_access=ft-ff)
    for name, values in effects.items():
        for group, idx in GROUPS.items():
            close(values[idx].mean(), check['effects'][name][group], name)
    if 'intervals' in check:
        verify_intervals(effects, check['intervals'])
    return [ff, tf, tt]


def inspect(held, table, limit, diagnostic):
    a, b = (held[arm][-1] for arm in ('Free','Table'))
    (free, _), _ = reroute(a, table, limit)
    (full, selective), (x, y) = reroute(b, table, limit)
    raw = bits(b[:,32:].transpose(0,2,1))-bits(a[:,32:].transpose(0,2,1))
    for group, subset in GROUPS.items():
        result = diagnostic[group]
        ids = np.arange(2560)[subset]
        for field, who in [('held_free_ids',free), ('held_table_ids',full)]:
            close(result[field], np.mean([raw[i,who[i]] for i in ids]), field)
        assert result['changed_under_free'] == np.sum(free[ids] != full[ids])
        blocked, restored = [], []
        for i in ids:
            if full[i] != selective[i]:
                expected_s = i < 1024 or 2048 <= i < 2304
                group_list = blocked if (full[i] < 2) == expected_s else restored
                group_list.append(y[i]-x[i])
        assert len(blocked) == result['blocked'] and len(restored) == result['restored']
        assert result['blocked_hurt'] == sum(t > 0 for t in blocked)
        assert result['restored_helped'] == sum(t < 0 for t in restored)


def verify(tree, fixed, out, order, result, prior, train, labels, test, hashes):
    manifest(tree, MANIFEST, [order+'/'+name for name in ('frozen.npz','tree.pt','summary.json')])
    manifest(fixed, FIXED, [order+'.npz'])
    parent = json.loads((tree/order/'summary.json').read_text())['arms']['tree']['4096']
    folder = out/order
    meta = json.loads((folder/'summary.json').read_text())
    assert meta['data'] == hashes and meta['table_bytes'] == 326592
    for name, h in meta['code'].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == h
    with np.load(folder/'reference.npz') as a, np.load(fixed/(order+'.npz')) as b:
        selector = {k:b[k] for k in ('bi','tri','cutoffs')}
        selector['table'] = np.vstack([a['train'],a['test']])
        costs, limits = rebuild(tree/order, prior, np.vstack([train,test]), selector)
        close(limits[0,0], result['cutoff'], '25th percentile')
        limit = result['cutoff']
        original, anchor = a['frozen'], b['tree'][-512:]
        np.testing.assert_array_equal(original, b['frozen'][-512:])
    old_choice = original[:, :32].astype(float).sum(1).argmin(1)
    old = bits(original[np.arange(512), 32:, old_choice])
    frozen = dict(zip(('end-S','end-G'), [x.mean() for x in np.split(old,2)]))
    for k,v in frozen.items():
        close(v, result['frozen'][k], 'F64 reference')
    table = costs[4096:]
    count = 2+2*(abs(table[:,0]-table[:,1]) <= limit)
    for group, idx in GROUPS.items():
        close(count[idx].mean(), result['candidates'][group], 'Candidate count')

    who, mean, held = {}, {}, {}
    for arm in ARMS:
        with np.load(folder/(arm+'.npz')) as trace:
            info = meta['arms'][arm]
            who[arm], mean[arm] = online(arm, trace, result['online'][arm], info,
                                         labels, parent, costs[:4096], limit)
            held[arm] = trace['test']
        scores = held[arm]
        assert scores.shape == (6,2560,128,4) and np.isfinite(scores).all() and scores.min() >= 0
        np.testing.assert_array_equal(scores[0], held['Free'][0])
        check_state(folder/(arm+'.pt'), info['checkpoints']['4096'], test, scores[-1])
    check_state(tree/order/'tree.pt', parent, test, held['Free'][0])
    np.testing.assert_allclose(anchor.mean(1,dtype=float), held['Free'][0,-512:].mean(1,dtype=float),
                               atol=.000005, rtol=0)
    for i, step in enumerate(POINTS):
        check = result['tests'][str(step)]
        assert ('intervals' in check) == (step == 4096)
        ff, tf, tt = probe({k:v[i] for k,v in held.items()}, check, table, limit, frozen)

    inspect(held, table, limit, json.loads((out/'diagnostics.json').read_text())[order])
    different = {a:int(sum(who[a] != who['Table'])) for a in ('Free','Lag')}
    assert different == result['changed_updates']
    old_free, old_original = [], []
    for k, ref in frozen.items():
        group = GROUPS[k]
        for values in (tt, tf):
            old_free.append(values[group].mean() <= ff[group].mean()+.03)
            old_original.append(values[group].mean() <= ref+.03)
    gate = dict(assignments=min(different.values()) > 0, stream=mean['Table'] <= mean['Free']+.03,
                targeting=mean['Table'] < mean['Lag'],
                cost=max(count[:2048].mean(), result['online']['Table']['candidates']) <= 3.2,
                new=max(tt[:2048].mean(), tf[:2048].mean()) <= ff[:2048].mean()+.03,
                old_vs_free=all(old_free), old_vs_frozen=all(old_original))
    assert gate == result['checks']
    print(order, 'verified', result['checks'])
    print('12,288 online choices, 18 frozen checkpoints with both routes, '
          '5,242,880 GPU target scores and 12,288 CPU target checks')


def compare(original, repeat):
    assert original.resolve() != repeat.resolve()
    for name in ('data.json','diagnostics.json'):
        assert (original/name).read_bytes() == (repeat/name).read_bytes()
    reports = [json.loads((root/'summary.json').read_text()) for root in (original, repeat)]
    for order in ('SG','GS'):
        logs = [json.loads((root/order/'summary.json').read_text()) for root in (original, repeat)]
        for log, report in zip(logs, reports):
            log.pop('revision')
            timings = {}
            for arm in ARMS:
                timings[arm] = report[order]['online'][arm].pop('seconds')
                close(sum(log['arms'][arm].pop('block_seconds')[1:]), timings[arm], 'Seconds')
            print(order, 'seconds', timings, 'Table saving', 1-timings['Table']/timings['Free'])
        assert logs[0] == logs[1]
        for arm in ARMS:
            for log in logs:
                assert len(log['arms'][arm]['checkpoints']) == 6
    assert reports[0] == reports[1]
    files = ['data.npz']+[order+'/'+key+'.npz' for order in ('SG','GS')
                         for key in (*ARMS,'reference')]
    for name in files:
        with np.load(original/name) as a, np.load(repeat/name) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], strict=True)
    print('Matched all nine array archives, 36 model and optimizer snapshots, '
          'scores, controls, intervals and decisions. Wall times vary.')


if __name__ == '__main__':
    if sys.argv[1] == '--compare':
        compare(*map(Path,sys.argv[2:]))
        sys.exit()
    te.configure()
    tree, fixed, out = map(Path, sys.argv[1:])
    data = check_text(tree, fixed, out)
    report = json.loads((out/'summary.json').read_text())
    for order in ('SG','GS'):
        verify(tree, fixed, out, order, report[order], *data)
