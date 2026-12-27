"""F00050. Frozen CPU benchmark on ordered passages outside F00049 development."""
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

import cautious
import endings_in_context as ec
import fresh_excerpts as ex
import matched_text as mt
import small_networks as sn
import suffix_tree as st
import tiny_experts as te

ARMS = ('Pair', 'Hybrid', 'D', '8D', 'Joint256', 'Joint27')
PASSAGES = {
    'primary': {'S': 'eeb0e4b4bb8d76db064bb6bb77662cacca5d7246cc704ae8abe6ef1b8fbf8991',
                'G': '9618cabad1b90821ae4b6af3eab9a26315808512d9e3a0a1952d233c75d3bde3'},
    'tail': {'S': '29a478e20c7785c3f11f79ac8642fff0c1a2b1f566eee109dd626713163fbd1b',
             'G': '7dff0680cff58f9566368403d8ddc63184d1b3a6280cacbaae8a9ea4584d55cf'},
}
FILES = {
    'joint': {'summary.json': '22f7df560f95f23b5102fd140eaab1f185345d8e062ac45730d704719aa25c39',
              'SG-4096.pt': 'a8203ed06e322bc5683dea994e3f26d8494065dc0848ebc28a42354609e39d41'},
    'tree': {'summary.json': '12c477dbb51573a41db1183358f3c8fa05a069ad34f5291f3de7aceda725bd95',
             'tree.npz': '007fb5f1554dedc97181e5f4e2b7863851127bfad8c78ae46be8dc0f7d97d3cd'},
    'cautious': {'summary.json': '6e441254d563784136e03539a13848874aa035b9e30e8a5a4fc196cfacf3f18d'},
}


def load_tree(path):
    tree = st.Tree()
    with np.load(path / 'tree.npz', allow_pickle=False) as data:
        for name, values in data.items():
            depth, key = name.split('-')
            tree.levels.setdefault(int(depth), {})[key] = values
    return tree


def load(args, metadata):
    refs = {}
    for name, files in FILES.items():
        for filename, expected in files.items():
            assert ec.digest(getattr(args, name)/filename) == expected, filename
        refs[name] = json.loads((getattr(args, name)/'summary.json').read_text())
    jr = refs['joint']
    assert jr['data'] == metadata == json.loads((args.base/'summary.json').read_text())['data']
    for path in (mt.__file__, te.__file__):
        assert ec.digest(Path(path)) == jr['script'][Path(path).name]
    joint = te.Model(200, 0)
    state = torch.load(args.joint/'SG-4096.pt', map_location='cpu', weights_only=True)
    joint.load_state_dict(state['model'])
    joint.eval().requires_grad_(False)
    assert state['step'] == 4096 and te.model_hash(joint) == jr['records']['SG'][-1]['model']
    assert refs['cautious']['previous'] == FILES['tree']['summary.json']
    assert refs['tree']['inputs']['base'] == ec.F42 and refs['cautious']['factor'] == 8
    for name, module in [('tree', st), ('cautious', cautious)]:
        assert ec.digest(Path(module.__file__)) == refs[name]['script']
    tree = load_tree(args.tree)
    assert tree.describe() == refs['tree']['sizes']['G']
    old, _, table, nets, counts, parity, files = ec.load_base(args.base)
    trees = {'D': tree, '8D': cautious.cautious(tree)}
    for key in 'SG':
        rows = sn.samples(old[key])
        for name, tag in [('D', 'tree'), ('8D', 'cautious')]:
            assert st.means(trees[name].score(rows)) == refs[tag]['pure']['G'][key]
    storage = dict(bank=nets['S4'].nbytes, routing=table.nbytes,
                   counts=counts.counts.nbytes + counts.totals.nbytes,
                   tree=sum(row['size'] for row in tree.describe()),
                   joint=sum(p.nbytes for p in joint.parameters()))
    return (joint, trees, table, nets, counts), dict(storage_bytes=storage, files=dict(FILES, base=files),
                                                      base_parity=parity, training=metadata['post'])


def f40():
    # Preserve the original contiguous rows, including each row's initial input byte.
    raw = mt.read('S')
    rest = mt.normalize(raw[:9*len(raw)//10].decode())[mt.TRAIN:]
    values = {'S': rest[:129*1024], 'G': mt.stories('data03', 5000)['G'][:129*1024],
              'end-S': rest[129*1040:129*1296], 'end-G': mt.stories('data03', 10000)['G'][:129*256]}
    assert {k: mt.digest(v) for k, v in values.items()} == ex.CHECK
    return values


def passages(name, train, probes, old):
    earlier = {f'{n}-{k}': v for n, d in [('train', train), ('probe', probes)] for k, v in d.items()}
    if name == 'primary':
        values = {k: old['end-' + k][:32768] for k in 'SG'}
    else:
        assert name == 'tail'
        earlier.update(old)
        s = mt.read('S')
        reserve = s[9*len(s)//10:]
        normalized = mt.normalize(reserve.decode())
        earlier['F25'] = mt.normalize(reserve[:65537+32768].decode())
        assert normalized.startswith(earlier['F25']) and len(normalized) - len(earlier['F25']) >= 12288
        values = {'S': normalized[-12288:], 'G': mt.stories('data00', 10000)['G'][:12288]}
    for k, raw in values.items():
        assert mt.digest(raw) == PASSAGES[name][k] and set(raw) <= set(sn.ALPHABET)
        ex.verify(k, raw, earlier)
        earlier['current-' + k] = raw
    return values


def schedule(n, scale):
    rng = random.Random(2750 + scale)
    visits = []
    for side in (0, 1):
        remaining = n
        while remaining:
            length = min(remaining, rng.randint(scale//2, 3*scale//2))
            visits.append((side, length))
            remaining -= length
    rng.shuffle(visits)
    roles, lengths = zip(*visits)
    labels = np.repeat(np.asarray(roles, dtype=np.uint8), lengths)
    return labels ^ labels[0]


def streams(data):
    n = len(data['S'])
    assert n == len(data['G'])
    for i, k in enumerate('SG'):
        yield k, data[k], np.full(n, i, np.uint8)
    for scale in (512, 64):
        roles = schedule(n, scale)
        for first, k in enumerate('SG'):
            labels = roles ^ first
            buf = np.empty(2*n, dtype=np.uint8)
            for idx, key in enumerate('SG'):
                buf[labels == idx] = np.frombuffer(data[key], dtype=np.uint8)
            yield f'{scale}-{k}', buf.tobytes(), labels


def blocks(n):
    """(input start, length) with 7 overlapping inputs and no right padding."""
    if n <= 8:
        raise ValueError('Need at least one target')
    return [(start, min(n - 1 - start, 128)) for start in range(0, n - 8, 121)]


@torch.inference_mode()
def transformer(net, raw):
    ids = torch.tensor(list(raw), dtype=torch.long)
    alpha = torch.tensor(list(sn.ALPHABET))
    sections = blocks(len(raw))
    parts = []
    for start in range(0, len(sections), 16):
        # A final partial block always has at least eight real inputs.
        batch = sections[start:start+16]
        for width in sorted(set(size for _, size in batch), reverse=True):
            origins = torch.tensor([i for i, size in batch if size == width])
            at = origins[:, None] + torch.arange(width)[None, :]
            logits = net(ids[at])[0][:, 7:].double()
            targets = at[:, 7:] + 1
            correct = logits.gather(2, ids[targets].unsqueeze(2)).squeeze(2)
            native = (logits.logsumexp(2) - correct) / math.log(2)
            allowed = (logits.index_select(2, alpha).logsumexp(2) - correct) / math.log(2)
            hist = targets - origins[:, None]
            parts.append(torch.stack([t.flatten() for t in (targets, hist, native, allowed)]))
    index, context, full, limited = torch.cat(parts, dim=1).numpy()
    np.testing.assert_array_equal(index, np.arange(8, len(raw)))
    assert context.min() == 8 and context.max() <= 128
    assert (limited <= full+1e-12).all() and limited.min() >= 0 and np.isfinite(full).all()
    return dict(history=context.astype(np.uint8), Joint256=full, Joint27=limited)


@torch.inference_mode()
def prefix_check(net, raw, d):
    # Change the target and all later input bytes in each tested block. Compare
    # its entire predicted distribution with that obtained from the prefix alone.
    alpha = list(sn.ALPHABET)
    ix = set([8, len(raw)-1, 128, 129, 249, 250, 8+121*16-1, 8+121*16])
    ix.update(i+8 for i in np.linspace(0, len(raw)-9, 9, dtype=int))
    error = 0.
    for t in sorted(x for x in ix if x < len(raw)):
        start = ((t-8)//121)*121
        hist = t - start
        assert int(d['history'][t-8]) == hist
        before = raw[start:t]
        suffix = raw[t:start+128]
        changed = bytes(97 if c != 97 else 98 for c in suffix)
        inputs = torch.tensor([list(before+suffix), list(before+changed)])
        logits = net(inputs)[0][:, hist-1].double()
        np.testing.assert_allclose(logits[0], logits[1], rtol=0, atol=1e-6)
        single = net(torch.tensor([list(before)]))[0][0, -1].double()
        np.testing.assert_allclose(logits[0], single, rtol=0, atol=5e-5)
        p = single.softmax(dim=0)
        assert abs(float(p.sum()) - 1.) < 1e-12
        for name, mass in [('Joint256', 1.), ('Joint27', float(p[alpha].sum()))]:
            loss = -math.log2(float(p[raw[t]]) / mass)
            error = max(error, abs(float(d[name][t-8]) - loss))
    assert error < 5e-5
    return error


def predict(models, raw):
    joint, trees, table, nets, counts = models
    rows = sn.samples(raw)
    scores = ec.predictions(ec.frozen(rows, table, nets, counts))
    del scores['Static']
    for key, tree in trees.items():
        result = tree.score(rows)
        np.testing.assert_array_equal(result['counts'], scores['Counts'])
        scores[key] = result['tree8']
    scores.update(transformer(joint, raw))
    assert all(np.isfinite(x).all() and x.min() >= 0 for x in scores.values())
    return scores


def describe(d, labels):
    switch = np.r_[False, labels[1:] != labels[:-1]]
    age = ec.since(switch)[8:]
    d.update(label=labels[8:], switch=switch[8:])
    def group(mask):
        return dict(n=int(mask.sum()), **{k: float(d[k][mask].mean()) for k in ARMS})
    totals = group(np.ones(len(age), bool))
    result = dict(all=totals, switches=int(switch.sum()),
                  gain=min(totals['Pair'], totals['Hybrid']) - totals['8D'],
                  vs_original=totals['D'] - totals['8D'])
    for idx, k in enumerate('SG'):
        if (d['label'] == idx).any():
            result[k] = group(d['label'] == idx)
    if switch.any():
        result['early'] = group((age >= 0) & (age < 8))
    return result


def decision(cases):
    long = [cases['512-' + k] for k in 'SG']
    short = [cases['64-' + k] for k in 'SG']
    return dict(primary=all(c['gain'] >= .02 for c in long) and all(c['gain'] >= -.02 for c in short),
                stop=all(c['all']['8D'] > max(c['all']['Pair'], c['all']['Hybrid']) for c in long),
                parent_wins=all(c['vs_original'] > 0 for c in long + short),
                positive_long=all(c['gain'] > 0 for c in long))


def run(args):
    verify = args.action == 'verify'
    if not verify:
        args.out.mkdir(exist_ok=True, parents=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty output folder')
    train, probes, meta = mt.corpora()
    old = f40()
    models, report = load(args, meta)
    report['cases'] = {}
    if verify:
        from check_new_passages import Audit
        audit = Audit(models, train, old)
    for name in ('primary', 'tail'):
        data = passages(name, train, probes, old)
        if verify:
            audit.source(name, data)
        cases = {}
        for key, raw, labels in streams(data):
            if '-' in key:
                assert not mt.matches(raw, train)
            d = predict(models, raw)
            error = prefix_check(models[0], raw, d)
            case = describe(d, labels)
            case.update(prefix_error=error, digest=mt.digest(raw))
            cases[key] = case
            d['raw'] = np.frombuffer(raw, np.uint8)
            path = args.out/f'{name}-{key}.npz'
            if verify:
                with np.load(path, allow_pickle=False) as saved:
                    assert set(saved.files) == set(d)
                    for arm, values in d.items():
                        np.testing.assert_array_equal(saved[arm], values)
                audit.check(name, key, data, d)
            else:
                np.savez_compressed(path, **d)
            print(name, key, case['all'], 'gain', case['gain'], flush=True)
        call = decision(cases)
        report['cases'][name] = cases
        if name == 'primary':
            report['decision'] = call
            if call['stop']:
                break
        else:
            report['confirmation'] = dict(positive_long=call['positive_long'],
                                          parent_wins=call['parent_wins'])
    path = args.out / 'summary.json'
    if verify:
        assert report == json.loads(path.read_text())
        audit.save(args.out)
    else:
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print('Verified' if verify else 'Finished', report['decision'], report.get('confirmation'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action', choices=('run', 'verify', 'page'))
    for key in ('base', 'joint', 'tree', 'cautious', 'out'):
        cli.add_argument('--' + key, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.action == 'page':
        from passages_page import page
        page(args.out, load_tree(args.tree))
    else:
        run(args)
