"""F00065. Measure one fresh prompt at a time and export a portable frozen model."""
import argparse
from base64 import b64encode
from hashlib import sha256
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

import fresh_excerpts
import packed_counts
import tiny_experts
import tree_after_learning as full


HERE = Path(__file__).resolve().parent
ALPHABET = b' abcdefghijklmnopqrstuvwxyz'
TESTS = ('old-S', 'old-G', 'end-S', 'end-G')
MODELS = ('Live', 'Saved')
SCORES = ('Tree', 'Live', 'Saved', 'Pair', 'Mix', 'ContinuousPair', 'ContinuousMix')
HASHES = {
    'learners/summary.json': '66d52e9d4ae0485340cf28d341113580f93f3cd545b7778c958efeff8eae401d',
    'learners/SG-winner.pt': 'eae4db9b17cc5cd69dcb7ca9769c8901b2054bee5eba3fa93b4cc63e09d80a39',
    'probes/summary.json': '26ee0d12a6d759340fe351e6e2623b273dc25cd02b5d831044f1fb345858609a',
    'probes/rows.npz': '969feae609a7630a8541567bbe9ce469dbdc9adce94c8eeaaf78357ec075578a',
    'tree/summary.json': '7b810c730387fbc65862fa937d92e942046094528f98b9b5edb0cb0afe90a231',
    'tree/retained.bin': 'b0933de875b11dd8d2a8424a2db62a5da2e2c840ba11400bb70da826b3d85dba',
}
CONTROL_TOL = 1e-5
ARTIFACTS = ('summary.json', 'rows.json', 'comparison.html', 'audit.json')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(raw):
    return sha256(raw).hexdigest()


def source(args):
    result = {}
    for key, expected in HASHES.items():
        folder, name = key.split('/')
        image = (getattr(args, folder)/name).read_bytes()
        require(digest(image) == expected, 'Input changed: '+key)
        result[key] = json.loads(image) if name.endswith('.json') else image
    return result


def inputs(blobs):
    f53 = blobs['learners/summary.json']
    f54 = blobs['probes/summary.json']
    f59 = blobs['tree/summary.json']
    tree = blobs['tree/retained.bin']
    packed_counts.validate(tree)
    require(f59['selection']['sizes']['selected']['hash'] == digest(tree)
            and len(tree) == 3_883_640, 'Wrong F59 tree')
    require(full.sn.ALPHABET == ALPHABET and full.PROBES == TESTS, 'F54 vocabulary or tests')
    checkpoint = torch.load(io.BytesIO(blobs['learners/SG-winner.pt']), weights_only=True, map_location='cpu')
    arm = f53['arms']['SG']['winner']
    require(arm['end'] == f54['end'] == 7168 and len(checkpoint) == 2, 'Wrong endpoint')
    models, identities = {}, {}
    for i, name in enumerate(MODELS):
        part = checkpoint[i]
        net = tiny_experts.Model(200, 0)
        net.load_state_dict(part['model'], strict=True)
        net.eval().requires_grad_(False)
        count = sum(p.numel() for p in net.parameters())
        require(count == 562_176 and all(t.dtype == torch.float32 and torch.isfinite(t).all()
                                          for t in net.parameters()), 'Wrong shape or weights')
        info = dict(hash=tiny_experts.model_hash(net), step=part['step'], bytes=4*count)
        require(info == f54['orders']['SG']['models'][name]
                and info['hash'] == arm['hashes']['7168'][i]
                and info['step'] == arm['steps']['7168'][i], 'Wrong '+name+' checkpoint')
        models[name], identities[name] = net, info
    return tree, models, identities


def load_rows(blobs):
    # F54 stored only the first and last texts per probe, plus hashes over all rows.
    _, tests, meta = fresh_excerpts.corpus()
    require(meta == blobs['learners/summary.json']['data'] and set(tests) == set(TESTS), 'Corpus mismatch')
    expected = blobs['probes/summary.json']['rows']
    with np.load(io.BytesIO(blobs['probes/rows.npz']), allow_pickle=False) as samples:
        for tag in TESTS:
            rows = tests[tag]
            require(rows.shape == (512 if tag.startswith('old') else 256, 129)
                    and rows.dtype == np.uint8 and digest(rows.tobytes()) == expected[tag]
                    and np.isin(rows, list(ALPHABET)).all(), 'Unmatched open probe '+tag)
            np.testing.assert_array_equal(rows[[0, -1]], samples[tag+'-text'])
    return tests


def fresh_pair(live, saved):
    """One filter per row. The input character itself never contributes evidence."""
    require(live.shape == saved.shape and live.ndim == 2, 'Expected two aligned arrays')
    weight = np.full(live.shape[0], .5)
    priors = np.empty(live.shape, dtype=np.float64)
    probability = np.empty_like(priors)
    for j, (a, b) in enumerate(zip(np.exp2(-live.T), np.exp2(-saved.T), strict=True)):
        priors[:, j] = weight
        probability[:, j] = (1-weight)*a + weight*b
        posterior = weight*b/probability[:, j]
        weight = (1+254*posterior)/256
    return -np.log2(probability), priors


def mix(tree, pair):
    return -np.log2(.75*np.exp2(-tree)+.25*np.exp2(-pair))


def measure(tree, models, rows):
    # Float64 arithmetic on the original float32 parameters for both scores and export audit.
    losses = {k: full.evaluate(model, rows)[1] for k, model in models.items()}
    pair, prior = fresh_pair(losses['Live'], losses['Saved'])
    carry = full.route(losses)
    tree_loss = packed_counts.predict(tree, full.tree_windows(rows))[0].reshape(len(rows), 121)
    matched = slice(7, None)
    scores = dict(Tree=tree_loss, Live=losses['Live'][:, matched], Saved=losses['Saved'][:, matched],
                  Pair=pair[:, matched], Mix=mix(tree_loss, pair[:, matched]),
                  ContinuousPair=carry['Pair'][:, matched],
                  ContinuousMix=mix(tree_loss, carry['Pair'][:, matched]))
    require(all(x.shape == tree_loss.shape and np.isfinite(x).all() and x.min() >= 0
                for x in scores.values()), 'Unusable losses')
    return scores, prior, carry['Prior'], losses


def decide(results):
    values = {key: row['mean'] for key, row in results.items()}
    require(set(values) == set(TESTS), 'Missing probe')
    average = {k: math.fsum(values[t][k] for t in TESTS)/4 for k in SCORES}
    gains = {t: {k: m[k]-m['Mix'] for k in ('Tree', 'Pair')}
             for t, m in {**values, 'mean': average}.items()}
    failed = [[t, k] for t, d in gains.items() for k, gain in d.items()
              if t != 'mean' and gain <= 0]
    return dict(mean=average, savings=gains, mean_pass=min(gains['mean'].values()) > 0,
                every_probe_pass=not failed, failures=failed)


def score(blobs, tree, models, identities, tests, verify):
    results, rows_out = {}, {}
    models = {k: v.double() for k, v in models.items()}
    for tag in TESTS:
        rows = tests[tag]
        sums, prior, continuous, losses = measure(tree, models, rows)
        if verify:
            from check_try_model import check_filter
            check_filter(sums, prior, losses)
        mean = {k: float(v.mean()) for k, v in sums.items()}
        old = blobs['tree/summary.json']['results']['selected']['probes'][tag]
        refs = dict(Tree=old['Tree'], ContinuousMix=old['SG'], ContinuousPair=
                    blobs['probes/summary.json']['orders']['SG']['probes'][tag]['matched']['Pair'])
        delta = {k: mean[k]-v for k, v in refs.items()}
        require(max(map(abs, delta.values())) <= CONTROL_TOL, ('Archived controls', tag, delta))
        rows_out[tag] = np.column_stack([sums[k].mean(axis=1) for k in SCORES]).tolist()
        results[tag] = dict(mean=mean, targets=rows.shape[0]*121, rows=len(rows), reference_delta=delta,
                            reset_cost={k: mean[k]-mean['Continuous'+k] for k in ('Pair', 'Mix')},
                            saved_weight=float(prior[:, 7:].mean()),
                            continuous_saved_weight=float(continuous[:, 7:].mean()),
                            hashes={k: digest(v.astype('<f8').tobytes()) for k, v in
                                    dict(**sums, prior=prior, continuous=continuous).items()})
        print(tag, mean, 'reset minus continuous', results[tag]['reset_cost'], flush=True)
    decision = decide(results)
    print('Decision', decision, flush=True)
    return (dict(source=HASHES, models=identities, symbols=ALPHABET.decode(), tree_bytes=len(tree),
                 probes=results, row_hashes=blobs['probes/summary.json']['rows'], decision=decision),
            dict(columns=list(SCORES), probes=rows_out))


def bundle(tree, models):
    """Sequential little-endian tensors. Keep the tied embedding only once."""
    layout, blocks = None, {}
    for name in MODELS:
        state = models[name].state_dict()
        shapes = [[key, list(v.shape)] for key, v in state.items()]
        require(layout is None or shapes == layout, 'Inconsistent models')
        layout = shapes
        require(all(v.dtype == torch.float32 for v in state.values()), 'Export from original float32 only')
        raw = b''.join(v.numpy().astype('<f4', copy=False).tobytes() for v in state.values())
        require(len(raw) == 4*562_176, 'Wrong weight size')
        blocks[name] = b64encode(raw).decode('ascii')
    return dict(layout=layout, tree=b64encode(tree).decode('ascii'), **blocks)


def compact(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=True, separators=(',', ':'))


def page(tree, models, result):
    template = (HERE/'try_model.html.in').read_text()
    content = dict(ENGINE=(HERE/'try_model.js').read_text(), DATA=compact(bundle(tree, models)),
                   RESULTS=compact(result))
    for key, text in content.items():
        token = '__'+key+'__'
        require(template.count(token) == 1 and '</script' not in text.lower(), 'Bad template '+key)
        template = template.replace(token, text)
    return template.encode('utf-8')


def write_or_compare(name, content, verify):
    if verify and name.exists():
        require(name.read_bytes() == content, 'Different regenerated output '+name.name)
    else:
        with name.open('xb') as output:
            output.write(content)


def record(path, obj, verify):
    write_or_compare(path, (json.dumps(obj, indent=2, allow_nan=False)+'\n').encode(), verify)


def main(args):
    if not __debug__:
        raise ValueError('Enable assertions for the archived reference functions')
    torch.set_num_threads(min(torch.get_num_threads(), 3))
    torch.set_num_interop_threads(1)
    verify = args.action == 'verify'
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.action == 'run' and any(out.iterdir()):
        raise FileExistsError('Choose an empty output directory')
    blobs = source(args)
    tree, models, identity = inputs(blobs)
    if args.action in ('page', 'verify'):
        saved = json.loads((out/'summary.json').read_bytes())
        require(saved['models'] == identity and saved['source'] == HASHES, 'Unexpected summary')
        if verify:
            require(all((out/file).exists() for file in ARTIFACTS[:3]), 'Missing output')
        write_or_compare(out/'comparison.html', page(tree, models, saved), verify)
        if not verify:
            print('Open', (out/'comparison.html').resolve())
            return
    tests = load_rows(blobs)
    report, row_scores = score(blobs, tree, models, identity, tests, verify)
    record(out/'summary.json', report, verify)
    record(out/'rows.json', row_scores, verify)
    if verify:
        from check_try_model import audit
        checks = audit(args.node, out/'comparison.html', tree, models, tests, report)
        record(out/'audit.json', checks, True)
        checksums = ''.join(f'{digest((out/name).read_bytes())}  {name}\n' for name in ARTIFACTS)
        write_or_compare(out/'SHA256SUMS', checksums.encode(), True)
        print(checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'page', 'verify'))
    for src in ('learners', 'tree', 'probes', 'out'):
        parser.add_argument('--'+src, type=Path, required=True)
    parser.add_argument('--node', default='node')
    main(parser.parse_args())
