"""F00094 independent CPU audit of frozen pair forecasts and retention decisions.

Read sampled symbols, individual loss traces, model weights and old scores.
No training or probe passages and no calls to the experiment's scoring code.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from torch.nn import functional as F


DRAWS = ('2915', '2916')
ORDERS = ('SG', 'GS')
LIMITS = ('0.03', '0.15')
CHARACTERS = np.array([32, *range(97, 123)], dtype=np.uint8)
ROWS = [0, 17, 63]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def maximum_error(observed, expected, tolerance, name):
    x, y = np.asarray(observed, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    require(x.shape == y.shape, f'{name} shape {x.shape} != {y.shape}')
    error = float(np.max(np.abs(x - y)))
    require(error <= tolerance, f'{name} maximum absolute error {error} > {tolerance}')
    return error


def check_hash(state, expected):
    digest = hashlib.sha256()
    for key, tensor in state.items():
        digest.update(key.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    require(digest.hexdigest() == expected, 'Unexpected model contents')


def routed(raw):
    """Forward probabilities of the observed character under a two-state HMM."""
    require(raw.shape == (2, 64, 2, 128) and raw.dtype == np.float32,
            'Expected two generators, 64 samples, two learners, 128 answers')
    require(np.isfinite(raw).all() and raw.min() >= 0., 'Invalid recorded loss')
    result = []
    for generated in raw:
        # Only the mixture weights propagate between rows, without a reset.
        a, b = 0.5, 0.5
        terms = []
        for row in np.exp(-generated.astype(np.float64)):
            for left, right in zip(*row.tolist(), strict=True):
                u, v = a * left, b * right
                evidence = u + v
                terms.append(-math.log2(evidence))
                a = (255 * u + v) / (256 * evidence)
                b = (u + 255 * v) / (256 * evidence)
        require(len(terms) == 8192, 'Wrong forecast count')
        result.append(math.fsum(terms) / len(terms))
    return np.asarray(result)


def logits(state, tokens):
    """Direct double precision implementation with an explicit triangular mask."""
    n = tokens.shape[1]
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)
    table = state['embed.weight']
    x = table[tokens] + state['pos'][:n]

    def norm(y, key):
        return F.layer_norm(y, (128,), state[key + '.weight'], state[key + '.bias'])

    for layer in ('first.', 'mid.', 'last.'):
        y = norm(x, layer + 'ln') @ state[layer + 'qkv.weight'].T
        q, k, v = (t.reshape(len(x), n, 4, 32).transpose(1, 2) for t in y.chunk(3, -1))
        affinity = q @ k.transpose(-1, -2) / math.sqrt(32)
        weights = affinity.masked_fill(mask, -torch.inf).softmax(-1)
        context = (weights @ v).transpose(1, 2).reshape(len(x), n, 128)
        x = x + context @ state[layer + 'out.weight'].T
        y = norm(x, layer + 'ln2')
        ff = layer + 'ff.'
        if layer == 'mid.':
            z = F.gelu(y @ state[ff + 'up.weight'].T)
            z = z / (z.square().mean(-1, keepdim=True) + 1e-8).sqrt()
            x = x + z @ state[ff + 'down.weight'].T
        else:
            z = F.gelu(y @ state[ff + '0.weight'].T + state[ff + '0.bias'])
            x = x + (z @ state[ff + '2.weight'].T + state[ff + '2.bias'])
    return norm(x, 'norm') @ table.T


@torch.inference_mode()
def check_tokens(path, hashes, steps, symbols, costs):
    pair = torch.load(path, map_location='cpu', weights_only=True)
    require(len(pair) == 2 and [p['step'] for p in pair] == steps, f'Wrong checkpoint {path}')
    rows = torch.as_tensor(symbols[:, :, ROWS].reshape(-1, 129), dtype=torch.long)
    worst = 0.
    for j, branch in enumerate(pair):
        check_hash(branch['model'], hashes[j])
        params = {k: t.double() for k, t in branch['model'].items()}
        forecasts = logits(params, rows[:, :-1])
        clipped = logits(params, rows[:1, :39])
        maximum_error(clipped, forecasts[:1, :39], 1e-10, 'Prefix causal check')
        # Full 256-symbol normalization, independent of the 27-symbol sampling limit.
        chosen = forecasts.gather(2, rows[:, 1:, None]).squeeze(-1)
        loss = forecasts.logsumexp(2) - chosen
        expected = costs[:, :, ROWS, j, :].reshape(-1, 128)
        worst = max(worst, maximum_error(loss, expected, 2e-4, f'{path} learner {j}'))
    return worst


def classify(estimate, truth, limit):
    if truth > limit:
        return 'hit' if estimate > limit else 'miss'
    return 'false' if estimate > limit else 'quiet'


def damage(old, current):
    change = {key: current['probes'][key]['routed'] - old[key]['routed']
              for key in ('old-S', 'end-S', 'old-G', 'end-G')}
    require(current['result']['damage'] == change, 'Unexpected archived probe differences')
    peak = max(change.values())
    require(peak == current['result']['peak'], 'Wrong archived peak')
    return peak


def checkpoints(args):
    def load(folder):
        return json.loads((folder / 'summary.json').read_bytes())
    shifts = load(args.shifts)
    window = load(args.window)
    sources = {'64': load(args.base), '67': load(args.second)}
    files, truth = {}, {}
    for order in ORDERS:
        filename = order + '-winner.pt'
        for num, folder in [('64', args.base), ('67', args.second)]:
            initial = sources[num]['arms'][order]['winner']
            key = num + '-' + order
            files[key] = (folder / filename, initial['hashes']['8192'], initial['steps']['8192'])
        for suffix in ('ae', 'io', 'nt', 'bp', 'mw', 'ck', 'qz', '85H', '85ae'):
            key = suffix + '-' + order
            if suffix.startswith('85'):
                root, part = '67', ('plain' if suffix == '85H' else 'altered')
                entry = window['controls'][part][order]['at']['512']
                path = args.window / part / filename
            else:
                root = '64'
                entry = shifts['arms'][suffix][order]['final']
                path = args.shifts / suffix / filename
            initial = sources[root]['arms'][order]['winner']
            require(sum(entry['steps']) == sum(initial['steps']['8192']) + 512, key)
            files[key] = (path, entry['hashes'], entry['steps'])
            truth[key] = (root + '-' + order, damage(initial['probes']['8192'], entry))
    return files, truth


def verify_arrays(args, files, truth):
    expected_samples = set(files) - set(truth)
    with np.load(args.out / 'samples.npz', allow_pickle=False) as data:
        require(set(data.files) == {f'{s}-{k}' for s in DRAWS for k in expected_samples},
                'Incorrect sample keys')
        samples = {k: data[k] for k in data.files}
    for key, batch in samples.items():
        require(batch.shape == (2, 64, 129) and batch.dtype == np.uint8, key)
        require((batch[:, :, 0] == 32).all() and np.isin(batch, CHARACTERS).all(), key)
    records, worst = {}, 0.
    with np.load(args.out / 'losses.npz', allow_pickle=False) as data:
        require(set(data.files) == {f'{s}-{k}' for s in DRAWS for k in files},
                'Incorrect loss keys')
        for key, checkpoint in files.items():
            root = truth[key][0] if key in truth else key
            symbols = np.stack([samples[f'{s}-{root}'] for s in DRAWS])
            costs = np.stack([data[f'{s}-{key}'] for s in DRAWS])
            scores = [routed(v) for v in costs]
            records[key] = dict(zip(DRAWS, scores, strict=True))
            worst = max(worst, check_tokens(*checkpoint, symbols, costs))
    return records, worst


def verify_report(report, truth, records):
    cases, summary = report['cases'], report['results']
    require(set(cases) == set(truth) and len(cases) == 18, 'Wrong evaluation paths')
    totals = {c: {s: Counter() for s in DRAWS} for c in LIMITS}
    changed = {c: set() for c in LIMITS}
    narrow = {}
    worst = 0.
    for name, (root, old_loss) in truth.items():
        case = cases[name]
        require(case['damage'] == old_loss and case['start'] == root, name)
        require(set(case['draws']) == set(DRAWS), name)
        outcomes = {}
        for s in DRAWS:
            before, after = records[root][s], records[name][s]
            delta, peak = after - before, float(max(after - before))
            result = case['draws'][s]
            for field, expected in [('before', before), ('after', after),
                                    ('delta', delta), ('peak', peak)]:
                worst = max(worst, maximum_error(result[field], expected, 1e-11, name + ' ' + field))
            grades = {c: classify(peak, old_loss, float(c)) for c in LIMITS}
            require(result['grades'] == grades, f'{name} {s} grade')
            outcomes[s] = grades
            for c, grade in grades.items():
                totals[c][s][grade] += 1
        for c in LIMITS:
            if len({v[c] for v in outcomes.values()}) > 1:
                changed[c].add(name)
        if name.startswith(('io-', 'nt-', '85H-')):
            wanted = 'quiet' if name.startswith('85H-') else 'hit'
            narrow[name] = all(v['0.15'] == wanted for v in outcomes.values())
    passed = {c: all(counts['quiet'] + counts['hit'] == 18 for counts in group.values())
              for c, group in totals.items()}
    require(summary['counts'] == totals, 'Classification totals')
    require(summary['passed'] == passed, 'Overall tests')
    require({c: sorted(v) for c, v in summary['changed'].items()} ==
            {c: sorted(v) for c, v in changed.items()}, 'Disagreement across draws')
    require(len(narrow) == 6 and summary['narrow'] == narrow and
            summary['progress'] == all(narrow.values()), 'Narrow tests')
    return worst


def audit(args):
    torch.set_num_threads(1)
    report = json.loads((args.out / 'summary.json').read_bytes())
    inputs = {key: hashlib.sha256((getattr(args, key) / 'summary.json').read_bytes()).hexdigest()
              for key in ('base', 'second', 'window', 'shifts')}
    require(inputs == report['inputs'], 'Wrong source reports')
    files, truth = checkpoints(args)
    scores, tokens = verify_arrays(args, files, truth)
    means = verify_report(report, truth, scores)
    predictions = len(files) * len(DRAWS) * 2 * 64 * 128
    print(json.dumps(dict(pairs=len(files), forecasts=predictions,
                          raw_token_checks=2 * predictions * len(ROWS) // 64, cpu_rows=ROWS,
                          max_token_error_nats=tokens, max_mean_or_delta_error_bits=means,
                          classification_checks=len(truth) * len(LIMITS) * len(DRAWS)),
                     sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('base', 'second', 'window', 'shifts', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    audit(parser.parse_args())
