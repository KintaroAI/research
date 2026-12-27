"""F00065 independent checks of reset weights, the exported page and its JS engine."""
from base64 import b64decode
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

import packed_counts
import two_paths

SYMBOLS = ' abcdefghijklmnopqrstuvwxyz'
TOL = 1e-8
SIMPLEX = 1e-10
COLUMNS = ('live', 'saved', 'tree', 'pair', 'mix')


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_filter(scores, prior, losses):
    """Independently restart the F00054 filter at each 129-character row."""
    for i, (a, b) in enumerate(zip(losses['Live'], losses['Saved'], strict=True)):
        neural = np.column_stack([a, b])
        p = two_paths.filter_prior(neural)
        np.testing.assert_allclose(p, prior[i], rtol=0., atol=1e-12)
        pair = two_paths.mix_loss(neural, p)[7:]
        mix = two_paths.mix_loss(np.column_stack([scores['Tree'][i], pair]), .25)
        np.testing.assert_allclose(pair, scores['Pair'][i], rtol=0., atol=1e-11)
        np.testing.assert_allclose(mix, scores['Mix'][i], rtol=0., atol=1e-11)


def verify_export(html, blob, models):
    body = html.read_text(encoding='utf-8')
    payload = json.loads(body.split('id="weights">', 1)[1].split('</script>', 1)[0])
    check(b64decode(payload['tree'], validate=True) == blob, 'Different embedded count table')
    for key, model in models.items():
        raw = b64decode(payload[key], validate=True)
        params = dict(model.named_parameters())
        data = np.frombuffer(raw, dtype='<f4')
        i = 0
        for name, shape in payload['layout']:
            tensor = params.pop(name)
            check(list(tensor.shape) == shape, 'Mismatched shape')
            actual = data[i:i+tensor.numel()].reshape(shape)
            expected = tensor.numpy().astype('<f4')
            check(actual.tobytes() == expected.tobytes(), 'Changed tensor '+name)
            i += tensor.numel()
        check(not params and i == len(data) == 562176, 'Missing or additional tensors')
    return {key: sha256(b64decode(payload[key])).hexdigest() for key in ('tree', 'Live', 'Saved')}


def reference_tree(levels, prefix):
    """Encode forward from each literal ending and apply scalar smoothing."""
    p = np.full(27, 1/27)
    lookups = []
    for d, keys, starts, words in levels:
        if d > len(prefix):
            break
        code = 0
        for c in prefix[len(prefix)-d:]:
            code = code*27 + SYMBOLS.index(c)
        index = bisect_left(keys, np.uint64(code))
        if index == len(keys) or int(keys[index]) != code:
            lookups.append(None)
            continue
        counts = [0]*27
        for w in words[starts[index]:starts[index+1]].tolist():
            n, c = divmod(w, 32)
            counts[c] = n
        mass = 8*sum(n > 0 for n in counts)
        p = (np.array(counts) + p*mass)/(sum(counts)+mass)
        lookups.append(counts)
    return p, lookups


@torch.inference_mode()
def branches(models, batch):
    """Use original PyTorch modules with a causal mask and per-prefix softmax."""
    raw = torch.tensor(batch[:, :128], dtype=torch.long)
    result = []
    for key in ('Live', 'Saved'):
        model = models[key]
        check(next(model.parameters()).dtype == torch.float64 and not model.training, 'Need eval double')
        logits = model(raw)[0]
        result.append(logits[:, :, list(SYMBOLS.encode())].softmax(-1).numpy())
    return result


def compare_answers(prompts, actual, levels, live, saved):
    worst = {k: 0. for k in (*COLUMNS, 'prior', 'posterior', 'normalization')}
    counts = Counter()
    for r, (text, row) in enumerate(zip(prompts, actual, strict=True)):
        p = .5
        check(len(row) == len(text) == 128, 'Missing prefixes')
        for t, record in enumerate(row):
            a, b = live[r, t], saved[r, t]
            if t:
                c = SYMBOLS.index(text[t])
                old = np.array([1-p, p])*np.array([live[r, t-1, c], saved[r, t-1, c]])
                posterior = old[1]/old.sum()
                error = abs(float(record['posterior']-posterior))
                check(error <= TOL, 'Wrong posterior')
                worst['posterior'] = max(worst['posterior'], error)
                p = (255*posterior + (1-posterior))/256
                counts['posteriors'] += 1
            else:
                check(record['posterior'] is None and record['prior'] == .5, 'Initial evidence leak')
            distance = abs(float(record['prior']-p))
            check(distance <= TOL, 'Incorrect next weight')
            worst['prior'] = max(worst['prior'], distance)
            tree, path = reference_tree(levels, text[:t+1])
            check(path == record['counts'], f'Different suffix votes {r}/{t}')
            counts['lookups'] += len(path)
            counts['matches'] += sum(step is not None for step in path)
            counts['prefixes'] += 1
            counts['short'] += int(t < 7)
            pair = p*b + (1-p)*a
            for name, target in zip(COLUMNS, (a, b, tree, pair, (3*tree+pair)/4), strict=True):
                values = np.asarray(record[name], dtype=np.float64)
                check(values.shape == (27,) and np.isfinite(values).all()
                      and values.min() >= 0 and values.max() <= 1, 'Invalid distribution')
                for v in (target, values):
                    residual = abs(math.fsum(v)-1)
                    worst['normalization'] = max(worst['normalization'], residual)
                    check(residual <= SIMPLEX, 'Wrong probability mass')
                err = float(np.max(np.abs(values-target)))
                worst[name] = max(worst[name], err)
                check(err <= TOL, (name, r, t, err))
                counts['probabilities'] += 27
                counts['distributions'] += 1
                top, second = np.sort(target)[-2:][::-1]
                if top-second > 2*TOL:
                    counts['decisive'] += 1
                    check(target.argmax() == values.argmax(), 'Wrong unique winner')
                else:
                    counts['near_ties'] += 1
                if target.argmax() != values.argmax():
                    counts['top_differences'] += 1
    return dict(counts=dict(counts), max_abs=worst)


def audit(node, html, tree, models, tests, report):
    weights = verify_export(html, tree, models)
    samples = np.vstack([rows[[0, -1]] for rows in tests.values()])
    prompts = [row[:128].tobytes().decode('ascii') for row in samples]
    command = Path(__file__).with_name('try_model_cli.js')
    process = subprocess.run([node, str(command), str(html), '--audit'], input=json.dumps(prompts),
                             text=True, capture_output=True, timeout=120)
    check(process.returncode == 0, process.stderr[-1000:])
    got = json.loads(process.stdout)
    a, b = branches(models, samples)
    result = compare_answers(prompts, got, list(packed_counts.levels(tree)), a, b)
    result.update(prompt_hashes=[sha256(x.encode()).hexdigest() for x in prompts],
                  weights=weights, rows=sum(len(rows) for rows in tests.values()),
                  filter_steps=sum(len(rows)*128 for rows in tests.values()),
                  targets=sum(p['targets'] for p in report['probes'].values()),
                  tolerance=TOL, simplex=SIMPLEX, passed=True)
    check(result['targets'] == 185856 and result['counts']['prefixes'] == 1024, 'Incorrect coverage')
    return result
