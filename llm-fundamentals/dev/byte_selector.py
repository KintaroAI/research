"""F00029. Choose one archived Transformer per byte with a causal pair table."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import tiny_experts as te
import two_paths as paths

RULES = ('full', 'letters', 'layout')


def checked(folder, name):
    checks = dict(reversed(line.split()) for line in (folder / 'SHA256SUMS').read_text().splitlines())
    raw = (folder / name).read_bytes()
    if te.digest(raw) != checks[name]:
        raise ValueError(f'Archive checksum mismatch for {name}')
    return raw


def classes(rule):
    if rule == 'full':
        return np.arange(256), 256
    if rule == 'letters':
        result = np.full(256, -1)
        result[65:91] = result[97:123] = np.arange(26)
        return result, 26
    if rule == 'layout':
        code = np.arange(256)
        code[65:91], code[97:123] = 65, 97
        _, mapping = np.unique(code, return_inverse=True)
        return mapping, 206
    raise ValueError(rule)


def raw_counts(blocks):
    """Never create an edge from the end of one sampled block to the next."""
    pairs = 256 * blocks[:, :-1].astype(np.int32) + blocks[:, 1:]
    return np.bincount(pairs.ravel(), minlength=256**2).reshape(256, 256)


def collapse(counts, rule):
    mapping, n = classes(rule)
    keep = np.flatnonzero(mapping >= 0)
    out = np.zeros((n, n), dtype=np.int64)
    idx = mapping[keep]
    np.add.at(out, (idx[:, None], idx), counts[np.ix_(keep, keep)])
    return out


def likelihoods(counts):
    # Two smoothed, normalized successor distributions. Last axis is the source.
    freq = counts.astype(float) + 1
    return freq / freq.sum(axis=1, keepdims=True)


def choose(raw, rule, prob):
    mapping, _ = classes(rule)
    codes = mapping[np.frombuffer(b'\n' + raw, np.uint8)]
    left, right = codes[:-1], codes[1:]
    valid = (left >= 0) & (right >= 0)
    cost = np.zeros((len(raw), 2))
    cost[valid] = -np.log2(prob[left[valid], right[valid]])
    prior = paths.filter_prior(cost)
    return prior, int(valid.sum())


def verify_online(raw, rule, counts, prior):
    """Independent scalar recursion in probability space, deciding before observing."""
    mapping, n = classes(rule)
    totals = counts.sum(axis=1) + n
    state = .5
    left = mapping[10]
    for i, target in enumerate(raw):
        if abs(state - prior[i]) > 1e-11 or (state > .5) != (prior[i] > .5):
            raise ValueError(f'Prior mismatch on {rule} at position {i}')
        right = mapping[target]
        if min(left, right) >= 0:
            a = (1 - state) * (int(counts[left, right, 0])+1) / int(totals[left, 0])
            b = state * (int(counts[left, right, 1])+1) / int(totals[left, 1])
            state = b / (a+b)
        state = ((1-state) + 255*state) / 256
        left = right


def repeat_spans(raw, starts, texts, domain):
    """Find all maximal >=128-byte matches to either fresh slice, including unaligned ones.

    Every such match contains an aligned 64-byte training substring. Verify each
    seed match byte for byte and extend in both directions. Endpoints are exclusive.
    """
    index = {}
    for name, text in zip('AB', texts):
        for i in range(len(text)-63):
            index.setdefault(text[i:i+64], []).append((name, text, i))
    found = set()
    for k in range(0, len(raw)-63, 64):
        for name, text, i in index.get(raw[k:k+64], ()):
            left, right = 0, 64
            while min(i, k) > left and text[i-left-1] == raw[k-left-1]:
                left += 1
            while i+right < len(text) and k+right < len(raw) and text[i+right] == raw[k+right]:
                right += 1
            if left + right >= te.T:
                found.add((name, i-left, i+right, k-left, k+right))
    rows = []
    for name, a, b, lo, hi in sorted(found):
        # Only wholly included batches of 128 successive targets are counted here.
        blocks = starts[(starts+1 >= lo) & (starts+te.T < hi)]
        rows.append(dict(train=domain, train_span=[lo, hi], probe=name, fresh_span=[a, b],
                         sampled_target_starts=(blocks+1).tolist()))
    return rows


def merged_ranges(spans):
    result = {'A': [], 'B': []}
    for match in sorted(spans, key=lambda x: x['fresh_span']):
        ranges = result[match['probe']]
        start, end = match['fresh_span']
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = max(end, ranges[-1][1])
        else:
            ranges.append([start, end])
    return result


def keep_targets(labels, ranges):
    keep = np.ones(len(labels), dtype=bool)
    for i, name in enumerate('AB'):
        pos = np.flatnonzero(labels == i)
        for start, end in ranges[name]:
            keep[pos[start:end]] = False
    return keep


def fit(train_dir, texts, verify):
    parent = json.loads(checked(train_dir, 'summary.json'))
    train, _, meta = te.read_data('cpu')
    order = te.streams(train)
    if (parent['data'] != meta or parent['seed'] != te.SEED or parent['suite'] != 'small'
            or parent['order'] != {k: te.digest(t.numpy().tobytes()) for k, t in order.items()}):
        raise ValueError('F00022 corpus or schedule mismatch')
    by_rule = {key: [] for key in RULES}
    spans = []
    for domain in 'AB':
        starts = order[domain].numpy().reshape(-1)
        blocks = train[domain].numpy()[starts[:, None] + np.arange(te.T + 1)]
        counts = raw_counts(blocks)
        if counts.sum() != len(starts)*te.T:
            raise ValueError('Training block mismatch')
        spans.extend(repeat_spans(train[domain].numpy().tobytes(), starts, texts, domain))
        for rule in RULES:
            table = collapse(counts, rule)
            if verify:
                mapping, n = classes(rule)
                ids = mapping[blocks]
                left, right = ids[:, :-1], ids[:, 1:]
                mask = (left >= 0) & (right >= 0)
                direct = np.bincount(n*left[mask] + right[mask], minlength=n*n)
                np.testing.assert_array_equal(direct.reshape(n, n), table)
            by_rule[rule].append(table)
    return {key: np.stack(value, axis=-1) for key, value in by_rule.items()}, parent, spans


def traffic(route, labels):
    age = paths.ages(labels)
    changes = np.flatnonzero(route[1:] != route[:-1]) + 1
    boundaries = np.flatnonzero(age == 0)[1:]
    valid = np.arange(len(route)) >= (boundaries[0] if len(boundaries) else len(route))
    bins = []
    match = route == labels
    for lo, hi in ((0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, len(route))):
        mask = valid & (age >= lo) & (age < hi)
        bins.append(dict(start=lo, n=int(mask.sum()), correct=paths.mean(match[mask])))
    return dict(match=paths.mean(match), changes=len(changes),
                within=int((age[changes] > 0).sum()), by_age=bins)


def work(route, context=te.T):
    """One live cache. A switch at position j within a block needs j past tokens."""
    changes = np.flatnonzero(route[1:] != route[:-1]) + 1
    extra = int((changes % context).sum())
    return dict(requested=1, extra=extra, positions_per_byte=1 + extra/len(route))


def score(cost, labels, route, verify):
    v = cost[np.arange(len(labels)), route]
    if verify:
        direct = np.where(route == 0, cost[:, 0], cost[:, 1])
        np.testing.assert_array_equal(direct, v)
    return dict(A=paths.mean(v[labels == 0]), B=paths.mean(v[labels == 1]), all=paths.mean(v))


def sensitivity(cost, labels, routes, exact, keep):
    """Remove matching *targets* from the means. Leave every context and choice intact."""
    vals = dict(old=cost[:, 0], final=cost[:, 1], half=paths.mix_loss(cost, .5),
                filter=paths.mix_loss(cost, paths.filter_prior(cost)))
    for name, choice in dict(hard=exact, source=labels, window=paths.window_choice(cost),
                             **routes).items():
        vals[name] = np.where(choice, cost[:, 1], cost[:, 0])
    return dict(n=int(keep.sum()), scores={
        k: dict(A=paths.mean(v[keep & (labels == 0)]), B=paths.mean(v[keep & (labels == 1)]),
                all=paths.mean(v[keep])) for k, v in vals.items()})


def gates(rows, rule):
    tests = []
    for order in 'AB':
        s = rows['512-'+order]['scores']
        tests.append(dict(fixed=s['half']['all']-s[rule]['all'] >= .05,
                          source=all(s[rule][k]-s['source'][k] <= .15 for k in 'AB'),
                          hard=s[rule]['all']-s['hard']['all'] <= .03))
    return dict(quality=all(t['fixed'] and t['source'] for t in tests),
                close_to_hard=all(t['hard'] for t in tests))


def packed(arr):
    return base64.b64encode(np.packbits(arr)).decode('ascii')


def experiment(train_dir, source, verify=False):
    f25 = json.loads(checked(source, 'summary.json'))
    texts = paths.fresh_texts()
    if [te.digest(x) for x in texts] != f25['text_hashes']:
        raise ValueError('F00025 open texts mismatch')
    tables, parent, spans = fit(train_dir, texts, verify)
    result = dict(order=parent['order'], train_data=parent['data'], texts=f25['text_hashes'],
                  tables={}, families={key: dict(rows={}) for key in paths.FAMILIES}, streams={})
    ranges = merged_ranges(spans)
    result['repeat_audit'] = dict(matches=spans, excluded=ranges)
    probs = {}
    for key, table in tables.items():
        probs[key] = likelihoods(table)
        result['tables'][key] = dict(classes=len(table), counts=table.sum(axis=(0, 1)).tolist(),
                                     sha256=te.digest(table.tobytes()))
    for key, (raw, labels) in paths.streams(texts):
        routes, evidence = {}, {}
        for rule in RULES:
            prior, evidence[rule] = choose(raw, rule, probs[rule])
            if verify:
                verify_online(raw, rule, tables[rule], prior)
            routes[rule] = (prior > .5).astype(np.uint8)
        # Only here do we introduce true labels and the large model losses.
        result['streams'][key] = dict(evidence=evidence, starts=np.flatnonzero(
            paths.ages(labels) == 0).tolist(), first=int(labels[0]),
            trace={k: packed(v) for k, v in routes.items()})
        for family in paths.FAMILIES:
            content = checked(source, f'{family}-{key}.npy')
            cost = np.load(BytesIO(content), allow_pickle=False)
            if cost.shape != (len(raw), 2) or not np.isfinite(cost).all() or np.any(cost < 0):
                raise ValueError('Invalid cached losses')
            row = dict(paths.assess(cost, labels), stream=te.digest(raw))
            if row != f25['families'][family]['rows'][key]:
                raise ValueError('F00025 score mismatch')
            exact = (paths.filter_prior(cost) > .5).astype(np.uint8)
            if row['traffic']['hard'] != traffic(exact, labels):
                raise ValueError('Traffic accounting mismatch')
            row['exact_trace'] = packed(exact)
            row['sensitivity'] = sensitivity(cost, labels, routes, exact, keep_targets(labels, ranges))
            row['work'] = {k: dict(requested=2, extra=0, positions_per_byte=2)
                           for k in ('half', 'window', 'filter', 'hard')}
            for name, route in dict(old=np.zeros(len(raw)), final=np.ones(len(raw)),
                                    source=labels, **routes).items():
                row['work'][name] = work(route)
                if name in RULES:
                    row['scores'][name] = score(cost, labels, route, verify)
                    row['traffic'][name] = traffic(route, labels)
                    row['traffic'][name]['same_as_hard'] = paths.mean(route == exact)
            result['families'][family]['rows'][key] = row
    for data in result['families'].values():
        audit = {k: r['sensitivity'] for k, r in data['rows'].items()}
        keys = (*RULES, 'hard', 'filter', 'window', 'source')
        data['gates'] = {k: gates(data['rows'], k) for k in keys}
        data['sensitivity_gates'] = {k: gates(audit, k) for k in keys}
        if paths.gate(audit) != data['sensitivity_gates']['filter']['quality']:
            raise ValueError('F00025 sensitivity decision mismatch')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'verify', 'page'])
    for key in ('train', 'source', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'page':
        template = Path(__file__).with_suffix('.html.in').read_text()
        result = json.loads((args.out/'summary.json').read_text())
        text = json.dumps(result, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
        (args.out/'comparison.html').write_text(template.replace('__REPORT__', text))
        return
    verify = args.action == 'verify'
    report = experiment(args.train, args.source, verify)
    if verify:
        if report != json.loads((args.out/'summary.json').read_text()):
            raise ValueError('Failed independent verification')
        print('Verified all source arrays, pair counts, prior probabilities, choices and scores')
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        te.save_json(args.out, report)
        for name, data in report['families'].items():
            print(name, data['gates'])


if __name__ == '__main__':
    main()
