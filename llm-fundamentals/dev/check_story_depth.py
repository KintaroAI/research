"""F146. Audit saved checkpoints, input streams and matched-budget decisions.

No training imports or reruns. The BF16 pass reuses Reader. A separate CPU
implementation checks a complete FP64 window for each architecture. Times and
intermediate validation scores can only be audited from the saved records.
"""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from crossed import Reader

# F143 imports tiny_experts, which changes CUBLAS_WORKSPACE_CONFIG on import.
with patch.dict(os.environ):
    import verify_crossed as f143


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00134-story-depth.json'
STORIES = HERE/'data/tinystories/TinyStories_all_data'
PRIMARY = ('Dense', 'Cross')
ARMS = PRIMARY + ('Tree', 'Exact', 'Local', 'Small')
SEEDS = (1461, 1462)
T, B, STEPS = 2048, 8, 100_000
SPLITS = {'validation': (256, [0]), 'report': (4096, [49]), 'train': (B*STEPS, range(2, 49))}
TIMES = range(60, 361, 60)
VALIDATION = [0, 500, 1200, 3000, 6000, *range(10_000, STEPS+1, 10_000)]
MARGIN = .05


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rebuild(seen, shards, rows, files):
    """Hash the prefix only, but reserve the entire last document for this split."""
    remaining = 1 + T*rows
    used = duplicates = empty = 0
    h = sha256()
    for i in files:
        path = STORIES/f'data{i:02d}.json'
        raw = path.read_bytes()
        shards[path.name] = sha256(raw).hexdigest()
        for record in json.loads(raw):
            text = record['story'].strip()
            if not text:
                empty += 1
                continue
            normalized = ' '.join(text.split()).casefold().encode('utf-8')
            key = sha256(normalized).digest()
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            part = ((b'\n\n' if used else b'') + text.encode('utf-8'))[:remaining]
            h.update(part)
            remaining -= len(part)
            used += 1
            if not remaining:
                return dict(used=used, duplicates=duplicates, empty=empty, sha=h.hexdigest(),
                            rows=rows, nbytes=1+T*rows)
    raise ValueError(f'Insufficient source data for {rows} rows')


def transitions(raw):
    # A two-byte big-endian integer starting at every input byte encodes (x, y).
    pairs = np.ndarray((len(raw)-1,), dtype='>u2', buffer=raw, strides=(1,))
    counts = np.zeros(65536, dtype=np.int64)
    for i in range(0, len(pairs), 2**22):
        counts += np.bincount(pairs[i:i+2**22], minlength=len(counts))
    require(counts.sum() == len(raw)-1, 'bigram denominator')
    return counts.reshape(256, 256)


def corpus(cache):
    """Compare raw sources, a new derivation, the manifest and actual cached bytes."""
    manifest = json.loads((cache/'manifest.json').read_text())
    sources, seen, reserved = {}, set(), set()
    held, counts = {}, {}
    require(manifest['code'] == digest(HERE/'story_corpus.py'), 'corpus code changed')
    for name, (rows, files) in SPLITS.items():
        split = rebuild(seen, sources, rows, files)
        require(split == manifest[name], f'{name} derivation changed: {split}')
        raw = np.memmap(cache/f'{name}.bin', dtype=np.uint8, mode='r')
        require(len(raw) == split['nbytes'] and sha256(raw).hexdigest() == split['sha'],
                f'{name} cache mismatch')
        targets = np.asarray(raw[1:]).reshape(rows, T)
        require(reserved.isdisjoint(y.tobytes() for y in targets), f'{name} target overlap')
        counts[name] = transitions(raw)
        if name != 'train':
            reserved.update(y.tobytes() for y in targets)
            inputs = np.asarray(raw[:-1]).reshape(rows, T)
            held[name] = tuple(torch.tensor(a, dtype=torch.long) for a in (inputs, targets))
        print(name, split['used'], 'unique stories', split['sha'])
    require(sources == manifest['shards'], 'source checksums changed')
    smoothed = counts['train'] + .5
    bits = np.log2(smoothed.sum(1, keepdims=True)) - np.log2(smoothed)
    bigram = float((bits*counts['report']).sum()/counts['report'].sum())
    require(0 < bigram < 5, 'bigram control')
    return held, dict(**manifest, bigram=bigram, overlaps=0)


def draw_sha(seed):
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(STEPS*B, generator=gen).numpy().astype('<i8', copy=False)
    require(np.all(np.bincount(order, minlength=STEPS*B) == 1), 'repeated train positions')
    return sha256(order.reshape(STEPS, B)).hexdigest()


def check_record(row, arm, seed, draw, bigram):
    label = f'{arm}-{seed}'
    require((row['arm'], row['seed'], row['params']) == (arm, seed, f143.parameters(arm)),
            f'{label} wrong identity or shape')
    require(row['draw_sha'] == draw, f'{label} training order')
    elapsed = row['elapsed']
    require(len(elapsed) == STEPS//100 and all(0 < t < math.inf for t in elapsed)
            and all(a < b for a, b in zip(elapsed, elapsed[1:])), f'{label} timing trace')
    trace = np.asarray(row['trace'])
    require(trace.shape == (len(elapsed), 2) and np.isfinite(trace).all(),
            f'{label} loss or gradient trace')
    validation = row['validation']
    require([m['step'] for m in validation] == VALIDATION, f'{label} validation schedule')
    require(validation[VALIDATION.index(10_000)]['bpb'] <= bigram, f'{label} 10k stop')
    for m in [*validation, *row['clock'].values(), row['final']]:
        require(0 < m['bpb'] < math.inf and 0 < m['edge'] < math.inf
                and 0 <= m['accuracy'] <= 1, f'{label} invalid scores')
    final = row['final']
    require(final['step'] == STEPS and final['seconds'] == elapsed[-1], f'{label} final budget')
    require(row['clock'].keys() <= set(map(str, TIMES)), f'{label} unexpected clock')
    eligible = set()
    for seconds in TIMES:
        i = bisect_left(elapsed, seconds)
        step = (i+1)*100
        snap = row['clock'].get(str(seconds))
        if step > 70_000:
            require(snap is None, f'{label} recorded {seconds}s after decay began')
            continue
        require(snap and snap['step'] == step and snap['seconds'] == elapsed[i],
                f'{label} missing or incorrect first crossing of {seconds}s')
        if elapsed[i] <= seconds+2:
            eligible.add(seconds)
    milestone = next((dict(step=v['step'], seconds=elapsed[v['step']//100-1] if v['step'] else 0,
                           bpb=v['bpb']) for v in validation if v['bpb'] <= 1.5), None)
    return eligible, milestone


def load_model(path, arm):
    state = torch.load(path, map_location='cpu', weights_only=True)
    require({k: tuple(p.shape) for k, p in state.items()} == f143.shapes(arm), f'{path} shapes')
    require(all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in state.values()),
            f'{path} invalid parameters')
    model = Reader('Cross' if arm == 'Exact' else arm).eval()
    if arm == 'Exact':
        model.kind = 'dense'
    model.load_state_dict(state)
    return model


@torch.no_grad()
def fp64_check(model, arm, tokens, erase=False):
    """Use F143's independent softmax and block-diagonal weight implementation."""
    model.double()
    # F143 used one argument for both channel wiring and context. Separate
    # them for Exact (Cross permutations, dense attention) and erased Tree.
    context = 'Local' if erase else ('Dense' if arm == 'Exact' else arm)
    wiring = 'Cross' if arm == 'Exact' else arm
    attention = f143.attention
    with patch.object(f143, 'attention', lambda z, _: attention(z, context)):
        expected = f143.reference(tokens, model.state_dict(), wiring)
    actual = model(tokens[None], erase=erase)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
    model.float()
    return float((actual-expected).abs().max())


@torch.no_grad()
def score(model, data, saved, erase=False):
    x, y = data
    losses, correct, finite = [], [], []
    for i in range(0, len(x), B):
        batch, target = x[i:i+B], y[i:i+B]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(batch, erase=erase)
            if not i:
                cuts = x.new_tensor([1, 127, 128, 129, 256, 1024, 1537, 2047])
                keep = torch.arange(T, device=x.device) < cuts[:, None]
                modified = model(torch.where(keep, batch, 255-batch), erase=erase)
                require(torch.equal(logits[keep], modified[keep]), 'noncausal checkpoint')
                require(not torch.equal(logits[~keep], modified[~keep]), 'insensitive edit')
        ce = F.cross_entropy(logits.float().reshape(-1, 256), target.reshape(-1), reduction='none')
        if not i:
            # Compare the FP32 scorer with log partition minus target logit.
            z = logits.double()
            nats = torch.logsumexp(z, -1) - z.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(ce.double(), nats.flatten(), atol=2e-6, rtol=1e-6)
        losses.append(ce.view(B, T))
        correct.append((logits.argmax(-1) == target).sum(-1))
        finite.append(torch.isfinite(logits).all())
    bits = torch.cat(losses).cpu().numpy().astype(np.float64)/math.log(2)
    hits = torch.cat(correct).cpu().numpy()
    require(bits.shape == (len(x), T) and np.isfinite(bits).all()
            and torch.stack(finite).all(), 'invalid byte scores')
    edge = bits[:, np.arange(T) % 128 < 16]
    stats = dict(bpb=float(bits.mean()), edge=float(edge.mean()), accuracy=float(hits.sum()/bits.size))
    for k in (['bpb'] if erase else stats):
        np.testing.assert_allclose(stats[k], saved[k], rtol=0, atol=1e-9, err_msg=k)
    rows = dict(bpb=bits.mean(1), edge=edge.mean(1), accuracy=hits/T)
    return stats, rows


def paired(dense, cross, dense_rows, cross_rows):
    # Resample fixed, nonoverlapping blocks. Subtract first so both arms
    # and both budgets use identical positions in every resample.
    diff = cross_rows['bpb'] - dense_rows['bpb']
    require(diff.shape == (4096,), 'paired row count')
    blocks = diff.reshape(-1, 32).mean(1)
    rng = np.random.default_rng(146)
    trials = rng.choice(blocks, size=(2000, len(blocks))).mean(1)
    delta = {key: cross[key]-dense[key] for key in ('bpb', 'edge', 'accuracy', 'bytes')}
    for k in ('bpb', 'edge', 'accuracy'):
        np.testing.assert_allclose((cross_rows[k]-dense_rows[k]).mean(), delta[k],
                                   rtol=0, atol=1e-12, err_msg='paired '+k)
    return dict(**delta, ci95=np.quantile(trials, [.025, .975]).tolist(),
                within_margin=cross['bpb'] <= dense['bpb'] + MARGIN)


def audit_fit(out, row, clock, data, sample):
    arm, seed = row['arm'], row['seed']
    label = f'{arm}-{seed}'
    fit, rows = {}, {}
    erase = arm in ('Cross', 'Tree')
    snapshots = {'final': row['final']}
    if clock is not None:
        snapshots[str(clock)] = row['clock'][str(clock)]
    for suffix, saved in snapshots.items():
        key = 'final' if suffix == 'final' else 'clock'
        path = out/f'{label}-{suffix}.pt'
        model = load_model(path, arm)
        if key == 'final' and sample is not None:
            fit['fp64_error'] = fp64_check(model, arm, sample)
            if erase:
                fit['erased_fp64_error'] = fp64_check(model, arm, sample, erase=True)
        model.cuda()
        stats, rows[key] = score(model, data['report'], saved)
        fit[key] = dict(**stats, step=saved['step'], bytes=saved['step']*T*B,
                        seconds=saved['seconds'], checkpoint_sha=digest(path))
        print(label, suffix, stats)
        if key == 'final':
            fit['validation'], _ = score(model, data['validation'], row['validation'][-1])
            if erase:
                fit['erased'], rows['erased'] = score(model, data['report'],
                                                      {'bpb': saved['erased_bpb']}, erase=True)
                fit['erased_delta'] = fit['erased']['bpb'] - stats['bpb']
    return fit, rows


def preflight(setup, manifest, draws):
    """Check the registered evidence. The training measurements are not rerun."""
    spec = json.loads(SPEC.read_text())
    require(digest(SPEC) == setup['spec_sha256'] and
            digest(SPEC.with_suffix('.md')) == spec['plan_sha256'], 'plan or spec changed')
    source = {k: digest(HERE/f'{k}.py') for k in
              ('crossed', 'crossed_graph', 'story_corpus', 'story_depth')}
    require(source == setup['source'], 'training source changed')
    require(draws == setup['draws'], 'unexpected draw hashes')
    data = setup['corpus']
    require(all(data[key] == val for key, val in manifest.items() if key != 'bigram')
            and data['shift_errors'] == 0, 'setup data mismatch')
    np.testing.assert_allclose(data['bigram'], manifest['bigram'], atol=1e-12, rtol=0)
    for arm in ARMS:
        checks = setup['fits'][arm]
        losses = np.array(checks['losses'])
        require(losses.shape == (8, 2) and np.isfinite(losses).all()
                and 0 <= checks['relative'] < .02 and checks['errors'] == 0
                and len(checks['future']) >= 3 and all(0 <= v <= 1e-5 for v in checks['future']),
                f'{arm} setup evidence')
        torch.manual_seed(SEEDS[0])
        model = Reader('Cross' if arm == 'Exact' else arm)
        initial = torch.cat([p.detach().ravel() for p in model.parameters()])
        require(sha256(initial.numpy()).hexdigest() == checks['initial'], f'{arm} initial weights')
    observations = {(o['metric'], o['group']): o for o in setup['observations']}
    for rule in spec['input'] + spec['control'] + spec['measurement']:
        key = rule['metric'], rule['group']
        obs = observations[key]
        value, limit = obs['value'], rule['limit']
        passed = {'==': value == limit, '<': value < limit, '<=': value <= limit}[rule['op']]
        require(obs['count'] >= rule['min_count'] and passed, f'failed preflight {key}')


def audit(out, cache, partial):
    setup = json.loads((out/'setup.json').read_text())
    require(setup['torch'] == torch.__version__ and setup['gpu'] == torch.cuda.get_device_name(),
            'training and audit environments differ')
    draws = {str(s): draw_sha(s) for s in SEEDS}
    records, eligible, milestones = {}, {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            label = f'{arm}-{seed}'
            path = out/f'{label}.json'
            if not path.is_file():
                require(partial or arm not in PRIMARY, f'{label} missing primary fit')
                continue
            row = records[label] = json.loads(path.read_text())
            require(row['source'] == setup['source'], f'{label} changed training code')
            eligible[label], milestones[label] = check_record(
                row, arm, seed, draws[str(seed)], setup['corpus']['bigram'])
    require(records, 'no completed fits')
    held, manifest = corpus(cache)
    preflight(setup, manifest, draws)
    sample = held['report'][0][0]
    data = {k: (x.cuda(), y.cuda()) for k, (x, y) in held.items()}
    checked, fits, pairs, rows = set(), {}, {}, {}
    for seed in SEEDS:
        dense, cross = [f'{a}-{seed}' for a in PRIMARY]
        complete = dense in records and cross in records
        clock = None
        if complete:
            clock = max(eligible[dense] & eligible[cross], default=None)
            require(partial or clock is not None, f'{seed} no eligible matched clock')
        for arm in ARMS:
            label = f'{arm}-{seed}'
            if label not in records:
                continue
            match = clock if clock in eligible[label] else None
            fit, rows[label] = audit_fit(out, records[label], match, data,
                                         None if arm in checked else sample)
            checked.add(arm)
            fit['milestone'] = milestones[label]
            fit['eligible_seconds'] = sorted(eligible[label])
            fits[label] = fit
        if complete:
            pair = dict(seconds=clock)
            for key in ('final', 'clock'):
                if key == 'final' or clock is not None:
                    pair[key] = paired(fits[dense][key], fits[cross][key],
                                       rows[dense][key], rows[cross][key])
            pairs[str(seed)] = pair
            print(seed, 'Cross minus Dense', pair)
    close = {}
    for key in ('final', 'clock'):
        tests = [p[key]['within_margin'] for p in pairs.values() if key in p]
        close[key] = all(tests) if len(tests) == len(SEEDS) else None
    return dict(fits=fits, pairs=pairs, close=close, margin=MARGIN,
                bootstrap=dict(seed=146, samples=2000, block_rows=32, percentile=[2.5, 97.5]),
                report_targets=SPLITS['report'][0]*T, edge_targets=SPLITS['report'][0]*T//8,
                setup_sha=digest(out/'setup.json'), corpus=manifest, draws=draws, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--partial', action='store_true', help='allow missing primary fits or clocks')
    args = parser.parse_args()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = audit(args.out, args.cache, args.partial)
    payload = json.dumps(result, allow_nan=False, default=np.ndarray.tolist)
    (args.out/'verified.json').write_text(payload+'\n')
    print('Audited', len(result['fits']), 'fits. Cross within margin:', result['close'])


if __name__ == '__main__':
    main()
