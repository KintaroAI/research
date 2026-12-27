"""F96. Scheduled vs surprise-triggered copies, scored before any return practice."""
import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import dream_check as exam
import parent_returns as returns
import return_access as access
import smaller_shifts as shifts
import third_branch as fork
from third_branch import bg, cold, pair, slow, st, te

CLOCKS = (16, 32, 64, 128)
N = 512
MARGIN = .03
SEED = 2701
DRAW = 2915
H = fork.HAZARD


def route(bits, prior):
    """Return target losses and one extra prior after the final target."""
    bits = bits.reshape(-1, len(prior))
    assert np.isfinite(bits).all() and bits.min() >= 0 and abs(sum(prior)-1) < 1e-12
    if len(prior) == 3:
        loss, w = fork.three(np.vstack([bits, np.zeros(3)]), prior)
        return loss[:-1], w
    assert len(prior) == 2
    ratios = np.exp2(bits[:, 1] - bits[:, 0])
    weights = np.empty(len(bits)+1)
    p = prior[1]
    for i, r in enumerate(ratios.tolist()):
        weights[i] = p
        p = H + (1-2*H)*p/(p + (1-p)*r)
    weights[-1] = p
    return st.win.tp.mix_loss(bits, weights[:-1]), np.column_stack([1-weights, weights])


def check_source(base):
    data = (base/'summary.json').read_bytes()
    assert te.digest(data) == exam.FINGERPRINTS['base']
    return json.loads(data)


def recover(base, out, key):
    """Reconstruct F64's missing token-level posterior and its earlier S-control start."""
    original = check_source(base)
    out.mkdir(exist_ok=True, parents=True)
    if (out/f'{key}-prefix.npz').exists():
        raise FileExistsError('Already recovered this order')
    te.configure()
    initial, fresh, _, meta = cold.training(SEED)
    assert meta == original['data']
    saved = torch.load(base/f'{key}-fork.pt', map_location='cpu', weights_only=True)
    nets, opts, steps = cold.rc.restore(saved)
    lag = steps[0]-cold.ROWS
    assert lag == 16
    raw, chosen = [], []
    for i, row in enumerate(cold.sequence(key, initial, fresh), 1):
        if i <= lag:
            continue
        cost, who = st.fit(nets, opts, steps, row[None])
        raw.append(cost)
        chosen.append(who)
        if i == cold.END-1024:
            torch.save(fork.model_state(nets, opts, steps), out/f'{key}-earlier.pt')
        if i % 1024 == 0:
            print('F64 recovery', key, i, steps, flush=True)
    got = st.make_trace(torch.stack(raw), chosen)
    with np.load(base/f'{key}-winner.npz') as old:
        for name in got:
            np.testing.assert_array_equal(got[name], old[name])
    winner = torch.load(base/f'{key}-winner.pt', map_location='cpu', weights_only=True)
    slow.compare(fork.model_state(nets, opts, steps), winner)
    bits = fork.logits_cost(torch.stack(raw))
    assert bits.shape == (8176, te.T, 2)
    _, weights = route(bits, [.5, .5])
    np.savez(out/f'{key}-prefix.npz', prior=weights[-1], earlier=weights[-1-1024*te.T],
             bits=bits, hashes=[te.model_hash(n) for n in nets])
    print('Restored', key, weights[-1], weights[-1-1024*te.T], flush=True)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('recover', 'run', 'page'))
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--order', choices=('SG','GS'), default='SG')
    args = p.parse_args()
    if args.action == 'recover':
        recover(args.base, args.out, args.order)
    elif args.action == 'run':
        run(args.base, args.out)
    else:
        from early_branch_page import page
        page(args.out)


def decision(generated, incoming, fixed=False, cutoff=MARGIN):
    method = 'replace_' if fixed else 'without_'
    if incoming[method+'copy']-incoming['all'] <= MARGIN:
        return 'release'
    if max(x[method+'parent']-x['all'] for x in generated) > cutoff:
        return 'keep'
    return 'replace'


def merged(prior, parent):
    weights = prior[:2].copy()
    weights[parent] += prior[2]
    return weights


def snapshot(models):
    return deepcopy(fork.model_state(*models))


def fingerprints(models):
    nets, opts, steps = models
    pair.clocks(opts, steps)
    digests = []
    for opt in opts:
        state = opt.state_dict()
        arrays = [tensor.cpu().numpy().tobytes() for row in state['state'].values()
                  for tensor in row.values()]
        digests.append(te.digest(repr(state['param_groups']).encode()+b''.join(arrays)))
    return dict(models=[te.model_hash(n) for n in nets], optimizers=digests, steps=list(steps))


@torch.inference_mode()
def predict(nets, rows):
    bits = torch.cat([torch.stack([st.sv.predict(n, x) for n in nets], dim=1)
                      for x in rows.split(32)])
    return fork.logits_cost(bits)


def read(nets, tests, record, prefix):
    scores = {}
    for k, rows in tests.items():
        x = predict(nets, rows)
        record[prefix+'_'+k] = x
        assert len(x) == len(rows)*te.T
        scores[k] = float(route(x, np.full(len(nets), 1/len(nets)))[0].mean())
    return scores


def assessed(bits, prior, parent, runs=None):
    if runs is None:
        runs = access.compare(bits, prior, parent)
    means = {name:float(loss.mean()) for name,(loss,_) in runs.items()}
    means.update(parent=float(bits[:,parent].mean()), copy=float(bits[:,2].mean()))
    return means


def incoming(raw, weights, parent):
    last = raw.reshape(-1, 3)[-16*te.T:]
    assert len(last) == 16*te.T
    return assessed(last, weights[-1-len(last)], parent)


def review(nets, samples, parent, raw, weights, tests, record, clock):
    t = 't'+str(clock)
    generated = np.stack([predict(nets, rows) for rows in samples])
    record[t+'_generated'] = generated
    gen = [assessed(x, fork.split_prior(.5, parent), parent) for x in generated]
    inc = incoming(raw, weights, parent)
    return dict(generated=gen, incoming=inc, action=decision(gen, inc),
                fixed=decision(gen, inc, fixed=True), strict=decision(gen, inc, cutoff=.15),
                probes=read(nets, tests, record, t))


def tick(models, row):
    nets, opts, steps = models
    assert len(nets) == 2 and all(n.embed.weight.requires_grad for n in nets)
    cost, which = st.fit(nets, opts, steps, row[None])
    cold.rate(opts[which], steps[which])
    return fork.logits_cost(cost), which


def starts(prefix):
    return {(phase-prefix-1) % N + 1:f'p{phase}' for phase in (0,64)}


def shared(models, rows, prior, prefix, tests, ret):
    gate = bg.Gate()
    for x in prefix:
        gate.observe(x)
    assert gate.first is None
    record = dict(prior=prior, rows=rows.cpu().numpy().astype('uint8'),
                  return_row=ret[0].cpu().numpy().astype('uint8'))
    initial = read(models[0], tests, record, 'initial')
    result = dict(initial=initial, origin=fingerprints(models), alarm=None, forks={})
    losses, choices, forks = [], [], {}
    schedule = starts(len(prefix))
    for i, row in enumerate(rows, 1):
        raw, who = tick(models, row)
        losses.append(raw)
        choices.append(who)
        gate.observe(raw.mean(0).min())
        triggers = [schedule[i]] if i in schedule else []
        if gate.first == gate.step:
            result['alarm'] = i
            triggers.append('alarm')
        for trigger in triggers:
            assert i >= 4 and i + CLOCKS[-1] < N, 'Insufficient time for trial'
            parent = int(np.stack(losses[-4:]).sum((0,1)).argmin())
            forks[trigger] = i, parent, snapshot(models)
    bits = np.stack(losses)
    online, weights = route(bits, prior)
    r = predict(models[0], ret)
    record.update(bits=bits, choice=np.array(choices), ret=r, priors=weights, online=online)
    result['shared'] = dict(online=float(online.mean()),
                            probes=read(models[0], tests, record, 'final'),
                            state=fingerprints(models), **{'return':float(route(r, weights[-1])[0].mean())})
    return result, record, forks


def forked(state, parent):
    nets, opts, steps = returns.restore(state, SEED)
    fork.clone_from(nets, opts, steps, parent)
    nets[parent].requires_grad_(False)
    assert all(not p.requires_grad for p in nets[parent].parameters())
    return nets, opts, steps


def train_copy(models, row, parent):
    # Preserve original tie order. Only the two moving learners enter fit.
    indices = [0,1]
    indices[parent] = 2
    moving = tuple([group[i] for i in indices] for group in models)
    cost, who = tick(moving, row)
    models[2][indices[who]] += 1
    frozen = predict([models[0][parent]], row[None])
    bits = np.column_stack([cost, cost[:,parent]])
    bits[:,parent] = frozen[:,0]
    return bits, who


def deploy(action, state, parent, rows, ret, tests, prior, before, record):
    selected = state[:2]
    if action == 'replace':
        selected[parent] = state[2]
    else:
        assert action == 'release'
    models = returns.restore(selected, SEED)
    values, chosen = zip(*(tick(models, row) for row in rows))
    bits = np.stack(values)
    loss, weights = route(bits, merged(prior, parent))
    r = predict(models[0], ret)
    record.update(deployed_bits=bits, deployed_ret=r, deployed_choice=np.array(chosen),
                  deployed_priors=weights)
    return dict(online=float(np.concatenate([before, loss]).mean()),
                probes=read(models[0], tests, record, 'deployed'), state=fingerprints(models),
                **{'return':float(route(r, weights[-1])[0].mean())})


def trial(spec, data, baseline, rows, tests, ret, path):
    at, parent, state = spec
    models = forked(state, parent)
    nets = models[0]
    source = fingerprints(models)
    with torch.inference_mode():
        samples = torch.stack([exam.sample(net, DRAW) for net in nets[:2]])
    assert samples.shape == (2,64,129)
    prior = np.array(fork.split_prior(data['priors'][at*te.T,1], parent))
    record = dict(prior=prior, samples=samples.cpu().numpy().astype('uint8'))
    points, raw, recipients = {}, [], []
    for clock, row in enumerate(rows[at:], 1):
        costs, who = train_copy(models, row, parent)
        raw.append(costs)
        recipients.append(2 if who == parent else who)
        if clock in CLOCKS:
            values = np.stack(raw)
            _, w = route(values, prior)
            point = review(nets, samples, parent, values, w, tests, record, clock)
            point['state'] = fingerprints(models)
            points[str(clock)] = point
            if clock == CLOCKS[-1]:
                trial_state = snapshot(models)
            print(path.name, clock, point['action'],
                  'P', round(max(v['without_parent']-v['all'] for v in point['generated']),5),
                  'C', round(point['incoming']['without_copy']-point['incoming']['all'],5), flush=True)
    bits = np.stack(raw)
    np.testing.assert_array_equal(bits[0,:,parent], bits[0,:,2])
    move = [0,1]
    move[parent] = 2
    np.testing.assert_array_equal(bits[:,:,move], data['bits'][at:])
    np.testing.assert_array_equal(recipients, np.asarray(move)[data['choice'][at:]])
    end = fingerprints(models)
    for field in end:
        assert [end[field][j] for j in move] == baseline['state'][field]
        assert all(x[field][parent] == source[field][parent] for x in
                   [end, *(p['state'] for p in points.values())])
    slow.compare(fork.model_state(*models)[parent], state[parent])

    loss, weights = route(bits, prior)
    r = predict(nets, ret)
    checks, runs = access.first_return(r, weights[-1], parent)
    record.update(bits=bits, priors=weights, online=loss, ret=r, choice=np.array(recipients))
    for k,(cost, w) in runs.items():
        record['return_loss_'+k], record['return_prior_'+k] = cost, w
    full = np.r_[data['online'][:at*te.T], loss]
    final = dict(online=float(full.mean()), incoming=incoming(bits, weights, parent),
                 access=checks, probes=read(nets, tests, record, 'final'), state=end,
                 **{'return':assessed(r, weights[-1], parent, runs)})
    action = points['128']['action']
    if action == 'keep':
        deployed = dict(online=final['online'], probes=final['probes'], state=end,
                        **{'return':final['return']['all']})
    else:
        stop = at+128
        deployed = deploy(action, trial_state, parent, rows[stop:], ret, tests,
                          weights[128*te.T], full[:stop*te.T], record)
        if action == 'replace':
            assert deployed['state'] == baseline['state']
    assert all(np.isfinite(x).all() for x in record.values())
    np.savez(path, **record)
    return dict(at=at, parent=parent, source=source, points=points, final=final, deployed=deployed,
                extra_predictions=(N-at)*te.T, exam_samples=2*64*128)


def outcome(case, probes):
    old = max(probes[k]-case['initial'][k] for k in shifts.OLD)
    gap = probes['H'] - case['shared']['probes']['H'] if 'H' in probes else None
    return old, gap


def primary(case):
    path = case['forks']['p0']
    old, gap = outcome(case, path['deployed']['probes'])
    useful = path['final']['return']['without_parent'] - path['final']['return']['all'] > MARGIN
    return (old <= MARGIN and gap <= MARGIN) or (useful and any(
        p['action']=='keep' for p in path['points'].values()))


def one_order(key, base, out, raw, tests, fresh, ret):
    with np.load(out/f'{key}-prefix.npz') as history:
        priors = {'S':history['earlier'], 'H':history['prior']}
    prefix = bg.read(base, key)
    assert len(prefix) == 8176
    result = {}
    for name in ('io','ae','H','S'):
        started = time.monotonic()
        if name == 'S':
            start = out/f'{key}-earlier.pt'
            rows, probes = fresh['S'][512:], {k:v for k,v in tests.items() if k != 'H'}
        else:
            start = base/f'{key}-winner.pt'
            rows, probes, _ = shifts.prepare(raw, tests, name)
        assert rows.shape == (512,129) and ret.shape == (1,129)
        state = torch.load(start, map_location='cpu', weights_only=True)
        models = returns.restore(state, SEED)
        prior = priors['S' if name == 'S' else 'H']
        case, data, specs = shared(models, rows, prior, prefix[:-1024] if name=='S' else prefix, probes, ret)
        np.savez(out/f'{key}-{name}.npz', **data)
        print(key, name, 'alarm', case['alarm'], 'sharing', outcome(case, case['shared']['probes']), flush=True)
        for trigger, spec in specs.items():
            path = out/f'{key}-{name}-{trigger}.npz'
            item = trial(spec, data, case['shared'], rows, probes, ret, path)
            case['forks'][trigger] = item
            print(path.name, 'deployed', outcome(case, item['deployed']['probes']),
                  'return', item['final']['access']['without_parent'], flush=True)
        case['elapsed_seconds'] = time.monotonic()-started
        result[name] = case
        (out/f'{key}-{name}.json').write_text(json.dumps(case, indent=2, allow_nan=False)+'\n')
    return result


def run(base, out):
    te.configure()
    check_source(base)
    if (out/'summary.json').exists():
        raise FileExistsError('Choose a fresh output directory')
    raw, tests, _, meta = pair.data(SEED)
    fresh, _, _ = pair.ex.corpus()
    fresh = {'S':torch.tensor(fresh['S'], device='cuda', dtype=torch.long)}
    g, source = returns.stories()
    ret = g[:1].cuda()
    report = dict(orders={}, data=meta, first_return=source, seed=SEED, draw=DRAW,
                  script=te.digest(Path(__file__).read_bytes()), device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), base=exam.FINGERPRINTS['base'])
    for key in ('SG','GS'):
        if not (out/f'{key}-prefix.npz').exists():
            recover(base, out, key)
        cases = one_order(key, base, out, raw, tests, fresh, ret)
        report['orders'][key] = cases
        if key == 'SG':
            report['confirm'] = any(primary(cases[k]) for k in ('io','ae'))
        if not report['confirm']:
            break
    te.save_json(out, report)


if __name__ == '__main__':
    cli()
