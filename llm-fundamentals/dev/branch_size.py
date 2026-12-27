"""F00097. Same training assignments, varying only the writable branch."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn

import parent_returns
from smaller_shifts import OLD, N, rows_bytes
from third_branch import pair, te

SEED = 2701
CONDITIONS = ('H', 'io', 'reverse')
POINTS = (16, 32, 64, 128, N)
RATES = dict(map=(.01, .03), vectors=(.001, .003), last=(.0001, .0003), full=(.0001, .0003))
SYMBOLS = b' abcdefghijklmnopqrstuvwxyz'
PRIOR = (.25, .50, .25)  # G specialist, other original, new branch
LOG2 = math.log(2.)
LIMIT = .03


def transform(text, name):
    if name == 'reverse':
        return b' '.join(w[::-1] for w in text.split(b' '))
    if name == 'io':
        return text.translate(bytes.maketrans(b'io', b'oi'))
    assert name == 'H'
    return text


def inputs(args):
    raw = {k: (getattr(args, k) / 'summary.json').read_bytes() for k in ('base', 'shifts', 'returns')}
    base, shifts, returns = map(json.loads, raw.values())
    assert base['seed'] == shifts['seed'] == SEED
    assert returns['source']['base'] == shifts['sources']['64']['summary.json'] == te.digest(raw['base'])
    for order in ('SG', 'GS'):
        filename = order + '-winner.pt'
        assert te.digest((args.base / filename).read_bytes()) == shifts['sources']['64'][filename]
    mt = pair.ex.mt
    train, probe, meta = mt.corpora()
    _, old, extra = pair.ex.corpus()
    assert meta == extra['base'] == base['data']['base']
    g, fresh = parent_returns.stories()
    assert fresh == {k: returns['data'][k] for k in fresh}
    fixed = {k: torch.tensor(rows, device='cuda', dtype=torch.long) for k, rows in old.items()}
    fixed['G'] = g[:1].cuda()
    starts = te.starts(len(train['H']), pair.ROWS // te.BATCH, SEED + 2).flatten()
    assert torch.equal(starts.sort().values, torch.arange(0, mt.TRAIN - 1, te.T))
    datasets, checks = {}, {}
    for key in CONDITIONS:
        t, h = [transform(v['H'], key) for v in (train, probe)]
        assert transform(t, key) == train['H'] and transform(h, key) == probe['H']
        assert set(t + h) == set(SYMBOLS)
        seen = dict(S=train['S'], G=train['G'], incoming=t)
        assert not mt.matches(h, seen)
        assert not mt.matches(rows_bytes(fixed['G']), dict(incoming=t, held=h))
        for label in OLD:
            check_text = probe[label[-1]] if label.startswith('old') else old[label].tobytes()
            assert not mt.matches(check_text, {'incoming': t})
        data = torch.tensor(list(t))[starts[:N, None] + torch.arange(te.T + 1)].cuda()
        test = torch.tensor(list(h)).unfold(0, te.T + 1, te.T).contiguous().cuda()
        assert test.shape == data.shape == (N, te.T + 1)
        datasets[key] = dict(train=data, H=test)
        canon = datasets['H']['train']
        checks[key] = dict(train=te.digest(rows_bytes(data)), probe=te.digest(rows_bytes(test)),
                           targets=int((data[:, 1:] != canon[:, 1:]).sum()),
                           contexts=int((data[:, 0] != canon[:, 0]).sum()))
        if key != 'reverse':
            assert checks[key] == shifts['data'][key]
    return base, fixed, datasets, dict(archives={k: te.digest(v) for k, v in raw.items()},
                                     inputs=checks, first_G=te.digest(rows_bytes(fixed['G'])))


class Branch(nn.Module):
    """Only the private tensors appear in the optimizer or the saved snapshots."""
    def __init__(self, source, mode):
        super().__init__()
        self.net = deepcopy(source).requires_grad_(False)
        if mode == 'map':
            self.register_buffer('symbols', torch.tensor(list(SYMBOLS), device=source.pos.device))
            self.mapping = nn.Parameter(torch.eye(len(SYMBOLS), device=source.pos.device))
        else:
            assert mode in ('vectors', 'last', 'full')
            for name, p in self.net.named_parameters():
                p.requires_grad_(mode == 'full' or (mode == 'vectors' and p.ndim == 1)
                                 or (mode == 'last' and name.startswith('last.')))

    def private(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def forward(self, ids):
        if not hasattr(self, 'mapping'):
            return self.net(ids)[0]
        weight = self.net.embed.weight
        updated = self.mapping @ weight[self.symbols]
        tied = torch.index_copy(weight, 0, self.symbols, updated)
        return torch.func.functional_call(self.net, {'embed.weight': tied}, (ids,))[0]


def losses(model, rows):
    logits = model(rows[:, :-1])
    return te.losses(logits if isinstance(model, Branch) else logits[0], rows[:, 1:])


@torch.no_grad()
def evaluate(model, rows):
    raw = torch.cat([losses(model, b) for b in rows.split(32)])
    cost = raw.cpu().numpy().astype(np.float64) / LOG2
    assert cost.shape == (rows.shape[0] * te.T,) and np.all(np.isfinite(cost)) and cost.min() >= 0
    return cost


def route(g, other, child, prior=PRIOR):
    """Three-slot causal filter. Evidence before the switch pays for this target."""
    assert g.shape == other.shape == child.shape
    p, q, r = prior
    h = 1 / 512
    scale = 1 - 3*h
    costs = np.empty(len(g))
    for i, (a, b, c) in enumerate(zip(*(np.exp2(-v).tolist() for v in (g, other, child)), strict=True)):
        a, b, c = p*a, q*b, r*c
        prob = a+b+c
        assert 0 < prob <= 1+1e-12
        costs[i] = -math.log2(prob)
        s = scale/prob
        p, q, r = s*a+h, s*b+h, s*c+h
    assert min(p, q, r) > 0 and abs(p+q+r-1) < 1e-12
    return costs, (p, q, r)


def fixed_losses(nets, rows):
    return {k: tuple(evaluate(net, v) for net in nets) for k, v in rows.items()}


def inverse_check(parent, ordinary, swapped):
    model = Branch(parent, 'map')
    order = [SYMBOLS.index(x) for x in transform(SYMBOLS, 'io')]
    with torch.no_grad():
        model.mapping.copy_(model.mapping[order])
    result = {}
    for k in ordinary:
        a, b = evaluate(parent, ordinary[k]), evaluate(model, swapped[k])
        assert abs(a.mean()-b.mean()) < .0001
        result[k] = dict(plain=float(a.mean()), inverse=float(b.mean()),
                         max_diff=float(np.abs(a-b).max()))
    return result


def tensors_hash(named):
    acc = hashlib.sha256()
    for name, v in named:
        acc.update(name.encode())
        acc.update(v.detach().cpu().contiguous().numpy().tobytes())
    return acc.hexdigest()


def opt_tensors(opt):
    for i, states in enumerate(opt.state.values()):
        for key, v in states.items():
            yield f'{i}/{key}', v


def train(parent, mode, train_rows):
    """Two independent rate trials to 128. Only the winner continues."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    trials = []
    for rate in RATES[mode]:
        branch = Branch(parent, mode)
        params = branch.private()
        opt = torch.optim.AdamW(list(params.values()), lr=rate)
        frozen = [(k, p) for k, p in branch.named_parameters() if not p.requires_grad]
        assert not opt.state and tensors_hash(frozen) == tensors_hash(
            [('net.'+k, p) for k, p in parent.named_parameters() if 'net.'+k not in params])
        trials.append(dict(rate=rate, branch=branch, opt=opt, losses=[], states={},
                           frozen=frozen, initial=tensors_hash(frozen)))
    for lo, hi in ((0, 128), (128, N)):
        for trial in (trials if lo == 0 else [chosen]):
            model, opt = trial['branch'], trial['opt']
            params = model.private()
            for i, row in enumerate(train_rows[lo:hi], lo+1):
                opt.zero_grad(set_to_none=True)
                raw = losses(model, row[None])
                trial['losses'].append(raw.detach())
                raw.mean().backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
                opt.step()
                if i in POINTS:
                    trial['states'][str(i)] = {k: v.detach().cpu().clone() for k, v in params.items()}
            assert tensors_hash(trial['frozen']) == trial['initial']
            assert all(int(state['step']) == hi for state in opt.state.values())
            trial['bits'] = torch.cat(trial['losses']).cpu().double().numpy() / LOG2
            assert np.isfinite(trial['bits']).all()
        if lo == 0:
            means = [float(x['bits'].mean()) for x in trials]
            chosen = trials[int(means[1] < means[0])]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    opt = chosen['opt']
    meta = dict(params=sum(v.numel() for v in chosen['branch'].private().values()),
                optimizer_bytes=sum(v.nbytes for _, v in opt_tensors(opt)),
                optimizer_hash=tensors_hash(opt_tensors(opt)), seconds=elapsed,
                rate=chosen['rate'], rates=RATES[mode], prefix_means=means)
    return meta, chosen['states'], chosen['bits'], np.stack([x['bits'][:128*te.T] for x in trials])


def score(parent, mode, rows, frozen, old_control, states, online):
    # None denotes routing alone. The third probability slot mirrors the frozen parent.
    model = Branch(parent, mode) if mode else None
    routed, prior = route(*frozen['train'], online)
    scores = {}
    for i in POINTS:
        if mode:
            with torch.no_grad():
                for k, param in model.private().items():
                    param.copy_(states[str(i)][k])
        metrics = {}
        for name in (*OLD, 'H'):
            child = evaluate(model, rows[name]) if mode else frozen[name][0]
            mixed = route(*frozen[name], child)[0]
            metrics[name] = dict(assigned=float(child.mean()), routed=float(mixed.mean()))
        old = {k: metrics[k]['routed']-old_control[k] for k in OLD}
        scores[str(i)] = dict(probes=metrics, old=old, worst=max(old.values()),
                              online=float(online[:i*te.T].mean()), routed=float(routed[:i*te.T].mean()))
    g = evaluate(model, rows['G']) if mode else frozen['G'][0]
    result = route(*frozen['G'], g, prior=prior)[0]
    return dict(points=scores, return_prior=prior, first_return=float(result.mean()))


def decide(arms):
    end = {k: v['points']['512'] for k, v in arms.items()}
    held = {k: v['probes']['H']['assigned'] for k, v in end.items()}
    gain = held['fixed']-held['full']
    valid = gain > LIMIT and end['full']['worst'] <= LIMIT
    ok = [k for k in end if valid and held[k]-held['full'] <= LIMIT
          and end[k]['online']-end['full']['online'] <= LIMIT and end[k]['worst'] <= LIMIT]
    return dict(gain=gain, valid=valid, eligible=ok,
                smallest=min(ok, key=lambda k: arms[k]['params']) if ok else None)


def confirm(results):
    return any(r['decision']['smallest'] in ('map', 'vectors', 'last')
               for k, r in results.items() if k != 'H')


def experiment(args):
    te.configure()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('Use an empty output directory')
    started = time.perf_counter()
    base, common, cases, inputs_meta = inputs(args)
    print('F64, F87, F89 inputs matched', inputs_meta, flush=True)
    run = dict(seed=SEED, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               script=te.digest(Path(__file__).read_bytes()), sources=inputs_meta, orders={})
    for order, specialist in [('SG', 0), ('GS', 1)]:
        if order == 'GS' and not confirm(run['orders']['SG']['conditions']):
            break
        nets, opts, steps = pair.restore(args.base/(order+'-winner.pt'),
                                         base['arms'][order]['winner'], SEED)
        for net in nets:
            net.requires_grad_(False)

        def hashes():
            return [(te.model_hash(m), tensors_hash(opt_tensors(o))) for m, o in zip(nets, opts, strict=True)]

        original = hashes()
        pair_order = nets[specialist], nets[1-specialist]
        parent = pair_order[0]
        static = fixed_losses(pair_order, common)
        old_control = {k: float(route(*static[k], static[k][0])[0].mean()) for k in OLD}
        reference = base['arms'][order]['winner']['probes'][str(pair.cold.END)]
        for k in OLD:
            roles = ('live', 'saved') if specialist == 0 else ('saved', 'live')
            for role, v in zip(roles, static[k], strict=True):
                assert abs(reference[k][role]-v.mean()) < 1e-5
        inv = inverse_check(parent, cases['H'], cases['io'])
        data = dict(control=old_control, inverse=inv, originals=original, conditions={})
        run['orders'][order] = data
        for condition, changing in cases.items():
            rows = {**common, **changing}
            frozen = {**static, **fixed_losses(pair_order, changing)}
            arms, saved = {}, {}
            for mode in ('fixed', *RATES):
                if mode == 'fixed':
                    meta = dict(params=0, optimizer_bytes=0, seconds=0., rate=None)
                    states, online = {}, frozen['train'][0]
                else:
                    meta, states, online, prefix = train(parent, mode, rows['train'])
                    saved[mode] = dict(states=states, online=torch.from_numpy(online), prefix=torch.from_numpy(prefix))
                scores = score(parent, None if mode == 'fixed' else mode, rows, frozen,
                               old_control, states, online)
                arms[mode] = dict(**scores, **meta)
                assert hashes() == original
                pair.clocks(opts, steps)
                point = scores['points']['512']
                print(order, condition, mode, meta['rate'], point['online'], point['probes']['H']['assigned'],
                      point['worst'], scores['first_return'], flush=True)
            decision = decide(arms)
            filename = f'{order}-{condition}.pt'
            torch.save(saved, args.out/filename)
            data['conditions'][condition] = dict(arms=arms, decision=decision, file=filename,
                                                 sha256=te.digest((args.out/filename).read_bytes()))
            print(order, condition, decision, flush=True)
    run['seconds'] = time.perf_counter()-started
    te.save_json(args.out, run)
    print('Done', run['seconds'], flush=True)


def cli(actions):
    parser = argparse.ArgumentParser()
    if actions:
        parser.add_argument('action', choices=actions)
    for name in ('base', 'shifts', 'returns', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    return parser.parse_args()


if __name__ == '__main__':
    args = cli(['run', 'page'])
    if args.action == 'run':
        experiment(args)
    else:
        from branch_size_page import render
        render(args.out)
