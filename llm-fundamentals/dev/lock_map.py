"""F99. Learn a tied character permutation, then separate translation from story adaptation."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import branch_size as bs
from branch_size import LIMIT, LOG2, N, OLD, SEED, SYMBOLS, pair, te

mt = pair.ex.mt
POINTS = (16, 32, 64, 128, 144, 160, 256, 512)
READS = (128, 144, 160)
LOCK = READS[-1]
MODES = ('fixed', 'exact', 'map', 'lock', 'adapt', 'full')
CASES = ('H', 'io', 'rs')
WIDTH = te.T + 1
F64 = {
    'summary.json': '26e1d7f2d387e9fc31b991079a36805cee2b7cbb12f9904aa4840163956f525b',
    'SG-winner.pt': '00f0a94cb4ee6bdae0ec036fd1d6ae879b7890d6ce33ffd251ebc18e95894a28',
    'GS-winner.pt': 'f5df22c8a40917151ea36aebd52975046ff13ab22ebddee69a9ccaf98bb77e5e',
}


def spell(raw, key):
    assert key in CASES
    letters = key.encode()
    return raw.translate(bytes.maketrans(letters, letters[::-1]))


def oracle(key):
    return [SYMBOLS.index(x) for x in spell(SYMBOLS, key)]


def windows(shard, first, tag, count, seed):
    """One excerpt per distinct source row, no padding or cross-document windows."""
    rng = np.random.default_rng(seed)
    selected, starts = [], []
    for i in range(first, first + 5000):
        if shard[i]['source'] != mt.TAGS[tag]:
            continue
        text = mt.normalize(shard[i]['story'])
        if len(text) < WIDTH:
            continue
        offset = int(rng.integers(len(text) - WIDTH + 1))
        starts.append([i, offset])
        selected.append(text[offset:offset + WIDTH])
        if len(selected) == count:
            break
    assert len(selected) == count
    return b''.join(selected), dict(first=first, seed=seed, starts=starts)


def tensor(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, WIDTH).long().cuda()


def inputs(args):
    files = {k: te.digest((args.base / k).read_bytes()) for k in F64}
    assert files == F64
    base = json.loads((args.base / 'summary.json').read_text())
    train, probe, meta = mt.corpora()
    earlier, old, extra = pair.ex.corpus()
    assert base['seed'] == SEED and meta == extra['base'] == base['data']['base']
    seen = {label + k: v for label, split in [('train', train), ('probe', probe)]
            for k, v in split.items()}
    for i, k in enumerate('SG'):
        ix = np.random.default_rng(2740+i).permutation(pair.ex.ROWS).argsort()
        seen['visit'+k] = earlier[k][ix].tobytes()
        assert te.digest(seen['visit'+k]) == pair.ex.CHECK[k]
        seen['end'+k] = old['end-'+k].tobytes()
    shard = json.loads(mt.read('data03'))
    # Include the source pools for previous fresh returns, before any slicing.
    for tag in mt.TAGS.values():
        seen[tag] = b' '.join(mt.normalize(r['story']) for r in shard[15000:35000] if r['source'] == tag)
    incoming, a = windows(shard, 35000, 'H', N, 2919)
    held, b = windows(shard, 40000, 'H', N, 2920)
    returns, c = windows(shard, 45000, 'G', 32, 2921)
    common = {k: torch.tensor(v, device='cuda', dtype=torch.long) for k, v in old.items()}
    common['G'] = tensor(returns)
    checks, cases = {}, {}
    for key in CASES:
        data, test = spell(incoming, key), spell(held, key)
        assert spell(data, key) == incoming and spell(test, key) == held
        assert set(data + test) == set(SYMBOLS)
        pair.ex.verify(key, data, seen)
        pair.ex.verify(key, test, {**seen, key: data})
        cases[key] = dict(train=tensor(data), H=tensor(test))
        checks[key] = dict(train=te.digest(data), H=te.digest(test),
                           targets=int((cases[key]['train'][:, 1:] != cases['H']['train'][:, 1:]).sum()))
    all_h = {key + name: spell(raw, key) for key in CASES for name, raw in [('in', incoming), ('out', held)]}
    pair.ex.verify('returns', returns, {**seen, **all_h})
    info = dict(files=files, shard=meta['raw']['data03'], train=a, H=b, G=c,
                checks=checks, returns=te.digest(returns))
    return base, common, cases, info


def choose_lock(states, frozen, continuous):
    """Only three checkpoints and the last 64 completed excerpts are visible."""
    assert len(frozen) == len(continuous) == LOCK*te.T
    readings = [states[str(i)]['mapping'].argmax(1).tolist() for i in READS]
    chosen = readings[-1]
    identity = list(range(len(SYMBOLS)))
    stable = all(read == chosen for read in readings) and sorted(chosen) == identity
    gain = float((frozen[-64*te.T:] - continuous[-64*te.T:]).mean())
    accepted = stable and (chosen != identity or gain <= LIMIT)
    return dict(accepted=accepted, permutation=chosen, readings=readings, gain=gain)


@torch.no_grad()
def translated(parent, permutation, adapt):
    """Materialize the 27 stored indices in a working copy of the tied embedding."""
    assert sorted(permutation) == list(range(len(SYMBOLS)))
    branch = bs.Branch(parent, 'vectors')
    weight = branch.net.embed.weight
    weight[list(SYMBOLS)] = parent.embed.weight[[SYMBOLS[i] for i in permutation]]
    return branch if adapt else branch.requires_grad_(False)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Trial:
    """One rate trial. Only private values are archived at checkpoints."""
    def __init__(self, branch, rate, permutation=None):
        self.rate, self.branch = rate, branch
        self.permutation = permutation
        self.params = branch.private()
        self.opt = torch.optim.AdamW(self.params.values(), lr=rate)
        self.frozen = [(k, p) for k, p in branch.named_parameters() if not p.requires_grad]
        self.initial = bs.tensors_hash(self.frozen)
        self.states, self.trace = {}, []

    def snapshot(self, i):
        state = {k: v.detach().cpu().clone() for k, v in self.params.items()}
        if self.permutation is not None:
            state['permutation'] = self.permutation
        self.states[str(i)] = state

    def advance(self, rows, start):
        for i, row in enumerate(rows, start + 1):
            self.opt.zero_grad(set_to_none=True)
            raw = bs.losses(self.branch, row[None])
            self.trace.append(raw.detach())
            raw.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.params.values(), 1., error_if_nonfinite=True)
            self.opt.step()
            if i in POINTS:
                self.snapshot(i)
        assert bs.tensors_hash(self.frozen) == self.initial
        assert all(int(s['step']) == len(self.trace) for s in self.opt.state.values())
        cost = torch.cat(self.trace).cpu().double() / LOG2
        assert torch.isfinite(cost).all() and cost.min() >= 0.
        return cost

    def opt_bytes(self):
        return sum(v.nbytes for _, v in bs.opt_tensors(self.opt))


def storage(state, optimizer_bytes, updates, seconds):
    return dict(params=sum(v.numel() for v in state.values() if v.is_floating_point()),
                private_bytes=sum(v.nbytes for v in state.values()), optimizer_bytes=optimizer_bytes,
                updates=updates, seconds=seconds)


def train(parent, mode, rows, frozen):
    """Select at 128, read at 160, and keep a continuous trajectory to 512."""
    start = now()
    trials = [Trial(bs.Branch(parent, mode), rate) for rate in bs.RATES[mode]]
    prefix = torch.stack([t.advance(rows[:128], 0) for t in trials])
    means = prefix.mean(1)
    winner = trials[int(means.argmin())]
    del trials
    through_lock = winner.advance(rows[128:LOCK], 128)
    lock = None
    if mode == 'map':
        lock = choose_lock(winner.states, frozen[:LOCK*te.T], through_lock.numpy())
    prefix_time = now()-start
    online = winner.advance(rows[LOCK:], LOCK)
    meta = storage(winner.states[str(N)], winner.opt_bytes(), N+128, now()-start)
    meta.update(prefix_seconds=prefix_time, prefix_means=means.tolist(), rate=winner.rate)
    return dict(states=winner.states, online=online, prefix=prefix), meta, lock


def project(parent, rows, lock, continuous, meta, adapt):
    """Same pre-decision trajectory for the two ways of using an accepted lock."""
    if not lock['accepted']:
        return continuous, meta
    start = now()
    permutation = torch.tensor(lock['permutation'], dtype=torch.uint8)
    branch = translated(parent, lock['permutation'], adapt)
    states = {k: v for k, v in continuous['states'].items() if int(k) < LOCK}
    if adapt:
        trial = Trial(branch, .003, permutation)
        trial.snapshot(LOCK)
        suffix = trial.advance(rows[LOCK:], LOCK)
        states.update(trial.states)
        opt_bytes = trial.opt_bytes()
    else:
        state = dict(permutation=permutation)
        states.update({str(i): state for i in POINTS if i >= LOCK})
        suffix = torch.from_numpy(bs.evaluate(branch, rows[LOCK:]))
        opt_bytes = 0
    online = torch.cat((continuous['online'][:LOCK*te.T], suffix))
    info = storage(states[str(N)], opt_bytes, (N if adapt else LOCK)+128,
                   meta['prefix_seconds'] + now()-start)
    return dict(states=states, online=online), info


def control(parent, rows, frozen, permutation=None):
    start = now()
    if permutation is None:
        state, cost = {}, frozen
    else:
        state = dict(permutation=torch.tensor(permutation, dtype=torch.uint8))
        cost = bs.evaluate(translated(parent, permutation, False), rows)
    record = dict(online=torch.from_numpy(cost), states={str(i): state for i in POINTS})
    return record, storage(state, 0, 0, now()-start)


@torch.no_grad()
def restore(parent, state):
    if not state:
        return parent
    if 'permutation' in state:
        branch = translated(parent, state['permutation'].tolist(), len(state) > 1)
    else:
        branch = bs.Branch(parent, 'map' if 'mapping' in state else 'full')
    assert branch.private().keys() == state.keys() - {'permutation'}
    for name, p in branch.private().items():
        p.copy_(state[name])
    return branch


def first_returns(costs, prior):
    """Counterfactual first visits. Carry H evidence, restart for each distinct excerpt."""
    series = (cost.reshape(-1, te.T) for cost in costs)
    return [float(bs.route(*row, prior=prior)[0].mean()) for row in zip(*series, strict=True)]


def score(parent, rows, frozen, baseline, archive, cache):
    online = archive['online'].numpy()
    mixed, prior = bs.route(*frozen['train'], online)
    points = {}
    for i in POINTS:
        state = archive['states'][str(i)]
        # Shared snapshots, including the identical pre-fork prefix, need only one readout.
        if id(state) not in cache:
            branch = restore(parent, state)
            probes = {}
            for k in (*OLD, 'H'):
                child = bs.evaluate(branch, rows[k]) if state else frozen[k][0]
                routed = bs.route(*frozen[k], child)[0]
                probes[k] = dict(assigned=float(child.mean()), routed=float(routed.mean()))
            cache[id(state)] = probes
        probes = cache[id(state)]
        old = {k: probes[k]['routed']-baseline[k] for k in OLD}
        points[str(i)] = dict(probes=probes, old=old, worst=max(old.values()),
                              online=float(online[:i*te.T].mean()), routed=float(mixed[:i*te.T].mean()))
    child = bs.evaluate(restore(parent, archive['states'][str(N)]), rows['G'])
    return dict(points=points, return_prior=prior,
                first_return=first_returns((*frozen['G'], child), prior),
                assigned_return=child.reshape(-1, te.T).mean(1).tolist())


def decide(arms, accepted):
    end = {k: v['points'][str(N)] for k, v in arms.items()}
    held = {k: v['probes']['H']['assigned'] for k, v in end.items()}
    gain = held['fixed']-held['full']
    valid = gain > LIMIT and end['full']['worst'] <= LIMIT
    candidates = ('map', 'lock', 'adapt', 'full') if accepted else ('map', 'full')
    ok = [k for k in candidates if valid and held[k]-held['full'] <= LIMIT
          and end[k]['online']-end['full']['online'] <= LIMIT and end[k]['worst'] <= LIMIT]
    costs = {k: np.array(v['first_return'])-arms['fixed']['first_return'] for k, v in arms.items()}
    return dict(valid=valid, gain=gain, eligible=ok,
                smallest=min(ok, key=lambda k: arms[k]['private_bytes'], default=None),
                access={k: float(v.mean()) for k, v in costs.items()},
                above={k: int((v > LIMIT).sum()) for k, v in costs.items()})


def run_case(parent, rows, frozen, plain, baseline, key):
    data, meta, cache, arms = {}, {}, {}, {}
    data['fixed'], meta['fixed'] = control(parent, rows['train'], frozen['train'][0])
    data['exact'], meta['exact'] = control(parent, rows['train'], None, oracle(key))
    exact = restore(parent, data['exact']['states'][str(N)])
    errors = dict(train=float(np.abs(data['exact']['online'].numpy()-plain['train'][0]).max()),
                  H=float(np.abs(bs.evaluate(exact, rows['H'])-plain['H'][0]).max()))
    assert max(errors.values()) < .0001
    data['map'], meta['map'], lock = train(parent, 'map', rows['train'], frozen['train'][0])
    print('Decision at 160', lock, flush=True)
    for mode in ('lock', 'adapt'):
        data[mode], meta[mode] = project(parent, rows['train'], lock, data['map'],
                                         meta['map'], mode == 'adapt')
    data['full'], meta['full'], _ = train(parent, 'full', rows['train'], frozen['train'][0])
    for mode in MODES:
        scores = score(parent, rows, frozen, baseline, data[mode], cache)
        arms[mode] = {**meta[mode], **scores}
        point = scores['points'][str(N)]
        print(mode, point['online'], point['probes']['H']['assigned'],
              np.mean(scores['first_return']), flush=True)
    decision = decide(arms, lock['accepted'])
    print('At 512', decision, flush=True)
    info = dict(arms=arms, lock=lock, inverse_errors=errors, decision=decision)
    return info, data


def experiment(args):
    te.configure()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError('Use an empty output directory')
    start = now()
    base, common, cases, meta = inputs(args)
    print('Inputs verified', meta['checks'], meta['returns'], flush=True)
    run = dict(seed=SEED, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               script=te.digest(Path(__file__).read_bytes()), sources=meta, orders={})
    for order, specialist in [('SG', 0), ('GS', 1)]:
        ref = base['arms'][order]['winner']
        nets, opts, steps = pair.restore(args.base/(order+'-winner.pt'), ref, SEED)
        for net in nets:
            net.requires_grad_(False)

        def hashes():
            return [(te.model_hash(m), bs.tensors_hash(bs.opt_tensors(o)))
                    for m, o in zip(nets, opts, strict=True)]

        original = hashes()
        ordered = nets[specialist], nets[1-specialist]
        static = bs.fixed_losses(ordered, common)
        baseline = {k: float(bs.route(*static[k], static[k][0])[0].mean()) for k in OLD}
        for k in OLD:
            roles = ('live', 'saved') if specialist == 0 else ('saved', 'live')
            for role, v in zip(roles, static[k], strict=True):
                assert abs(ref['probes'][str(pair.cold.END)][k][role]-v.mean()) < 1e-5
        results = dict(originals=original, control=baseline, conditions={})
        run['orders'][order] = results
        plain = bs.fixed_losses(ordered, cases['H'])
        for key, changing in cases.items():
            print(order, key, flush=True)
            rows = {**common, **changing}
            frozen = {**static, **(plain if key == 'H' else bs.fixed_losses(ordered, changing))}
            info, archive = run_case(ordered[0], rows, frozen, plain, baseline, key)
            assert hashes() == original
            pair.clocks(opts, steps)
            path = args.out / f'{order}-{key}.pt'
            torch.save(archive, path)
            info.update(file=path.name, sha256=te.digest(path.read_bytes()))
            results['conditions'][key] = info
            run['seconds'] = now()-start
            te.save_json(args.out, run)
    print('Finished', run['seconds'], flush=True)


def cli():
    parser = argparse.ArgumentParser()
    for key in ('base', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    return parser.parse_args()


if __name__ == '__main__':
    experiment(cli())
