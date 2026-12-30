"""F229. Immutable 128-vector chronological nodes and limited reopening.

Only append() sees the new packet. A query ranks resident summaries and
can read children of the winners. Audits and exhaustive reads are separate.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
from math import log
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

import attention_idle_study as capture
import audit229

SPEC = Path(__file__).resolve().parents[1]/'tasks/00217-forest-replay.json'
B, D = 128, 64
CAPS = (1, 3, 5)
RULES = ('Mass', 'Recent', 'Shift')
ARMS = ('Fold128', 'Roots', 'Before') + tuple(r+str(c) for c in CAPS for r in RULES)
# First three costs for a single query, then the raw peak hit and priority scores.
KEYS, VALUES, OPEN, HIT, NODES = range(5)
# Node counts and timing for a single packet insertion.
OLD, ROOTS, MERGES, PARENTS, RAW, SUMMARY, PREFIX, APPEND_NS, SUM_NS = range(9)


@dataclass(frozen=True, eq=False)
class Node:
    start: int                 # packet index
    span: int                  # packets per node = positions per entry
    kv: np.ndarray             # 128 ordered [key,value] pairs
    children: tuple = ()


def seal(start, span, kv, children=()):
    assert kv.shape == (B, 2, D) and kv.dtype == np.float64
    kv.flags.writeable = False
    return Node(start, span, kv, children)


def merge(earlier, later):
    assert earlier.start + earlier.span == later.start and earlier.span == later.span
    parent = np.empty((B, 2, D), np.float64)
    for i, child in enumerate((earlier, later)):
        target = parent[i*64:(i+1)*64]
        np.add(child.kv[::2], child.kv[1::2], out=target)
        target *= .5
    return seal(earlier.start, 2*earlier.span, parent, (earlier, later))


class Forest:
    """Persistent children. Only the active root list changes after a merge."""

    def __init__(self, local):
        assert local in (2, 5)
        self.keep = local
        self.exact = deque()
        self.roots = []
        self.steps = self.parents = 0

    def append(self, kv):
        block = seal(self.steps, 1, np.array(kv, copy=True, dtype=np.float64, order='C'))
        self.steps += 1
        self.exact.append(block)
        if len(self.exact) <= self.keep:
            return (), (block,)
        self.roots.append(self.exact.popleft())
        before = tuple(self.roots)
        added = [block]
        while len(self.roots) >= 2 and self.roots[-1].span == self.roots[-2].span:
            new = merge(self.roots[-2], self.roots[-1])
            self.roots[-2:] = [new]
            self.parents += 1
            added.append(new)
        return before, tuple(added)


class Sums:
    """FP64 Fold128 reference. Store only old prefix sums plus the shared local blocks."""

    def __init__(self, capacity):
        self.rows = np.empty((capacity*B+1, 2, D), np.float64)
        self.rows[0].fill(0)
        self.end = 0

    def append(self, leaf):
        assert leaf.start == self.end and leaf.span == 1
        start = self.end*B
        row = self.rows[start+1:start+B+1]
        np.cumsum(leaf.kv, axis=0, out=row)
        row += self.rows[start]
        self.end += 1

    def bands(self):
        end, span = self.end, 1
        out = []
        while end:
            span = min(span, end)
            start = end - span
            rows = self.rows[B*start:B*end+1:span]
            out.append(seal(start, span, np.diff(rows, axis=0)/span))
            end, span = start, span*2
        return out[::-1]


def score(q, node):
    logits = (node.kv[:, 0] @ q)/8 + log(node.span)
    mx = logits.max()
    # Every scored node incurs the same priority calculation in all policies.
    return node, logits, float(mx + log(np.exp(logits-mx).sum()))


def read(q, roots, local, rule='Mass', cap=0):
    """One charged query. No raw peak location, dense reference or future input."""
    cover = [score(q, node) for node in roots]
    dots = len(cover)*B
    path = []
    for _ in range(cap):
        eligible = [i for i, (node, _, _) in enumerate(cover) if node.children]
        if not eligible:
            break
        j = max(range(len(eligible)), key=lambda k: cover[eligible[k]][2])
        if rule == 'Recent':
            j = len(eligible)-1
        elif rule == 'Shift':
            j = (j+1) % len(eligible)
        elif rule != 'Mass':
            raise ValueError(rule)
        i = eligible[j]
        parent = cover[i][0]
        path.append((parent.start, parent.span))
        cover[i:i+1] = [score(q, node) for node in parent.children]
        dots += 2*B
    cover.extend(score(q, node) for node in local)
    dots += B * len(local)
    logits = np.stack([part[1] for part in cover])
    weights = np.exp(logits-logits.max())
    weights /= weights.sum()
    out = np.zeros(D)
    for w, (node, _, _) in zip(weights, cover, strict=True):
        out += w @ node.kv[:, 1]
    return out, dots, tuple(part[0] for part in cover), path


def records(n):
    return dict(out=np.empty((n, len(ARMS), D)),
                work=np.zeros((n, len(ARMS), 5), np.int32),
                paths=np.full((n, len(ARMS), max(CAPS), 2), -1, np.int16),
                times=np.zeros((n, len(ARMS)), np.int64),
                build=np.zeros((n, 9), np.int64))


def replay(z, local, rotation=0):
    n = len(z)//B
    assert len(z) == B*n and z.shape[1:] == (3,D)
    events = records(n)
    forest, sums = Forest(local), Sums(max(n-local, 0))
    for packet in range(n):
        block = z[packet*B:(packet+1)*B]
        t = perf_counter_ns()
        before, added = forest.append(block[:, 1:])
        append_ns = perf_counter_ns()-t
        t = perf_counter_ns()
        if before:
            sums.append(before[-1])
        sum_ns = perf_counter_ns()-t
        old = sums.end
        # The live forest owns every raw KV packet, either directly or through children.
        events['build'][packet] = (old, len(forest.roots), len(added)-1, forest.parents,
            forest.steps*added[0].kv.nbytes, forest.parents*added[0].kv.nbytes,
            (old*B+1)*2*D*8, append_ns, sum_ns)
        q = block[-1,0].astype(float)
        visible = {}
        for turn in range(len(ARMS)):
            idx = (turn+packet+rotation) % len(ARMS)
            arm = ARMS[idx]
            t = perf_counter_ns()
            if arm == 'Fold128':
                result = read(q, sums.bands(), forest.exact)
            elif arm in ('Roots', 'Before'):
                result = read(q, before if arm == 'Before' else forest.roots, forest.exact)
            else:
                result = read(q, forest.roots, forest.exact, arm[:-1], int(arm[-1]))
            events['times'][packet,idx] = perf_counter_ns()-t
            out, dots, cover, path = result
            events['out'][packet,idx] = out
            events['work'][packet,idx] = (dots, len(cover)*B, len(path), -1, dots//B)
            if path:
                events['paths'][packet,idx,:len(path)] = path
            # Retain the exact positions available in each answer, to score hits
            # later without exposing which key is strongest to the selectors.
            visible[idx] = {node.start for node in cover if node.span == 1}
        if old:
            remote = z[:old*B,1].astype(float)
            strongest = int((remote @ q).argmax())//B
            for idx in visible:
                events['work'][packet,idx,HIT] = strongest in visible[idx]
    assert np.isfinite(events['out']).all()
    return events


def identity(prior):
    """Reuse the complete capture checks of F203, including the original source hashes."""
    assert capture.digest(SPEC.with_suffix('.md')) == capture.load(SPEC)['plan_sha256']
    info = capture.bind(prior)
    info['dependencies'] = info.pop('spec_sha256')
    info['spec_sha256'] = capture.digest(SPEC)
    for k in ('forest_replay', 'audit229', 'test_forest_replay'):
        info['code'][k] = capture.digest(SPEC.parents[1]/'dev'/(k+'.py'))
    return info


def rules():
    spec = capture.load(SPEC)
    return spec['input'] + spec['control'] + spec['measurement']


def validate(info, setup):
    assert all(setup[k]==v for k,v in info.items())
    for req, got in zip(rules(), setup['observations'], strict=True):
        assert (req['metric'], req['group']) == (got['metric'], got['group'])
        assert np.isfinite(got['value']) and got['count'] >= req['min_count']
        assert capture.CMP[req['op']](got['value'], req['limit']), got


def exhaustive(z, keep):
    """Open every branch and verify immutable contents from arrival to the last read."""
    state = Forest(keep)
    answers, stored = [], []
    max_merge = 0
    for packet in z.reshape(-1, B, 3, D):
        _, added = state.append(packet[:,1:])
        for node in added:
            stored.append((node, hashlib.sha256(node.kv).digest()))
        max_merge = max(max_merge,len(added)-1)
        ans, _, cover, path = read(packet[-1,0].astype(float), state.roots, state.exact,
                                   'Mass', state.steps)
        assert len(path) == state.parents
        assert [item.start for item in cover] == list(range(state.steps))
        assert all(item.span == 1 for item in cover)
        answers.append(ans)

    def descendants(node):
        yield node
        for child in node.children:
            yield from descendants(child)

    current = set(state.exact)
    for root in state.roots:
        current.update(descendants(root))
    assert current == {node for node, _ in stored}
    assert len(stored) == len(current) == state.steps+state.parents
    errors = sum(node.kv.flags.writeable or hashlib.sha256(node.kv).digest() != saved
                 for node, saved in stored)
    return np.stack(answers), max_merge, errors


def hidden():
    z = np.zeros((512, 3, D), dtype=np.float32)
    z[0,1,0], z[1,1,0], z[0,2,0], z[-1,0,0] = 20, -20, 1, 8
    expected = 1/(1+np.exp(-40)+510*np.exp(-20))
    result = replay(z, 2)['out'][-1,:,0]
    assert abs(result[ARMS.index('Mass1')]-expected) < 1e-12
    assert abs(result[ARMS.index('Roots')]-1/512) < 1e-12
    return float(result[ARMS.index('Mass1')]-result[ARMS.index('Roots')])


def preflight(pack):
    damage, native, full, frozen, coverage = [], 0., 0., 0, 0
    manifest = capture.load(pack/'manifest.json')
    suffix = 0.
    for case in capture.CASES:
        suffix = max(suffix, manifest['cases'][case]['future_error'])
        for h, (z, original) in enumerate(capture.heads(pack, case)):
            local = 2 if h < 12 else 5
            y = capture.reference(z)
            native = max(native, float(abs(original-y).max()))
            exhaustive_out, merges, bad = exhaustive(z, local)
            full = max(full, float(abs(exhaustive_out-y).max()))
            frozen += int(bad)
            coverage += int(merges < 3)
            changed = z.copy()
            changed[:,2] *= -1
            damage.append(float(abs(capture.reference(changed)-original).max()))
            if h in (0, 12):
                edited = z.copy()
                edited[32*B:] *= -1
                before, after = replay(z,local), replay(edited,local)
                for key in ('out','paths','work'):
                    assert np.array_equal(before[key][:32], after[key][:32])
                assert abs(before['out'][32:]-after['out'][32:]).max() > .001
        assert h == 15
        print(case, 'native', native, 'exhaustive', full, 'changed nodes', frozen)
    assert len(damage) == 64
    z = np.random.default_rng(229).normal(size=(8192,3,D)).astype(np.float32)
    truth = capture.reference(z)
    audit = max(audit229.check(z, keep, replay(z, keep), ARMS, truth) for keep in (2,5))
    values = [(0,4),(coverage,64),(min(damage),64),(hidden(),1),(native,4096),(full,4096),
              (suffix,8),(audit,128),(frozen,64)]
    return [dict(metric=req['metric'], group=req['group'], value=v, count=n)
            for req, (v,n) in zip(rules(), values, strict=True)]


def stream_case(pack, case):
    events = []
    for h, (z, native) in enumerate(capture.heads(pack, case)):
        truth = capture.reference(z)
        assert abs(native-truth).max() <= 1e-5
        rec = replay(z, 2 if h<12 else 5, h+capture.CASES.index(case))
        events.append(dict(truth=truth, **rec))
    return {k:np.stack([entry[k] for entry in events]) for k in events[0]}


def verify_case(pack, case, data):
    worst = 0.
    for h,(z, native) in enumerate(capture.heads(pack, case)):
        row = {k:v[h] for k,v in data.items()}
        assert np.max(abs(row['truth']-native)) <= 1e-5
        worst = max(worst, audit229.check(z,2 if h<12 else 5,row,ARMS,row['truth']))
    assert worst <= 1e-10
    return dict(max_abs=worst, verified_queries=16*64, policies=len(ARMS))


def score_case(data):
    truth, build = data['truth'], data['build']
    assert truth.shape == (16,64,D) and build.shape == (16,64,9)
    late = np.broadcast_to(np.arange(64)>=31, truth.shape[:2])
    carries = late & (build[:,:,MERGES]>=3)
    assert np.all(carries.sum(1)==4) and not carries[:,-1].any()
    masks = dict(all=np.ones_like(late), late=late, carry=carries,
                 prev=np.roll(carries,-1,axis=1), next=np.roll(carries,1,axis=1),
                 other=late & ~carries)
    arms = {}
    for idx,arm in enumerate(ARMS):
        y, work = data['out'][:,:,idx,:], data['work'][:,:,idx,:]
        timing = data['times'][:,:,idx]
        def mean(col):
            return float(work[:,:,col][late].mean())
        ratio = np.linalg.norm((y-truth)[late], axis=-1)/np.maximum(
            np.linalg.norm(truth[late], axis=-1), 1e-12)
        hit = work[:,:,HIT][late]
        assert np.isin(hit, (0,1)).all()
        errors = {name:capture.rrmse(y[mask],truth[mask]) for name,mask in masks.items()}
        layers = [capture.rrmse(y[h:h+4,31:], truth[h:h+4,31:]) for h in range(0,16,4)]
        work_units = dict(keys=mean(KEYS),values=mean(VALUES),opened=mean(OPEN),
                          nodes=mean(NODES),peak_dots=int(work[:,:,KEYS][late].max()),
                          logical_read_bytes=(mean(KEYS)+mean(VALUES))*D*8,
                          median_us=float(np.median(timing[late])/1000),
                          p95_us=float(np.percentile(timing[late],95)/1000))
        arms[arm] = dict(errors=errors, layers=layers, old_peak_hits=int(hit.sum()),
                         relative_p95=float(np.percentile(ratio,95)), cost=work_units)

    same = {}
    for cap in CAPS:
        indices = [ARMS.index(k+str(cap)) for k in RULES]
        for idx in indices[1:]:
            assert np.array_equal(data['work'][:,:,indices[0],:3],data['work'][:,:,idx,:3])
            agree = np.all(data['paths'][:,:,indices[0]] == data['paths'][:,:,idx],axis=(2,3))
            same[ARMS[idx]] = int(agree[late].sum())

    build_cost = {}
    for h in (0,12):
        stage = build[h]
        last = stage[-1]
        # 128*2*64 coordinates, one add and one half multiply per parent coordinate.
        # Prefix construction uses 127 adds per packet column plus 128 offsets.
        record = dict(old=int(last[OLD]), parents=int(last[PARENTS]), merged_most=int(stage[:,MERGES].max()),
                    raw_bytes=int(last[RAW]), parent_bytes=int(last[SUMMARY]),
                    prefix_bytes=int(last[PREFIX]),local_bytes=int((64-last[OLD])*B*2*D*8),
                    merge_ops=int(last[PARENTS]*B*2*D*2), prefix_ops=int(last[OLD]*(2*B-1)*2*D),
                    append_us_per_block=float(np.median(build[h:h+4,:,APPEND_NS])/1000),
                    sum_us_per_old_block=float(np.median(build[h:h+4,64-int(last[OLD]):,SUM_NS])/1000))
        older_slots = data['work'][h,31:,ARMS.index('Fold128'),VALUES]-(64-int(last[OLD]))*B
        record['fold_read_ops'] = float(older_slots.mean()*2*D*2)
        build_cost['layers1_3' if h==0 else 'layer4'] = record

    def err(arm):
        return arms[arm]['errors']['late']
    gains = {k:1.-err('Mass3')/err(k) for k in ('Roots','Recent3','Shift3','Fold128')}
    gates = {k:gains[k]>=.02 for k in ('Roots','Recent3','Shift3')}
    fold = dict(error=gains['Fold128']>0,
                dots=arms['Mass3']['cost']['keys'] < arms['Fold128']['cost']['keys'])
    return dict(arms=arms, counts={k:int(mask.sum()) for k,mask in masks.items()},
                gains=gains, tests=gates, passed=all(gates.values()), fold=fold, jointly=all(fold.values()),
                same_path=same, accounting=build_cost)


def inspect_decision(cases):
    report = [cases['report-'+str(s)] for s in (1461,1462)]
    def verdict(key):
        count = sum(int(row[key]) for row in report)
        return ('negative','inconclusive','success')[count]
    return dict(decision=verdict('passed'), joint_fold=verdict('jointly'))


def run(mode, out, prior):
    if not __debug__:
        raise RuntimeError('Keep validation enabled')
    info = identity(prior)
    pack = prior/'pack'
    out.mkdir(parents=True, exist_ok=True)
    setup = out/'setup.json'
    if mode == 'preflight':
        data = dict(**info, observations=preflight(pack))
        capture.write(setup, data)
        validate(info, data)
        return
    assert mode in ('run','verify')
    validate(info,capture.load(setup))
    results, checks = {}, {}
    scores = out/'scores.json'
    saved = capture.load(scores) if mode == 'verify' else None
    for case in capture.CASES:
        path = out/(case+'.npz')
        if mode == 'run':
            data = stream_case(pack, case)
            np.savez(path, **data)
        else:
            assert capture.digest(path) == saved['cases'][case]['sha256']
            with np.load(path,allow_pickle=False) as archive:
                data = dict(archive)
            checks[case] = verify_case(pack,case,data)
        results[case] = dict(**score_case(data),sha256=capture.digest(path))
        print(case, results[case]['gains'], results[case]['tests'])
    result = dict(setup=capture.digest(setup), cases=results, **inspect_decision(results))
    print(result['decision'], 'versus Fold128', result['joint_fold'])
    if mode == 'run':
        capture.write(scores,result)
    else:
        assert saved == result
        capture.write(out/'verified.json',dict(**result, audit=checks, saved=capture.digest(scores)))


if __name__ == '__main__':
    run(sys.argv[1], *map(Path,sys.argv[2:]))
