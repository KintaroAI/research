"""F442. Share F411's objective. Swap two frozen practice writers in place."""
from hashlib import sha256
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import pairpractice_loss
import stableforecast_loss
import scale_heads
import subword_sibling as base
import subword_longpieces as long
from subword_tree import Tree
from relative_heads import Student
from subword_common import digest, vector
from lifespan_score import slots, ARMS, LEVELS
from lifespan_data import STEPS

CHECKS = (0, 512, 2048, 4096, STEPS)


def weights(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def tree_weights(path):
    values = weights(path)
    return {k[5:]: v for k, v in values.items() if k.startswith('tree.')} if 'tree.levels' in values else values


def student(path, device='cuda'):
    m = Student(Tree('Mean'))
    m.load_state_dict(weights(path))
    assert not any(v.requires_grad for v in m.teacher.parameters())
    return m.to(device).eval()


def stamp(path):
    return dict(bytes=path.stat().st_size, sha=digest(path))


def snapshot(path, out, replay):
    """Persist a standalone tree, separately from checkpoints used for replay."""
    clean = tree_weights(path)
    if replay:
        saved = weights(out)
        assert clean.keys() == saved.keys()
        for k, value in clean.items():
            assert torch.equal(value, saved[k])
    else:
        with out.open('xb') as f:
            torch.save(clean, f)
    signature = sha256()
    for value in clean.values():
        signature.update(value.contiguous().numpy())
    return dict(**stamp(out), state=signature.hexdigest(), tensor=sum(v.numel()*v.element_size() for v in clean.values()))


def roots(m):
    return (m.first, m.latest)


class Active:
    """Only two writers are resident. At swap time load the requested state into each slot."""
    def __init__(self, paths, pair, device='cuda'):
        self.sources = paths
        self.fixed = pairpractice_loss.Pair(Tree('Mean'), Tree('Mean')).to(device).eval()
        self.active = [None, None]
        self.expected = [None, None]
        self.pointers = [v.data_ptr() for v in self.fixed.parameters()]
        self.swap(pair)

    def check(self):
        assert self.pointers == [v.data_ptr() for v in self.fixed.parameters()]
        assert all(v.grad is None and not v.requires_grad for v in self.fixed.parameters())
        assert self.expected == [base.state(tree) for tree in roots(self.fixed)]

    def swap(self, pair):
        if None not in self.active:
            self.check()
        for j, (tree, code) in enumerate(zip(roots(self.fixed), pair, strict=True)):
            if self.active[j] != code:
                state = tree_weights(self.sources[int(code)])
                tree.load_state_dict(state)
                self.active[j] = int(code)
                self.expected[j] = base.state(tree)
        assert self.pointers == [v.data_ptr() for v in self.fixed.parameters()]
        assert self.active == list(pair)
        return self.expected.copy()


@torch.no_grad()
def exercise_terms(m, fixed, batch):
    ids = batch[:, 64:].contiguous()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        ordinary = scale_heads.objective(m, batch, 'Both')[0]
        packet = fixed.tree(ids)[-1]
        extra = []
        for j, writer in enumerate(roots(fixed)):
            part = slice(16*j, 16*j+16)
            node = writer.tree(ids[part])[-1]
            assert torch.equal(packet[part], node)
            different = ids.clone()
            different[part] = (different[part]+23) % 10000
            moved = fixed.tree(different)[-1]
            assert torch.equal((moved != packet).flatten(1).any(1), (ids != different).any(1))
            # Decode the halves simultaneously below to match F411's 32-row kernel.
        for depth in (3, 2, 1):
            packet = m.tree.expand(packet, depth)
        logits = m.tree.read(packet).view(32, 64, -1).float()
        for start in (0, 16):
            span = slice(start, start+16)
            extra.append(F.cross_entropy(logits[span].flatten(0, 1), ids[span].flatten()))
        practice = torch.stack(extra).mean()
        return ordinary+.25*practice, practice


def captured(m, active, batch):
    before = base.state(m)
    step = stableforecast_loss.Update(m, active.fixed, batch, 'Practice')
    assert base.state(m) == before
    assert all(not v.any() for group in step.opt.state.values() for v in group.values())
    active.check()
    return step


def qualify(paths, rows):
    pairpractice_loss.controls()
    checks = {}
    for arm in ARMS:
        m = student(paths[2])
        active = Active(paths, slots(arm, 3)[0])
        batch = rows[0]
        step = captured(m, active, batch)
        tests = [active.active.copy()]
        if arm == 'Rotate':
            tests += [slots(arm, 3)[1].tolist(), slots(arm, 3)[2].tolist()]
        evidence = []
        for j, order in enumerate(tests):
            batch = rows[j]
            if j:
                _, stale = exercise_terms(m, active.fixed, batch)
                active.swap(order)
            total, practice = exercise_terms(m, active.fixed, batch)
            if j:
                assert abs(float(stale-practice)) > 1e-6
            teacher = vector(m.teacher)
            before = base.state(m.tree)
            actual = step(batch, base.gpu(.00005)).clone()
            assert torch.isfinite(actual).all()
            for got, want in ((actual[0], total), (actual[16], practice)):
                torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
            assert m.tree.base.table.weight.grad.norm() > 0 and m.predictor[0].weight.grad.norm() > 0
            assert base.state(m.tree) != before and all(v.grad is None for v in m.teacher.parameters())
            torch.testing.assert_close(vector(m.teacher), torch.lerp(teacher, vector(m.tree),
                                       scale_heads.net.EMA), rtol=1e-6, atol=1e-8)
            active.check()
            evidence.append(dict(order=order, practice=float(actual[16]), expected=float(practice),
                                 stale=float(stale) if j else None))
        checks[arm] = evidence
        del m, active, step
    return checks


@torch.no_grad()
def evaluate(m, inputs, previous, initial=False):
    """One fresh write per stage. All reads only receive frozen roots."""
    state = base.state(m)
    items = {}
    if not initial:
        wire = base.reader.send(m.tree, inputs['ids'], 16)[0]
        previous = [*previous, wire]
        items['wire'] = wire
    items['decoded'] = np.stack([base.reader.receive(m.tree, w, 16, 3)[1] for w in previous])
    for level, width in zip(LEVELS, (16, 32), strict=True):
        def encode(x):
            if width == 32:
                return long.write32(m, x.reshape(-1, width))
            return base.reader.send(m.tree, x.reshape(-1, width), 16)[0]
        z = base.gpu(base.values(encode(inputs['norm'])))
        packets = encode(inputs[level])
        items[level] = long.task.crossing(*long.vectors(m, packets, z, False), False)
    assert base.state(m) == state
    return items


def train(arm, generation, sources, m, x, rate, val, out, replay):
    pair = slots(arm, generation)
    key = arm+'G'+str(generation)
    checkpoint = out/(key+'.pt')
    loss_path = out/(key+'.npy')
    before = base.state(m)
    if replay is not None:
        assert replay['initial'] == before and replay['model'] == stamp(checkpoint)
        assert replay['losses'] == stamp(loss_path)
        assert base.validation(m, val) == replay['validation']['0']
        m.load_state_dict(weights(checkpoint))
        assert base.state(m) == replay['state']
        assert base.validation(m, val) == replay['validation'][str(replay['steps'])]
        return replay
    active = Active(sources, pair[0])
    step = captured(m, active, x[0])
    history = torch.empty((STEPS, 17), device='cuda')
    writer_ids = []
    validation = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for j in range(STEPS+1):
        if j:
            if (j-1) % 100 == 0:
                writer_ids.append(active.swap(pair[(j-1)//100]))
            history[j-1] = step(x[j-1], rate[j-1])
        if j in CHECKS:
            assert torch.isfinite(history[:j]).all()
            v = validation[str(j)] = base.validation(m, val)
            print(key, j, v, round(time.monotonic()-start, 2), flush=True)
            if j == 4096 and max(validation[k]['token'] for k in ('2048', '4096')) < .90:
                break
    active.check()
    seconds = time.monotonic()-start
    np.save(loss_path, history[:j].cpu().numpy())
    with checkpoint.open('xb') as f:
        torch.save(m.state_dict(), f)
    return dict(steps=j, validation=validation, seconds=seconds, model=stamp(checkpoint),
                losses=stamp(loss_path), state=base.state(m), initial=before,
                sources=writer_ids, peak_reserved=torch.cuda.max_memory_reserved())
