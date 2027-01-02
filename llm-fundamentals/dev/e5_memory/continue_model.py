"""F643. Distill unrestricted next-token distributions on two training continuations."""
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from memory_reader import START, END
from .audit import load, require, save
from .prefix_model import compose, fresh, optimizer, order, snapshot
from .read_cases import events, grammar

TRAIN_SUFFIXES = tuple(f"Who {verb} the box? Reply with just the person's name."
                       for verb in ("gave", "received"))
N, BATCH, WIDTH = 2688, 32, 2048


def role_schedule(steps):
    # F630 draws 8 groups of four. Keep the same question on each reversal pair.
    groups = (torch.arange(steps)[:, None] + torch.arange(8)) % 2
    return groups.repeat_interleave(4, dim=1)


def suffix_ids(reader):
    return reader.tokens([q + END for q in TRAIN_SUFFIXES])


def read_arrays(reader, prior, out):
    device = reader.embed.weight.device
    x = np.load(prior/"train.npy", allow_pickle=False)
    require(x.shape == (N, 768) and x.dtype == np.float32 and np.isfinite(x).all(), "training E5")
    a = np.load(out/"teacher.npy", allow_pickle=False)
    require(a.shape == (N, 2, WIDTH) and a.dtype == np.uint16, "teacher format")
    t = torch.from_numpy(a).view(torch.bfloat16).to(device)
    require(torch.isfinite(t).all().item(), "nonfinite teacher")
    return torch.from_numpy(x).to(device), t, reader.embed(suffix_ids(reader))


@torch.no_grad()
def head(reader, states, positions):
    # Direct Qwen passes the last-position view of [batch, positions, width]
    # to the output layer. A contiguous copy can change BF16 rounding.
    # Restore that stride without retaining the earlier hidden states.
    shape = (len(states), positions, states.shape[-1])
    last = states.new_empty(shape)[:, -1:]
    last[:, 0].copy_(states)
    return reader.net.lm_head(last)[:, 0].float()


def forward(reader, net, arrays, ids, roles):
    x, states, suffix = arrays
    inputs = torch.cat([compose(reader, net(x[ids])), suffix[roles]], dim=1)
    return reader.logits(inputs), head(reader, states[ids, roles], 3+8+suffix.shape[1])


def winners(scores, ids):
    return torch.where(scores[..., 0] > scores[..., 1], ids[..., 0], -1)


def target_probs(teacher, damage):
    p = teacher.detach().float().softmax(-1)
    # F630's [0,2,1,3] order puts each actor reversal immediately beside its partner.
    other = torch.arange(len(p), device=p.device) ^ int(damage)
    return (p + p[other]) * .5, p


def objective(student, teacher, damage=False):
    """Return the optimized KL, comparable intact KL and untied teacher matches."""
    require(student.shape == teacher.shape and student.ndim == 2 and len(student) % 2 == 0,
            "unpaired logits")
    q, p = target_probs(teacher, damage)
    logp = student.float().log_softmax(-1)
    loss = F.kl_div(logp, q, reduction="batchmean")
    with torch.no_grad():
        signed = F.kl_div(logp, p, reduction="batchmean")
        predicted = winners(*student.topk(2, dim=-1))
        match = predicted.ge(0) & predicted.eq(winners(*teacher.topk(2, dim=-1)))
    return loss, signed, match


@torch.enable_grad()
def loss_checks(teacher):
    """Use real logits, keeping gradients confined to the disposable student tensor."""
    reverse = teacher.reshape(-1, 2, teacher.shape[-1]).flip(1).reshape_as(teacher)
    perfect = objective(teacher, teacher)[0].item()
    swapped = objective(teacher, reverse)[0].item()
    student = teacher.detach().clone().requires_grad_()
    damaged = []
    for t in (teacher, reverse):
        q = target_probs(t, True)[0]
        loss = objective(student, t, True)[0]
        gradient, = torch.autograd.grad(loss, student)
        damaged.append((q, gradient))
    require(all(torch.equal(a, b) for a, b in zip(*damaged)), "asymmetric damage")
    require(abs(perfect) < 1.e-5 and np.isfinite(swapped), "invalid KL")
    return dict(perfect=perfect, reversed=swapped, invariant=True)


def scores(pred, gold):
    # Archive order [group, actor order, verb, role]. Count whole paired outcomes.
    hit = pred.eq(gold).reshape(-1, 2, 2, 2)
    return dict(rows=int(hit.sum()), role=hit.sum((0, 1, 2)).tolist(),
                verb=hit.sum((0, 1, 3)).tolist(), reversal_pairs=int(hit.all(1).sum()),
                panels=int(hit.flatten(1).all(1).sum()))


def qualify(pred, empty, gold):
    require(pred.shape == gold.shape and gold.shape[1] == 2 and len(gold) % 4 == 0,
            "training panel grid")
    reverse = torch.arange(len(pred)) ^ 2
    require(torch.equal(gold[reverse], gold.flip(1)), "wrong reversal")
    text, blank = scores(pred, gold), scores(empty.expand_as(gold), gold)
    n = gold.numel()
    passed = (text["rows"] >= .85*n and min(text["role"] + text["verb"]) >= .75*n/2
              and text["reversal_pairs"] >= .7*n/2 and text["panels"] >= n/16
              and blank["rows"] <= n/2 and blank["panels"] == 0)
    return passed, dict(Text=text, Empty=blank, ReverseText=scores(pred[reverse], gold))


def labels(reader, strings):
    # Called only by setup to score the teacher and disposable probe.
    return torch.tensor([[reader.ids[name] for name in grammar(s)] for s in strings])


@torch.no_grad()
def cache_teacher(reader, prior, out):
    """Save detached BF16 states and an audit trail. Missed quality floors return False."""
    start = perf_counter()
    frozen = snapshot(reader)
    strings = events("train")
    require(not reader.net.training and len(strings) == N and strings == load(prior/"train_events.json"),
            "training archive")
    require(all(grammar(s) == grammar(strings[i ^ 2])[::-1] for i, s in enumerate(strings)),
            "actor reversal")
    ids = reader.tokens([s + "\n" for s in strings])
    require(ids.shape == (N, 8) and ids[:, -1].eq(624).all().item() and
            np.array_equal(ids.cpu().numpy(), np.load(prior/"train_ids.npy", allow_pickle=False)),
            "training tokens")
    first, suffix = reader.tokens([START]), suffix_ids(reader)
    require(first.shape == (1, 3) and not torch.equal(*suffix), "training template")
    cache = torch.empty((N, 2, WIDTH), dtype=torch.bfloat16, device=ids.device)
    references = []
    for role, query in enumerate(TRAIN_SUFFIXES):
        full = torch.cat([first.expand(N, -1), ids, suffix[role].expand(N, -1)], dim=1)
        require(torch.equal(full, reader.tokens([START + s + "\n" + query + END for s in strings])),
                "prompt boundary")
        sample = full[:BATCH]
        logits = reader.net(input_ids=sample, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        require(torch.equal(logits, reader.logits(reader.embed(sample))), "ID vs embedding logits")
        references.append(logits)
        for block, batch in enumerate(full.split(BATCH)):
            states = reader.net.model(input_ids=batch, use_cache=False).last_hidden_state[:, -1]
            require(states.dtype == cache.dtype and states.shape == (len(batch), WIDTH), "last state")
            cache[block*BATCH:(block+1)*BATCH, role] = states

    with (out/"teacher.npy").open("xb") as stream:
        np.save(stream, cache.cpu().view(torch.uint16).numpy(), allow_pickle=False)
    _, restored, _ = read_arrays(reader, prior, out)
    require(torch.equal(cache, restored), "teacher cache reload")
    values = torch.empty((N, 2, 2), dtype=torch.float32)
    top = torch.empty((N, 2, 2), dtype=torch.int64)
    checks = []
    for role, expected in enumerate(references):
        for block, batch in enumerate(restored[:, role].split(BATCH)):
            logits = head(reader, batch.contiguous(), full.shape[1])
            require(torch.isfinite(logits).all().item(), "teacher logits")
            if block == 0:
                require(torch.equal(logits, expected), "cached head logits")
                checks.append(loss_checks(logits[order(range(BATCH//4))]))
            ix = slice(block*BATCH, (block+1)*BATCH)
            values[ix, role], top[ix, role] = logits.topk(2, dim=-1)

    # The two empty requests depend only on role. Reuse exactly identical inputs.
    bare = torch.cat([first.expand(2, -1), suffix], dim=1)
    empty = reader.logits(reader.embed(bare))
    require(torch.isfinite(empty).all().item() and snapshot(reader) == frozen, "empty or frozen")
    ev, ei = empty.cpu().topk(2, dim=-1)
    valid, marks = qualify(winners(values, top), winners(ev, ei), labels(reader, strings))
    info = dict(passed=valid and all(c["reversed"] > 0 for c in checks),
                n=N*2, panels=N//4, scores=marks, checks=checks, seconds=perf_counter()-start,
                suffix_ids=suffix.tolist(), positions=2*N*full.shape[1],
                extra_positions=4*BATCH*full.shape[1] + bare.numel(),
                bytes=cache.nbytes, file_bytes=(out/"teacher.npy").stat().st_size)
    trace = dict(Text=dict(ids=top.tolist(), values=values.tolist()),
                 Empty=dict(ids=ei.tolist(), values=ev.tolist()))
    save(out/"teacher.json", dict(**info, top=trace))
    return info


@torch.no_grad()
def probe_scores(reader, net, arrays, ids, gold):
    losses, matches, predictions = [], [], []
    for r in range(2):
        student, teacher = forward(reader, net, arrays, ids, torch.full_like(ids, r))
        loss, _, match = objective(student, teacher)
        losses.append(loss)
        matches.append(match)
        predictions.append(winners(*student.topk(2, dim=-1)))
    hit = torch.stack(matches).reshape(2, 8, 2, 2)  # role, group, verb, order
    return dict(loss=torch.stack(losses).mean().item(), matches=int(hit.sum()),
                cells=hit.sum((1, 3)).tolist(), panels=int(hit.all((0, 2, 3)).sum()),
                rows=int(torch.stack(predictions, 1).cpu().eq(gold).sum()))


@torch.enable_grad()
def prefit(reader, prior, out):
    """A train-only acquisition check, with its own optimizer and no saved weights."""
    frozen = snapshot(reader)
    arrays = read_arrays(reader, prior, out)
    net = fresh(prior)
    before = [p.detach().clone() for p in net.parameters()]
    opt = optimizer(net)
    groups = order(np.arange(8)*8)
    ids = torch.as_tensor(groups, device=arrays[0].device)
    gold = labels(reader, events("train"))[groups]
    start = perf_counter()
    initial = probe_scores(reader, net, arrays, ids, gold)
    steps = 128
    for step, roles in enumerate(role_schedule(steps).to(ids.device)):
        opt.zero_grad(set_to_none=True)
        loss = objective(*forward(reader, net, arrays, ids, roles))[0]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        if step == 0:
            require(all(p.grad is not None and p.grad.norm().item() > 0 for p in net.parameters()),
                    "missing gradient")
            first = norm.item()
        opt.step()
    terminal = probe_scores(reader, net, arrays, ids, gold)
    require(snapshot(reader) == frozen and all(not torch.equal(p, b) for p, b in
            zip(net.parameters(), before)), "probe updates")
    passed = (terminal["loss"] < initial["loss"] and terminal["matches"] >= 48 and
              min(map(min, terminal["cells"])) >= 9 and terminal["panels"] >= 1)
    return dict(passed=passed, initial=initial, terminal=terminal, steps=steps, first_gradient=first,
                positions=(steps+4)*BATCH*(8+arrays[2].shape[1]), seconds=perf_counter()-start)
