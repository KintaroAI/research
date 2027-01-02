"""Matched training schedules and a captured backward pass for short messages."""
import math
import time

import torch

from .base import amp


def schedule(step, steps, peak, warmup=300):
    if step <= warmup:
        return peak * step/warmup
    return peak * (.55 + .45 * math.cos(math.pi*(step-warmup)/(steps-warmup)))


def mask_schedule(batch, partial):
    assert batch % 8 == 0
    entries = [-1, -1, -1, -1, 1, 1, 0, 2] if partial else [-1]*8
    return torch.tensor(entries, device='cuda').repeat(batch//8)


def trainer(net, objective, example):
    """Capture only gradients. Dry runs never call the optimizer or change weights."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    x = torch.empty_like(example)
    x.copy_(example)
    stream.wait_stream(torch.cuda.current_stream())

    def gradient():
        net.zero_grad(set_to_none=True)
        with amp():
            costs = objective(x)
        costs[0].backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        return torch.cat([costs.detach(), norm.reshape(1)])

    with torch.cuda.stream(stream):
        for _ in range(3):
            reference = gradient()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        metrics = gradient()
    graph.replay()
    torch.testing.assert_close(metrics[:-1], reference[:-1], rtol=1e-4, atol=1e-6)

    def update(data):
        x.copy_(data)
        graph.replay()
        return metrics

    return update


def fit(net, objective, cache, batch, peak, inspection, points, warmup=300):
    steps = len(cache)//batch
    assert steps*batch == len(cache) and points[-1] == steps
    opt = torch.optim.AdamW(net.parameters(), lr=peak, weight_decay=.01, fused=True)
    update = trainer(net, objective, cache[:batch])
    metrics = []
    trace = []
    start = time.monotonic()
    for step, block in enumerate(cache.split(batch), 1):
        opt.param_groups[0]['lr'] = schedule(step, steps, peak, warmup)
        row = update(block)
        opt.step()
        metrics.append(row.clone())
        if step in points or step % 1000 == 0:
            block_metrics = torch.stack(metrics)
            assert torch.isfinite(block_metrics).all(), step
            measurements = block_metrics.double().mean(0).tolist()
            metrics.clear()
            record = dict(step=step, means=measurements, seconds=time.monotonic()-start)
            if step in points:
                with torch.no_grad():
                    record['pilot'] = inspection(net)
            trace.append(record)
            print('step', step, *(round(m, 6) for m in measurements), 'elapsed', round(record['seconds'], 2))
    return trace
