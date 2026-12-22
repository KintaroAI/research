"""Task 00284. Retrieve one initial recurrent state from prior calibration inputs."""
import hashlib

import numpy as np
import torch

import loop_data as L
import priming_data as P
from priming_cache import spatial
from shift_data import render


SIZE = 128


def histories():
    """Reconstruct only the sampled observations, in vm-00266 calibration order."""
    total = sum(L.COUNTS[k] for k in ("A", "D", "O", "R"))
    order = torch.randperm(total, generator=torch.Generator().manual_seed(281))[:SIZE]
    boards = P._boards(False)
    letters = {k: P._sequence(boards, 0, k)[:, :24] for k in ("A", "D")}
    letters["O"] = P._order_windows(P._orders(False))[:, :24]
    gaps = [L._clips("R", gap, False)[:, :-2] for gap in L.TRAIN_GAPS]
    for position, index in enumerate(order.tolist()):
        row = index
        for kind in ("A", "D", "O", "R"):
            if row < L.COUNTS[kind]:
                break
            row -= L.COUNTS[kind]
        if kind == "R":
            block, within = divmod(row, len(gaps[0]))
            observed = np.repeat(gaps[block][within], 4, axis=0)
        else:
            observed = letters[kind][row]
        # Metadata is for later inspection. Neither grouping nor retrieval uses it.
        yield render(observed), dict(kind=kind, row=row, index=index, position=position)


def query(first):
    """Average histories equally, omitting left padding and the opening itself."""
    z, length = (first[k].detach().cpu() for k in ("z", "length"))
    if (z.ndim != 4 or z.shape[0] != 4 or z.shape[2:] != (16, 64)
            or length.shape != (4,) or (length < 2).any() or (length > z.shape[1]).any()):
        raise ValueError("Need four complete histories with post-opening clips")
    return torch.stack([x[len(x)-n+1:].double().mean((0, 1))
                        for x, n in zip(z, length.tolist(), strict=True)]).mean(0)


@torch.no_grad()
def build(net, codec, first):
    """Encode each unique opening in isolation and retrieve by subsequent context."""
    device = net.ticks.device
    groups = {}
    for observed, source in histories():
        clip = observed[:4].tobytes()
        x = torch.from_numpy(observed).unsqueeze(0).to(device)
        if clip not in groups:
            opening = spatial(codec.codes(x[:, :4]))
            length = torch.ones(1, device=device, dtype=torch.long)
            state = net.remember(opening, length, off=True)[0][0]
            groups[clip] = (state.cpu(), [], [])
        _, contexts, sources = groups[clip]
        z = spatial(codec.codes(x[:, 4:]))[0]
        contexts.append(z.cpu().double().mean((0, 1)))
        sources.append(source)

    states, contexts, sources = zip(*groups.values(), strict=True)
    states = torch.stack(states)
    signatures = torch.stack([torch.stack(group).mean(0) for group in contexts])
    q = query(first)
    distances = (signatures-q).square().mean(1).sqrt()
    if (states.shape != (len(groups), 16, 32) or states.dtype != torch.float32
            or not states.isfinite().all() or not distances.isfinite().all()):
        raise ValueError("Invalid calibration bank")
    # Dictionary insertion order and argmin resolve ties by first occurrence.
    return dict(states=states, selected=int(distances.argmin()), signatures=signatures,
                query=q, distances=distances, counts=torch.tensor(list(map(len, sources))),
                opening_sha256=[hashlib.sha256(clip).hexdigest() for clip in groups],
                sources=list(sources))
