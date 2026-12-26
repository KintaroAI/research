"""Task 485. Frozen dreams from real histories in progress, with matched commands."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import dreamcurve as models
import eight
from folio_eval import archive
import mazecursor as maze
from paired_eval import append, light
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
from stream_live import save

SEED = 48501
STEPS = 4
AGES = (12000, 60000)


def directions(n):
    """Exhaustive opening directions, followed by the same random draws for both models."""
    a = np.empty((4*n, STEPS), np.int8)
    a[:, 0] = np.arange(len(a)) % 4
    a[:, 1:] = np.random.default_rng(SEED).integers(0, 4, (len(a), STEPS-1), dtype=np.int8)
    return a


def reconstruct(probes, played):
    """Recreate paired_eval.navigate's real input stream. Save only pre-decision histories."""
    current = probes['starts'].copy()
    history = probes['history'].copy()
    actions = played['actions']
    stop = np.zeros(len(current), np.int16)
    inputs = hashlib.sha256()
    saved = []
    for t in range(actions.shape[1]):
        ids = np.flatnonzero(stop == 0)
        if not ids.size:
            break
        batch = history[ids]
        inputs.update(batch)
        a = actions[ids, t]
        require(((0 <= a) & (a <= 4)).all(), 'Missing command')
        lamp = probes['lights'][ids, t]
        if 1 <= t <= actions.shape[1]-STEPS:
            selected = current[ids, 0] != current[ids, 1]
            rows = ids[selected]
            saved.append(dict(maze=rows, step=np.full_like(rows, t), starts=current[rows],
                              live=a[selected], lamp=lamp[selected], history=batch[selected]))
        issued = append(batch, light(batch[:, -1], a, lamp))
        inputs.update(issued)
        frames = np.empty_like(issued[:, -1])
        for j, i in enumerate(ids):
            c, g, w = current[i]
            if c == g and a[j] == 4:
                stop[i] = t+1
            current[i, 0] = maze.move(c, a[j], w)
            frames[j] = maze.frame(current[i], a[j], lamp[j])
        exact(current[ids], played['after'][ids, t], 'recorded real outcomes')
        history[ids] = append(issued, frames)
    exact(stop, played['hit'], 'completion times')
    require(inputs.hexdigest() == played['history_sha256'].item(), 'Archive history mismatch')
    data = {k: np.concatenate([r[k] for r in saved]) for k in saved[0]}
    order = np.lexsort((data['step'], data['maze']))
    roots = {k: v[order] for k, v in data.items()}
    roots['actions'] = directions(len(order))
    return roots


def roots_from(continued):
    files = manifest(continued, models.CONTINUED)
    base = 'Student/eval/'
    with np.load(verified(continued, files, base+'probes.npz'), allow_pickle=False) as p, \
            np.load(verified(continued, files, base+'1060000/predictions.npz'), allow_pickle=False) as z:
        return reconstruct({k: p[k] for k in ('history', 'lights', 'starts')},
                           {k: z[k] for k in ('actions', 'after', 'hit', 'history_sha256')})


def imagine(roots, predict, chunk=64):
    """No actual states or future lights are consulted after branching."""
    actions = roots['actions']
    n, steps = actions.shape
    require(n == 4*len(roots['history']) and steps == STEPS, 'Branch dimensions')
    output = np.empty((n, STEPS, 64, 64), np.uint8)
    digest = hashlib.sha256()
    history = np.repeat(roots['history'], 4, axis=0)
    lamps = np.repeat(roots['lamp'], 4, axis=0)
    for t in range(steps):
        for start in range(0, n, chunk):
            part = slice(start, start+chunk)
            before = history[part]
            a, lamp = actions[part, t], lamps[part]
            issued = append(before, light(before[:, -1], a, lamp))
            digest.update(issued)
            result = predict(issued)
            output[part, t] = result
            # Restore only the issued command, even on unreadable predicted boards.
            history[part] = append(issued, light(result, a, lamp))
        print('Recorded step', t+1, 'for', n, 'branches', flush=True)
    return dict(results=output, history_sha256=np.array(digest.hexdigest()))


@torch.inference_mode()
def evaluate(out, vision, previous, continued):
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    roots = roots_from(continued)
    save(out/'roots.npz', roots)
    print('Matched recorded histories', len(roots['step']), 'mazes', len(np.unique(roots['maze'])), flush=True)
    codec, net = initial(vision, 'cuda')
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, net)), 'Expected frozen models')
    original = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    archive(out/'config.json', dict(previous=models.PREVIOUS, continued=models.CONTINUED,
                                   ages=list(AGES), seed=SEED, steps=STEPS, torch=str(torch.__version__),
                                   device=torch.cuda.get_device_name(), cuda=torch.version.cuda), False)

    def predict(x):
        return eight.forecast(codec, net, torch.from_numpy(x).cuda())[:, 0].cpu().numpy()

    for age in AGES:
        weights = models.weights_for(previous, continued, 'Teacher', age)
        vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        print('Frozen teacher', age, flush=True)
        rows = imagine(roots, predict)
        rows['weights_sha256'] = np.array(hashlib.sha256(weights).hexdigest())
        save(out/f'{age//1000}k.npz', rows)
        exact(parameters_to_vector(net.parameters()).cpu().numpy(), weights, 'frozen predictor')
        check_base(codec, original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'previous', 'continued'):
        parser.add_argument('--'+key, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
