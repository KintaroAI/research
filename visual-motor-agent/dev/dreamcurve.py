"""Task 484. Frozen open-loop maze forecasts through continued learning."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
from folio_eval import archive
import longdream
import longdream_scores as scores
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
from salience import WIDTH
from stream_live import save


PREVIOUS = '4c3d5df0c11cf542f51acb77c6d5b1c3440152df1a5d1e5299131a538358efe9'
CONTINUED = '78607ad8176619b3a1b58b98f1e68a050ad6a3064f0a33c1c60f81f79265b777'
BASELINE = '6d82180bca1e1575879da8d22e703d92b08d0cc50721cf7ffa5cf07847de1053'
ARMS = ('Student', 'Teacher')
TICKS = (12000, 24000, 36000, 48000, 60000)
MODELS = [(a, t) for t in (60000, 12000, 24000, 36000, 48000) for a in ARMS]+[('Original', 0)]
MODES = ('walk', 'wall', 'reverse', 'random', 'free')
HORIZONS = (1, 2, 4, 8, 16, 32)
SEED = 48401
BASE = 1000000


def retrace(walk):
    """Follow the first eight decisions, undo them in reverse order, then repeat."""
    outward = walk[:, :8]
    require(outward.shape[1] == 8 and ((outward >= 0) & (outward < 4)).all(), 'Expected directions')
    back = np.bitwise_xor(outward[:, ::-1], 1)  # U/D and L/R are adjacent pairs
    return np.tile(np.column_stack((outward, back)), (1, 2))


def probes(baseline):
    data, schedule = longdream.scripts()
    files = manifest(baseline, BASELINE)
    with np.load(verified(baseline, files, 'eval/probes.npz'), allow_pickle=False) as old:
        require(set(data) == set(old), 'Unexpected vm454 probes')
        for k, v in data.items():
            exact(v, old[k], 'vm454 '+k)
    data['reverse'] = retrace(data['walk'])
    data['random'] = np.random.default_rng(SEED).integers(0, 4, data['walk'].shape, dtype=np.int8)
    return data, schedule


def source(previous, continued, arm, tick):
    require((arm, tick) in MODELS, 'Unknown snapshot')
    directory, digest = (previous, PREVIOUS) if tick <= TICKS[0] else (continued, CONTINUED)
    folder = 'Student' if tick == 0 else arm
    files = manifest(directory, digest)
    return directory, files, f'{folder}/', str(BASE+tick)


def weights_for(previous, continued, arm, tick):
    directory, files, root, clock = source(previous, continued, arm, tick)
    name = f'demo/weights/{clock}.npy'
    path = verified(directory, files, root+name)
    if tick == 0:
        require(files[root+name] == files['Teacher/'+name], 'Expected identical original models')
    w = np.load(path, allow_pickle=False)
    require(w.shape == (WIDTH,) and w.dtype == np.float32 and np.isfinite(w).all(), 'Invalid weights')
    return w


def check_script(key, rows, data, schedule):
    if key == 'free':
        return
    exact(rows['actions'], data[key], 'fixed commands')
    require(rows['scored'].all(), 'Early end to a scripted walk')
    if key in ('walk', 'reverse'):
        require(rows['moved'].all(), 'Unexpected stall')
        if key == 'reverse':
            for index in (15, 31):
                exact(rows['after'][:, index], data['starts'], 'return to start')
    if key == 'wall':
        require((rows['wall'] | rows['moved']).all(), 'Unexpected boundary attempt')
        require(scores.schedule(rows['wall'])[1] == schedule, 'Changed contact timing')


def summarize(starts, rows):
    report = scores.summary(starts, rows)
    report['horizon'] = {str(h): scores.horizon(rows, h) for h in HORIZONS}
    return report


@torch.inference_mode()
def evaluate(out, vision, previous, continued, baseline):
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, 'cuda')
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, net)), 'Expected frozen networks')
    original = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    data, schedule = probes(baseline)
    starts = data['starts']
    root = out/'eval'
    root.mkdir(parents=True, exist_ok=True)
    save(root/'probes.npz', data)
    archive(out/'config.json', dict(previous=PREVIOUS, continued=CONTINUED, baseline=BASELINE,
                                   seed=SEED, horizons=list(HORIZONS), modes=list(MODES),
                                   checkpoints=list(map(list, MODELS)), torch=str(torch.__version__),
                                   device=torch.cuda.get_device_name(), cuda=torch.version.cuda), False)

    def predict(batch):
        parts = torch.from_numpy(batch).split(64)
        return np.concatenate([eight.forecast(codec, net, x.cuda())[:, 0].cpu().numpy() for x in parts])

    for arm, tick in MODELS:
        folder = root/arm/str(tick)
        folder.mkdir(exist_ok=True, parents=True)
        weights = weights_for(previous, continued, arm, tick)
        vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        report = dict(arm=arm, tick=tick, games=len(starts), schedule=schedule)
        print('Frozen', arm, tick, flush=True)
        for mode in MODES:
            rows = longdream.rollout(starts, data['history'], data['lights'], predict, data.get(mode))
            rows.update(scores.outcomes(starts, rows['actions'], rows['results']))
            rows['weights_sha256'] = np.array(hashlib.sha256(weights).hexdigest())
            check_script(mode, rows, data, schedule)
            report[mode] = summarize(starts, rows)
            save(folder/(mode+'.npz'), rows)
            print(arm, tick, mode, 'prefixes', [report[mode]['horizon'][str(h)]['prefix'] for h in HORIZONS],
                  'clicks', report[mode]['totals']['clicks'], flush=True)
        check_base(codec, original)
        exact(parameters_to_vector(net.parameters()).cpu().numpy(), weights, 'frozen predictor')
        archive(folder/'summary.json', report, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'previous', 'continued', 'baseline'):
        parser.add_argument('--'+key, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
