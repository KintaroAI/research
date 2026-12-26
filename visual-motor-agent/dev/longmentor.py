"""Task 480. Extend the verified vm464 pair in the middle of its last maze."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from correction_model import check_base
from eight_verify import load
import livemaze as live
from livemaze_verify import reconstruct
import mazementor as mentor
import paired_eval
import paired_train as train
from priming_audit import require
from ratecontrol_check import exact, manifest, verified
from salience import save_npy
from stream_live import save

PREVIOUS = '4c3d5df0c11cf542f51acb77c6d5b1c3440152df1a5d1e5299131a538358efe9'
START = live.N
STOP = 60000
TICKS = tuple(range(START*2, STOP+1, START))
OPT = (START+500, STOP-500, STOP)
AUDIT = sorted((START+1, START+2, START+6, *TICKS, *OPT[:-1]))


def restore(previous):
    files = manifest(previous, PREVIOUS)
    state = load(verified(previous, files, f'demo/optimizer/{START}.npz'))
    for arm, key in zip(mentor.ARMS, ('weights', 'teacher'), strict=True):
        path = verified(previous, files, f'{arm}/demo/weights/{live.BASE+START}.npy')
        exact(state[key], np.load(path, allow_pickle=False), arm)
    require(state['steps'] == live.BASE+START-2*train.WARM, 'Unexpected Adam age')
    return state


def extended(first, parent, control):
    omitted = live.excluded(first, parent)
    plan = live.schedule(omitted, STOP//9+1)
    prior = load(verified(control, manifest(control, mentor.CONTROL), 'mazes.npz'))
    for k, v in prior.items():
        exact(plan[k][:len(v)], v, 'original maze schedule')
    return plan, len(omitted)


class Resume:
    """Rebuild the simulator using saved forecasts, then hand the next history to the student."""
    def __init__(self, data, film, predict):
        self.data, self.film, self.predict = data, film, predict
        self.index = 0

    def __call__(self, history):
        j = self.index
        self.index += 1
        if j <= len(self.data['actions'])*2:
            exact(history, self.film[j:j+24], 'restored history')
            if j < len(self.data['actions'])*2:
                return self.data['outcome' if j % 2 else 'policy'][j//2]
        return self.predict(history)


def snapshot(out, model, tick, opt=OPT):
    state = train.state_at(model, live.BASE+tick-train.WARM)
    teacher = model.teacher.weights.cpu().numpy()
    require(np.isfinite(teacher).all(), 'Nonfinite teacher')
    if tick in opt:
        np.savez(out/f'demo/optimizer/{tick}.npz', **state, teacher=teacher)
    if tick in TICKS:
        for arm, weights in zip(mentor.ARMS, (state['weights'], teacher), strict=True):
            save_npy(out/arm/f'demo/weights/{live.BASE+tick}.npy', weights)


def run(out, previous, vision, parent, control, first, *, forced=None, metadata=None,
        queries=None, first_check=None, stop=STOP):
    # Preserve the full vm465 layout schedule even for a shorter continuation.
    require(stop in TICKS, 'End at a scheduled evaluation')
    ticks = tuple(t for t in TICKS if t <= stop)
    opt = (START+500, stop-500, stop)
    audit = sorted((START+1, START+2, START+6, *ticks, *opt[:-1]))
    files = manifest(previous, PREVIOUS)
    plan, omitted = extended(first, parent, control)
    old = load(verified(previous, files, 'Student.npz'))
    require(len(old['actions']) == START, 'Incorrect continuation point')
    film, _ = reconstruct(plan, old)
    old_valid = load(verified(previous, files, 'learning.npz'))['valid']
    state = restore(previous)
    model = mentor.learner(vision, state)
    for key, value in train.state_at(model, live.BASE+START-train.WARM).items():
        exact(value, state[key], 'restored Adam '+key)
    exact(model.teacher.weights.cpu().numpy(), state['teacher'], 'restored teacher')
    original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
    cfg = dict(parent=live.PARENT, first=live.parent_run.PARENT, seed=live.SEED, vision=train.VISION,
               n=START, warm=train.WARM, params=train.WIDTH, lr=model.opt.lr, weight=train.FIRST_WEIGHT,
               excluded=omitted, age=live.BASE-train.WARM, torch=str(torch.__version__),
               cuda=torch.version.cuda, device=torch.cuda.get_device_name(), control=mentor.CONTROL,
               ema=model.teacher.rate, penalty=mentor.MEAN)
    require(cfg == json.loads(verified(previous, files, 'config.json').read_text()), 'vm464 settings')
    cfg.update(previous=PREVIOUS, start=START, n=stop, resume_age=int(state['steps']), ticks=ticks)
    if forced is not None:
        require((forced[:START] == -1).all(), 'Intervention before handover')
        cfg.update(metadata)
    if queries is not None:
        require(forced is None, 'Expected greedy play for simulator queries')
        cfg.update(metadata)
    (out/'demo/optimizer').mkdir(parents=True)
    for arm in mentor.ARMS:
        (out/arm/'demo/weights').mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    save(out/'mazes.npz', plan)
    losses = torch.empty((stop-START, 4), device='cuda')
    valid = np.empty((len(losses), 2, 8), bool)
    windows = []

    def update(tick, frames, targets):
        if tick <= START:
            exact(targets, old_valid[tick-1-train.WARM], 'original labels')
            return
        if tick == START+1:
            exact(frames[:-1], film[-32:], 'pending training window')
            require(not model.count, 'Trained on old decisions')
            print('Resuming at', tick, 'Adam', int(state['steps']), 'last game and step',
                  int(old['game'][-1])+1, int(old['step'][-1])+1, flush=True)
        offset = tick-1-START
        valid[offset] = targets
        if queries is None:
            terms = model.pair(torch.from_numpy(frames), torch.from_numpy(targets))
        else:
            terms = queries.step(model, tick, frames, targets)
        losses[offset].copy_(terms)
        if tick in audit:
            windows.append(model.batch.cpu().numpy())
        if tick in ticks or tick in opt:
            snapshot(out, model, tick, opt)
            if tick == ticks[0] and first_check is not None:
                first_check()

    predict = live.Predictor(model)
    print('Reconstructing vm464 prefix from saved forecasts without updates', flush=True)
    data = live.play(plan, Resume(old, film, predict), update, count=stop, forced=forced,
                     observe=queries.observe if queries is not None else None)
    require(model.count == stop-START and predict.calls == 2*model.count, 'Wrong update count')
    require(torch.isfinite(losses).all(), 'Invalid objective')
    check_base(model.codec, original)
    for key, value in old.items():
        if value.ndim:
            exact(data[key][:START], value, 'student prefix '+key)
    terms = losses.cpu().numpy()
    save(out/'learning.npz', dict(losses=terms[:, :2], disagreement=terms[:, 2:], valid=valid,
                                  windows=np.stack(windows), ticks=np.array(audit)))
    if forced is not None:
        proposed = live.eight.actions(data['policy'])
        exact(data['actions'], np.where(forced >= 0, forced, proposed), 'executed directions')
        save(out/'injections.npz', dict(forced=forced, proposed=proposed))
    if queries is not None:
        queries.finish(out)
    save(out/'Student.npz', data)
    print(model.count, 'new updates, unchanged vision, matched vm464 prefix')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('play', 'eval'))
    for name in ('out', 'previous', 'vision', 'parent', 'control', 'first'):
        parser.add_argument('--'+name, type=Path, required=name in ('out', 'previous', 'vision'))
    parser.add_argument('--ticks', nargs='+', type=int, choices=TICKS, default=TICKS)
    args = vars(parser.parse_args())
    ticks = args.pop('ticks')
    torch.use_deterministic_algorithms(True)
    if args.pop('mode') == 'play':
        with torch.cuda.stream(torch.cuda.Stream()):
            run(**args)
    else:
        for tick in ticks:
            for arm in mentor.ARMS:
                print('Frozen evaluation', arm, tick, flush=True)
                paired_eval.evaluate(args['out']/arm, args['vision'], live.BASE+tick)
