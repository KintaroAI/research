"""Task 479. A live paired student and a teacher tracking its weights after each update."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from correction_model import check_base
from cursormean_train import MeanTeacher, MEAN
import livemaze as live
import paired_eval
import paired_train as train
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import save_npy
from stream_live import save

CONTROL = '57250cf2b64a44a85ba1442fef7a352b2a12d25ecfd54a74e60bf7135bf6bf13'
ARMS = ('Student', 'Teacher')


class Student(train.Paired):
    def __init__(self, codec, net, weights):
        super().__init__(codec, net, weights)
        self.teacher = MeanTeacher('Mean', copy.deepcopy(net), self.opt.weights, live.N-train.WARM)
        require(self.teacher.weights.data_ptr() != self.opt.weights.data_ptr(), 'Teacher alias')
        require(not any(p.requires_grad for p in self.teacher.net.parameters()), 'Teacher gradients')

    def update(self, additional=None):
        clips = torch.stack((self.batch[:32], self.batch[1:]))
        history = self.codec.codes(clips[:, :24])
        prediction = history[:, -1:]+self.net.ahead_block(history)
        code, pixel = train.objective(prediction, clips[:, 24:], self.valid, self.codec)
        # Match vm432 over both complete forecasts. Only real targets depend on the reset mask.
        extra = self.teacher.disagreement(prediction, self.codec.paint(prediction), history, self.codec)
        objective = code+pixel+extra
        if additional is not None:
            objective = objective+additional
        objective.backward()
        gradient = torch.cat([p.grad.flatten() for p in self.net.parameters()])
        self.net.zero_grad(set_to_none=True)
        self.opt.advance(gradient, self.dense)
        self.teacher.follow(self.opt.weights)
        return torch.stack((code.detach(), pixel.detach(), *self.teacher.current.unbind()))


def learner(vision, state):
    codec, net = initial(vision, 'cuda')
    model = Student(codec, net, torch.from_numpy(state['weights']).cuda())
    for key in ('m', 'v'):
        getattr(model.opt, key).copy_(torch.from_numpy(state[key]))
    model.opt.steps.fill_(int(state['steps']))
    model.opt.mask.fill_(True)
    if 'teacher' in state:
        model.teacher.weights.copy_(torch.from_numpy(state['teacher']))
    return model


def snapshot(out, model, tick):
    clock = live.BASE+max(0, tick-train.WARM)
    state = train.state_at(model, clock)
    teacher = model.teacher.weights.cpu().numpy()
    require(np.isfinite(teacher).all(), 'Nonfinite teacher')
    if tick in live.OPT:
        np.savez(out/f'demo/optimizer/{tick}.npz', **state, teacher=teacher)
    if tick in live.TICKS:
        for arm, weights in zip(ARMS, (state['weights'], teacher), strict=True):
            save_npy(out/arm/f'demo/weights/{live.BASE+tick}.npy', weights)


def run(out, control, parent, vision):
    files = manifest(control, CONTROL)
    with np.load(verified(control, files, 'mazes.npz'), allow_pickle=False) as z:
        plan = dict(z)
    state = live.inherited(parent)
    model = learner(vision, state)
    cfg = dict(parent=live.PARENT, first=live.parent_run.PARENT, seed=live.SEED, vision=train.VISION,
               n=live.N, warm=train.WARM, params=train.WIDTH, lr=model.opt.lr, weight=train.FIRST_WEIGHT,
               excluded=46841, age=int(state['steps']), torch=str(torch.__version__),
               cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    require(cfg == json.loads(verified(control, files, 'config.json').read_text()), 'vm463 settings')
    cfg.update(control=CONTROL, ema=model.teacher.rate, penalty=MEAN)
    for key, value in train.state_at(model, live.BASE).items():
        np.testing.assert_array_equal(value, state[key], strict=True)
    np.testing.assert_array_equal(model.teacher.weights.cpu().numpy(), state['weights'], strict=True)
    original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
    (out/'demo/optimizer').mkdir(parents=True)
    for arm in ARMS:
        (out/arm/'demo/weights').mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(cfg, indent=2)+'\n')
    snapshot(out, model, 0)
    print('Both vm453 copies restored, age', cfg['age'], 'teacher', cfg['ema'], 'penalty', MEAN)
    losses = torch.empty((live.N-train.WARM, 4), device='cuda')
    valid = np.empty((len(losses), 2, 8), bool)
    windows = []

    def update(tick, frames, targets):
        offset = tick-1-train.WARM
        valid[offset] = targets
        losses[offset].copy_(model.pair(torch.from_numpy(frames), torch.from_numpy(targets)))
        if tick in live.AUDIT:
            windows.append(model.batch.cpu().numpy())
        if tick in live.TICKS or tick in live.OPT:
            snapshot(out, model, tick)

    data = live.play(plan, live.Predictor(model), update)
    require(model.count == len(losses) and torch.isfinite(losses).all(), 'Missing or invalid updates')
    check_base(model.codec, original)
    save(out/'Student.npz', data)
    terms = losses.cpu().numpy()
    save(out/'learning.npz', dict(losses=terms[:, :2], disagreement=terms[:, 2:], valid=valid,
                                  windows=np.stack(windows), ticks=np.array(sorted(live.AUDIT))))
    with np.load(verified(control, files, 'Learn.npz'), allow_pickle=False) as z:
        for k in ('actions', 'before', 'after'):
            np.testing.assert_array_equal(data[k][:17], z[k][:17], strict=True)
        for k in ('policy', 'outcome'):
            delta = np.abs(data[k][:17].astype(np.int16)-z[k][:17])
            print('Initial', k, 'changed pixels', np.count_nonzero(delta), 'max', delta.max())
            require(delta.max() <= 1 and delta.mean() < .001, 'Pre-update forecast drift')
    print(model.count, 'updates, unchanged vision, pre-update actions match vm463')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('play', 'eval'))
    for name in ('out', 'control', 'vision', 'parent'):
        parser.add_argument('--'+name, type=Path, required=name != 'parent')
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.mode == 'play':
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.out, args.control, args.parent, args.vision)
    else:
        for tick in live.TICKS:
            for arm in ARMS:
                print('Frozen evaluation', arm, tick)
                paired_eval.evaluate(args.out/arm, args.vision, live.BASE+tick)
