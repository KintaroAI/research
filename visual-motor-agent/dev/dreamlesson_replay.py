"""Task 486. Replay the boundary updates and compare every training term."""
import argparse
from pathlib import Path

import numpy as np
import torch

from dreamlesson import STOP, lesson_step
from eight_verify import load
import livemaze as live
from livemaze_verify import reconstruct
from longmentor import START, restore
import mazementor
from paired_check import readout
from paired_verify import choose
from priming_audit import require
from randommoves import REFERENCE
from ratecontrol_check import exact, manifest, verified


def replay(out, previous, reference, vision):
    plan = load(out/'mazes.npz')
    control = load(verified(reference, manifest(reference, REFERENCE), 'mazes.npz'))
    for k in plan:
        exact(plan[k], control[k], 'live plan '+k)
    data = load(out/'Student.npz')
    film, _ = reconstruct(plan, data)
    work = load(out/'learning.npz')
    labels = readout(np.zeros(STOP, bool), data['hit'] | data['timeout'])
    exact(work['valid'], labels[START-live.train.WARM:], 'resumed masks')
    terms = np.column_stack((work['losses'], work['disagreement']))
    lessons = load(out/'lessons.npz')
    with np.load(out/'dreams.npz', allow_pickle=False) as z:
        rows = z['chosen'] >= 0
        exact(z['ticks'][rows], lessons['ticks'], 'lesson positions')
        chosen = z['chosen'][rows]
    index = dict(zip(lessons['ticks'], range(len(chosen)), strict=True))
    folder = out/'demo/optimizer'
    for begin in (START, STOP-500):
        state = restore(previous) if begin == START else load(folder/f'{begin}.npz')
        model = mazementor.learner(vision, state)
        forecast = live.Predictor(model)
        teacher = torch.from_numpy(state['teacher']).cuda()
        n = 0
        for i in range(begin, begin+500):
            inputs = film[2*i-8:2*i+25]
            for frames, key in ((inputs[8:32], 'policy'), (inputs[9:], 'outcome')):
                prediction = forecast(frames)
                exact(prediction, data[key][i], 'prediction '+key)
                if key == 'policy':
                    require(choose(prediction) == data['actions'][i], 'Different command')
            valid = work['valid'][i-START]
            if i+1 in index:
                k = index[i+1]
                lamp = plan['lights'][data['game'][i], data['step'][i]]
                losses, image, loss = lesson_step(model, inputs, valid, chosen[k], lamp)
                exact(image, lessons['forecast'][k], 'lesson forecast')
                require(lessons['loss'][k] == loss, 'Different command loss')
                n += 1
            else:
                losses = model.pair(torch.from_numpy(inputs), torch.from_numpy(valid))
            exact(losses.cpu().numpy(), terms[i-START], 'update terms')
            teacher.lerp_(model.opt.weights, .0001)
            require(torch.equal(teacher, model.teacher.weights), 'Moving teacher')
        saved = load(folder/f'{begin+500}.npz')
        for key, value in live.train.state_at(model, live.BASE+begin+500-live.train.WARM).items():
            exact(value, saved[key], key)
        exact(teacher.cpu().numpy(), saved['teacher'], 'teacher state')
        print(begin+1, 'to', begin+500, 'including', n, 'lessons. Matched predictions, terms, Adam and EMA.',
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous', 'reference', 'vision'):
        parser.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(**vars(parser.parse_args()))
