"""Task 479. Replay the first and last 500 updates, checking both Transformers."""
import argparse
from pathlib import Path

import numpy as np
import torch

from eight_verify import load
import livemaze as live
from livemaze_verify import reconstruct
import mazementor as mentor
from mazementor_verify import training
from paired_verify import choose
from priming_audit import require
from ratecontrol_check import exact, manifest, verified


def replay(out, parent, first, vision, control):
    prior = live.inherited(parent)
    plan = load(verified(control, manifest(control, mentor.CONTROL), 'mazes.npz'))
    data = load(out/'Student.npz')
    film, _ = reconstruct(plan, data)
    work = training(out, data, film)
    losses = np.column_stack((work['losses'], work['disagreement']))
    folder = out/'demo/optimizer'
    for begin in (16, 11500):
        state = prior if begin == 16 else load(folder/f'{begin}.npz')
        model = mentor.learner(vision, state)
        forecast = live.Predictor(model)
        # A second, independent EMA over actual post-Adam weights, outside graph capture.
        teacher = torch.from_numpy(state.get('teacher', state['weights'])).cuda()
        changed = maximum = 0
        for i in range(begin, begin+500):
            history = film[2*i:2*i+25]
            for frames, key in ((history[:-1], 'policy'), (history[1:], 'outcome')):
                prediction = forecast(frames)
                error = np.abs(prediction.astype(np.int16)-data[key][i])
                changed += int(np.count_nonzero(error))
                maximum = max(maximum, int(error.max()))
                if key == 'policy':
                    require(choose(prediction) == data['actions'][i], 'Different executed command')
            inputs = torch.from_numpy(film[2*i-8:2*i+25])
            loss = model.pair(inputs, torch.from_numpy(work['valid'][i-16]))
            exact(loss.cpu().numpy(), losses[i-16], 'training objective')
            teacher.lerp_(model.opt.weights, .0001)
            require(torch.equal(teacher, model.teacher.weights), 'Different teacher update')
        saved = load(folder/f'{begin+500}.npz')
        for key, value in live.train.state_at(model, live.BASE+begin+500-16).items():
            exact(value, saved[key], key)
        exact(teacher.cpu().numpy(), saved['teacher'], 'teacher')
        require(maximum <= 1 and changed < 4096, 'GPU forecast drift exceeds rounding tolerance')
        print('Exact commands, losses, Adam and teacher for decisions', begin+1, 'to', begin+500,
              'forecast differences', changed, 'of', 1000*4096, 'pixels with max', maximum, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'parent', 'first', 'vision', 'control'):
        parser.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(**vars(parser.parse_args()))
