"""Task 480. Recreate the first and last 500 updates of the resumed pair."""
import argparse
from pathlib import Path

import numpy as np
import torch

from eight_verify import load
import livemaze as live
from livemaze_verify import reconstruct
import mazementor as mentor
from longmentor import START, STOP, restore
from paired_check import readout
from paired_verify import choose
from priming_audit import require
from ratecontrol_check import exact


def replay(out, previous, vision, interventions=False, queries=False, double_queries=False):
    prior = restore(previous)
    plan = load(out/'mazes.npz')
    data = load(out/'Student.npz')
    if queries or double_queries:
        from boardqueries import schedule, simulate, query_step, double_schedule
        query = load(out/'queries.npz')
        exact(query['direction'], double_schedule() if double_queries else schedule(), 'query directions')
    if interventions:
        from randommoves import schedule
        forced = schedule()
        saved_moves = load(out/'injections.npz')
        exact(forced, saved_moves['forced'], 'random direction schedule')
        exact(choose(data['policy']), saved_moves['proposed'], 'unmodified proposals')
    else:
        forced = np.full(STOP, -1, np.int8)
    film, _ = reconstruct(plan, data, forced)
    work = load(out/"learning.npz")
    labels = readout(forced >= 0, data["hit"] | data["timeout"])
    exact(work["valid"], labels[START-live.train.WARM:], "resumed masks")
    losses = np.column_stack((work['losses'], work['disagreement']))
    folder = out/'demo/optimizer'
    for begin in (START, STOP-500):
        state = prior if begin == START else load(folder/f'{begin}.npz')
        model = mentor.learner(vision, state)
        forecast = live.Predictor(model)
        # A second, independent EMA over actual post-Adam weights, outside graph capture.
        teacher = torch.from_numpy(state["teacher"]).cuda()
        changed = maximum = 0
        for i in range(begin, begin+500):
            history = film[2*i:2*i+25]
            for frames, key in ((history[:-1], 'policy'), (history[1:], 'outcome')):
                prediction = forecast(frames)
                error = np.abs(prediction.astype(np.int16)-data[key][i])
                changed += int(np.count_nonzero(error))
                maximum = max(maximum, int(error.max()))
                if key == 'policy':
                    proposal = choose(prediction)
                    if interventions:
                        require(proposal == saved_moves['proposed'][i], 'Different proposal')
                    action = forced[i] if forced[i] >= 0 else proposal
                    require(action == data['actions'][i], 'Different executed command')
            inputs = film[2*i-8:2*i+25]
            mask = work['valid'][i-START]
            if (queries or double_queries) and query['direction'][i] >= 0:
                j = np.searchsorted(query['ticks'], i+1)
                require(query['ticks'][j] == i+1, 'Missing replayed query')
                lamp = plan['lights'][data['game'][i], data['step'][i]]
                _, command, target = simulate(data['before'][i], query['direction'][i], lamp)
                loss, image, mse, digest = query_step(model, inputs, mask, command, target)
                exact(image, query['forecast'][j], 'simulated outcome forecast')
                require(mse == query['mse'][j] and digest == query['input_sha256'][j], 'Query loss or history')
            else:
                loss = model.pair(torch.from_numpy(inputs), torch.from_numpy(mask))
            exact(loss.cpu().numpy(), losses[i-START], 'training objective')
            teacher.lerp_(model.opt.weights, .0001)
            require(torch.equal(teacher, model.teacher.weights), 'Different teacher update')
        saved = load(folder/f'{begin+500}.npz')
        for key, value in live.train.state_at(model, live.BASE+begin+500-live.train.WARM).items():
            exact(value, saved[key], key)
        exact(teacher.cpu().numpy(), saved['teacher'], 'teacher')
        require(maximum <= 1 and changed < 4096, 'GPU forecast drift exceeds rounding tolerance')
        print('Exact commands, losses, Adam and teacher for decisions', begin+1, 'to', begin+500,
              'forecast differences', changed, 'of', 1000*4096, 'pixels with max', maximum, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--interventions', action='store_true')
    group.add_argument('--queries', action='store_true')
    group.add_argument('--double-queries', action='store_true')
    for name in ('out', 'previous', 'vision'):
        parser.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(**vars(parser.parse_args()))
