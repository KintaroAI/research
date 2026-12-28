"""C54. Local competitive cells choose practice from a stream of noisy scenes."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from benchmark_receptive import make_conjunction_data
from column import SoftWTACell

POLICIES = ('Random', 'Independent', 'Shared', 'Late', 'Spaced')
CHECKS = (0, 8, 16, 32, 56, 64)
SEEDS = (42, 43)
STEPS, WIDTH, BATCH, TEST = 64, 8, 8, 4096
CELLS, UNITS, CLASSES = 4, 8, 4


@dataclass
class Preview:
    responses: torch.Tensor  # cell x example x prototype
    prediction: torch.Tensor  # example x class
    scores: torch.Tensor  # one disagreement score per local example


class Group:
    """Four competitive cells. Each prototype has its own label counts."""

    def __init__(self):
        self.cells = [SoftWTACell(WIDTH, UNITS, temperature=0.3, lr=0.2,
                                  match_threshold=0.5, usage_decay=0.99) for _ in range(CELLS)]
        self.counts = torch.ones((CELLS, UNITS, CLASSES), dtype=torch.float64)

    def preview(self, field):
        responses = torch.stack([c.forward(field) for c in self.cells])
        nearest = responses.argmax(dim=2)
        votes = self.counts[torch.arange(CELLS)[:, None], nearest]
        forecasts = votes / votes.sum(dim=2, keepdim=True)
        prediction = forecasts.mean(dim=0)
        scores = ((forecasts-prediction)**2).mean(dim=0).sum(dim=1)
        return Preview(responses, prediction, scores)

    def observe(self, field, responses, answer):
        winners = []
        for i, cell in enumerate(self.cells):
            # Recruitment may redirect the update away from the pre-feedback winner.
            winner, _ = cell.update(field, responses[i])
            self.counts[i, winner, answer] += 1
            winners.append(winner)
        return winners

    def state(self):
        return [dict(prototypes=c.prototypes.tolist(), usage=c.usage.tolist(), counts=t.tolist())
                for c, t in zip(self.cells, self.counts, strict=True)]


def choose(scores, policy, step):
    """Only scores cross the boundary between the two local groups."""
    if policy not in POLICIES or not 1 <= step <= STEPS:
        raise ValueError('Invalid policy or step')
    local = scores.argmax(dim=1).tolist()
    private = (policy == 'Independent' or (policy == 'Late' and step > 56)
               or (policy == 'Spaced' and step % 8 == 0))
    if private:
        return local, list(local), False
    i = 0 if policy == 'Random' else int(scores.mean(dim=0).argmax())
    return local, [i, i], True


def train_step(groups, inputs, reveal, policy, step):
    fields = inputs.split(WIDTH, dim=1)
    views = [g.preview(x) for g, x in zip(groups, fields, strict=True)]
    scores = torch.stack([v.scores for v in views])
    local, chosen, shared = choose(scores, policy, step)
    predictions = [v.prediction[i].tolist() for i, v in zip(chosen, views, strict=True)]
    answers = [reveal(j, i) for j, i in enumerate(chosen)]
    winners = [g.observe(fields[j][i], views[j].responses[:, i], answers[j])
               for j, (g, i) in enumerate(zip(groups, chosen, strict=True))]
    return dict(step=step, shared=shared, scores=scores.tolist(), local=local,
                chosen=chosen, predictions=predictions, answers=answers, winners=winners)


def metrics(p, y):
    assert torch.allclose(p.sum(dim=1), p.new_ones(len(p))) and (p >= 0).all()
    brier = ((p - one_hot(y, p.shape[1]))**2).sum(dim=1).mean()
    accuracy = (p.argmax(dim=1) == y).double().mean()
    return brier.item(), accuracy.item()


def joint(left, right):
    return (left[:, :, None]*right[:, None, :]).flatten(1)


def evaluate(groups, inputs, targets, steps):
    views = [g.preview(x) for g, x in zip(groups, inputs.split(WIDTH, dim=1), strict=True)]
    local = [metrics(v.prediction, targets[:, j]) for j, v in enumerate(views)]
    p = joint(views[0].prediction, views[1].prediction)
    brier, accuracy = metrics(p, CLASSES*targets[:, 0] + targets[:, 1])
    used = [[len(torch.unique(w)) for w in v.responses.argmax(dim=2)] for v in views]
    distinct = sum(len(set(s['chosen'])) for s in steps)
    overrides = [sum(s['local'][j] != s['chosen'][j] for s in steps) for j in range(2)]
    different = sum(a != b for a, b in (s['chosen'] for s in steps))
    conflicts = sum(a != b for a, b in (s['local'] for s in steps))
    assert distinct == len(steps) + different
    return dict(brier=brier, accuracy=accuracy, local_brier=[x[0] for x in local],
                local_accuracy=[x[1] for x in local], used=used, distinct=distinct,
                overrides=overrides, private=sum(not s['shared'] for s in steps),
                different=different, conflicts=conflicts)


def dataset(seed):
    # Use the separate field labels so each group sees only its chosen target.
    x, y, _ = make_conjunction_data(STEPS*BATCH+TEST, n_inputs=2*WIDTH, n_features=2,
                                    n_values=CLASSES, noise=0.2, seed=seed)
    return torch.from_numpy(x), torch.from_numpy(y).long()


def experiment(seed, policy, inputs, targets):
    torch.manual_seed(seed)
    groups = [Group(), Group()]
    steps, states, report = [], {}, {}
    for step in range(STEPS+1):
        if step:
            start = (step-1)*BATCH

            def reveal(side, position):
                return targets[start+position, side].item()

            # A schedule can select an existing policy using only the step number.
            current = policy(step) if callable(policy) else policy
            steps.append(train_step(groups, inputs[start:start+BATCH], reveal, current, step))
        if step in CHECKS:
            assert all(torch.all(g.counts.sum(dim=(1, 2)) == UNITS*CLASSES+step) for g in groups)
            states[str(step)] = [g.state() for g in groups]
            result = evaluate(groups, inputs[STEPS*BATCH:], targets[STEPS*BATCH:], steps)
            assert [g.state() for g in groups] == states[str(step)]
            if step == 0:
                assert result['brier'] == 15/16
            report[str(step)] = result
    return dict(steps=steps, states=states), report


def compare(reports, first, second, checks):
    deltas = [r['runs'][first][str(t)]['brier'] - r['runs'][second][str(t)]['brier']
              for r in reports for t in checks]
    return ('lower' if max(deltas) < 0 else 'higher' if min(deltas) > 0 else 'mixed'), deltas


@torch.no_grad()
def run(out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print('torch', torch.__version__, 'CPU threads', torch.get_num_threads())
    evidence, summary = [], []
    for seed in SEEDS:
        inputs, targets = dataset(seed)
        traces, reports = {}, {}
        for policy in POLICIES:
            traces[policy], reports[policy] = experiment(seed, policy, inputs, targets)
            assert traces[policy]['states']['0'] == traces['Random']['states']['0']
            print(seed, policy, reports[policy]['64'], flush=True)
        for name, n in (('Late', 56), ('Spaced', 7)):
            assert traces[name]['steps'][:n] == traces['Shared']['steps'][:n]
        assert traces['Late']['states']['56'] == traces['Shared']['states']['56']
        evidence.append(dict(seed=seed, runs=traces))
        summary.append(dict(seed=seed, runs=reports))
    for a, b, checks in [('Independent', 'Random', (32, 64)), ('Shared', 'Random', (32, 64)),
                         ('Shared', 'Independent', (64,)), ('Late', 'Shared', (64,)),
                         ('Spaced', 'Shared', (64,)), ('Spaced', 'Late', (64,))]:
        print(a, 'minus', b, 'at', checks, compare(summary, a, b, checks))
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [('evidence', evidence), ('summary', summary)]:
        (out/(name+'.json')).write_text(json.dumps(data, allow_nan=False,
                                                   indent=2 if name == 'summary' else None)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    run(parser.parse_args().out)
