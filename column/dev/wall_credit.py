"""Credit a small sender's input subsets using only delayed move correctness."""

import argparse
from copy import deepcopy
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random

import wall_symbols as ws


class Gate(ws.Sender):
    """Each gate competes for symbols on its own coordinates only."""

    def __init__(self, capacity, axes):
        super().__init__(capacity)
        self.axes = tuple(axes)

    def send(self, x, learn=False):
        return super().send(tuple(x[i] for i in self.axes), learn)


def gates(capacity, seed):
    groups = list(combinations(range(3), {2: 1, 4: 2}[capacity]))
    Random(seed + 21).shuffle(groups)
    return [Gate(capacity, subset) for subset in groups]


def select(feedback):
    """Feedback is three streams of binary rewards. No command or label input."""
    if len(feedback) != 3 or any(len(stream) != 64 for stream in feedback):
        raise ValueError('Each gate needs one equally long trial')
    if any(type(bit) is not int or bit not in (0, 1) for stream in feedback for bit in stream):
        raise ValueError('Each return signal must be one bit')
    return max(range(3), key=lambda i: sum(feedback[i]))


CHECKS = (4, 8, 16)


def schedule(seed):
    rng = Random(seed)
    for _ in range(max(CHECKS)):
        episodes = list(product(ws.TRAIN, ws.BITS, (0, 1)))
        rng.shuffle(episodes)
        yield episodes


def sweep(sender, receiver, episodes):
    trace = []
    for layout, walls, side in episodes:
        token, pair, correct = ws.lesson(sender, receiver, True, ws.board(layout, walls), side)
        trace.append(f'{token}{int(pair)}{int(correct)}')
    return trace


def evaluate(sender, receiver):
    snapshot = ws.evaluate(sender, receiver, True)
    top = ws.blank()
    for layout, walls in product(ws.HELD, ws.BITS):
        x = ws.crop(ws.board(layout, walls), True)
        original = sender.send(x)
        swap = sender.send((*x[:2], 1-x[2]))
        restored = receiver.restore(original)
        for side in range(2):
            before = (restored, receiver.move(original, side))
            ws.score(top, receiver, swap, before, side, walls)
    snapshot['scores']['top'] = top
    if (snapshot['sender'], snapshot['receiver']) != (vars(sender), vars(receiver)):
        raise AssertionError('Intervention changed the learners')
    return snapshot


def continue_with(sender, receiver, episodes, start):
    traces, checks = [], []
    for i in range(start, len(episodes)):
        traces.append(sweep(sender, receiver, episodes[i]))
        if i+1 in CHECKS:
            checks.append(dict(sweep=i+1, **evaluate(sender, receiver)))
    return dict(traces=traces, checks=checks)


def run(k, seed, reset):
    candidates = gates(k, seed)
    episodes = list(schedule(seed))
    receiver = ws.Receiver(k)
    trials = []
    rewards = []
    for gate, block in zip(candidates, episodes[:3]):
        if reset:
            receiver = ws.Receiver(k)
        trace = sweep(gate, receiver, block)
        binary = [int(row[2]) for row in trace]
        rewards.append(binary)
        trials.append(dict(axes=gate.axes, trace=trace, correct=sum(binary)))

    # No held-out evaluation is consulted. Each assignment receives the same 192 bits.
    credits = []
    for order in permutations(range(3)):
        winner = select([rewards[source] for source in order])
        credits.append(dict(order=order, winner=winner))

    # Identical commitments have identical dynamics. Reuse one trajectory per gate.
    # With tied scores one gate may never win. Keep it as a diagnostic counterfactual.
    arms = [continue_with(g, ws.Receiver(k) if reset else deepcopy(receiver), episodes, 3)
            for g in candidates]
    return dict(capacity=k, seed=seed, reset=reset, trials=trials, credits=credits, arms=arms)


def decide(runs, reset, k):
    passes = []
    clean, uniform = 0, 0
    for run in runs:
        if run['capacity'] != k or run['reset'] != reset:
            continue
        outcomes = [run['arms'][item['winner']]['checks'][-1]['scores'] for item in run['credits']]
        first = outcomes[0]
        passes.append(ws.passes(k, first) and first['requested']['flips'] == k*16
                      and first['other']['flips'] == first['top']['flips'] == 0)
        clean += first['clean']['moves']
        uniform += sum(s['clean']['moves'] for s in outcomes)
    return dict(reset=reset, capacity=k, passes=passes, true_total=clean, permuted_total=uniform,
                passed=len(passes) == 2 and all(passes) and clean*6 > uniform)


def experiment():
    runs = [run(k, seed, reset) for reset, k, seed in product((True, False), (2, 4), (0, 1))]
    baseline = [dict(capacity=k, seed=seed,
                     **continue_with(ws.Sender(k), ws.Receiver(k), list(schedule(seed)), 0))
                for k, seed in product((2, 4), (0, 1))]
    decisions = [decide(runs, reset, k) for reset, k in product((True, False), (2, 4))]
    return dict(runs=runs, baseline=baseline, decisions=decisions, held=ws.HELD, walls=ws.BITS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    data = experiment()
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(',', ':'))
    (out / 'summary.json').write_text(payload + '\n', encoding='utf-8')
    template = Path(__file__).with_name('wall_credit.html.in').read_text(encoding='utf-8')
    (out / 'comparison.html').write_text(template.replace('__RESULTS__', payload), encoding='utf-8')
    for d in data['decisions']:
        print('Reset' if d['reset'] else 'Continuous', d['capacity'], 'IDs',
              f"real {d['true_total']}/128, uniform {d['permuted_total']}/768, gate {d['passed']}")


if __name__ == '__main__':
    main()
