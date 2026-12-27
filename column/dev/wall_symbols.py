"""Two local learners and a one-symbol channel on a 3x3 cursor board."""

import argparse
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random


class Sender:
    """Competitive online clustering. The prototype index is the entire message."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.visits = []
        self.sums = []

    def distance(self, x, i):
        n = self.visits[i]
        return Fraction(sum((v*n-s)**2 for v, s in zip(x, self.sums[i], strict=True)), n*n)

    def send(self, x, learn=False):
        if self.visits:
            best = min(range(len(self.visits)), key=lambda i: self.distance(x, i))
            if not learn:
                return best
            if len(self.visits) == self.capacity or self.distance(x, best) == 0:
                self.visits[best] += 1
                self.sums[best] = [v+s for v, s in zip(x, self.sums[best])]
                return best
        elif not learn:
            raise ValueError('Empty sender')
        # Every unused prototype is free to specialize in a previously unseen patch.
        self.visits.append(1)
        self.sums.append(list(x))
        return len(self.visits)-1


class Receiver:
    """Separate predictions of hidden tiles and of the two command outcomes."""

    def __init__(self, capacity):
        self.votes = [[0] * 4 for _ in range(capacity)]
        self.pooled = [0] * 4

    def read(self, message):
        if message is None:  # Silence during tests
            return self.pooled
        if type(message) is not int or not 0 <= message < len(self.votes):
            raise ValueError('Expected a single legal symbol')
        return self.votes[message]

    def restore(self, message):
        a, b = self.read(message)[:2]
        return int(a > 0), int(b > 0)

    def move(self, message, side):
        return int(self.read(message)[2+side] >= 0)

    def learn(self, message, side, clean, moved):
        if message is None:
            raise ValueError('Silence is a frozen control')
        for counters in (self.read(message), self.pooled):
            for i, label in enumerate(clean):
                counters[i] += 2*label-1
            counters[2+side] += 2*moved-1


# Everything below belongs to the simulator and evaluator.
BITS = tuple(product((0, 1), repeat=2))
LAYOUTS = tuple(product((0, 1), repeat=4))
TRAIN = tuple(p for p in LAYOUTS if sum(p) % 2 == 0)
HELD = tuple(p for p in LAYOUTS if sum(p) % 2 == 1)
CHECKS = (1, 4, 16)
INTERVENTIONS = ('clean', 'requested', 'other', 'silence', 'hidden', 'shuffle')


def board(layout, walls):
    a, b, c, d = layout
    return a, b, c, walls[0], None, walls[1], 0, d, 0


def crop(pixels, wider):
    return (pixels[3], pixels[5]) + ((pixels[1],) if wider else ())


def flip(walls, side):
    return tuple(w ^ (i == side) for i, w in enumerate(walls))


def lesson(sender, receiver, wider, pixels, command):
    message = sender.send(crop(pixels, wider), learn=True)
    walls = receiver.restore(message)
    prediction = receiver.move(message, command)
    # Only the simulator supplies targets, and only after this decision.
    actual = (pixels[3], pixels[5])
    moved = int(pixels[3 + 2*command] == 0)
    receiver.learn(message, command, actual, moved)
    return message, walls == actual, prediction == moved


def blank():
    return dict(n=0, pair=0, moves=0, left=0, right=0, flips=0,
                changed_requested_only=0, changed_other_only=0)


def score(tally, receiver, message, original, side, walls):
    pair = receiver.restore(message)
    move = receiver.move(message, side)
    correct = move == 1-walls[side]
    before, initial_move = original
    tally['n'] += 1
    tally['pair'] += pair == walls
    tally['moves'] += correct
    tally['right' if side else 'left'] += correct
    tally['flips'] += move != initial_move
    tally['changed_requested_only'] += pair == flip(before, side)
    tally['changed_other_only'] += pair == flip(before, 1-side)


def evaluate(sender, receiver, wider):
    before = deepcopy((vars(sender), vars(receiver)))
    scores = {key: blank() for key in INTERVENTIONS}
    rows = []
    for layout in HELD:
        # All messages are chosen before considering either command.
        codes = {w: sender.send(crop(board(layout, w), wider)) for w in BITS}
        for walls, code in codes.items():
            hidden = sender.send(crop(board(layout, (0, 0)), wider))
            restored = receiver.restore(code)
            moves = [receiver.move(code, side) for side in range(2)]
            rows.append(dict(symbol=code, hidden=hidden, restored=restored, moves=moves))
            for side in range(2):
                initial = (restored, moves[side])
                for key, intervention in (
                        ('clean', code), ('silence', None), ('hidden', hidden),
                        ('requested', codes[flip(walls, side)]),
                        ('other', codes[flip(walls, 1-side)])):
                    score(scores[key], receiver, intervention, initial, side, walls)
                # Marginalize a uniform donor independently, including identical states.
                for independent in codes.values():
                    score(scores['shuffle'], receiver, independent, initial, side, walls)
    if before != (vars(sender), vars(receiver)):
        raise AssertionError('Frozen probes changed one of the learners')
    for key in ('silence', 'hidden', 'shuffle'):
        t = scores[key]
        if 2*t['moves'] != t['n'] or 4*t['pair'] != t['n']:
            raise AssertionError(f'Uninformative control {key} departed from chance')
    hit, k = scores['clean'], sender.capacity
    if 4*hit['pair'] > k*hit['n'] or 8*hit['moves'] > (4+k)*hit['n']:
        raise AssertionError('Exceeded channel limit')
    return dict(sender=before[0], receiver=before[1], rows=rows, scores=scores)


def passes(capacity, scores):
    clean, requested, other = (scores[k] for k in ('clean', 'requested', 'other'))
    n = clean['n']
    ceiling = 4*clean['pair'] == capacity*n and 8*clean['moves'] == (4+capacity)*n
    precise = (requested['flips'] == requested['changed_requested_only'] == n and
               other['flips'] == 0 and other['changed_other_only'] == n)
    return ceiling and (capacity == 2 or precise)


def run(capacity, wider, seed):
    rng = Random(seed)
    sender, receiver = Sender(capacity), Receiver(capacity)
    traces, checks = [], []
    for sweep in range(1, max(CHECKS)+1):
        episodes = list(product(TRAIN, BITS, (0, 1)))
        rng.shuffle(episodes)
        trace = []
        for layout, walls, command in episodes:
            token, pair, move = lesson(sender, receiver, wider, board(layout, walls), command)
            trace.append(f'{token}{int(pair)}{int(move)}')
        traces.append(trace)
        if sweep in CHECKS:
            checks.append(dict(sweep=sweep, **evaluate(sender, receiver, wider)))
    return dict(capacity=capacity, wider=wider, seed=seed, traces=traces, checks=checks,
                passed=passes(capacity, checks[-1]['scores']))


def experiment():
    runs = [run(k, wide, seed) for wide, k, seed in product((False, True), (2, 4), (0, 1))]
    return dict(held=HELD, walls=BITS, train=TRAIN, runs=runs,
                passed=all(r['passed'] for r in runs if not r['wider']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    data = experiment()
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(',', ':'))
    (out / 'summary.json').write_text(payload + '\n', encoding='utf-8')
    template = Path(__file__).with_name('wall_symbols.html.in').read_text(encoding='utf-8')
    (out / 'comparison.html').write_text(template.replace('__RESULTS__', payload), encoding='utf-8')
    print('Local sender gate', data['passed'])
    for r in data['runs']:
        t = r['checks'][-1]['scores']['clean']
        print('Wider' if r['wider'] else 'Local', r['capacity'], r['seed'],
              f"Moves {t['moves']}/64, pairs {t['pair']}/64")


if __name__ == '__main__':
    main()
