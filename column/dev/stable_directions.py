"""Select a local rule by the stable directions of past texture pairs."""

import argparse
from collections import Counter
from itertools import combinations, permutations, product
import json
from pathlib import Path

from order_branches import LESSON, NEUTRAL, ROWS, RULES, TILES, context, target
from trace_saturation import Selector


class DirectionSelector(Selector):
    """Use the same post-outcome credit assignment in all four modes."""

    def __init__(self, mode):
        super().__init__(saturate=(mode == 'presence'))
        self.mode = mode

    def features(self, opening):
        counts = super().features(opening)
        if self.mode in ('counts', 'presence'):
            return counts
        result = Counter()
        for a, b in combinations(sorted(set(opening)), 2):
            margin = counts[a, b] - counts[b, a]
            result[a, b] = (margin > 0) - (margin < 0)
        return result

    def reliable(self):
        """A feature must be unanimous within branches and opposite between them."""
        if len(self.branches) < 2:
            return {}
        old, new = self.branches
        return {key: v // old.visits for key, v in old.total.items()
                if abs(v) == old.visits and v * new.total[key] == -old.visits * new.visits}

    def select(self, opening):
        if self.mode != 'stable' or len(self.branches) < 2:
            return super().select(opening)
        features = self.features(opening)
        vote = sum(features[k] * sign for k, sign in self.reliable().items())
        return int(vote < 0)


# Only the simulator and scorer know the texture names or the two rules.
TEXTURES = dict(zip('AB.DEF', (*TILES, NEUTRAL, (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0))))
DIRECTIONS = list(combinations(TEXTURES, 2))
TIMES = [(3, 0, 3), (1, 3, 8), (8, 11, 1), (1, 28, 1)]
SITES = ('start', 'middle', 'end')
FAMILIES = ('short', 'repeat')
MODES = ('counts', 'presence', 'direction', 'stable')
CONDITIONS = ('exception', 'perfect')
CASES = list(product(TIMES, SITES, map(''.join, permutations('DEF'))))


def sequence(case, family, rule):
    (lead, gap, trail), site, decoy = case
    if family == 'short':
        left, right = 'AB' if rule == 'XOR' else 'BA'
    else:
        left, right = ('AAAB', 'BA') if rule == 'XOR' else ('AB', 'BAAA')
    prefix, center, suffix = '.' * lead, left + '.' * gap + right, '.' * trail
    if site == 'start':
        prefix = '.' + decoy + prefix[1:]
    elif site == 'middle':
        # The repeated motifs put their first B at different positions.
        # Split the cue region evenly to keep the decoy at the same absolute index.
        mid = len(center) // 2
        center = center[:mid] + decoy + center[mid:]
    elif site == 'end':
        suffix = suffix[:-1] + decoy + '.'
    return prefix + center + suffix


def pixels(s):
    return tuple(TEXTURES[c] for c in s)


def demonstrations(condition, rules):
    for family in FAMILIES:
        for rule, leads in zip(rules, ((1, 2, 3, 4, 5), (1, 2, 1, 2, 1))):
            for index, lead in enumerate(leads):
                aligned = condition == 'perfect' or index != 4
                decoy = 'DEF' if (rule == 'XOR') == aligned else 'FED'
                case = ((lead, 0, 6-lead), 'start', decoy)
                yield sequence(case, family, rule), rule


def display(branch):
    # The model stores each unordered pair once, in pixel order. Convert to label order.
    return [branch.total[TEXTURES[a], TEXTURES[b]] - branch.total[TEXTURES[b], TEXTURES[a]]
            for a, b in DIRECTIONS]


def evaluate(model, rules):
    state = [b.state() for b in model.branches]
    forced = []
    for branch, rule in zip(model.branches, rules):
        forced.append(sum(branch.forecast(row) == target(row, rule) for row in ROWS))
        if forced[-1] != len(ROWS):
            raise AssertionError('Incorrect local table')
    check = dict(forced=forced, visits=[b.visits for b in model.branches])
    if model.mode in ('direction', 'stable'):
        check['sums'] = [display(b) for b in model.branches]
    for family in FAMILIES:
        routes = []
        null_joint = null_correct = 0
        for case in CASES:
            old, new = [pixels(sequence(case, family, r)) for r in rules]
            a, b = model.select(old), model.select(new)
            # Negative control. Use the old opening again for the opposite target.
            identity_control = model.select(old)
            null_joint += int(a == 0 and identity_control == 1)
            null_correct += int(a == 0) + int(identity_control == 1)
            if a != identity_control:
                raise AssertionError('The same opening selected different tables')
            routes.append(str(a) + str(b))
        if null_joint or null_correct != len(CASES):
            raise AssertionError('Matched-opening control failed')
        check[family] = dict(routes=routes, both=routes.count('01'),
                             null_joint=null_joint, null_correct=null_correct,
                             old=sum(s[0] == '0' for s in routes),
                             new=sum(s[1] == '1' for s in routes))
    if state != [b.state() for b in model.branches]:
        raise AssertionError('Evaluation changed the learner')
    return check


def run(mode, first, condition):
    rules = RULES if first == 'XOR' else RULES[::-1]
    model = DirectionSelector(mode)
    training, checks = [], []
    for text, rule in demonstrations(condition, rules):
        opening = pixels(text)
        chosen = model.select(opening)
        prediction = None if chosen is None else model.branches[chosen].forecast(LESSON)
        observed = target(LESSON, rule)
        taught = model.update(opening, LESSON, observed)
        training.append(dict(opening=text, chosen=chosen, taught=taught,
                             correct=None if chosen is None else prediction == observed))
        if len(training) >= 5:
            checks.append(evaluate(model, rules))
    worst = {family: min(c[family]['both'] for c in checks[1:]) for family in FAMILIES}
    return dict(training=training, checks=checks, worst=worst)


def example(case):
    timing, site, decoy = case
    record = dict(timing=timing, site=site, decoy=decoy)
    for family in FAMILIES:
        record[family] = {}
        for rule in RULES:
            seq = sequence(case, family, rule)
            pairs = context(pixels(seq), 'trace')
            record[family][rule] = dict(
                text=seq, counts=[[pairs[TEXTURES[a], TEXTURES[b]], pairs[TEXTURES[b], TEXTURES[a]]]
                                  for a, b in DIRECTIONS])
    return record


def experiment():
    results = {s: {r: {m: run(m, r, s) for m in MODES} for r in RULES} for s in CONDITIONS}
    passes = {s: {m: min(results[s][r][m]['worst'][f] for r in RULES for f in FAMILIES)
                     >= .95 * len(CASES) for m in MODES} for s in CONDITIONS}
    return dict(cases=[example(c) for c in CASES], rows=len(ROWS),
                pairs=list(map(''.join, DIRECTIONS)), runs=results, passes=passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    data = experiment()
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, separators=(',', ':'))
    (out / 'summary.json').write_text(payload + '\n', encoding='utf-8')
    template = Path(__file__).with_name('stable_directions.html.in').read_text(encoding='utf-8')
    (out / 'comparison.html').write_text(template.replace('__RESULTS__', payload), encoding='utf-8')
    print('Reached 95% on both families at every checkpoint after recruitment', data['passes'])


if __name__ == '__main__':
    main()
