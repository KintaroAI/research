"""Build the offline C55 comparison from the saved choices and frozen scores."""
import hashlib
import json
from pathlib import Path
import sys

from cell_curiosity import BATCH, CHECKS, SEEDS, STEPS, TEST
from random_exploration import POLICIES, schedule


def decisions(policy, steps):
    """Recover the joint favorite on this trajectory, even when ignored."""
    if len(steps) != STEPS:
        raise ValueError(f'Incomplete schedule for {policy}')
    for number, step in enumerate(steps, 1):
        means = [(a+b)/2 for a, b in zip(*step['scores'], strict=True)]
        favorite = means.index(max(means))  # Earliest candidate wins ties.
        random = schedule(policy, number) == 'Random'
        chosen = 0 if random else favorite
        if (len(means) != BATCH or number != step['step'] or
                step['chosen'] != [chosen, chosen]):
            raise ValueError(f'Choice mismatch at {policy} step {number}')
        yield dict(random=random, favorite=favorite, chosen=chosen,
                   ties=means.count(means[favorite]), answers=step['answers'])


def page(folder):
    inputs = ('evidence.json', 'summary.json', 'coverage.json')
    evidence, summary, coverage = (json.loads((folder/name).read_bytes()) for name in inputs)
    for rows in (evidence, summary, coverage):
        if tuple(row['seed'] for row in rows) != SEEDS or any(
                set(row['runs']) != set(POLICIES) for row in rows):
            raise ValueError('Missing or unexpected seeds or policies')

    for trace, scores, classes in zip(evidence, summary, coverage, strict=True):
        scores['coverage'] = classes['runs']
        scores['steps'] = {}
        for name in POLICIES:
            steps = list(decisions(name, trace['runs'][name]['steps']))
            scores['steps'][name] = steps
            for t in CHECKS:
                for side, rows in enumerate(classes['runs'][name][str(t)]):
                    accuracy = scores['runs'][name][str(t)]['local_accuracy'][side]
                    if (sum(r['total'] for r in rows) != TEST or
                            sum(r['correct'] for r in rows) != accuracy*TEST):
                        raise ValueError(f'Frozen counts disagree at {name} step {t}')
                    for pattern, row in enumerate(rows):
                        hits = [s for s in steps[:t] if s['answers'][side] == pattern]
                        if (len(hits) != row['count'] or
                                sum(s['random'] for s in hits) != row['random'] or
                                not len(hits) <= row['available'] <= t):
                            raise ValueError(f'Practice counts disagree at {name} step {t}')

    data = json.dumps(summary, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(template.replace('C55_DATA', data.replace('<', r'\u003c')))
    lines = []
    for name in (*inputs, 'comparison.html'):
        with (folder/name).open('rb') as f:
            lines.append(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {name}\n')
    (folder/'SHA256SUMS').write_text(''.join(lines))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
