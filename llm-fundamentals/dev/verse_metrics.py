"""F103. Measure continuations, mask rating packets and score blinded responses.

Run with OUT to measure writing.json and prepare blind/*.txt. Give each grader
only their packet and the rubric in the plan. Save the ordered 0000A-style
codes in blind/<packet>.ratings. Run again with OUT --ratings to decode.
"""
import argparse
import hashlib
import json
import random
import re
import statistics
from bisect import bisect_left
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np


BOOK = Path(__file__).resolve().parents[1] / '00001-karpathy-gpt-local/input.txt'
BOOK_SHA = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
PANELS = {
    'part': ('solo48', 'solo136', 'tree.fixed', 'tree.16', 'tree.1', 'tree.mix',
             'flat.1', 'tree.shuffle', 'real'),
    'extra': ('tree.leaf0', 'tree.leaf1', 'tree.leaf2', 'tree.leaf3', 'pair.1'),
}
SEED = 2937
BOOTSTRAP = 2938
N, LENGTH = 100, 128
FIELDS = ('grammar', 'meaning', 'relevance', 'continuity', 'prompt', 'raw_relevance')


def lexemes(text):
    """Lowercase maximal A–Z strings, with a known left boundary. Drop trailing fragments."""
    return [m[0].lower() for m in re.finditer('[a-zA-Z]+', text) if m.end() < len(text)]


def longest_match(text, index):
    """Longest exact substring in training. Index contains all sorted 128-char prefixes."""
    best = 0
    for i in range(len(text)):
        if len(text) - i <= best:
            break
        tail = text[i:]
        pos = bisect_left(index, tail)
        # A shared prefix is a contiguous interval, so either neighbor can witness it.
        for j in (pos-1, pos):
            if 0 <= j < len(index):
                for k, (a, b) in enumerate(zip(tail, index[j]), 1):
                    if a != b:
                        break
                    best = max(best, k)
    return best


def surface(texts, vocab, index):
    words = [w for text in texts for w in lexemes(text)]
    known = sum(w in vocab for w in words)
    total = repeats = 0
    for text in texts:
        grams = [text[i:i+12] for i in range(len(text)-11)]
        repeats += len(grams) - len(set(grams))
        total += len(grams)
    copies = [longest_match(t, index) for t in texts]
    count = sum(k >= 48 for k in copies)
    return dict(words=len(words), known=known, known_rate=known/len(words) if words else None,
                repeats=repeats, grams=total, repeat_rate=repeats/total, copy_lengths=copies,
                longest_copy=max(copies), copy_count=count, copy_rate=count/len(texts))


def switching(routes, interval):
    """Primary winner by character. The opening choice has no predecessor."""
    if interval not in (0, 1, 16):
        raise ValueError('Unknown evaluation interval')
    opportunities = set(range(interval, LENGTH, interval)) if interval else set()
    early = {i for i in opportunities if i < LENGTH//2}
    runs, counts = [], Counter()
    n_early = n_late = changed = 0
    for row in routes:
        if len(row) != LENGTH or any(type(r) is not int or r < 0 for r in row):
            raise ValueError('Invalid primary winner trace')
        switches = {i for i in range(1, LENGTH) if row[i] != row[i-1]}
        if switches - opportunities:
            raise ValueError('Off-schedule change')
        changed += bool(switches)
        n_early += len(switches & early)
        n_late += len(switches - early)
        counts.update(row)
        runs.extend(sum(1 for _ in run) for _, run in groupby(row))
    n = len(routes)
    first, last = len(early)*n, len(opportunities - early)*n
    return dict(interval=interval, opportunities=first+last, switches=n_early+n_late,
                switch_rate=(n_early+n_late)/(first+last) if opportunities else None,
                switched_prompts=changed, switched_rate=changed/n,
                early_opportunities=first, early_switches=n_early,
                late_opportunities=last, late_switches=n_late,
                early_rate=n_early/first if first else None, late_rate=n_late/last if last else None,
                runs=runs, mean_run=statistics.mean(runs), median_run=statistics.median(runs),
                top_share=max(counts.values())/(n*LENGTH), counts=dict(counts))


def validate(writing):
    prompts = writing['prompts']
    if (len(prompts) != N or len({p[-80:] for p in prompts}) != N
            or Counter(p[-1] for p in prompts) != {' ': 50, '\n': 50}):
        raise ValueError('Expected 100 distinct prompt endings evenly split by final separator')
    if 'real' in writing['arms'] or any(len(x['routes']) != N for x in writing['arms'].values()):
        raise ValueError('Expected exactly one primary route per prompt per arm')
    groups = [prompts, writing['real'], *(x['text'] for x in writing['arms'].values())]
    if any(len(g) != N or any(len(t) != LENGTH or '|' in t for t in g) for g in groups):
        raise ValueError('Expected 100 strings of 128 characters each')


def metrics(writing):
    raw = BOOK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BOOK_SHA:
        raise ValueError('Unexpected training corpus')
    train = raw.decode('ascii')[:int(.8*len(raw))]
    index = sorted(train[i:i+LENGTH] for i in range(len(train)))
    vocab = set(lexemes(train))
    arms = {}
    for name, item in writing['arms'].items():
        arms[name] = {**surface(item['text'], vocab, index),
                      **switching(item['routes'], item['interval'])}
    blank = {k: None for k in switching([[0]*LENGTH], 0)}
    arms['real'] = {**surface(writing['real'], vocab, index), **blank}
    return dict(arms=arms, train_chars=len(train), train_words=len(vocab), definitions={
        'known_rate': 'Fraction of complete ASCII alphabetic tokens in training, ignoring case.',
        'repeat_rate': 'Fraction of 12-character windows repeating an earlier window within a row.',
        'copy_rate': 'Fraction of rows sharing a case-sensitive 48-character substring with training.',
        'switch_rate': 'Primary changes divided by reevaluations, excluding each initial choice.',
        'early_rate': 'Reevaluations for characters 2–64. Late covers 65–128.',
        'runs': 'Lengths of uninterrupted primary runs in characters, split at prompt boundaries.',
        'top_share': 'Largest overall fraction of generated characters assigned to any one primary.',
    })


def packets(writing):
    """Randomize trials within reader blocks, balancing prompts used as distractors."""
    rng = random.Random(SEED)
    prompts = [p[-80:] for p in writing['prompts']]
    texts = {k: v['text'] for k, v in writing['arms'].items()}
    texts['real'] = writing['real']
    # Each shard scores the same prompts in both panels. 34, 33 and 33 prompts.
    blocks = [[[i for i in ids.tolist() if prompts[i].endswith(sep)] for sep in (' ', '\n')]
              for ids in np.array_split(np.arange(N), 3)]
    if any(len(cohort) < 2 for block in blocks for cohort in block):
        raise ValueError('Missing same-boundary decoy')
    files, key = {}, {}
    for panel, arms in PANELS.items():
        for shard, block in enumerate(blocks):
            name = f'{panel}{shard}'
            trials = []
            for arm in arms:
                for cohort in block:
                    # A random cyclic permutation gives each prompt one decoy role
                    # per arm. It cannot be its own decoy. Sides vary independently.
                    order = rng.sample(cohort, len(cohort))
                    for i, j in zip(order, order[1:] + order[:1]):
                        trials.append([arm, i, j, rng.choice('AB')])
            rng.shuffle(trials)
            lines = []
            for t, (arm, i, j, side) in enumerate(trials, 1):
                p, q = (i, j) if side == 'A' else (j, i)
                line = f'{t:03}|{prompts[p]}|{prompts[q]}|{texts[arm][i]}'
                lines.append(line.replace('\n', r'\n') + '\n')
            files[name] = ''.join(lines)
            key[name] = dict(sha256=hashlib.sha256(files[name].encode()).hexdigest(), trials=trials)
    return files, key


def read_grades(trials, codes):
    answers = codes.split()
    if len(answers) != len(trials):
        raise ValueError(f'{len(answers)} ratings for {len(trials)} trials')
    for k, ((arm, index, _, side), answer) in enumerate(zip(trials, answers), 1):
        if not re.fullmatch('[01]{4}[AB]', answer):
            raise ValueError(f'Invalid grade on trial {k}')
        grammar, meaning, relevance, continuity = map(int, answer[:4])
        correct = int(side == answer[4])
        yield arm, index, [grammar, meaning, relevance * correct, continuity, correct, relevance]


def summarize(writing, key, codes):
    judged = {arm: np.full((N, len(FIELDS)), -1, dtype=int) for arm in PANELS['part']}
    expected = {f'part{i}' for i in range(3)}
    if set(codes) == set(key):
        judged.update({arm: np.full((N, len(FIELDS)), -1, dtype=int) for arm in PANELS['extra']})
    elif set(codes) != expected:
        raise ValueError('Need all three main packets and either all three extra packets or none')
    for name, answers in codes.items():
        for arm, i, score in read_grades(key[name]['trials'], answers):
            if judged[arm][i, 0] != -1:
                raise ValueError(f'Duplicate rating for {arm} prompt {i}')
            judged[arm][i] = score
    if any((arr < 0).any() for arr in judged.values()):
        raise ValueError('Some ratings missing')
    # Same prompt resamples for every comparison, conditional on this reader assignment.
    draw = np.random.default_rng(BOOTSTRAP).integers(N, size=(4000, N))
    rates, comparisons, agreement = {}, {}, {}
    for name, arr in judged.items():
        rates[name] = dict(n=N, **dict(zip(FIELDS, arr.mean(axis=0).tolist())))
        if name == 'tree.1':
            continue
        delta = judged['tree.1'] - arr
        stats = np.vstack((delta.mean(0), np.quantile(delta[draw].mean(1), [.025, .975], axis=0)))
        comparisons[name] = dict(zip(FIELDS, stats.T.tolist()))
        texts = writing['arms']
        other = writing['real'] if name == 'real' else texts[name]['text']
        same = [p == q for p, q in zip(texts['tree.1']['text'], other)]
        agreement[name] = dict(identical=sum(same),
                               meaning_disagreements=int(np.count_nonzero(delta[same, 1])))
    return dict(arms=rates, tree_one_minus=comparisons, tree_one_overlaps=agreement,
                draws=len(draw), seed=BOOTSTRAP, columns=FIELDS,
                by_prompt={k: arr.tolist() for k, arr in judged.items()})


def run(out, ratings=False):
    writing = json.loads((out/'writing.json').read_text())
    validate(writing)
    files, key = packets(writing)
    blind, labels = out/'blind', out/'key.json'
    saved = list(blind.glob('*.ratings'))
    if ratings or saved:
        if json.loads(labels.read_text()) != key or any(
                (blind/f'{name}.txt').read_text() != text for name, text in files.items()):
            raise ValueError('Writing or packets changed since the grades were assigned')
    if ratings:
        report = summarize(writing, key, {p.stem: p.read_text() for p in saved})
        output = out/'ratings.json'
        for name, r in report['arms'].items():
            print(name, r)
    else:
        report = metrics(writing)
        output = out/'metrics.json'
        blind.mkdir(exist_ok=True)
        for name, text in files.items():
            (blind/f'{name}.txt').write_text(text)
            print(name, len(key[name]['trials']), 'trials')
        labels.write_text(json.dumps(key, indent=2) + '\n')
        for name, r in report['arms'].items():
            print(name, r['known_rate'], r['repeat_rate'], r['copy_rate'], r['switch_rate'])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--ratings', action='store_true')
    args = parser.parse_args()
    run(args.out, args.ratings)
