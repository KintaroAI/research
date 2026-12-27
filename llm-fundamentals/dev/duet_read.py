"""F104. Counterbalance each prompt across readers and measure generated text."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from verse_metrics import BOOK, BOOK_SHA, LENGTH, N, lexemes, surface

ARMS = ('solo', 'calibrated', 'compete', 'random', 'compete_self',
        'random_self', 'compete_parent', 'random_parent', 'real')
FIELDS = ('grammar', 'meaning', 'relevance', 'continuity')
RUBRIC = Path(__file__).resolve().parents[1] / '00104-writing-together/rubric.md'
DESIGN = 2945
BOOTSTRAP = 2946
DRAWS = 4000


def validate(writing):
    prompts = writing['prompts']
    texts = {arm: entry['text'] for arm, entry in writing['arms'].items()}
    if set(texts) != set(ARMS) - {'real'}:
        raise ValueError('Expected all eight generated conditions')
    texts['real'] = writing['real']
    for rows in [prompts, *texts.values()]:
        if len(rows) != N or any(len(t) != LENGTH or re.search(r'[|\\\r]', t) for t in rows):
            raise ValueError('Expected 100 unambiguous rows of 128 characters')
    if len(set(prompts)) != N or Counter(p[-1] for p in prompts) != {' ': 50, '\n': 50}:
        raise ValueError('Expected 100 unique prompts split evenly by final separator')
    return texts


def metrics(texts):
    raw = BOOK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BOOK_SHA:
        raise ValueError('Training corpus changed')
    train = raw.decode('ascii')[:int(.8 * len(raw))]
    vocab = set(lexemes(train))
    index = sorted(train[i:i+LENGTH] for i in range(len(train)))
    arms = {name: surface(texts[name], vocab, index) for name in ARMS}
    return dict(arms=arms, train_chars=len(train), train_words=len(vocab), definitions={
        'known_rate': 'Fraction of complete alphabetic tokens in training, ignoring case.',
        'repeat_rate': 'Fraction of 12-character spans duplicating earlier spans in that row.',
        'copy_rate': 'Fraction of continuations with an exact 48-character training match.',
    })


def packets(writing):
    """Rotate all nine versions across readers. No reader gets a prompt twice."""
    texts = validate(writing)
    prompts = writing['prompts']
    rng = random.Random(DESIGN)
    m = len(ARMS)
    readers = {f'r{i}': [] for i in range(m)}
    # Each full Latin square gives each reader one exposure to each arm.
    # The 100th prompt gives one extra trial per reader, balanced across arms.
    ids = rng.sample(range(N), N)
    for start in range(0, N, m):
        arms = rng.sample(ARMS, m)
        for shift, reader in enumerate(rng.sample(list(readers), m)):
            for j, i in enumerate(ids[start:start+m]):
                readers[reader].append([arms[(shift+j) % m], i])

    files, key = {}, {}
    for reader, trials in readers.items():
        rng.shuffle(trials)
        lines = [f'{t:03}|{prompts[i]}|{texts[arm][i]}'.replace('\n', r'\n')
                 for t, (arm, i) in enumerate(trials, 1)]
        files[reader] = '\n'.join(lines)+'\n'
        key[reader] = dict(sha256=hashlib.sha256(files[reader].encode()).hexdigest(),
                           trials=trials)
    return files, key


def grades(key, responses):
    if set(responses) != set(key):
        raise ValueError('Need one response file for each of the nine readers')
    judged = {k: np.full((N, len(FIELDS)), -1, dtype=np.int8) for k in ARMS}
    for reader, sheet in key.items():
        codes = responses[reader].split()
        if len(codes) != N:
            raise ValueError(f'{reader} returned {len(codes)} codes for {N} items')
        for trial, ((arm, i), code) in enumerate(zip(sheet['trials'], codes, strict=True), 1):
            if not re.fullmatch('[01]{4}', code):
                raise ValueError(f'Expected four binary digits at {reader} trial {trial}')
            if judged[arm][i, 0] != -1:
                raise ValueError(f'Duplicate judgment for {arm} prompt {i}')
            judged[arm][i] = list(map(int, code))
    if any((x < 0).any() for x in judged.values()):
        raise ValueError('Missing judgments')

    # Each draw reuses the same prompt indices across all arms. Intervals are
    # conditional on these readers, assignments, sampled endings and models.
    draw = np.random.default_rng(BOOTSTRAP).integers(N, size=(DRAWS, N))
    sampled = {k: x[draw].sum(1) for k, x in judged.items()}
    rates, contrasts = {}, {}
    for k, x in judged.items():
        rates[k] = dict(n=len(x), **dict(zip(FIELDS, x.mean(0).tolist())))
        contrasts[k] = {}
        for other, y in judged.items():
            if other == k:
                continue
            delta = (sampled[k]-sampled[other])/N
            stats = np.vstack([(x-y).mean(0), np.quantile(delta, [.025, .975], axis=0)])
            contrasts[k][other] = dict(zip(FIELDS, stats.T.tolist()))
    return dict(arms=rates, contrasts=contrasts, columns=FIELDS,
                by_prompt={k: x.tolist() for k, x in judged.items()},
                seed=BOOTSTRAP, draws=DRAWS, reader_seed=DESIGN,
                contrast_definition='First arm minus second, mean and paired 95% prompt interval.')


def run(out, score=False):
    writing = json.loads((out/'writing.json').read_text())
    files, key = packets(writing)
    blind = out/'blind'
    answers = list(blind.glob('*.ratings'))
    if score or answers:
        if (json.loads((out/'key.json').read_text()) != key
                or (blind/'rubric.md').read_bytes() != RUBRIC.read_bytes()
                or any((blind/(k+'.txt')).read_bytes() != text.encode() for k, text in files.items())):
            raise ValueError('Stored packets or rubric changed. Refuse to reuse responses.')
    if score:
        report = grades(key, {p.stem: p.read_text() for p in answers})
        output = out/'ratings.json'
    else:
        report = metrics(validate(writing))
        output = out/'metrics.json'
        if not answers:
            blind.mkdir(exist_ok=True)
            (blind/'rubric.md').write_bytes(RUBRIC.read_bytes())
            for k, text in files.items():
                (blind/(k+'.txt')).write_bytes(text.encode())
            (out/'key.json').write_text(json.dumps(key, indent=2)+'\n')
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for k, r in report['arms'].items():
        print(k, r if score else [r[x] for x in ('known_rate','repeat_rate','copy_rate')])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('--grades', action='store_true')
    args = cli.parse_args()
    run(args.out, args.grades)
