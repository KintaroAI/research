"""C38. Four active candidates and no retired scores. CPU replay of C37."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
from struct import Struct

from discover_groups import CUTS, CONTEXTS, evaluate, transform

SOURCE = 'fb12633620cef397e5cfcfe8e76e7c040940997f5b6e31c58185d86013441688'
RULES = ('Merit', 'Clock', 'Fixed', 'Full')
WIDTH, BLOCK = 4, 32
PACK = Struct('<B36s5H')
WINDOWS = tuple((i, i+n) for n in range(1, 7) for i in range(7-n))


def permutation(skills, path):
    grid = bytes(range(36))
    for c in path:
        grid = bytes(map(grid.__getitem__, skills[c]))
    return grid


@dataclass
class Slot:
    word: str
    grid: bytes
    n: int = 0
    y: int = 0
    x: int = 0
    xx: int = 0
    xy: int = 0

    def update(self, count, hit):
        self.n += 1
        self.y += hit
        self.x += count
        self.xx += count*count
        self.xy += count*hit

    def score(self):
        den = (self.n*self.xx-self.x**2) * self.y * (self.n-self.y)
        return (self.n*self.xy-self.x*self.y) / sqrt(den) if den else 0.

    def rank(self):
        return -self.score(), len(self.word), self.word

    def pack(self):
        code = int('1'+self.word.replace('A','0').replace('B','1'), 2)
        return PACK.pack(code, self.grid, self.n, self.y, self.x, self.xx, self.xy)

    @classmethod
    def unpack(cls, raw):
        code, *values = PACK.unpack(raw)
        return cls(bin(code)[3:].replace('0','A').replace('1','B'), *values)


def offer(skills, rule, state, seed, trial, path, *, interval=BLOCK, replacements=None):
    """Before feedback, propose from the current action string. No slot history in scratch."""
    slots = [Slot.unpack(b) for b in state]
    capacity = 22 if rule == 'Full' else WIDTH
    index, offset = divmod(trial-1, interval)
    opening = offset == 0 and (replacements is None or index <= replacements)
    replace = None
    if opening and trial > 1:
        if rule == 'Merit':
            replace = max(range(WIDTH), key=lambda j: slots[j].rank())
        if rule == 'Clock':
            replace = (index - 1) % WIDTH
    costs = Counter()
    order = list(WINDOWS)
    if opening:
        Random(380000 + seed*2000 + trial).shuffle(order)
    counts = [0]*capacity
    for lo, hi in order:
        part = path[lo:hi]
        grid = permutation(skills, part)
        costs['windows'] += 1
        costs['compositions'] += len(part)
        for j, slot in enumerate(slots):
            costs['checks'] += 1
            if len(slot.word) == len(part) and slot.grid == grid:
                slot.word = min(slot.word, part)
                break
        else:
            if len(slots) < capacity:
                j = len(slots)
                if rule == 'Full' and j:
                    # Before discovery every historical occurrence count was zero.
                    slots.append(Slot(part, grid, slots[0].n, slots[0].y))
                else:
                    slots.append(Slot(part, grid))
            elif replace is not None:
                j, replace = replace, None
                slots[j] = Slot(part, grid)
                counts[j] = 0
                costs['evictions'] += 1
            else:
                continue
            costs['admissions'] += 1
        counts[j] += 1
    assert len(slots) == WIDTH or rule == 'Full'
    assert replace is None
    return slots, counts[:len(slots)], costs


def update(slots, counts, hit):
    for slot, k in zip(slots, counts, strict=True):
        slot.update(k, hit)
    return tuple(s.pack() for s in slots)


def inspect(state):
    """The audit reads the stored state. It never sends information back."""
    slots = [Slot.unpack(b) for b in state]
    best = min(range(len(slots)), key=lambda j: slots[j].rank())
    ties = sum(s.score() == slots[best].score() for s in slots)
    return dict(best=best, winner=slots[best].word, ties=ties,
                slots=[[s.word, s.n, s.y, s.x, s.xx, s.xy, s.score()] for s in slots])


def learn(skills, rule, seed, paths, hits, *, interval=BLOCK, replacements=None, record_every=BLOCK):
    if interval <= 0 or record_every <= 0 or interval % record_every:
        raise ValueError('Record each replacement interval at least once, with aligned boundaries')
    state, costs, blocks = (), Counter(), []
    for t, path in enumerate(paths, 1):
        slots, counts, charges = offer(skills, rule, state, seed, t, path,
                                       interval=interval, replacements=replacements)
        costs.update(charges)
        state = update(slots, counts, hits[t-1])
        if t % record_every == 0:
            blocks.append(inspect(state))
        del slots, counts, charges
    return dict(costs=dict(costs), blocks=blocks, payload=sum(map(len, state)))


def evaluate_history(row, cue, rule, rec, *, record_every=BLOCK):
    """External scorer only. All checkpoints are frozen before any answer is read."""
    skills, tiles, buttons = row['skills'], row['tiles'], row['buttons']
    target = cue['target']
    key = lambda word: (len(word), permutation(skills, word))
    wanted = key(target)
    snapshots = {}
    presence = [any(key(s[0]) == wanted for s in b['slots']) for b in rec['blocks']]
    chiefs = [key(b['winner']) for b in rec['blocks']]
    entries = [1+i*record_every for i, yes in enumerate(presence)
               if yes and (i == 0 or not presence[i-1])]
    exits = [1+i*record_every for i, yes in enumerate(presence)
             if not yes and i and presence[i-1]]
    if rule == 'Full':
        # Audit only. Full admits at any time, limited arms only at block starts.
        entries = [next(t for t, (path, _) in enumerate(row['trials'], 1)
                        if any(key(path[i:j]) == wanted for i, j in WINDOWS))]
        assert not exits
    for t in CUTS:
        block = rec['blocks'][t//record_every-1]
        word = block['winner']
        if rule == 'Full':
            reference = cue['snapshots'][str(t)]['Pooled']
            assert word == reference['winner'] and block['ties'] == reference['ties']
            assert len(block['slots']) == reference['candidates']
            assert block['slots'][block['best']][-1] == reference['score']
        test = evaluate(skills, tiles, word)
        if rule == 'Full' and t == CUTS[-1]:
            assert all(test[k] == cue['tests']['Pooled'][k] for k in CONTEXTS)
        scores = Counter()
        for context in CONTEXTS:
            pre, post = context.split('g')
            boards = [transform(x, pre+target, buttons) for x in tiles]
            expected = [transform(x, post, buttons) for x in boards]
            answers = test[context]
            exact = sum(y[1] == z for y,z in zip(answers, expected, strict=True))
            scores[context] = exact
            scores['board'] += sum(y[0] == z for y,z in zip(answers, boards, strict=True))
            scores['donor'] += sum(y[2] == z for y,z in zip(
                answers, expected[1:]+expected[:1], strict=True))
        scores['transfer'] = scores['BgC'] + scores['gAC']
        snapshots[str(t)] = dict(word=word, literal=word==target, recovered=key(word)==wanted,
                                 effect=key(word)[1]==wanted[1], ties=block['ties'],
                                 present=presence[t//record_every-1], scores=scores)
        if t == CUTS[-1]:
            rec['tests'] = test
    return dict(snapshots=snapshots, admitted=entries, evicted=exits,
                changes=sum(a!=b for a,b in zip(chiefs, chiefs[1:])),
                payload=rec['payload'], costs=rec['costs'])


def analyze(row):
    paths = [p for p, x in row['trials']]
    assert len(paths) == 1280 and len(row['tiles']) == 192 and len(row['cues']) == 4
    records, summary = {}, {}
    for name, cue in row['cues'].items():
        records[name] = {}
        summary[name] = dict(target=cue['target'], rules={})
        for rule in RULES:
            rec = learn(row['skills'], rule, row['seed'], paths, cue['hits'])
            records[name][rule] = rec
            summary[name]['rules'][rule] = evaluate_history(row, cue, rule, rec)
    totals = {}
    for rule in RULES:
        items = [x['rules'][rule] for x in summary.values()]
        scores = {}
        for t in CUTS:
            snapshots = [x['snapshots'][str(t)] for x in items]
            counts = {k: sum(b[k] for b in snapshots) for k in ('literal','effect','recovered','present')}
            counts['unique'] = sum(b['ties']==1 for b in snapshots)
            counts.update({k: sum(b['scores'][k] for b in snapshots) for k in snapshots[0]['scores']})
            scores[str(t)] = counts
        costs = sum((Counter(x['costs']) for x in items), Counter())
        scores['costs'] = costs
        scores['payload'] = sum(x['payload'] for x in items)
        scores['changes'] = sum(x['changes'] for x in items)
        totals[rule] = scores
    end = {r: x[str(CUTS[-1])] for r,x in totals.items()}
    def complete(s):
        return (s['unique']==s['recovered']==4 and s['transfer']==1536 and
                s['gC']==768 and s['board']==s['donor']==2304)
    match = complete(end['Full']) and complete(end['Merit'])
    advantage = end['Merit']['transfer'] > max(end[r]['transfer'] for r in ('Clock','Fixed'))
    return records, dict(seed=row['seed'], cues=summary, totals=totals, match=match,
                         replacement_lead=advantage)


def run(source, out):
    if not __debug__:
        raise RuntimeError('Assertions are required')
    raw = (source/'evidence.json').read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError('Use C37 original archive')
    data = json.loads(raw)
    assert [r['seed'] for r in data] == [0,1]
    runs = [analyze(row) for row in data]
    assert data == json.loads(raw)
    summaries = [s for _,s in runs]
    for row in summaries:
        print(row['seed'], 'match', row['match'], 'replacement lead', row['replacement_lead'])
        for name, arm in row['totals'].items():
            print(name, arm['1280'], arm['costs'], 'payload', arm['payload'])
    out.mkdir(parents=True,exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
    (out/'evidence.json').write_text(json.dumps([x for x,_ in runs], separators=(',',':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('source','out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
