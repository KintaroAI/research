"""F00069. Detect changes in recent successor distributions across preceding characters."""
import argparse
import json
from pathlib import Path

import numpy as np

import transition_alarm as f60

N, WIDTH, SKIP, BURN, TAIL = 6144, 64, 512, 1024, 128
DROP, MARGIN = 4, 1.5
SYMBOLS = f60.ALPHABET.decode('ascii')
RULES = ('All', 'Broad')
GROUPS = (('ordered',), ('original', 'trial2811', 'trial2841'))
SEEDS = dict(ordered=None, original=2701, trial2811=2811, trial2841=2841)
BASE_SHA256 = '99540e1b0a3876e1c71b3d4154dd71600bf42ad1b81df51cf7649c8b65500ead'


def distances(recent, old):
    """Per preceding character, 4 n m / (n+m) times equal-weight JS in base 2."""
    n, m = recent.sum(1), old.sum(1)
    p = recent / np.maximum(1, n[:, None])
    q = old / np.maximum(1, m[:, None])
    center = .5*(p+q)

    def kl(x):
        ratio = np.divide(x, center, out=np.ones_like(center), where=x>0)
        return (x*np.log2(ratio)).sum(1)

    js = .5*(kl(p)+kl(q))
    return 4.*n*m/np.maximum(1, n+m)*np.maximum(0., js)


def scores(contexts):
    ranked = np.sort(contexts, axis=-1)
    return np.stack((ranked.sum(-1), ranked[..., :-DROP].sum(-1)), axis=-1)


class Alarm:
    """Input-only observer. The only retained history is a ring of 64 pair histograms."""
    def __init__(self):
        self.t = 0
        self.window = np.zeros((WIDTH, 27, 27), np.uint8)
        self.recent = np.zeros((27, 27), np.int32)
        self.old = np.zeros((27, 27), np.int64)
        self.peak = np.zeros(2)
        self.first = [None, None]

    @property
    def threshold(self):
        if self.t < BURN:
            return None
        return MARGIN*self.peak

    def track(self, values):
        """Calibrate through row 1,024 and then latch only the first crossing."""
        if self.t <= BURN:
            self.peak = np.maximum(self.peak, values)
        else:
            for i, above in enumerate(values > self.threshold):
                if above and self.first[i] is None:
                    self.first[i] = self.t

    def observe(self, row):
        """Observe a 129-byte excerpt before deciding. Returns the 27 context scores."""
        if not isinstance(row, np.ndarray) or row.shape != (129,) or row.dtype != np.uint8:
            raise ValueError('Expected one 129-byte excerpt')
        counts = f60.pairs(row)
        i = self.t % WIDTH
        self.old += self.window[i]
        self.recent -= self.window[i]
        self.window[i] = counts  # Each cell is in 0..128 inclusive.
        self.recent += self.window[i]
        self.t += 1
        if self.t <= SKIP:
            return np.zeros(27)
        values = distances(self.recent, self.old)
        self.track(scores(values))
        return values


def sequence(order, key):
    """A real switch, or move the middle 128 excerpts to the end without repetition."""
    old = order[key[0]]
    if key[0] != key[1]:
        return np.concatenate((old, order[key[1]][:TAIL]))
    return np.concatenate((old[:3008], old[3136:], old[3008:3136]))


def describe(history, trace, control, first, threshold):
    split = len(trace)-TAIL
    above = trace > threshold
    above[:BURN] = False
    crossings = np.flatnonzero(above)
    assert first == (int(crossings[0])+1 if crossings.size else None)
    assert threshold == MARGIN*trace[SKIP:BURN].max()
    if control:
        reason = 'quiet' if first is None else 'false'
    elif first is None:
        reason = 'missed'
    else:
        reason = 'premature' if first <= split else 'detected'

    def peak(start, end):
        i = int(trace[start:end].argmax()) + start
        return dict(row=i+1, value=float(trace[i]))

    top = []
    if first:
        values = history[first-1]
        top = [SYMBOLS[i] for i in np.argsort(-values, kind='stable')[:DROP]]
    return dict(reason=reason, passed=reason in ('quiet', 'detected'), first=first,
                delay=first-split if first is not None and not control else None,
                limit=float(threshold), calibration=peak(SKIP, BURN),
                before=peak(BURN, split), tail=peak(split, len(trace)), largest_at_first=top,
                before_count=int(above[:split].sum()), tail_count=int(above[split:].sum()))


def run_case(rows, control):
    detector = Alarm()
    contexts = np.array([detector.observe(row) for row in rows])
    assert np.isfinite(contexts).all() and contexts.min() >= 0
    assert detector.t == len(rows) and detector.recent.sum() == WIDTH*128
    assert detector.old.sum() == (len(rows)-WIDTH)*128
    trace = scores(contexts)
    assert np.all(trace[:, 0] >= trace[:, 1]-1e-10)
    result = {k: describe(contexts, trace[:, i], control, detector.first[i], detector.threshold[i])
              for i, k in enumerate(RULES)}
    result.update(rows=len(rows), control=control, split=len(rows)-TAIL,
                  chain=f60.text.digest(rows.tobytes()))
    return result, contexts, trace


def storage():
    d = Alarm()
    return {k: x.nbytes for k, x in vars(d).items() if isinstance(x, np.ndarray)}


def experiment(args):
    checking = args.action == 'verify'
    if not checking:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty output directory')
    raw = (args.base/'summary.json').read_bytes()
    assert f60.text.digest(raw) == BASE_SHA256
    previous = json.loads(raw)
    train, _, metadata = f60.text.corpora()
    assert metadata == previous['data']
    summary = dict(data=metadata, base=BASE_SHA256,
                   script=f60.text.digest(Path(__file__).read_bytes()), storage=storage(),
                   config=dict(window=WIDTH, discard=DROP, skip=SKIP, burn=BURN, margin=MARGIN,
                               symbols=SYMBOLS, rules=RULES, tail=TAIL), stages={})
    fields = {}
    for group in GROUPS:
        for name in group:
            seed = SEEDS[name]
            source, hashes = f60.batches(train, seed)
            old = previous['stages'][name]
            assert old['order'] == hashes and old['seed'] == seed
            cases = {}
            for key in ('SG', 'GS', 'SS', 'GG'):
                rows = sequence(source, key)
                cases[key], values, trace = run_case(rows, key[0] == key[1])
                tag = name+'-'+key
                fields[tag+'-contexts'] = values
                fields[tag+'-scores'] = trace
                if key[0] == key[1]:
                    # Same causal prefix through row 3,008.
                    main = 'SG' if key == 'SS' else 'GS'
                    np.testing.assert_array_equal(fields[name+'-'+main+'-contexts'][:3008],
                                                  values[:3008])
                print(tag, [(r, cases[key][r]['reason'], cases[key][r]['first'])
                            for r in RULES], flush=True)
            passed = {r: all(c[r]['passed'] for c in cases.values()) for r in RULES}
            summary['stages'][name] = dict(seed=seed, order=hashes, cases=cases, passed=passed)
        if not all(summary['stages'][stage]['passed']['Broad'] for stage in group):
            break
    summary['opened_pass'] = {r: all(s['passed'][r] for s in summary['stages'].values()) for r in RULES}
    summary['passed'] = {r: len(summary['stages']) == len(SEEDS) and summary['opened_pass'][r]
                         for r in RULES}
    # JSON uses arrays for both tuples and lists.
    summary['config']['rules'] = list(RULES)
    if checking:
        assert json.loads((args.out/'summary.json').read_text()) == summary
        with np.load(args.out/'scores.npz', allow_pickle=False) as stored:
            assert set(stored.files) == set(fields)
            for k, v in fields.items():
                np.testing.assert_array_equal(stored[k], v)
        from check_broad_change import audit
        audit(train, summary, fields, args.out)
    else:
        f60.te.save_json(args.out, summary)
        np.savez_compressed(args.out/'scores.npz', **fields)
    print('Verified' if checking else 'Saved', 'decision', summary['passed'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['run', 'verify', 'page'])
    for arg in ('out', 'base'):
        cli.add_argument('--'+arg, type=Path, required=True)
    args = cli.parse_args()
    if args.action == 'page':
        from broad_change_page import render
        render(args.out)
    else:
        experiment(args)
