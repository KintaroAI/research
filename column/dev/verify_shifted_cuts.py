"""Independently recount C41 from the C40 archive, geometry and exact ranks."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import accumulate, pairwise, product
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import correlation

from verify_discover_groups import effect, load
from verify_group_boundaries import ARMS as CONTROLS, frozen, span_counts
from verify_recursive_actions import CHECKS, expand, observed_windows, score_checkpoint

C40 = '1aac213782a13502f1c8a3373282f75c88ce0bf80726bf90fe9b9ccc6c9bbcc4'
C40_SUMMARY = '1e877c81894cce4e239dc4090754c02fdf3dfa757eb42cd6e01c705e3854a468'
ARMS = (*CONTROLS, 'Shifted')


def retained(old, new):
    """Check original trials, cues, scores and predictions, permitting extra fields."""
    if isinstance(old, dict):
        for k, v in old.items():
            retained(v, new[k])
    else:
        assert old == new


def histories(row, source):
    retained(source, row)
    assert len(row['tiles']) == 192 and len(row['trials']) == 1280
    assert set(row['cues']) == set(source['cues'])
    words = (''.join(p) for p in product('AB', repeat=4))
    pieces = dict(source['expansions'], A='A', B='B')
    pieces.update(zip('0123456789mnoprs', words, strict=True))
    assert pieces == row['expansions']
    assert row['skills'] == {**source['skills'], **{k: list(effect(w)) for k, w in pieces.items()}}

    rng = Random(4100 + row['seed'])
    intervals, raw_paths = [], []
    for (base, _), path, offset in zip(row['trials'], row['shifted'], row['directions'], strict=True):
        assert offset == rng.choice((-1, 1))
        assert len(path) == len(base) == 6
        original = list(accumulate((len(pieces[k]) for k in base), initial=0))
        actual = list(accumulate((len(pieces[k]) for k in path), initial=0))
        assert actual[1:-1] == [i + offset for i in original[1:-1]]
        assert set(actual) & set(original) == {0, original[-1]}
        raw = expand(base, pieces)
        assert raw == expand(path, pieces)
        assert all(pieces[k] == raw[i:j] for k, (i, j) in zip(path, pairwise(actual), strict=True))
        intervals.append((original, actual))
        raw_paths.append(raw)
    streams = dict(Aligned=[p for p, _ in row['trials']], Recut=row['recut'],
                   Flat=raw_paths, Shifted=row['shifted'])
    return streams, intervals


def diagnostic(cue, streams, symbols, directions):
    """Count geometrically matching windows, including accidental matches at the same indices."""
    target, width = effect(cue['target']), cue['width']
    matches, totals, edge_hits = Counter(), [], 0
    for base, path, pos, hit, step in zip(streams['Aligned'], streams['Shifted'],
                                         cue['starts'], cue['hits'], directions, strict=True):
        old = expand(base[pos:pos+width], symbols)
        assert hit == int(effect(old) == target)
        correct = [effect(expand(path[i:i+width], symbols)) == target for i in range(7-width)]
        matches[hit] += int(correct[pos])
        totals.append(sum(correct))
        if hit:
            # A span at an outside edge gains or loses just one nonidentity move.
            if pos == 0 or pos+width == 6:
                edge_hits += 1
                assert not correct[pos]
            else:
                # An interior span trades an outgoing move for an incoming one.
                # They must match and commute with the target on this board.
                new = expand(path[pos:pos+width], symbols)
                removed, added = (old[0], new[-1]) if step == 1 else (old[-1], new[0])
                commutes = effect(removed+cue['target']) == effect(cue['target']+removed)
                assert correct[pos] == (removed == added and commutes)
    return matches, correlation(totals, cue['hits']), edge_hits


def audit(row, original, report, old_report):
    retained(old_report, report)
    paths, intervals = histories(row, original)
    symbols = row['expansions']
    features = {arm: observed_windows(paths[arm], symbols) for arm in ARMS}
    for arm, stream in paths.items():
        assert Counter(''.join(stream)) == report['inventory'][arm]
    progress = {str(n): dict.fromkeys(ARMS, 0) for n in CHECKS}
    lengths = {str(n): dict.fromkeys(set(ARMS) - {'Flat'}, 0) for n in CHECKS}
    alignment = report['shift_alignment']
    assert alignment['lost'] == 6400 and alignment['unchanged'] == 0
    assert alignment['histogram'] == {'5': 1280}
    diagnostics = report['diagnostics']
    assert diagnostics['left'] == row['directions'].count(-1)
    assert diagnostics['right'] == row['directions'].count(1)
    assert diagnostics['first'] == dict(Counter(str(b[1]) for _, b in intervals))
    assert diagnostics['last'] == dict(Counter(str(b[-1]-b[-2]) for _, b in intervals))
    spans, successes, transfer, half = Counter(), Counter(), Counter(), Counter()
    for name, cue in row['cues'].items():
        entry = report['cues'][name]
        assert entry['final'] == cue['snapshots']['1280']
        seen, good = span_counts(cue, intervals)
        assert seen['both'] == good['both'] == 0
        assert alignment['cues'][name] == dict(spans=dict(seen), successes=dict(good))
        spans.update(seen)
        successes.update(good)
        matches, credit, edge_hits = diagnostic(cue, paths, symbols, row['directions'])
        recorded = diagnostics['cues'][name]
        assert recorded['hits'] == sum(cue['hits'])
        assert (recorded['same_on_hits'], recorded['same_on_misses']) == (matches[1], matches[0])
        assert isclose(recorded['target_r'], credit, rel_tol=0, abs_tol=1e-12)
        winners = {}
        for n in CHECKS:
            key = str(n)
            assert set(cue['snapshots'][key]) == set(ARMS)
            for arm in ARMS:
                snap = cue['snapshots'][key][arm]
                winner, _ = score_checkpoint(cue['hits'], features[arm], n, snap)
                winners[arm] = winner
                ok = effect(expand(winner, symbols)) == effect(cue['target'])
                progress[key][arm] += ok
                if arm != 'Flat':
                    assert snap['windows'] == n * 21
                    lengths[key][arm] += ok and len(winner) == cue['width']

        for arm in ARMS:
            singles = sorted(k for k in report['inventory'][arm] if effect(symbols[k]) == effect(cue['target']))
            assert entry['single'][arm] == singles
            counts = frozen(row, cue, arm, winners[arm])
            for ctx, value in counts.items():
                assert entry['scores'][arm][ctx] == dict.fromkeys(('grid', 'answer', 'donor'), value)
            transfer[arm] += counts['guC'] + counts['wgC']
            if cue['target'] == 'AA':
                half[arm] += counts['guC'] + counts['wgC']
        print('Cue', name, cue['target'], cue['width'], winners['Shifted'],
              'same-index matches by bit', dict(matches), 'target r', round(credit, 6),
              'edge and interior successes', edge_hits, sum(cue['hits'])-edge_hits)

    assert alignment['spans'] == dict(spans) and alignment['successes'] == dict(successes)
    assert report['progression'] == progress and report['identified'] == lengths
    assert report['transfer'] == dict(transfer) and report['half'] == dict(half)
    print('Verified seed', row['seed'], dict(spans), dict(successes), dict(transfer), dict(half))
    return transfer, half


def verify(source, out):
    if not __debug__:
        raise RuntimeError('Enable assertions to run the audit')
    assert sha256((source/'evidence.json').read_bytes()).hexdigest() == C40
    assert sha256((source/'summary.json').read_bytes()).hexdigest() == C40_SUMMARY
    summaries = [json.loads((folder/'summary.json').read_bytes()) for folder in (out, source)]
    results = [audit(*args) for args in zip(load(out), load(source), *summaries, strict=True)]
    for name, scores in zip(('transfer', 'half'), zip(*results), strict=True):
        print(name, {arm: sum(run[arm] for run in scores) for arm in ARMS})
        for arm in CONTROLS:
            print(arm, 'minus Shifted', [run[arm]-run['Shifted'] for run in scores])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
