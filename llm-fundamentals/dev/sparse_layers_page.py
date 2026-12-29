"""F164. Build a self-contained layer explorer from the three archived records."""
from hashlib import sha256
from itertools import product
import json
from math import fsum, isclose, isfinite
from pathlib import Path
import sys


PATTERNS = tuple(map(''.join, product('FC', repeat=4)))
SEEDS = ('Dense-1461', 'Dense-1462')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def recount(group):
    require(len(group) == 128, 'paired story count')
    count = 0
    for (a, b), (c, d) in group:
        require(all(map(isfinite, (a, b, c, d))), 'nonfinite score')
        count += int(a > b and d > c)
    return count


def payload(out):
    setup, scores, verified = [(out/(stem+'.json')).read_bytes()
                               for stem in ('setup', 'scores', 'verified')]
    info, raw, result = map(json.loads, (setup, scores, verified))
    require(result['setup'] == raw['setup'] == sha256(setup).hexdigest(), 'changed setup')
    require(result['scores_sha'] == sha256(scores).hexdigest(), 'changed scores')
    for key in ('source', 'spec_sha256', 'prior', 'inputs', 'weights'):
        require(result[key] == raw[key] == info[key], 'changed '+key)
    require(set(raw['fits']) == set(result['fits']) == set(SEEDS), 'training starts')
    common = set(PATTERNS)
    for seed in SEEDS:
        arms = result['fits'][seed]
        require(set(arms) == set(raw['fits'][seed]) == set(PATTERNS), 'missing pattern')
        eligible = set()
        for pattern, fit in arms.items():
            saved = raw['fits'][seed][pattern]
            values, pairs = saved['rows'], saved['scores']
            require(len(values) == 256 and all(isfinite(v) and v > 0 for v in values),
                    'validation losses')
            require(isclose(fsum(values)/256, fit['bpb'], rel_tol=1e-12), 'validation mean')
            require(fit['both'] == [recount(pairs[:128]), recount(pairs[128:])], 'name counts')
            if (fit['bpb'] - arms['FFFF']['bpb'] <= .05
                    and 4*fit['both'][0] >= 3*arms['FFFF']['both'][0]):
                eligible.add(pattern)
        require(eligible == set(result['summary'][seed]['eligible']), 'eligibility changed')
        common.intersection_update(eligible)
        effects = result['summary'][seed]['effects']
        require(len(effects) == 4, 'expected four layer contrasts')
        for j, effect in enumerate(effects):
            delta = [arms[p[:j]+'C'+p[j+1:]]['bpb'] - arms[p]['bpb'] for p in PATTERNS if p[j]=='F']
            for k, expected in [('mean', fsum(delta)/8), ('minimum', min(delta)), ('maximum', max(delta))]:
                require(isclose(expected, effect[k], abs_tol=1e-12), 'incorrect layer effect')
    require(sorted(common) == result['common'], 'common patterns')
    require(min(p.count('F') for p in common) == result['fewest'], 'minimum full layers')
    require(any(p.count('F') == 1 for p in common) == result['passed'], 'primary conclusion')
    return {key: result[key] for key in ('fits', 'common', 'fewest', 'passed', 'summary')}


def build(out):
    data = json.dumps(payload(out), separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_suffix('.html.in').read_text(encoding='utf-8')
    require(template.count('@@DATA@@') == 1, 'template marker')
    target = out/'comparison.html'
    target.write_text(template.replace('@@DATA@@', data.replace('<', r'\u003c')), encoding='utf-8')
    print(target, target.stat().st_size, 'bytes, 16 combinations × 2 starts')


if __name__ == '__main__':
    build(Path(sys.argv[1]))
