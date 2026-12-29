"""Make report tables from audited TinyStories runs. No training or model selection."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def validated(raw):
    """Time to the first *observed* validation milestone, with no interpolation."""
    elapsed = raw['elapsed']
    assert len(elapsed) == 1000 and elapsed[-1] == raw['final']['seconds']
    assert all(b > a for a,b in zip([0]+elapsed,elapsed))
    checks = raw['validation']
    assert [r['step'] for r in checks] == [0,500,1200,3000,6000,*range(10000,100001,10000)]
    assert all(np.isfinite(r['bpb']) for r in checks)
    for limit in (1.5,1.,.9,.8):
        hit = next((r['step'] for r in checks if r['bpb'] <= limit), None)
        yield '—' if hit is None else f"{elapsed[hit//100-1]:,.1f}"


def difference(left, right):
    """Paired bootstrap over 128 consecutive held-text blocks, in bits/byte."""
    if isinstance(left,dict):
        left,right = left["bpb"],right["bpb"]
        assert len(left) == len(right) == 4096
    else:
        assert len(left) == len(right) == 128
    delta = np.asarray(right,dtype=float).reshape(128,-1).mean(1) - \
            np.asarray(left,dtype=float).reshape(128,-1).mean(1)
    sample = np.random.default_rng(146).choice(delta,size=(2000,128)).mean(1)
    return np.r_[delta.mean(),np.percentile(sample,[2.5,97.5])]


def table(headers, rows):
    hdr = headers.split('|')
    print('| '+' | '.join(hdr)+' |')
    print('|'+'|'.join(['---']+['---:']*(len(hdr)-1))+'|')
    for row in rows:
        assert len(row) == len(hdr)
        print('| '+' | '.join(map(str,row))+' |')
    print()


def report(path):
    load = lambda name: json.loads((path/(name+'.json')).read_text())
    audit = load('verified')
    assert audit['setup_sha'] == sha256((path/'setup.json').read_bytes()).hexdigest()
    raw = {k:load(k) for k in audit['fits']}
    blocks = audit.get('rows',audit.get('blocks'))
    conditions, milestones, contrasts = [],[],[]
    for seed, pair in audit['pairs'].items():
        alias = lambda arm: arm+'-'+seed
        models = [alias(k) for k in ('Dense','Cross','Exact','Tree','Local','Small')
                  if alias(k) in raw]
        def row(k, part):
            return audit['fits'][k][part]
        for name in models:
            entry = raw[name]
            final = row(name,'final')
            assert final['step'] == 100000 and final['bytes'] == 1638400000
            assert abs(final['bpb']-entry['final']['bpb']) < 2e-6
            sec = final['seconds']
            speed = row(alias('Dense'),'final')['seconds']/sec
            if name==alias('Cross') and 'speed' in pair:
                assert abs(speed-pair['speed']) < 1e-10
            if name.startswith(('Cross','Tree')):
                erase = f"{audit['fits'][name]['erased_delta']:+.5f}"
            else:
                erase = '—'
            conditions.append((name, f"{final['bpb']:.5f}",f"{final['accuracy']:.2%}",
                               f"{final['edge']:.5f}",f"{sec:,.1f}",f"{speed:.3f}×",
                               f"{entry['peak_MiB']:,.0f}",erase))
            milestones.append((name,*validated(entry)))
        for a,b in (('Dense','Cross'),('Dense','Exact'),('Dense','Tree'),('Tree','Cross'),
                    ('Exact','Cross'),('Local','Cross'),('Small','Cross')):
            x,y = alias(a),alias(b)
            if x not in models or y not in models:
                continue
            for part in (('final','clock','strict') if a=='Dense' and b=='Cross' else ('final',)):
                if part not in blocks[x] or part not in blocks[y]:
                    continue
                v = difference(blocks[x][part],blocks[y][part])
                assert abs(v[0]-(row(y,part)['bpb']-row(x,part)['bpb'])) < 1e-10
                if a=='Dense' and b=='Cross':
                    target = pair[part]
                    assert np.allclose(v,[target['bpb'],*target['ci95']],rtol=0,atol=1e-10)
                contrasts.append((seed,b+' minus '+a,part,f"{v[0]:+.5f}",f"[{v[1]:+.5f}, {v[2]:+.5f}]"))
    table('Reader|Loss|Accuracy|Block start|Seconds|Speed|Peak MiB|Erasure cost',conditions)
    table('Reader|≤1.5|≤1.0|≤0.9|≤0.8',milestones)
    table('Start|Difference|Budget|Gap|95% interval',contrasts)
    clocks = []
    for name, fit in audit['fits'].items():
        for part in ('clock','strict'):
            if part in fit:
                v = fit[part]
                clocks.append((name,part,f"{v['step']:,}",f"{v['seconds']:.2f}",f"{v['bpb']:.5f}",
                               f"{v['edge']:.5f}",f"{v['accuracy']:.2%}"))
    table('Reader|Clock|Updates|Seconds|Loss|Block start|Accuracy',clocks)


if __name__=='__main__':
    report(Path(sys.argv[1]))
