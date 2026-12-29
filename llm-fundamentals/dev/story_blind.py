"""Blinded descriptive review of the fixed F156 and F157 story continuations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def as_text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def sheets(output, study):
    """No fitting, generation, sampling or quality-dependent selection."""
    data = json.loads((output/'samples.json').read_text())
    assert data['temperature'] == .8 and data['max_bytes'] == 720
    assert study in ('156','157')
    keys = set(data['fits'])
    seeds = sorted(set(key.split('-')[1] for key in keys))
    assert seeds in (['1461'], ['1461','1462'])
    assert keys == {f'{arm}-{seed}' for arm in ('Dense','Cross') for seed in seeds}
    items, key = [], {}
    for seed in seeds:
        models = [f'{arm}-{seed}' for arm in ('Dense','Cross')]
        fits = [data['fits'][k] for k in models]
        for model, fit in zip(models, fits):
            assert len(fit['rows']) == 8
            assert fit['sha'] == sha256((output/f'{model}-final.pt').read_bytes()).hexdigest()
        for i, rows in enumerate(zip(*[f['rows'] for f in fits])):
            assert rows[0]['prompt'] == rows[1]['prompt']
            label = sha256(f'{study} review {seed} {i}'.encode()).hexdigest()
            order = [0,1] if int(label[-1],16) % 2 == 0 else [1,0]
            item = dict(id=label[:8], prompt=rows[0]['prompt'])
            assert item['id'] not in key
            key[item['id']] = dict(seed=seed, prompt=i+1)
            for side, arm in zip(('left','right'),order):
                row = rows[arm]
                raw = bytes.fromhex(row['hex'])
                assert raw.decode(errors='replace') == row['continuation']
                assert len(raw) == row['n'] <= 720 and row['seed'] == 14600+i
                assert raw.endswith(b'\n\n') == row['stopped']
                assert row['stopped'] or len(raw) == 720
                item[side] = row['continuation']
                key[item['id']][side] = models[arm]
            items.append(item)
    return sorted(items,key=lambda x:x['id']), key


def inspect(output, study, path):
    items, key = sheets(output, study)
    return summarize(study, path, items, key)


def summarize(study, path, items, key):
    assert (path/'blind.json').read_text() == as_text(items)
    notes = json.loads((path/'ratings.json').read_text())
    assert isinstance(notes, list) and len(notes) == len(key)
    assert {r['id'] for r in notes} == set(key)
    mapped = {r['id']:r for r in notes}
    counts = defaultdict(Counter)
    for item in items:
        info, review = key[item['id']], mapped[item['id']]
        assert set(review) == {'id','left','right'}
        for side in ('left','right'):
            arm, text, rating = info[side], item[side], review[side]
            assert set(rating) == {'prompt','fluent','consistent','loop','note'}
            assert isinstance(rating['note'],str) and rating['note'].strip()
            for name in ('prompt','fluent','consistent','loop'):
                assert type(rating[name]) is int and rating[name] in (0,1)
                counts[arm][name] += rating[name]
            counts[arm]['count'] += 1
            counts[arm]['stopped'] += int(text.endswith('\n\n'))
            words = re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())
            grams = list(zip(*(words[j:] for j in range(8))))
            counts[arm]['repeated_eight'] += int(len(set(grams)) < len(grams))
    assert all(r['count']==8 for r in counts.values())
    return dict(study=study,totals=dict(counts),key=key,
                sheet_sha256=sha256(as_text(items).encode()).hexdigest(),
                review_sha256=sha256((path/'ratings.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    action, number, samples, folder = sys.argv[1:]
    root = Path(folder)
    if action == 'mask':
        root.mkdir(exist_ok=True,parents=True)
        data, _ = sheets(Path(samples),number)
        (root/'blind.json').write_text(as_text(data))
    elif action == 'reveal':
        result = inspect(Path(samples),number,root)
        print(as_text(result['totals']))
        (root/'summary.json').write_text(as_text(result))
    else:
        raise ValueError(action)
