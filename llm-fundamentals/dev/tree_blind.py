"""Mask the F161 supplement and compare fresh judgments of the same Dense text."""
import hashlib
import json
from pathlib import Path
import sys

from story_blind import as_text, summarize


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sheets(out, prior, capacity):
    assert capacity in (2048, 8192)
    source = prior if capacity == 2048 else out
    verified = read(source/'verified.json')
    names = sorted(k for k in verified['fits'] if k.startswith('Tree-'))
    assert names in (['Tree-1461'], ['Tree-1461', 'Tree-1462'])
    previous = read(prior/'samples.json')
    assert previous['temperature'] == .8 and previous['max_bytes'] == 720
    items, key = [], {}
    for tree in names:
        seed = tree.split('-')[1]
        full = 'Dense-'+seed
        a = previous['fits'][full]
        b = read(out/f'tree-{capacity}-{seed}.json')
        assert a['sha'] == digest(prior/f'{full}-final.pt')
        assert b['arm'] == 'Tree' and b['seed'] == int(seed) and b['capacity'] == capacity
        assert b['sha'] == digest(source/f'{tree}-final.pt') == verified['fits'][tree]['final']['checkpoint_sha']
        assert b['temperature'] == .8 and b['max_bytes'] == 720
        assert hashlib.sha256(json.dumps(b['rows'], sort_keys=True, allow_nan=False).encode()).hexdigest() == b['rows_sha']
        assert len(a['rows']) == len(b['rows']) == 8
        for i, rows in enumerate(zip(a['rows'], b['rows'], strict=True)):
            assert rows[0]['prompt'] == rows[1]['prompt']
            h = hashlib.sha256(f'161 tree {capacity} {seed} {i}'.encode()).hexdigest()
            item = dict(id=h[:8], prompt=rows[0]['prompt'])
            assert item['id'] not in key
            mapping = key[item['id']] = dict(seed=seed, prompt=i+1)
            for side, index in zip(('left','right'), (0,1) if int(h[-1],16)%2 == 0 else (1,0)):
                row = rows[index]
                raw = bytes.fromhex(row['hex'])
                assert 0 < len(raw) == row['n'] <= 720 and row['seed'] == 14600+i
                assert raw.decode(errors='replace') == row['continuation']
                assert raw.endswith(b'\n\n') == row['stopped'] and b'\n\n' not in raw[:-1]
                assert row['stopped'] or row['n'] == 720
                item[side] = row['continuation']
                mapping[side] = (full, tree)[index]
            items.append(item)
    return sorted(items, key=lambda item:item['id']), key


def dense(path, key):
    notes = {r['id']:r for r in read(path/'ratings.json')}
    scores = {}
    for item in read(path/'blind.json'):
        info = key[item['id']]
        side = 'left' if info['left'].startswith('Dense-') else 'right'
        assert info[side] == 'Dense-'+info['seed']
        label = info['seed'], info['prompt'], item['prompt'], item[side]
        assert label not in scores
        scores[label] = notes[item['id']][side]['consistent']
    return scores


def compare(prior, path, key):
    old = prior/'review'
    summary = read(old/'summary.json')
    assert summary['sheet_sha256'] == digest(old/'blind.json')
    assert summary['review_sha256'] == digest(old/'ratings.json')
    before, now = dense(old, summary['key']), dense(path, key)
    assert now.keys() <= before.keys()
    return dict(n=len(now), agree=sum(now[k] == before[k] for k in now),
                both=sum(now[k] and before[k] for k in now),
                earlier=sum(before[k] for k in now), current=sum(now.values()))


def run(action, capacity, out, prior):
    folder = out/f'review-{capacity}'
    items, key = sheets(out, prior, capacity)
    if action == 'mask':
        folder.mkdir(exist_ok=True)
        with (folder/'blind.json').open('x', encoding='utf8') as f:
            f.write(as_text(items))
    elif action == 'reveal':
        result = summarize(f'161-{capacity}', folder, items, key)
        result['dense_consistency'] = compare(prior, folder, key)
        print(as_text(result['totals']), result['dense_consistency'])
        (folder/'summary.json').write_text(as_text(result))
    else:
        raise ValueError(action)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    action, capacity, out, prior = sys.argv[1:]
    run(action, int(capacity), Path(out), Path(prior))
