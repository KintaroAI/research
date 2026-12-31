"""F495. CPU reconstruction from the registered template, open bytes and saved scores."""
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load

SPEC = Path(__file__).resolve().parent.parent/'tasks/00483-recsa-storytime.json'
ARMS = ('DenseLong', 'LearnedLong', 'LocalFirstLong', 'TreeFirstLong', 'LocalLong')
PAIRS = 'Lily Lucy Sara Rose Anna Emma Mia Amy Tom Sam Ben Max Tim Bob Jack John'.split()
PANELS = ('Near', 'Blind', 'Short', 'Long')
eq = np.testing.assert_array_equal


def identify(args):
    f257, cache, f228, f242, f258 = args[:5]
    skip = set()
    for folder in (f228, f242):
        skip.update(r['report_row'] for r in load(folder/'setup.json')['rows'])
    prior = {r['doc'] for r in load(f258/'rows.json')}
    raw = (cache/'report.bin').read_bytes()
    path = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data/data49.json'
    assert digest(path) == load(cache/'manifest.json')['shards'][path.name]
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    cursor, complete, rows = 0, 0, []
    for j, rec in enumerate(load(path)):
        if complete == 10830:
            break
        s = rec['story'].strip()
        if not s or not raw.startswith(s.encode(), cursor):
            continue
        begin, cursor = cursor, cursor+len(s.encode())+2
        complete += 1
        assert raw[cursor-2:cursor] == b'\n\n'
        code = sha256(' '.join(s.casefold().split()).encode()).hexdigest()
        if begin < 300000 or code in prior:
            continue
        if any(8192*x < cursor-2 and 8192*(x+1) > begin for x in skip):
            continue
        names = set(re.findall('[a-z]+', s.casefold()))
        valid = [i for i in range(8) if PAIRS[2*i].lower() not in names and PAIRS[2*i+1].lower() not in names]
        if valid:
            rows.append((j, s, begin, valid))
    assert complete == 10830 and len(rows) == 5408
    lens = [len(z.ids) for z in tok.encode_batch([s for _, s, _, _ in rows])]
    sample = np.random.default_rng(4951)
    for panel in ('Long', 'Short'):
        order = sample.permutation(len(rows)).tolist()
        lo, hi = (450, 810) if panel == 'Long' else (80, 108)
        order = [x for x in order if lo <= lens[x] <= hi]
        for i in range(64):
            at = next(k for k, pos in enumerate(order) if i % 8 in rows[pos][3])
            n = order.pop(at)
            yield panel, i, rows[n][:3], lens[n]


def document(args, raw):
    pieces = list(map(bytes.fromhex, load(args[0]/'pieces.json')))
    template = SPEC.with_suffix('.md').read_text().splitlines()
    girls = '\n\n'.join(line[2:] for line in template if line.startswith('> '))
    assert girls.count('[story]') == 1 and girls.count('[') == 4
    # Rebuild the two versions independently from the text in the task.
    boys = girls.replace('girl', 'boy').replace('She', 'He').replace(' her.', ' him.').replace(' her ', ' his ')
    found = set()
    for length, i, (row, story, offset), size in identify(args):
        assert row not in found
        found.add(row)
        names = PAIRS[(i % 8)*2:(i % 8)*2+2]
        sex, who = (girls, 'her') if i % 8 < 4 else (boys, 'him')
        for panel in (('Near', 'Long', 'Blind') if length == 'Long' else ('Short',)):
            for key, expected in [('record', row), ('offset', offset), ('size', size)]:
                assert raw[panel+key][i] == expected
            x = raw[panel+'text'][i]
            q = raw[panel+'q'][i]
            cue = raw[panel+'cue'][i]
            labels = raw[panel+'labels'][i]
            eq(labels, [pieces.index((' '+w).encode()) for w in names])
            differences = np.flatnonzero(x[0] != x[1])
            eq(differences, [] if panel == 'Blind' else [cue])
            assert (cue < 0) == (panel == 'Blind') and 0 < q < 1023
            if panel != 'Blind':
                assert (cue < q-q%128-512) == (panel == 'Long')
                eq(x[:, cue], labels)
            eq(x[:, q+1], labels[0])
            assert np.count_nonzero(x[:, q+2:]) == 0
            for version, w in enumerate(names):
                actual = b''.join(pieces[j] for j in x[version, :q+1]).decode()
                early = w if panel in ('Long', 'Short') else who
                late = w if panel == 'Near' else who
                expect = sex.partition(' [name]')[0].replace('[early]', early).replace('[late]', late)
                assert actual == expect.replace('[story]', story)
                hits = np.isin(x[version, :q+1], labels)
                assert hits.sum() == int(panel != 'Blind')
    assert len(found) == 128
    print('Reconstructed 128 intact story assignments and all 512 prompts from the plan.')


def outcomes(record):
    assert record.shape == (64, 2, 2) and np.isfinite(record).all()
    a, b, c, d = record.reshape(-1, 4).T
    wins = (a > b) & (d > c)
    delta = ((a-b)+(d-c))*.5
    groups = [int(wins[i::8].sum()) for i in range(8)]
    r = dict(wins=int(wins.sum()), groups=groups, mean=float(delta.mean()),
             median=float(np.median(delta)), positive=int((delta > 0).sum()), unchanged=int((delta == 0).sum()))
    return wins, r


def positive(args, raw, cfg):
    for name in ARMS:
        directory = args[-2] if name in ARMS[:2] else args[-1]
        info = load(directory/'verified.json')[name]
        ref = directory/(name+'.npz')
        assert info['states'][-1] == digest(directory/(name+'-16384.pt'))
        assert info['raw'] == digest(ref)
        with np.load(ref) as old:
            q, cue = old['all_q'], old['all_cue']
            assert q.shape == cue.shape == (512,)
            assert (cue >= q-q%128-512).all()
            eq(raw[name+'Old'], np.concatenate([old['all_scores'][j:j+8] for j in [0, 128, 256]]))
        for panel in ('Near', 'Blind', 'Short'):
            _, scores = outcomes(raw[name+panel])
            assert scores == cfg['controls'][name][panel]
            if panel == 'Blind':
                x = raw[name+panel]
                eq(x[:, 0], x[:, 1])
    v = cfg['controls']
    assert cfg['checks']['blind']
    assert cfg['checks']['all_near'] == (min(a['Near']['wins'] for a in v.values()) >= 16)
    assert cfg['checks']['global_anchor'] == any(
            v[k]['Near']['wins'] >= 32 and v[k]['Short']['wins'] >= 16 for k in ARMS[:4])


def recount(archive, raw):
    same = raw['LocalLongLong']
    eq(same[:, 0], same[:, 1])
    win = {k: outcomes(raw[k+'Long'])[0] for k in ARMS}
    assert not win['LocalLong'].any()
    draws = np.random.default_rng(4952).integers(8, size=(5000, 8, 8))
    for i, name in enumerate(ARMS):
        result = archive['per_reader'][name]
        here, info = outcomes(raw[name+'Long'])
        assert all(result[k] == v for k, v in info.items())
        peers = dict(win, Near=outcomes(raw[name+'Near'])[0])
        for comp in peers:
            difference = here.astype(int)-peers[comp]
            paired = result['paired'][comp]
            assert paired['gained'] == (difference > 0).sum() and paired['lost'] == (difference < 0).sum()
            assert paired['rate'] == difference.mean()
            counts = np.zeros(5000)
            for j in range(8):
                counts += difference[j::8][draws[:, :, j]].sum(1)
            eq(paired['bounds'], np.percentile(counts, [2.5, 97.5])/64)
        if i in [1, 2, 3]:
            choices = raw[name+'Open']
            active = {1: range(4), 2: range(2, 4), 3: range(2)}[i]
            for j in range(4):
                if j in active:
                    assert (choices[:, :, j] >= 0).all()
                    required = (choices[:, :, j] == raw['Longq'][:, None, None, None]//8)
                    assert required.any(-1).all()
                    assert (choices[:, :, j] <= raw['Longq'][:, None, None, None]//8).all()
                else:
                    assert (choices[:, :, j] == -1).all()
            hits = ((8*choices <= 118) & (8*choices+8 > 118)).any(-1).any(-1)
            both = hits.any(-1).sum(1)
            assert result['opens'] == dict(by_layer=hits.sum((0, 1)).tolist(), queries=both.sum(),
                both=(both == 2).sum(), won_both=here[both == 2].sum(), won_neither=here[both == 0].sum())
        if i < 4:
            possible = info['wins'] >= 10 and sum(k > 0 for k in info['groups']) >= 3
            passed = result['paired']['LocalLong']['bounds'][0] > 0
            decision = ('success' if passed else 'inconclusive') if possible else 'negative'
            assert archive['decision'][name] == decision


def main(out, *args):
    blocked = (out/'blocked.json').exists()
    path = out/('blocked.json' if blocked else 'setup.json')
    cfg = load(path)
    assert cfg['spec_sha256'] == digest(SPEC)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for name, code in cfg['code'].items():
        assert digest(SPEC.parent.parent/'dev'/(name+'.py')) == code
    for f, folder in zip([257, 258, 415, 423, 420, 431, 433, 435, 480], (args[0], *args[4:]), strict=True):
        assert cfg['f'+str(f)] == digest(folder/'verified.json')
    with np.load(out/('blocked.npz' if blocked else 'control.npz')) as z:
        controls = dict(z)
    document(args, controls)
    positive(args, controls, cfg)
    if blocked:
        assert not all(cfg['checks'].values()) and 'LocalLongLong' not in controls
        print('Qualification failure confirmed. No comparison.')
        return
    assert all(cfg['checks'].values()) and not any(item['value'] for item in cfg['observations'])
    assert cfg['control'] == digest(out/'control.npz')
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(path)
    assert result['raw'] == digest(out/'answers.npz') and result['control'] == cfg['controls']
    with np.load(out/'answers.npz') as z:
        raw = dict(z)
    for k, v in controls.items():
        eq(raw[k], v)
    recount(result, raw)
    print('Prior anchors, blinded and local blockade, openings, paired bounds and outcomes verified.')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
