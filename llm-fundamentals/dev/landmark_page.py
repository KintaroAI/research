"""Offline F162 display. Reconstruct the first scoring query from verified byte positions."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from check_story_name import contexts, digest, outcomes, require, summary
import landmark_reference
from story_corpus import BASE, fingerprint

ARMS = ('Full', 'Local', 'Random', 'Capitals')
SEEDS = ('Dense-1461', 'Dense-1462')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cases(rows, data, verified, setup):
    inputs = contexts(rows, data)
    require(inputs.shape == (544, 2, 2, 2048), 'paired input shape')
    require(fingerprint(inputs) == setup['inputs'] == verified['inputs'], 'changed byte inputs')
    # Both earlier names and both answer candidates have identical capitalization.
    query = torch.tensor([(row['target']-1)//128 for row in rows])
    keys = {}
    for arm in ('Random', 'Capitals'):
        selected = landmark_reference.select(torch.from_numpy(inputs.reshape(-1, 2048)), arm)
        selected = selected.view(len(rows), 4, 16, -1)
        require(torch.equal(selected, selected[:, :1].expand_as(selected)), 'positions differ within a pair')
        keys[arm] = selected[torch.arange(len(rows)), 0, query]
    result = []
    for i, row in enumerate(rows[:512]):
        require(row['group'] == i//128, 'story order')
        first, end = row['first'], row['target']
        n = len(row['pair'][0])
        raw = bytes(inputs[i, 0, 0, :end])
        local = max(0, (int(query[i])-1)*128)
        selected = {a: sorted(p for p in v[i].tolist() if p >= 0) for a, v in keys.items()}
        for arm in ARMS:
            extra = selected.get(arm, [])
            require(len(set(extra)) == len(extra) and all(0 <= p < local for p in extra), 'visibility')
            covered = arm == 'Full' or all(j >= local or j in extra for j in range(first, first+n))
            require(covered == setup['coverage'][arm][i], 'cue coverage')
        result.append(dict(pair=row['pair'], source=row['original'], index=row['index'],
                           before=raw[:first].decode(), between=raw[first+n:].decode(),
                           local=local, first=first, target=end, gap=row['gap'], extra=selected))
    return result


def payload(out, prior, corpus):
    verified = read(out/'verified.json')
    setup, scores = read(out/'setup.json'), read(out/'scores.json')
    require(verified['setup'] == scores['setup'] == digest(out/'setup.json'), 'setup changed')
    require(verified['scores_sha'] == digest(out/'scores.json'), 'scores changed')
    require(verified['code']['landmark_reference'] == digest(Path(landmark_reference.__file__)),
            'different selector')
    require(setup['names'] == verified['names'] == digest(prior/'verified.json'), 'wrong F158')
    old, selection = read(prior/'verified.json'), read(prior/'setup.json')
    require(not old['failed'] and old['setup'] == digest(prior/'setup.json'), 'F158 setup')
    require(old['selection']['data01'] == digest(corpus), 'wrong story file')
    require(old['rows'] == selection['rows'] and verified['inputs'] == selection['inputs'], 'F158 inputs')
    rows = selection['rows']
    require(len(rows) == 512 and len(selection['pilot']) == 32, 'wrong number of cases')
    stories = cases(rows+selection['pilot'], read(corpus), verified, setup)
    require(set(verified['fits']) == set(scores['fits']) == set(SEEDS), 'training starts')
    for name in SEEDS:
        require(set(verified['fits'][name]) == set(scores['fits'][name]) == set(ARMS), 'arms')
        for arm in ARMS:
            fit = verified['fits'][name][arm]
            values = np.asarray(scores['fits'][name][arm]['scores'])
            require(values.shape == (512, 2, 2) and np.isfinite(values).all(), 'invalid score')
            for g in range(4):
                section = slice(128*g, 128*(g+1))
                s = summary(outcomes(values[section], rows[section]))
                require(s['both'] == fit['stats'][g]['both'] == verified['pairs'][name][g]['counts'][arm],
                        'wrong paired count')
                require(abs(s['accuracy']-fit['stats'][g]['accuracy']) < 1e-8, 'wrong accuracy')
                require(sum(setup['coverage'][arm][section]) == verified['coverage'][arm][g],
                        'wrong visible count')
            fit['scores'] = values.tolist()
    return dict(rows=stories, arms=ARMS, **{k: verified[k] for k in
                ('groups', 'pairs', 'fits', 'coverage', 'verdict')})


def build(out, prior):
    data = payload(out, prior, BASE/'data01.json')
    template = Path(__file__).with_suffix('.html.in').read_text(encoding='utf-8')
    require(template.count('@@DATA@@') == 1, 'missing template marker')
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    page = out/'comparison.html'
    page.write_text(template.replace('@@DATA@@', encoded.replace('<', r'\u003c')), encoding='utf-8')
    print(page, page.stat().st_size, 'bytes,', len(data['rows']), 'verified pairs')


if __name__ == '__main__':
    torch.set_num_threads(2)
    build(*map(Path, sys.argv[1:]))
