"""F136 self-review. Reconstruct the forecast sequence one target at a time."""
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import sys

import numpy as np

ARCHIVE = [
    ('2702', '8814a42e6590a4598b9f364cd15a134cb0ab24a9408d44467693cde6d1b83ab1', 1.67409, 2.53050),
    ('2703', '92d3e92e99866cd44109ff673b2a3dd7f9f6fbe8a610a8e01034c4ac92a707c2', 1.65184, 2.50066),
]
NAMES = ['Always', 'Agree', 'Prefix', 'Clock', 'Never']
FILES = ['rows.npy', 'summary.json', 'comparison.html']


def close(a, b):
    assert math.isfinite(float(a)) and abs(a-b) < 2e-11, (a, b)


def audit_passage(raw, rows):
    """Track the live predictions and then check the unused reader retrospectively."""
    pairs = raw.tolist()
    pre = int(math.fsum(a-b for a, b in pairs[:32]) > 0)
    held = [-1, -1, pre, -1, 0]
    cost = [64, 64, 64, 64, 32]
    dual = [0]*5
    losses = [0.]*5
    log_p, log_q = -math.log(2), -math.log(2)
    margin = 0.
    for k, (a, b) in enumerate(pairs[32:], 1):
        # Predict before reading the observed character. The log likelihood
        # of this target under Always normalizes weights for the next one.
        u, v = log_p - a, log_q - b
        log_likelihood = max(u, v) + math.log1p(math.exp(-abs(u-v)))
        for j, choice in enumerate(held):
            if choice < 0:
                cost[j] += 2
                dual[j] += 1
                losses[j] -= log_likelihood
            else:
                cost[j] += 1
                losses[j] += (a, b)[choice]
        log_p, log_q = u-log_likelihood, v-log_likelihood
        margin += a-b
        if k == 22:
            held[3] = int(margin > 0)
        if k < 96 and held[1] < 0 and (margin if pre else -margin) >= math.log(256):
            held[1] = pre
    values = []
    for j, got in enumerate(rows):
        assert (got['dual'], got['kept'], got['forecasts']) == (dual[j], held[j], cost[j])
        remaining = pairs[32+dual[j]:]
        wrong = held[j] >= 0 and math.fsum(p[held[j]]-p[1-held[j]] for p in remaining) > 0
        assert got['wrong'] == wrong
        bpc = losses[j] * math.log2(math.e) / 96
        close(got['bpc'], bpc)
        values.append((bpc, cost[j], held[j], dual[j], wrong))
    return values


def audit_group(events, reference, row):
    bpc, work, kept, duration, wrong = map(list, zip(*events, strict=True))
    delta = [x-y[0] for x, y in zip(bpc, reference, strict=True)]
    assert row['n'] == len(events) == 506
    assert row['forecasts'] == sum(work)
    assert row['first'] == kept.count(0)
    assert row['second'] == kept.count(1)
    assert row['both'] == kept.count(-1)
    assert row['wrong'] == sum(wrong)
    assert row['worst'] == 1+delta.index(max(delta))
    close(row['worst_gap'], max(delta))
    close(row['bpc'], math.fsum(bpc)/506)
    close(row['gap'], math.fsum(delta)/506)
    close(row['wrong_gap'], math.fsum(x for x, y in zip(delta, wrong) if y)/506)
    close(row['dual'], sum(duration)/506)
    close(row['saved'], (256*506-sum(work))/(256*506))


class Page(HTMLParser):
    """Check each selector, panel and displayed table against the verified metrics."""
    def __init__(self):
        super().__init__()
        self.buttons, self.labels, self.content = [], [], {}
        self.selected = 0
        self.area = None
        self.cell = False
        self.details = 0

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        assert tag not in ('script', 'link', 'iframe') and 'src' not in attributes
        if tag == 'input':
            assert attributes['type'] == 'radio' and attributes['name'] == 'probe'
            self.buttons.append(attributes['id'])
            self.selected += int('checked' in attributes)
        if tag == 'label':
            self.labels.append(attributes['for'])
        if tag == 'section':
            self.area = attributes['id']
            assert self.area not in self.content
            self.content[self.area] = []
        if tag == 'td':
            self.cell = True
        if tag == 'details':
            self.details += 1

    def handle_data(self, text):
        if self.cell:
            self.content[self.area].append(text)

    def handle_endtag(self, tag):
        if tag == 'td':
            self.cell = False


def audit_page(html, data):
    page = Page()
    page.feed(html)
    page.close()
    assert page.details == 4 and page.selected == 1 and page.buttons == page.labels
    buttons = []
    for order in ('2702', '2703'):
        methods = data['cases'][order]['rules']
        for group in ('story', 'play', 'rare'):
            key = order + group
            buttons.append('r'+key)
            assert f'#r{key}:checked ~ #s{key}' in html
            cells = []
            for rule in NAMES:
                r = methods[rule]
                if group == 'rare':
                    bpc = (31*r['story']['bpc']+r['play']['bpc'])/32
                    gap, saving = r['rare_gap'], r['rare_saved']
                else:
                    bpc, gap, saving = map(r[group].get, ['bpc', 'gap', 'saved'])
                cells.extend([f'{bpc:.5f}', f'{gap:+.5f}', f'{256*(1-saving):.2f}', f'{100*saving:.2f}%'])
            if group != 'rare':
                for rule in NAMES[1:]:
                    r = methods[rule][group]
                    cells.extend([f"{r['dual']:.2f}", *(str(r[k]) for k in ('first','second','both','wrong'))])
            assert page.content['s'+key] == cells
    assert page.buttons == buttons and len(page.content) == len(buttons)
    print('Verified six offline panels, associated selectors and every table cell')


def audit(prior, root):
    results = json.loads((root/'summary.json').read_text())
    rows = np.load(root/'rows.npy', allow_pickle=False)
    assert rows.shape == (2, 5, 1012)
    assert list(results['cases']) == ['2702', '2703']
    all_passed = dict.fromkeys(NAMES, True)
    for i, (seed, digest, story, play) in enumerate(ARCHIVE):
        path = prior / seed[2:] / 'Fresh/Twice/test_16384.npy'
        assert sha256(path.read_bytes()).hexdigest() == results['inputs'][seed] == digest
        raw = np.load(path, allow_pickle=False)
        assert raw.shape == (1012, 128, 2) and raw.dtype == np.float32
        assert np.isfinite(raw).all() and np.min(raw) >= 0
        events = [audit_passage(p, rows[i, :, k]) for k, p in enumerate(raw)]
        case = results['cases'][seed]
        assert list(case['rules']) == NAMES
        methods = case['rules']
        for j, name in enumerate(NAMES):
            info = methods[name]
            for group, sample in [('story', events[:506]), ('play', events[506:])]:
                audit_group([v[j] for v in sample], [v[0] for v in sample], info[group])
            total = sum(v[j][1] for v in events)
            assert info['forecasts'] == total
            close(info['saved'], 1-total/(256*1012))
            weight = [31]*506 + [1]*506
            cost = sum(v[j][1]*w for v, w in zip(events, weight))
            extra = math.fsum((v[j][0]-v[0][0])*w for v, w in zip(events, weight))
            close(info['rare_gap'], extra/(506*32))
            close(info['rare_saved'], 1-cost/(256*506*32))
            safe = all(info[k]['gap'] <= .03 for k in ('story', 'play'))
            cheap = total*100 <= 85*256*1012
            assert info['quality'] is safe and info['work'] is cheap
            assert info['passed'] is (safe and cheap)
            all_passed[name] &= safe and cheap
        for key, published in [('story', story), ('play', play)]:
            assert round(methods['Always'][key]['bpc'], 5) == published
        distance = abs(methods['Agree']['forecasts']-methods['Clock']['forecasts'])/1012
        close(distance, case['clock_distance'])
        assert case['matched'] is (distance <= 2)
        print(seed, 'matched F132 and 5,060 passage decisions, scores and costs')
    assert all_passed == results['passed']
    audit_page((root/'comparison.html').read_text(), results)
    print('Both seeds', all_passed)


def compare(first, second):
    assert first.resolve() != second.resolve()
    for root in first, second:
        assert sorted(p.name for p in root.iterdir()) == sorted(FILES)
    for key in FILES:
        a, b = first/key, second/key
        assert not a.samefile(b) and a.read_bytes() == b.read_bytes(), key
        print(key, 'byte-identical', sha256(a.read_bytes()).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    if sys.argv[1] == '--compare':
        compare(*map(Path, sys.argv[2:]))
    else:
        audit(*map(Path, sys.argv[1:]))
