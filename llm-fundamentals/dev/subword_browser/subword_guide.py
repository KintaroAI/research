"""Build an offline TinyStories subword guide using NumPy and the standard library.

    python -B subword_guide.py --data ~/data/research -o ~/data/research/subwords/index.html
    python -B subword_guide.py --batch /tmp/subtree-1230 -o /tmp/subtree-1230/guide/index.html
    python -B subword_guide.py --followups --extra 273="Follow-up" --run 273=/path/001_trial -o index.html

Only verified data enter figures. A missing study or optional example archive
is labeled on the page. Mismatches in present inputs abort the build before
writing. Use --pin to supply replacement or additional trust anchors.
"""
from argparse import ArgumentParser
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

import numpy as np


DATA = Path.home()/'data/research'
RUNS = {
    257: ('corpus', 'Recover the original text bytes'),
    258: ('dense', 'Check next-token prediction and name recall'),
    259: ('slots', 'Encode eight pieces in two slots'),
    260: ('events', 'Distinguish giving from receiving'),
    261: ('prior', 'Start from a language model'),
    262: ('bits', 'Teach a three-byte message to carry information'),
    263: ('recursive', 'Pack a longer passage into one root'),
    264: ('rate', 'Increase the number of discrete choices'),
}
PINS = {
    257: '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    258: '01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4',
    259: '8ce558de50a0f46385a43b8570c4c4245c1efe4c14cb993088cdc9622ad7397b',
    260: 'dabc11ecd0bcedc54fb4398109ab9f29db61655f8c03ca8290afde6bb78dd7a0',
    261: '6ed0a699f8c4f740e97f30640d75276249c38572b8f7738c0ef4f8a06429cab9',
    262: '16e7ff04cd9853136815d180555de96132c8630daecdf6136b57e750b71d63f6',
    263: 'f1ca4a361f5b85e141e7624dada4a8668d67b93a3cfbdc4b2598c742bad6498b',
    264: '62021ff58ed2825433d63a42538c095642bfa37b2d07536a9484927bcba01ce4',
}
ARMS = {
    259: ('Mean', 'Vector', 'Hard'),
    262: ('Direct', 'Spread', 'Bits'),
    261: ('Mean', 'Vector', 'Hard'),
    264: ('G1', 'G2', 'G4'),
}
DESIGN = {
    259: 'First comparison',
    262: 'Three-byte alternatives',
    261: 'Language pretraining',
    264: 'More groups per slot',
}
ARMTEXT = {
    'Mean': 'Average four contextual vectors for each slot.',
    'Vector': 'Read the outputs of two learned requests.',
    'Hard': 'Choose a single dictionary entry per slot using a separate code loss.',
    'Direct': 'Update selected rows with the decoding error.',
    'Spread': 'Add a penalty for uneven use of the dictionary.',
    'Bits': 'Use twelve signs per slot to combine learned basis vectors.',
    'G1': 'One 12-bit choice per slot, with the longer schedule.',
    'G2': 'Two independent 12-bit choices per slot.',
    'G4': 'Four independent 12-bit choices per slot.',
}
TESTS = ('clean', 'shuffle', 'first', 'second', 'reverse')
LABELS = ('Intact', 'Replace both', 'Replace slot 1', 'Replace slot 2', 'Swap slots')
ROWS = (0, 1, 17, 127, 511, 1024, 2047, 4095, 8191, 8192, 12288, 16383)
BLOCKS = (0, 1, 127, 255, 511, 1023, 1535, 2047)
# Future studies may provide a presentation function. It receives the verified
# result and returns (heading, note, columns, rows). All fields are plain text.
SECTIONS = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        while part := f.read(1024**2):
            h.update(part)
    return h.hexdigest()


def positive_id(x):
    n = int(str(x).removeprefix('F'))
    require(n > 0, 'Study numbers must be positive')
    return n


def assignments(fields):
    result = {}
    for item in fields:
        key, value = item.split('=', 1)
        n = positive_id(key)
        require(n not in result and value.strip(), f'Bad or duplicate override {key}')
        result[n] = value
    return result


def folder(root, batch, n, runs):
    if n in runs:
        return Path(runs[n]).expanduser()
    parent = (Path(batch).expanduser()/str(n) if batch is not None else root/f'exp_{n:05}')
    # Only the recomputed F267 gallery received the final independent check.
    if n == 267:
        return parent/'replay'
    if n in RUNS:
        return parent/('001_'+RUNS[n][0])
    choices = [p for p in parent.glob('001_*') if p.is_dir()]
    require(len(choices) <= 1, f'F{n} has ambiguous folders. Use --run {n}=PATH')
    return choices[0] if choices else parent


def checked(folder, pin):
    """Return a digest-bound result or an explicit reason for absence."""
    required = ('verified.json', 'setup.json', 'scores.json')
    verified, setup, scores = [folder/name for name in required]
    if not verified.is_file():
        status = ('Awaiting verification' if scores.is_file() else
                  'Setup only' if setup.is_file() else 'No result yet')
        return None, status
    if not setup.is_file() or not scores.is_file():
        return None, 'Incomplete archive'
    content = verified.read_bytes()
    sha = sha256(content).hexdigest()
    require(pin is None or sha == pin, f'{verified} differs from its pinned SHA-256')
    data = json.loads(content)
    expected = data.get('setup') or data.get('training', {}).get('setup')
    require(expected == digest(setup), f'{verified} setup hash mismatch')
    require(data.get('saved', sha) == digest(scores), f'{verified} scores hash mismatch')
    return (data, json.loads(setup.read_bytes()), sha), None


def bound(path, sha):
    """Read optional evidence only if present and bound to a checked result."""
    if not path.is_file():
        return False
    require(digest(path) == sha, f'{path} SHA-256 mismatch')
    return True


def vocabulary(path, setup):
    pieces = path/'pieces.json'
    if not bound(pieces, setup['artifacts']['pieces.json']):
        return None
    bank = [bytes.fromhex(item) for item in json.loads(pieces.read_bytes())]
    require(len(bank) == setup['vocab'] == 10000 and len(set(bank)) == 10000 and all(bank),
            'Invalid F257 byte table')
    return bank


def fragment(ids, bank):
    """Keep leading spaces. Reassemble bytes before decoding the sentence."""
    require(all(0 <= i < len(bank) for i in ids), 'Non-text token in a saved reconstruction')
    raw = [bank[i] for i in ids]
    labels = []
    for token in raw:
        try:
            labels.append(token.decode('utf8'))
        except UnicodeDecodeError:
            labels.append('0x'+token.hex())
    return dict(ids=list(ids), text=b''.join(raw).decode('utf8', errors='replace'), pieces=labels)


def discrete(data):
    """Unpack each consecutive 3-byte group into one symbol per slot."""
    require(len(data) in (3,6,12), 'Unknown discrete width')
    pairs = [int.from_bytes(data[i:i+3],'little') for i in range(0,len(data),3)]
    return [p & 4095 for p in pairs], [p >> 12 for p in pairs]


def packet(wire, width):
    """Display only the original packet. No intervention or decoder is run here."""
    require(wire.dtype == np.uint8 and wire.shape == (width,), 'Unexpected packet layout')
    data = wire.tobytes()
    if width == 1024:
        values = np.frombuffer(data, dtype='<f2').reshape(2,256)
        require(np.isfinite(values).all(), 'Nonfinite continuous slot')
        return {key:', '.join(f'{float(x):.4f}' for x in slot[:3])+' …'
                for key, slot in zip(('left','right'),values,strict=True)}
    left,right = discrete(data)
    return dict(left=' · '.join(map(str,left)), right=' · '.join(map(str,right)), wire=data.hex(' '))


def _samples(folder, number, name, study, bank, notices):
    path = folder/(name+'.npz')
    if not bound(path, study['updates'][name]['raw']):
        notices.append(f'F{number} {name} has no example archive here.')
        return None
    tree = number == 263
    with np.load(path, allow_pickle=False) as raw:
        ids, pred = raw['ids'], raw['pred']
        packets = raw['wire'][list(ROWS)] if not tree and 'wire' in raw.files else None
    expected = (2048, 64) if tree else (16384, 8)
    shape = ((4, 4) if tree else (5,)) + expected
    require(ids.shape == expected and pred.shape == shape, f'Unexpected shape in {path}')
    require(ids.dtype.kind in 'ui' and pred.dtype.kind in 'ui', f'Expected integer IDs in {path}')
    selected = BLOCKS if tree else ROWS
    examples = []
    for i in selected:
        base = fragment(ids[i].tolist(), bank)
        if tree:
            # At depth d, the 64 IDs comprise 8 >> d independent root messages.
            answers = []
            for d in range(4):
                answer = fragment(pred[d, 0, i].tolist(), bank)
                width = 8 << d
                answer['roots'] = [fragment(answer['ids'][j:j+width], bank)['text']
                                   for j in range(0, 64, width)]
                answers.append(answer)
            examples.append(dict(i=i, source=base, answers=answers))
        else:
            d = (i+len(ids)//2) % len(ids)
            answers = [fragment(pred[j, i].tolist(), bank) for j in range(5)]
            examples.append(dict(i=i, source=base, answers=answers,
                                 donor=fragment(ids[d].tolist(), bank), donor_i=d))
            if packets is not None:
                examples[-1]['packet'] = packet(packets[len(examples)-1],study['arms'][name]['wire_bytes'])
    return examples


def compact_role(arm):
    rows = arm['retrieval']
    return dict(direct=arm['direct']['event'], exact=arm['direct']['exact_span'],
                same=rows['same_order'], opposite=rows['opposite_order'],
                ties=arm['centered']['all']['tied'],
                examples=[x for x in arm['examples'] if x['kind'] == 'fixed'])


def collect(data=DATA, batch=None, runs=None, pins=None, extras=None, required=(), examples=True,
            followups=False, through=None):
    """Make the minimal page model. No language model, tokenizer or network access."""
    runs, extras = runs or {}, extras or {}
    known = dict(PINS)
    if through is not None:
        through = positive_id(through)
        require(through>=272, '--through extends the follow-up chapters from F272 onward')
        followups = True
    if followups:
        import subword_followups as follow
        later = {n:follow.LATER.get(n, f'Study {n}') for n in range(273,(through or 272)+1)}
        extras = {**follow.TITLES, **later, **extras}
        known.update(follow.PINS)
    known.update(pins or {})
    root = Path(data).expanduser()
    if root.name != 'llm-fundamentals' and not any(root.glob('exp_00*')):
        root /= 'llm-fundamentals'
    studies, entries, sources = {}, {}, {}
    for n in sorted(set(RUNS) | set(runs) | set(extras) | set(required) | set(pins or {})):
        path = folder(root, batch, n, runs)
        title = extras.get(n, RUNS.get(n, ('', f'Study {n}'))[1])
        item = entries[n] = dict(id=n, title=title, path=path, pinned=n in known)
        pack, pending = checked(path, known.get(n))
        if not pack:
            item['pending'] = pending
            continue
        record, setup, sha = pack
        item.update(sha=sha, decision=record.get('decision', 'verified'))
        sources[n] = (record, setup)
        studies[n] = record
    missing = set(required)-set(studies)
    require(not missing, f'Required studies missing or incomplete: {sorted(missing)}')
    for n, (_, setup) in sources.items():
        for key, sha in setup.items():
            ref = re.fullmatch(r'f([0-9]+)', key)
            if ref and (m := int(ref[1])) in studies:
                require(entries[m]['sha'] == sha, f'F{n} references a different F{m} result')

    page = dict(flat=[], trees=[], roles=[], evidence=entries, notices=[], studies=studies,
                examples={}, blocks={}, include_examples=examples)
    bank = vocabulary(entries[257]['path'], sources[257][1]) if examples and 257 in sources else None
    if bank is None and examples and any(n in studies for n in (*ARMS, 263)):
        page['notices'].append('Examples need the verified F257 piece table.')
    reference = {}
    for n, arms in (*ARMS.items(), (263, ('Mean', 'Vector'))):
        if n not in studies:
            continue
        record = studies[n]
        for name in arms:
            tag = f'F{n} {name}'
            arm = record['arms'][name]
            info = record['updates'][name]
            if n == 263:
                page['trees'].append(dict(tag=tag, name=name, steps=info['steps'], **arm))
            else:
                require(arm['n'] == 16384 and arm['source_bytes'] == 16, f'Unexpected F{n} panel')
                expected = 3*int(name[1:]) if n == 264 else (1024 if name in ('Vector', 'Mean') else 3)
                require(arm['wire_bytes'] == expected, f'Unexpected message width for {tag}')
                page['flat'].append(dict(id=n, name=name, tag=tag, steps=info['steps'],
                                         history=info['history'], **arm))
            if bank is None:
                continue
            rows = _samples(entries[n]['path'], n, name, record, bank, page['notices'])
            if rows is not None:
                tree = n == 263
                common = [(r['source']['ids'], r.get('donor',{}).get('ids')) for r in rows]
                require(reference.setdefault(tree, common) == common, f'Inconsistent example IDs in {tag}')
                page['blocks' if tree else 'examples'][tag] = rows
    for n in (260, 261, 264):
        if n not in studies:
            continue
        record = studies[n]
        for name in ARMS[259 if n == 260 else n]:
            arm = record['arms' if n == 260 else 'events'][name]
            require(arm['primary'] == 'centered', f'Unexpected geometry in F{n}')
            page['roles'].append(dict(id=n, name=name, tag=f'F{n} {name}', **compact_role(arm)))
    if page['roles']:
        # An example selector must refer to the same source comparison across writers.
        def identity(role):
            return [(ex['group'], ex['comparison'], ex['query']['input'],
                     ex['paraphrase']['input'], ex['reversed']['input']) for ex in role['examples']]
        expected = identity(page['roles'][0])
        require(len(expected) == 4 and all(identity(row)==expected for row in page['roles']),
                'Event examples differ between writers')
    if followups:
        page['followups'] = follow.prepare(page, sources, bank)
    return page


def e(value):
    return escape(str(value), quote=True)


def pct(value, places=2):
    require(math.isfinite(value) and 0 <= value <= 1, f'Invalid proportion {value}')
    if value == 0 or value == 1:
        return f'{int(value*100)}%'
    v = f'{value*100:.{places}f}'
    if float(v) == 0:
        return f'<{10**-places:.{places}f}%'
    if float(v) == 100:
        return f'>{100-10**-places:.{places}f}%'
    return v+'%'


def change(value):
    return f'{value*100:+.2f} pp'


def metric(value):
    return e(pct(value))


def ref(n):
    return f'<a class="ref" href="#f{n}">F{n}</a>'


def pending(n, text):
    return f'<p class="pending">{ref(n)} {e(text)}</p>'


def tag(arm):
    return f'{ref(arm["id"])} <strong>{e(arm["name"])}</strong>'


def table(title, headings, rows, cls=''):
    """Cells are pre-escaped HTML. The first column labels each row."""
    head = ''.join(f'<th scope="col">{e(h)}</th>' for h in headings)
    body = []
    for row in rows:
        require(len(row) == len(headings), f'Unexpected table width for {title}')
        cells = ''.join(f'<td>{cell}</td>' for cell in row[1:])
        body.append(f'<tr><th scope="row">{row[0]}</th>{cells}</tr>')
    return (f'<div class="tablewrap {cls}" role="region" aria-label="{e(title)}" tabindex="0">'
            f'<table><caption>{e(title)}</caption><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def select(key, title, choices, active=0):
    items = ''.join(f'<option value="{i}"{" selected" if i==active else ""}>{e(v)}</option>'
                    for i, v in enumerate(choices))
    return f'<label>{e(title)}<select id="{key}">{items}</select></label>'


def chooser(key, choices, selected=0):
    return ('<div class="rowselect">'
            f'<button type="button" data-for="{key}" data-step="-1" aria-label="Previous example">←</button>'
            + select(key, 'Example', choices, selected) +
            f'<button type="button" data-for="{key}" data-step="1" aria-label="Next example">→</button></div>')


def section(anchor, kicker, title, body):
    return (f'<section id="{anchor}" aria-labelledby="{anchor}-title">'
            f'<div class="kicker">{e(kicker)}</div><h2 id="{anchor}-title">{e(title)}</h2>'
            f'{body}</section>')


def hero(page, navigation=None):
    count = len(page['studies'])
    cards = []
    arms = {a['tag']:a for a in page['flat']}
    for label in ('F259 Vector', 'F259 Hard', 'F262 Spread', 'F264 G4'):
        if label not in arms:
            continue
        a = arms[label]
        cards.append(f'<div><span>{e(label)} · {a["wire_bytes"]:,} B</span>'
                     f'<strong>{metric(a["clean"]["exact"])}</strong><small>all eight correct</small>'
                     f'<small>{metric(a["clean"]["acc"])} of tokens</small></div>')
    summary = '<div class="hero-numbers">' + ''.join(cards) + '</div>' if cards else ''
    links = navigation or (('read','Examples'), ('sizes','Bytes & accuracy'), ('slots','Slot positions'),
                           ('roles','Meaning'), ('tree','Tree'), ('method','Setup'), ('evidence','Evidence'))
    menu = ''.join(f'<a href="#{e(k)}">{e(title)}</a>' for k,title in links)
    return f"""
    <header id="top"><div class="frame topbar">
      <div class="brand"><span class="seal" aria-hidden="true"><i></i><i></i></span>TinyStories</div>
      <div class="edition">Subword studies · {count} of {len(page['evidence'])} verified</div>
    </div></header>
    <div class="hero"><div class="frame">
      <div class="kicker">Text memory · Open development data</div>
      <h1>What survives in<br>two slots?</h1>
      <p>Give a Transformer eight pieces of a story. Save a two-slot summary, remove the text
      and ask a reader to write it back. Can it keep every word? Can it still tell who did what?</p>
      {summary}
      <p class="minor">The original eight IDs take 16 bytes. A slot holds either 256 numbers or a set of 12-bit choices. Byte counts exclude model weights.</p>
    </div></div>
    <nav class="frame" aria-label="Sections">{menu}</nav>"""


def token_row(label, answer, reference, role=''):
    ids = reference['ids']
    hits = sum(x == y for x,y in zip(answer['ids'], ids, strict=True))
    status = role or f'{hits} / {len(ids)}'
    return (f'<div class="line"><div class="line-label"><strong>{e(label)}</strong>'
            f'<span>{e(status)}</span></div><div class="textline"><span>{e(answer["text"])}</span></div></div>')


def examples(page):
    examples = page['examples']
    title = 'Read the same fragment through each model'
    if not examples:
        if not page['include_examples']:
            return section('read','01 · Story fragments',title,
                           '<p class="pending">This snapshot includes scores only. Rebuild without <code>--no-examples</code> to include text comparisons.</p>')
        return section('read', '01 · Story fragments', title,
                       '<p class="pending">The browser needs verified reconstruction archives and the F257 token table to display excerpts.</p>')
    base = next(iter(examples.values()))
    first = base[0]
    groups = list(dict.fromkeys(name.split()[0] for name in examples))
    controls = (chooser('row', [f'Row {r["i"]:,}' for r in base]) +
                select('condition', 'Reader input', LABELS) +
                select('display', 'Display', ['Text', 'Pieces', 'Token IDs']) +
                select('filter', 'Writers', ['All studies', *groups]))
    fallback = token_row('Source', first['source'], first['source'], '8 pieces')
    for name, rows in examples.items():
        fallback += token_row(name, rows[0]['answers'][0], first['source'])
    packets = ''
    if any('packet' in rows[0] for rows in examples.values()):
        packets = """<details class="live"><summary>What did the writer actually save?</summary>
        <p>These are the intact source slots for the selected row, before any replacement. A continuous
        slot shows the first three of 256 FP16 components, rounded for display. A discrete slot shows
        every 12-bit ID. Each pair of IDs occupies three bytes in the order shown in hexadecimal.
        ID numbers are addresses. Their numerical distance does not measure meaning.</p>
        <div class="tablewrap" role="region" aria-label="Saved slots" tabindex="0"><table>
        <caption id="packet-caption">Original messages</caption><thead><tr>
        <th scope="col">Writer</th><th scope="col">Slot 1</th><th scope="col">Slot 2</th>
        <th scope="col">Bytes</th></tr></thead><tbody id="packets"></tbody></table></div></details>"""
    return section('read','01 · Story fragments', title, f"""
      <p>The cut can land in the middle of a sentence. Each reader gets exactly two slots.
      Change the input to see what happens when a slot comes from a different fragment.</p>
      <div class="controls live">{controls}</div>
      <div id="story" class="sheet" aria-live="polite">{fallback}</div>
      <p id="story-note" class="note">Counts show exact token matches in the eight positions.</p>
      {packets}
      <details><summary>How the examples were picked</summary>
      <p>These are fixed zero-based rows from the same 16,384 open fragments. Row <em>i</em>
      starts at token 120 × <em>i</em>. The donor is 8,192 rows away, wrapping around.
      No example was selected for its score. All conditions compare with the original fragment.</p>
      <p>Text joins bytes before decoding. In piece view, · marks a space, ↵ marks a line break
      and hexadecimal labels preserve incomplete UTF-8 pieces. A word can occupy several pieces.
      Text may contain a replacement character at a broken byte boundary.</p></details>""")


def bar(x, kind):
    return (f'<div class="bar {kind}"><span>{metric(x)}</span>'
            f'<i aria-hidden="true"><b style="width:{100*x:.6f}%"></b></i></div>')


def overview(page):
    flat, studies = page['flat'], page['studies']
    parts = ['''<p>A correct token gets one vote. A correct span needs all eight tokens in the right places.
       Each row uses 16,384 fragments. Steps are training updates. The fixed-size input costs
       <strong>16 bytes</strong> as stored, or 14 bytes with tightly packed 14-bit IDs.</p>''']
    for n in ARMS:
        arms = [a for a in flat if a['id'] == n]
        if not arms:
            parts.append(pending(n, DESIGN[n]+' will appear after verification.'))
            continue
        rows = []
        for arm in arms:
            clean = arm['clean']
            rows.append([f'<strong>{arm["name"]}</strong><small>{arm["steps"]:,} steps</small>',
                         f'{arm["wire_bytes"]:,} B', bar(clean['acc'],'token'), bar(clean['exact'],'exact')])
        parts.append(f'<div class="section-title">{ref(n)}<h3>{DESIGN[n]}</h3></div>')
        parts.append(table(DESIGN[n], ['Writer', 'Payload', 'Tokens', 'All eight'], rows, 'chart'))
        if n == 259:
            parts.append('<p class="note">Mean and Vector each save two 256-wide FP16 vectors. Hard sends two 12-bit choices. The original study required Hard to carry useful information too.</p>')
        if n == 262:
            parts.append('<p class="note">All three send two 12-bit choices. Direct learns from the decoder, Spread also encourages varied choices and Bits combines twelve learned vectors.</p>')
        if n == 261:
            parts.append('<p class="note">The text network started from the F258 language model. The extra pretraining took additional compute. New requests and symbols kept their original initialization.</p>')
        if n == 264:
            winners = [a['name'] for a in arms if a['passes']]
            outcome = 'Lowest passing rate was '+winners[0]+'.' if winners else 'No rate met all five requirements.'
            parts.append('<p class="note"><strong>'+e(outcome)+'</strong> G1, G2 and G4 choose one, two or four symbols per slot. The number of parameters stays fixed. The grouping and schedule change, so the table cannot isolate the effect of adding bits.</p>')
            parts.append('<p class="note">The screen requires 90% tokens, 50% exact spans, a drop of ten percentage points with both slots replaced and two points with either slot replaced, and at most 5% using any one message.</p>')
    if flat:
        rows = [[tag(a), f'{a["pairs"]:,}', metric(a['top']), f'{a["entropy"]:.2f}',
                 metric(a['ceiling']), f'{a["clean"]["bits"]:.3f}'] for a in flat]
        parts.append('<details><summary>How many different messages survived?</summary>'
                     '<p>Largest is the share using the most common pair. Entropy describes pair frequencies on this panel. The collision ceiling is the best exact-span rate possible if a decoder could memorize the most common source for each pair. Loss measures surprise per token. Neither entropy nor loss is the stored message size.</p>' +
                     table('Distinct packets and collisions', ['Writer','Pairs','Largest','Entropy (bits)','Ceiling','Loss (bits)'], rows)+'</details>')
    if 259 in studies and 262 in studies:
        rows = []
        for a in flat:
            if (a['id']==259 and a['name']=='Hard') or a['id']==262:
                point = a['history']['5000']
                rows.append([tag(a),metric(point['acc']),metric(point['shuffle']),f'{point["pairs"]:,}',metric(point['top'])])
        parts.append('<details open><summary>Did the three-byte writer collapse?</summary>'
                     '<p>At 5,000 updates these four models had seen the same batches. A single message for every input leaves the reader guessing from common tokens. Compare intact and replaced accuracy at the same checkpoint.</p>' +
                     table('Matched validation check at 5,000 steps, 2,048 examples',
                           ['Writer','Intact','Replaced','Pairs','Largest'], rows)+'</details>')
    return section('sizes','02 · Reconstruction','How much fits in the message?', ''.join(parts))


def heat(x):
    # Nine lightness steps. Numbers preserve the exact meaning without color.
    color = round(x*8)
    return f'<span class="heat v{color}" title="{metric(x)}">{metric(x)}</span>'


def slots(page):
    flat = page['flat']
    title = 'Which positions use each slot?'
    if not flat:
        return section('slots','03 · Interventions', title, pending(259, 'No verified slot scores yet.'))
    el = ['<p>Each cell is the fraction of correct tokens at one position. Darker cells have higher accuracy. Replacing one slot shows which positions depend on it. Swapping keeps both slots and exchanges their order.</p>']
    start = next((i for i,a in enumerate(flat) if a['tag']=='F259 Vector'), 0)
    el.append('<div class="controls live">'+select('heat-model','Writer',[a['tag'] for a in flat],start)+'</div>')
    for a in flat:
        rows = [[label, *[heat(x) for x in a[key]['positions']], metric(a[key]['acc'])]
                for label,key in zip(LABELS,TESTS,strict=True)]
        el.append(f'<article class="heat-panel"><h3>{tag(a)}</h3><p class="note">{ARMTEXT[a["name"]]}</p>' +
                  table('Accuracy by source position', ['Slots',*range(1,9),'Overall'], rows, 'matrix'))
        info = []
        for i in range(2):
            info.append([f'Slot {i+1}', f'{a["slot_used"][i]:,}', metric(a['slot_top'][i]),
                         f'{a["slot_entropy"][i]:.2f}', f'{a["rank"][i]:.1f}'])
        el.append('<details><summary>Slot usage and training checkpoints</summary>' +
                  table('Complete slot values on report examples', ['Message','Distinct','Largest','Entropy (bits)','Rank'],info))
        el.append('<p class="note">Rank is the effective number of directions in the observed vectors, estimated by the participation ratio. Entropy is measured from complete slot values.</p>')
        if 'group_used' in a:
            info = [[f'Slot {i+1}, group {j+1}', f'{a["group_used"][i][j]:,}', metric(a['group_top'][i][j]),
                     f'{a["group_entropy"][i][j]:.2f}'] for i in range(2) for j in range(a['groups'])]
            el.append(table('Individual choices per group', ['Choice','Distinct','Largest','Entropy (bits)'], info))
        rows = [[f'{int(t):,}',metric(h['acc']),metric(h['shuffle']),f'{h["pairs"]:,}',metric(h['top'])]
                for t,h in sorted(a['history'].items(),key=lambda p:int(p[0]))]
        el.append(table('Validation on 2,048 fragments during training', ['Updates','Intact','Replaced','Pairs','Largest'],rows))
        el.append('</details></article>')
    if page['evidence'][259].get('sha') == PINS[259]:
        el.append('<p class="callout">Try F259 Vector and Mean. Replacing slot 1 disrupts the last four positions in Vector and the first four in Mean. Vector also reads the swapped pair almost as well as the original.</p>')
    return section('slots','03 · Interventions', title, ''.join(el))


def role_fallback(ex):
    blocks = []
    for i,(key,label) in enumerate((('query','Query'),('paraphrase','Same event'),('reversed','Reversed event'))):
        chosen = ex['chosen']==key
        sim = ex['similarity'][i-1] if i else None
        head = label+(' · closer' if chosen else '')+(' · '+f'{sim:.4f}' if sim is not None else '')
        blocks.append(f'<div><strong>{head}</strong><p>{e(ex[key]["input"])}</p><small>Decoded {e(ex[key]["decoded"])}</small></div>')
    return ''.join(blocks)


def roles(page):
    models = page['roles']
    title = 'Who gave the object to whom?'
    intro = '''<p>Compare a query to two sentences containing exactly the same candidate words.
       One describes the same transfer and one reverses it. A higher cosine means the stored
       messages are closer. Check the original sentences, then see what the reader wrote.</p>'''
    if not models:
        return section('roles','04 · Meaning',title,intro+pending(260,'Waiting for verified role comparisons.'))
    preferred = next((i for i,a in enumerate(models) if a['tag']=='F260 Vector'),0)
    examples = models[preferred]['examples']
    labels = [f'Group {x["group"]} · test {x["comparison"]}' for x in examples]
    controls = select('role-model','Writer',[a['tag'] for a in models],preferred)+select('role-row','Fixed example',labels,2)
    rows = []
    details = []
    for a in models:
        same, opposite = a['same'],a['opposite']
        rows.append([tag(a), metric(a['direct']),metric(same['half_credit']['estimate']),
                     metric(opposite['half_credit']['estimate']),metric(a['ties'])])
        for order,rec in [('Same',same),('Reversed',opposite)]:
            ci = rec['half_credit']['ci95']
            details.append([tag(a),order,metric(rec['joint']['estimate']),
                            change(rec['near_minus_far']['estimate']),f'{metric(ci[0])} – {metric(ci[1])}'])
    content = [intro, f'<div class="controls live">{controls}</div>',
               f'<div class="callout" id="role-example" aria-live="polite">{role_fallback(examples[2])}</div>',
               '<p class="note">Cosine uses the selected slot vectors after subtracting averages from unrelated validation data. A tie has no preferred candidate.</p>',
               '<h3>All 4,216 clauses</h3><p>Exact event checks the decoded giver, object and recipient. The two order columns measure which original candidate was closer. Each covers 4,216 comparisons. Ties receive half credit.</p>',
               table('Event recovery and choice by order of names',
                     ['Writer','Exact event','Same order','Reversed order','Ties'],rows)]
    if page['evidence'][260].get('sha') == PINS[260]:
        content.append('<p class="callout">A reader can reproduce both sentences perfectly and still pick the wrong one. F260 Vector and Mean favored the same sequence of names, just like matching tokens by position. A word bag alone always ties.</p>')
    content.append('<details><summary>Require both the right choice and the right decode</summary>'
                   '<p>Joint counts a strict win followed by a correct reconstruction of the transfer. '
                   'Near gain is the difference, in percentage points, between the nearer and farther decoded event match rates. '
                   'The 95% intervals on choice accuracy resample name pairs. These four sentence patterns test only one kind of meaning.</p>' +
                   table('Direction checks', ['Writer','Order','Joint','Near gain','Choice interval'],details)+'</details>')
    if 261 in page['studies']:
        d = page['studies'][261]
        rows = []
        for a in ARMS[261]:
            point = d['paired'][a]
            opp = point['opposite_order']
            rows.append([a,change(point['exact']),change(opp['estimate']),
                         ' to '.join(change(x) for x in opp['ci95'])])
        content.append(f'<h3>{ref(261)} Did prior language training help?</h3>'
                       '<p>Changes are in percentage points against the corresponding writer trained from scratch. '
                       'The second comparison reverses the order of names. Vector was the primary test.</p>' +
                       table('Change from the scratch model', ['Writer','Exact spans','Reversed choice','95% interval'],rows))
    else:
        content.append(pending(261,'A matched comparison with a pretrained language model is awaiting verification.'))
    return section('roles','04 · Meaning',title,''.join(content))


def tree(page):
    trees = page['trees']
    title = 'Pack a passage, then unfold it'
    diagram = []
    for d in (3,2,1,0):
        size = 8 << d
        nodes = ''.join(f'<i>{size}</i>' for _ in range(64//size))
        diagram.append(f'<div class="level depth{d}">{nodes}</div>')
    items = ['''<p>Start with eight adjacent leaves. A leaf covers eight tokens. Merge neighbors into one parent, then repeat until the root represents 64 tokens. At every level a node still holds two FP16 vectors.</p>''',
             '<figure class="tree"><figcaption>Tokens covered by each node</figcaption>'+''.join(diagram)+'</figure>',
             '<p class="note">One root always costs 1,024 bytes. Even 64 source IDs take only 128 bytes. Here the test is whether a fixed-size message can preserve detail over several levels.</p>']
    if not trees:
        return section('tree','05 · Recursion',title,''.join(items)+pending(263,'The design is shown above. Scores and examples need a verified run.'))
    items.append(f'<p>{ref(263)} Each arm begins with its F259 weights and continues training at every depth. '
                 'The reader receives the chosen starting messages alone. Every lower level is predicted.</p>')
    for arm in trees:
        rows = []
        for d, level in enumerate(arm['levels']):
            k = 8 << d
            a = level['clean']
            rows.append([f'{k} tokens', f'{2*k} B', bar(a['acc'],'token'),bar(a['exact'],'exact'),
                         metric(a['leaves']),metric(level['shuffle']['acc'])])
        items.append(f'<h3>{arm["name"]} · {arm["steps"]:,} further steps</h3>' +
                     table('Recovery by root size', ['Root','Input','Tokens','Entire root','8-token leaves','Replaced'],rows,'chart'))
    items.append('<p class="note">Entire root requires every token in one starting node to match. The leaf column scores eight-token pieces even inside a larger root. Replaced shows token accuracy after replacing both slots with those from a different example.</p>')
    items.append('<p class="note">The test requires 98%, 90%, 75% and 50% of tokens at 8, 16, 32 and 64 tokens respectively. Replacing the message must cost at least 30 percentage points at every depth.</p>')
    if page['blocks']:
        blocks = next(iter(page['blocks'].values()))
        controls = (chooser('block-row', [f'Block {x["i"]:,}' for x in blocks]) +
                    select('block-model','Writer',list(page['blocks'])) +
                    select('block-depth','One root covers',[f'{8 << i} tokens' for i in range(4)],3))
        first = blocks[0]
        items.append(f'<h3>Trace the same 64 tokens</h3><div class="controls live">{controls}</div>'
                     '<div id="block" class="sheet" aria-live="polite">' +
                     token_row('Source',first['source'],first['source'],'64 pieces')+
                     token_row('Decoded',first['answers'][3],first['source'])+'</div>'
                     '<p class="note">Each block begins at position 768 × the zero-based block number in a separate panel of 2,048 blocks. Changing the root size uses more or fewer independent messages for that same text.</p>')
    rows = []
    for a in trees:
        for key, point in sorted(a['descent'].items()):
            rows.append([a['name'], f'{8 << int(key[0])} → {8 << int(key[1])}',
                         f'{point["cosine"]:.4f}', f'{point["swapped"]:.4f}', metric(point['match'])])
    items.append('<details><summary>Did the children stay distinct?</summary>'
                 '<p>Each generated child competes against the true sibling pair. A match means the cosine is higher with its own target. Ties earn half. Compare direct expansion with descent from the 64-token root.</p>' +
                 table('Child and sibling cosine after expansion', ['Writer','From → to','Own child','Sibling','Match'],rows)+'</details>')
    return section('tree','05 · Recursion',title,''.join(items))


def method(page):
    studies = page['studies']
    notes = ['''<p>The tokenizer breaks text into pieces. One piece might be punctuation, a word with a leading space or part of a word. The language model learns to predict the next piece. The two-slot models instead get a complete fragment and try to recover it.</p>''']
    if 257 in studies:
        rows = []
        for split in ('train','validation','report'):
            s = studies[257]['splits'][split]
            rows.append([e(split.title()), f'{s["bytes"]:,}', f'{s["tokens"]:,}', f'{s["payload_bytes"]:,}',
                         f'{s["bytes_per_token"]:.3f}'])
        notes.append(f'<h3>{ref(257)} A reversible starting point</h3>'
                     '<p>Byte-level BPE uses 10,000 text IDs. The byte table restored the original streams exactly. Packed sizes count two bytes per stored ID and exclude the tokenizer and offsets.</p>' +
                     table('Open TinyStories streams', ['Split','Source bytes','IDs','Packed bytes','Source B / ID'],rows))
    else:
        notes.append(pending(257,'No verified corpus record here.'))
    if 258 in studies:
        dense = studies[258]
        t = dense['text']
        rows = []
        for key in ('medium','far','transfer'):
            p = dense['names'][key]
            rows.append([key.title(), f'{p["both"]}/{p["n"]}', f'{p["gap_median"]:g}', f'{p["median"]:.2f}'])
        notes.append(f'<h3>{ref(258)} A separate prediction task</h3>'
                     f'<p>The {dense["training"]["parameters"]:,}-parameter reader predicted {metric(t["accuracy"])} '
                     f'of next tokens. Its loss was {t["bits"]:.3f} bits per token, compared with {t["unigram"]:.3f} for token frequencies alone. These scores answer a different question from copying a supplied fragment.</p>' +
                     table('Changing an earlier name', ['Panel','Both right','Median gap (IDs)','Median effect (bits)'],rows) +
                     '<p class="note">Both right requires the model to prefer the matching continuation after each of two alternative names. All names fit one token. Only the verified rerun enters this guide.</p>')
    else:
        notes.append(pending(258,'No verified next-token run here.'))
    return section('method','06 · Setup','How were the pieces made?', ''.join(notes))


def relative(path, base):
    return quote(os.path.relpath(path.absolute(), start=base.absolute()), safe='/')


def evidence(page, base, targets=None):
    records = []
    for n, meta in page['evidence'].items():
        title = e(meta['title'])
        anchor = (targets or {}).get(n)
        if n in SECTIONS and n in page['studies']:
            anchor = f'study-{n}'
        if anchor is not None and 'pending' not in meta:
            title = f'<a href="#{e(anchor)}">{title}</a>'
        if 'pending' in meta:
            detail = f'<span class="muted">{e(meta["pending"])}</span>'
        else:
            sha = meta['sha']
            result = relative(meta['path']/'verified.json', base)
            setup = relative(meta['path']/'setup.json', base)
            status = {'success':'Passed', 'negative':'Negative', 'blocked':'Blocked',
                      'stopped':'Stopped', 'inconclusive':'Inconclusive', 'verified':'Verified'
                      }.get(meta['decision'], str(meta['decision']))
            trust = 'Pinned' if meta['pinned'] else 'Local'
            detail = (f'<a href="{result}" aria-label="F{n} verified result">{e(status)} ↗</a>'
                      f'<a href="{setup}" aria-label="F{n} setup">Setup ↗</a>'
                      f'<code title="SHA-256 {sha}">{trust} {sha[:12]}</code>')
        records.append(f'<li id="f{n}"><strong>F{n}</strong><span>{title}</span><div>{detail}</div></li>')
    notices = ''.join(f'<p class="note">{e(t)}</p>' for t in page['notices'])
    return section('evidence','07 · Evidence','Open the saved results',
                   '<p>Each verdict applies to that study’s own test. All results are from open development data. The closed exam is separate. Partial runs stay out of the charts until verification.</p>'
                   f'<ul class="records">{"".join(records)}</ul>{notices}'
                   '<p class="note">Linked titles jump to the corresponding section. Arrows open local JSON files. This page remains usable on its own. '
                   'The short identifier starts the SHA-256 of each verified result. The builder checks the recorded setup, scores, shared dependencies and sample archives used here. Pinned rows also match a specified result digest. Local rows have no independent pin.</p>')


def additions(page):
    result = []
    for n, d in sorted(page['studies'].items()):
        if n not in SECTIONS:
            continue
        heading, text, headers, rows = SECTIONS[n](d)
        body = f'<p>{ref(n)} {e(text)}</p>' + table(heading, headers, [[e(x) for x in r] for r in rows])
        result.append(section(f'study-{n}', f'Follow-up · F{n}', heading, body))
    return ''.join(result)


STYLE = r"""
:root{
  color-scheme:light;
  --ink:#17293c;--deep:#142940;--sub:#465e70;--page:#f8f8f3;--paper:#fffefa;
  --line:#cdd8db;--sea:#00675e;--mist:#dff3eb;--blue:#365698;--rust:#9c371f;
  --sky:#e2ebfe;--sand:#f9e8dc;--lemon:#f8e77d;
  --sans: "Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
  --serif: Charter,"Bitstream Charter",Georgia,serif;
  --mono: "SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box}
html{scroll-padding-top:1.5rem}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.57 var(--sans);font-variant-numeric:tabular-nums}
.frame{width:min(100% - clamp(2rem,8vw,7rem),66rem);margin-inline:auto}
a{color:var(--sea);text-underline-offset:.23em;text-decoration-thickness:1px}
a:hover{color:var(--rust)}
a:focus-visible,button:focus-visible,select:focus-visible,summary:focus-visible,.tablewrap:focus-visible{
  outline:3px solid #4876cf;outline-offset:3px;border-radius:.15rem}
.skip{position:absolute;left:-1000px;top:.5em;background:white;padding:.7em;z-index:1}
.skip:focus{left:1em}
header,.hero{background:var(--deep);color:#fbfcfa}
.topbar,.brand,nav,.section-title,.line-label,.records li div,.controls,.rowselect{display:flex;align-items:center}
.topbar{justify-content:space-between;gap:1rem;padding:1.4rem 0;border-bottom:1px solid #405366}
.brand{gap:.7rem;font-size:1.06rem;letter-spacing:.01em;font-weight:750}
.seal{display:inline-flex;gap:4px;transform:skewX(-12deg)}
.seal i{width:10px;height:22px;border-radius:2px;background:#93e5c7}
.seal i+i{background:var(--lemon)}
.edition{color:#cfdeec;font-size:.85rem;text-align:right}
.hero{padding:clamp(2.3rem,5vw,4.2rem) 0 clamp(2rem,4vw,3.3rem)}
.kicker{font-size:.77rem;color:var(--sea);font-weight:770;letter-spacing:.105em;text-transform:uppercase}
.hero .kicker{color:#94e5c7}
h1,h2{font-family:var(--serif);font-weight:500;line-height:1.045;letter-spacing:-.033em}
h1{margin:.7rem 0 1rem;font-size:clamp(2.4rem,7vw,5.1rem)}
h2{font-size:clamp(2.1rem,4.7vw,3.3rem);margin:.65rem 0 1rem}
h3{line-height:1.28;margin:1.9rem 0 .45rem;font-weight:690;font-size:1.18rem}
p{max-width:74ch;margin:.65rem 0 1.2rem}
.hero p{max-width:60ch;font-size:clamp(1.05rem,2vw,1.24rem);color:#dce9f1;margin:.9rem 0}
.hero p.minor{margin:1.25rem 0 0;max-width:78ch;font-size:.87rem;color:#ccddea}
.hero-numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(12rem,100%),1fr));
  margin:1.8rem 0 0;border-top:1px solid #465a6b;padding-top:1.4rem;gap:1rem}
.hero-numbers div{border-left:3px solid #90dcc0;padding-left:.85rem}
.hero-numbers div:nth-child(even){border-color:var(--lemon)}
.hero-numbers strong,.hero-numbers small{display:block}
.hero-numbers strong{font:2.35rem/1.25 var(--serif)}
.hero-numbers span{font-size:.83rem;font-weight:650}
.hero-numbers small{color:#ccddea;font-size:.83rem}
nav{flex-wrap:wrap;gap:.35rem 1.3rem;padding:1.15rem 0;border-bottom:1px solid var(--line)}
nav a{font-weight:680;font-size:.91rem;text-decoration:none;padding:.35em 0}
nav a:hover{text-decoration:underline}
section{padding:clamp(2.5rem,5.5vw,4.4rem) 0;border-bottom:1px solid var(--line)}
.ref{display:inline-block;text-decoration:none;font:600 .82rem var(--mono);padding:.15rem .1rem;
      color:var(--sea);border-bottom:1px solid currentColor}
.section-title{gap:.65rem;margin:2rem 0 .65rem}
.section-title h3{margin:0}
.note,.muted,.pending{font-size:.9rem;color:var(--sub)}
.note{max-width:84ch}
.pending{border-left:3px solid var(--line);padding-left:.9rem;margin-top:1rem}
.callout{border-left:4px solid var(--sea);background:#eaf3ef;color:#1c403b;margin:1.25rem 0;
         padding:1rem 1.25rem;max-width:none}
summary{font-weight:670;cursor:pointer;padding:.3em 0;color:var(--sea)}
details{padding:.65rem .1rem;border-top:1px solid var(--line);margin-top:.7rem}
details[open] summary{margin-bottom:.6rem}
.controls{flex-wrap:wrap;align-items:end;gap:.8rem 1.15rem;margin:1.4rem 0 1.1rem}
.rowselect{gap:.45rem;align-items:end;max-width:100%}
.controls label{font-size:.82rem;font-weight:670;color:var(--sub);display:grid;gap:.32rem;max-width:100%}
select,button{background:var(--paper);color:var(--ink);border:1px solid #92a6ac;border-radius:.5rem;
              font:600 .97rem/1.35 var(--sans);height:2.8rem;margin:0;cursor:pointer}
select{padding:.4rem .45rem;min-width:0;max-width:100%}
button{width:2.8rem;font-size:1.25rem}
select:hover,button:hover{background:var(--mist);border-color:var(--sea)}
.sheet{border:1px solid var(--line);border-radius:.75rem;background:var(--paper);overflow:hidden}
.line{display:grid;grid-template-columns:10rem minmax(0,1fr);padding:1rem 1.15rem;align-items:center;
      gap:1rem;border-bottom:1px solid #d7dfe3}
.line:first-child{background:var(--mist)}
.line:last-child{border-bottom:0}
.line.donor{background:#edf1fa}
.line-label{font-size:.87rem;gap:.15rem;align-items:start;flex-direction:column}
.line-label span{color:var(--sub);font:500 .8rem/1.5 var(--mono)}
.textline,.token-grid{min-width:0;font:1.04rem/1.7 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.textline .bad{text-decoration:underline .1em;text-underline-offset:.18em;color:var(--rust);background:#fae9df}
.token-grid{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:.25rem;text-align:center;font-size:.91rem}
.token-grid span{border-radius:.25rem;padding:.3rem .08rem;background:#edf2f0;border-bottom:2px solid var(--sea)}
.token-grid .bad{color:var(--rust);background:#fae9df;border-bottom:2px dashed var(--rust)}
.donor .token-grid span{border-color:#819aca}
.root-ends{padding:1rem;display:grid;gap:.8rem}
.root-ends h4{margin:0;font-size:.88rem}
.root{border-left:3px solid var(--blue);padding:.5rem .8rem;background:#f3f6fb;overflow-wrap:anywhere}
.root div{font:1rem/1.65 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.tablewrap{margin:.8rem 0 1.1rem;overflow:auto;max-width:100%;border:1px solid var(--line);
           border-radius:.6rem;background:var(--paper);overscroll-behavior-inline:contain}
table{border-collapse:collapse;width:100%;text-align:right;font-size:.93rem;white-space:nowrap}
caption{text-align:left;font-size:.88rem;white-space:normal;font-weight:700;padding:.85rem .9rem .35rem}
td,th{padding:.75rem .95rem;border-bottom:1px solid #dfe5e4}
th[scope=row]{text-align:left;font-weight:600}
thead th{font-size:.8rem;color:var(--sub);font-weight:600}
th:first-child{text-align:left}
tbody tr:last-child>*{border-bottom:0}
tbody tr:hover{background:#f0f5f3}
.chart td,.chart th{padding:.6rem .95rem}
.chart caption,.matrix caption{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
.chart small{font-size:.8rem;color:var(--sub);display:block;font-weight:500}
#packets td{font: .87rem/1.5 var(--mono);white-space:normal;min-width:9rem}
.chart td:nth-child(3),.chart td:nth-child(4){width:35%}
.chart thead{background:#f3f5f4}
.bar{display:grid;grid-template-columns:4.9rem minmax(3.2rem,1fr);gap:.8rem;align-items:center}
.bar i{display:block;border-radius:.2rem;height:.65rem;background:#e3e8ea;overflow:hidden}
.bar b{display:block;height:100%;background:var(--blue)}
.bar.exact b{background:var(--sea)}
.heat-panel{padding-top:.1em}
.matrix td{padding:.45rem .28rem}
.matrix th{padding:.55rem .7rem}
.matrix td,.matrix thead th:not(:first-child){text-align:center}
.heat{display:block;padding:.35rem .45rem;border-radius:.2rem;font-size:.83rem}
.v0{background:#edf2f0}.v1{background:#dcebe5}.v2{background:#c2e4d8}
.v3{background:#a3dac8}.v4{background:#79c8b7}.v5{background:#4db09f}
.v6{background:#157c6d;color:white}.v7{background:#09665f;color:white}.v8{background:#004d49;color:white}
#role-example{display:grid;gap:.75rem;grid-template-columns:repeat(3,minmax(0,1fr));padding:.9rem}
#role-example>div{padding:.9rem;border:1px solid #bfd5ce;border-radius:.5rem;background:var(--paper);overflow-wrap:anywhere}
#role-example>div.selected{border:2px solid var(--sea);background:#d8f3e5}
#role-example>div.wrong{border:2px solid var(--rust);background:var(--sand)}
#role-example strong{font-size:.85rem}
#role-example p{font:1.35rem/1.3 var(--serif);margin:.65rem 0}
#role-example small{font-size:.88rem;color:#314750}
#role-example .verdict{grid-column:1/-1;margin:0;padding:.3rem}
figure.tree{max-width:44rem;margin:1.6rem auto;text-align:center}
.tree figcaption{font-size:.85rem;color:var(--sub);margin-bottom:.8rem}
.level{display:flex;gap:.4rem;margin-bottom:.45rem}
.level i{display:block;flex:1;font:600 1rem/2.25rem var(--mono);background:#e2edea;border-radius:.32rem}
.depth1 i{background:#a2d6ca}.depth2 i{background:#24796b;color:white}.depth3 i{background:var(--deep);color:white}
.records{list-style:none;padding:0}
.records li{display:grid;grid-template-columns:4rem minmax(0,1fr) auto;gap:.8rem;align-items:center;
            padding:.9rem .65rem;border-bottom:1px solid var(--line)}
.records li:target{background:#fcf2c5;outline:2px solid #b89d4b}
.records li div{flex-wrap:wrap;gap:1rem;font-size:.88rem}
code{font:.82rem var(--mono);color:var(--sub)}
footer{font-size:.9rem;padding:1.3rem 0 2.6rem}
[hidden]{display:none!important}
@media(max-width:820px){
 .records li{grid-template-columns:3.3rem minmax(0,1fr)}
 .records li div{grid-column:2}
 .line{grid-template-columns:8rem minmax(0,1fr);padding:.8rem;gap:.65rem}
 .hero-numbers{grid-template-columns:repeat(2,minmax(0,1fr))}
 #role-example{grid-template-columns:1fr}
 #role-example .verdict{grid-column:1}
 .tablewrap tbody th,.tablewrap thead th:first-child{position:sticky;left:0;background:var(--paper)}
 .tablewrap th,.tablewrap td{padding:.65rem}
 .matrix td{padding:.35rem .2rem}
 .matrix table,.matrix tbody{display:block}
 .matrix thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 .matrix tr{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:.25rem;
     padding:.65rem;border-bottom:1px solid var(--line);position:relative}
 .matrix tr:last-child{border-bottom:none}
 .matrix tbody tr th:first-child{grid-column:1/-1;position:static;max-width:none;padding:.1rem 0}
 .matrix tbody td,.matrix tbody th{border:none;padding:0}
 .matrix tbody td:not(:last-child){counter-increment:position}
 .matrix tbody tr{counter-reset:position}
 .matrix tbody td:not(:last-child)::before{content:counter(position);font-size:.75rem;color:var(--sub)}
 .matrix td:last-child{position:absolute;top:.7rem;right:.7rem;font-weight:600;font-size:.82rem}
 .matrix td:last-child::before{content:"Overall  ";color:var(--sub);font-weight:500}
 .matrix .heat{padding:.4rem .1rem;font-size:.8rem}
 .token-grid{grid-template-columns:repeat(4,minmax(0,1fr))}
 .bar{grid-template-columns:minmax(3.5rem,1fr);gap:.2rem}
}
@media(max-width:580px){
 .frame{width:calc(100% - 1.8rem)}
 .topbar{padding:.95rem 0}
 .edition{font-size:.78rem;max-width:45%}
 nav{gap:.05rem 1.1rem}
 nav a{font-size:.86rem}
 .hero-numbers div{padding-left:.55rem}
 .hero-numbers strong{font-size:1.85rem}
 .hero-numbers span{font-size:.77rem}
 .hero-numbers small{font-size:.76rem}
 .controls,.rowselect{gap:.45rem}
 select{font-size:1rem}
 .line{display:block}
 .line-label{flex-direction:row;justify-content:space-between;margin-bottom:.35rem}
 .textline{font-size:.94rem;line-height:1.6}
 .chart table{font-size:.82rem}
 .chart td,.chart th{padding:.5rem .27rem}
 .chart thead th{font-size:.75rem}
 .chart small{font-size:.71rem}
 .matrix tbody tr{grid-template-columns:repeat(4,minmax(0,1fr))}
 .tablewrap th:first-child{max-width:8rem;white-space:normal}
 .sheet{border-radius:.45rem}
 .records li{padding:.8rem 0;gap:.45rem .2rem}
 .records li div{gap:.35rem .7rem}
 .records li span{overflow-wrap:anywhere}
 .callout{padding:.8rem}
 .level{gap:.22rem}
 button{width:2.45rem;font-size:1.1rem}
 .rowselect{min-width:0}
 .rowselect label{min-width:0}
 .rowselect button{flex-shrink:0}
 .records li div{min-width:0}
}
@media(max-width:350px){
 .matrix td:last-child::before{content:""}
 .hero-numbers{gap:.8rem .45rem}
 .hero-numbers span,.hero-numbers small{font-size:.72rem}
 .bar{grid-template-columns:minmax(3rem,1fr)}
}
@media print{
 body{font-size:10pt;background:white}
 .frame{width:100%}
 header,.hero{background:white;color:var(--ink)}
 .hero p,.hero p.minor,.hero .kicker,.edition,.hero-numbers small{color:var(--sub)}
 .live,nav,.skip,footer{display:none}
 .hero{padding:1rem 0}
 .hero-numbers{margin:1rem 0}
 section{padding:1rem 0}
 .tablewrap{overflow:visible;break-inside:avoid}
 .tablewrap table,.heat{font-size:8pt}
 .tablewrap td,.tablewrap th{padding:.25rem}
 h2,h3{break-after:avoid}
}
"""


SCRIPT = r"""
'use strict';
(() => {
 const $ = id => document.getElementById(id);
 const data = JSON.parse($('payload').textContent);
 const active = id => Number($(id).value || 0);
 function el(tag, text, cls) {
   const n = document.createElement(tag);
   if (text !== undefined) n.textContent = text;
   if (cls) n.className = cls;
   return n;
 }
 const labelPiece = s => s.replace(/ /g,'·').replace(/\r/g,'␍').replace(/\n/g,'↵').replace(/\t/g,'⇥');
 const matched = (v,src) => v.ids.reduce((sum,x,i)=>sum+Number(x===src.ids[i]),0);
 function pieces(x, src, mode) {
   const line = el('div',undefined,mode ? 'token-grid':'textline');
   if (!mode && x.pieces.join('') !== x.text) {
     line.textContent=x.text;
     line.title='This example crosses UTF-8 piece boundaries. See Pieces or Token IDs to locate substitutions.';
     return line;
   }
   x.ids.forEach((id,i) => {
     const bad=src && id!==src.ids[i];
     const display=mode===2 ? String(id) : mode===1 ? labelPiece(x.pieces[i]) : x.pieces[i];
     const node=el('span',display,bad?'bad':'');
     node.title='Position '+(i+1)+' · ID '+id+(bad?' · expected '+src.ids[i]:'');
     line.append(node);
   });
   return line;
 }
 function line(label, x, src, mode, role) {
   const row=el('div',undefined,'line'+(role==='Donor'?' donor':''));
   const left=el('div',undefined,'line-label');
   left.append(el('strong',label),el('span',role || matched(x,src)+' / '+src.ids.length));
   row.append(left,pieces(x,src,mode));
   return row;
 }
 function story() {
   const i=active('row'), cond=active('condition'), view=active('display');
   const study=active('filter'), prefix=$('filter').options[study].textContent+' ';
   const models=Object.entries(data.examples).filter(([name])=>!study||name.startsWith(prefix));
   const first=models[0][1][i], source=first.source;
   const holder=$('story');
   holder.replaceChildren(line('Source',source,null,view,'8 pieces'));
   if(cond>=1 && cond<=3) holder.append(line('Row '+first.donor_i,first.donor,null,view,'Donor'));
   for(const [name, rows] of models) holder.append(line(name,rows[i].answers[cond],source,view));
   if ($('packets')) {
     $('packet-caption').textContent='Original messages · row '+first.i;
     $('packets').replaceChildren();
     for(const [name,rows] of models) {
       const p=rows[i].packet;
       if(!p) continue;
       const tr=el('tr'), th=el('th',name);
       th.setAttribute('scope','row');
       tr.append(th,el('td',p.left),el('td',p.right),el('td',p.wire||'1,024 bytes'));
       tr.querySelectorAll('td').forEach((cell,i)=>cell.dataset.column=['Slot 1','Slot 2','Bytes'][i]);
       $('packets').append(tr);
     }
   }
   const help=[
    'Both messages come from the original fragment.',
    'Both slots now come from the donor row.',
    'Only the first slot comes from the donor row.',
    'Only the second slot comes from the donor row.',
    'The two original slots exchange places. No text is added.'
   ];
   $('story-note').textContent=help[cond]+' The count shows exact token matches. '+(view?
      'A dashed underline marks a different token.':'Underlined pieces differ from the source. Fragments split inside a UTF-8 character show the joined text without underlines.');
 }
 function heat() {
   document.querySelectorAll('.heat-panel').forEach((node,i)=>{node.hidden=i!==active('heat-model')});
 }
 function role() {
   const row=data.roles[active('role-model')][active('role-row')];
   const holder=$('role-example');
   holder.replaceChildren();
   const names=['Query','Same event','Reversed event'];
   ['query','paraphrase','reversed'].forEach((key,i)=>{
     const chosen=row.chosen===key;
     const score=row.similarity[i-1];
     const box=el('div',undefined,chosen?(i===1?'selected':'wrong'):'');
     const head=names[i]+(chosen?' · closer':'')+(i?' · '+(score===null?'zero norm':score.toFixed(4)):'');
     box.append(el('strong',head),el('p',row[key].input),el('small','Decoded as “'+row[key].decoded+'”'));
     holder.append(box);
   });
   const result={tie:'Tie. This comparison earns half credit for choosing the source.',
      paraphrase:'The closer message describes the same transfer.',
      reversed:'The closer message swaps giver and recipient.'};
   holder.append(el('p',result[row.chosen]+' The decoded text is checked separately.','verdict'));
 }
 function part(x, offset, width) {
   const sl=y=>y.slice(offset,offset+width);
   const frag=sl(x.pieces);
   return {pieces:frag,ids:sl(x.ids),text:x.roots ? x.roots[offset/width] : frag.join('')};
 }
 function block() {
   const idx=active('block-row'), depth=active('block-depth');
   const example=Object.values(data.blocks)[active('block-model')][idx];
   const source=example.source, decoded=example.answers[depth], width=8<<depth, count=64/width;
   const target=$('block');
   target.replaceChildren(line('Source',source,null,0,'64 pieces'));
   const inside=el('div',undefined,'root-ends');
   inside.append(el('h4',count+' independent '+(count===1?'root':'roots')+' · '+width+
     ' tokens each · '+matched(decoded,source)+' / 64 correct'));
   for(let i=0;i<64;i+=width) {
     const base=part(source,i,width), pred=part(decoded,i,width);
     const root=el('div',undefined,'root');
     root.append(el('small','Positions '+(i+1)+'–'+(i+width)+' · '+matched(pred,base)+' / '+width+' correct'),
       pieces(pred,base,0));
     inside.append(root);
   }
   target.append(inside);
 }
 function listen(keys, fn) {
   if (!$(keys[0])) return;
   keys.forEach(name=>$(name).addEventListener('change',fn));
   fn();
 }
 document.querySelectorAll('button[data-for]').forEach(button=>{
   button.addEventListener('click',()=>{
     const choice=$(button.dataset.for), count=choice.options.length;
     const next=(active(choice.id)+Number(button.dataset.step)+count)%count;
     choice.options[next].selected=true;
     choice.dispatchEvent(new Event('change'));
   });
 });
 listen(['row','display','condition','filter'],story);
 listen(['heat-model'],heat);
 listen(['role-model','role-row'],role);
 listen(['block-row','block-depth','block-model'],block);
 /* Follow-up widgets */
})();
"""


def html(page, base):
    """Produce one page with no external script, image, stylesheet or model dependencies."""
    payload = dict(examples=page['examples'], blocks=page['blocks'],
                   roles=[row['examples'] for row in page['roles']])
    style, script, navigation = STYLE, SCRIPT, None
    if 'followups' in page:
        import subword_followups as follow
        payload['more'] = page['followups']
        navigation, main = follow.chapters(page,base)
        style += follow.STYLE
        script = script.replace('/* Follow-up widgets */', follow.SCRIPT)
    else:
        main = ''.join(render(page) for render in (examples, overview, slots, roles, tree, method, additions))
        main += evidence(page,base)
    encoded = json.dumps(payload, allow_nan=False, separators=(',', ':')).replace('<',r'\u003c')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · What survives in two slots?</title>
<style>{style}</style><noscript><style>.live{{display:none}}</style></noscript></head>
<body><a class="skip" href="#main">Skip to results</a>
{hero(page,navigation)}
<main class="frame" id="main">
<noscript>Interactive controls need JavaScript. Static scores and the first example are shown below.</noscript>
{main}
</main><footer class="frame"><a href="#top">Back to the start ↑</a></footer>
<script id="payload" type="application/json">{encoded}</script><script>{script}</script>
</body></html>
"""


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--data', type=Path, default=DATA, help='Published data root or llm-fundamentals folder')
    source.add_argument('--batch', type=Path, help='Use only staged NUMBER/001_* folders')
    parser.add_argument('--run', action='append', default=[], metavar='N=PATH', help='Override an input folder')
    parser.add_argument('--extra', '--title', action='append', default=[], metavar='N=TITLE', help='Include a later study in evidence')
    parser.add_argument('--pin', action='append', default=[], metavar='N=SHA256', help='Set a trusted result digest')
    parser.add_argument('--require', action='append', default=[], type=positive_id, metavar='N',
                        help='Fail if this study is incomplete')
    parser.add_argument('--no-examples', action='store_true', help='Skip reading NPZ and piece tables')
    parser.add_argument('--followups', action='store_true', help='Include the optional later studies and interactive chapters')
    parser.add_argument('--through', metavar='N', help='Enable --followups and include the evidence list through N, e.g. 280')
    parser.add_argument('-o', '--out', type=Path, help='Output HTML path, default stdout')
    args = parser.parse_args(argv)
    out = args.out.expanduser() if args.out else None
    try:
        pins = assignments(args.pin)
        for n, value in pins.items():
            require(re.fullmatch(r'[0-9a-f]{64}', value), f'Invalid digest for F{n}')
        page = collect(args.data, args.batch, assignments(args.run), pins, assignments(args.extra),
                       args.require, not args.no_examples, args.followups, args.through)
        text = html(page, out.parent if out else Path.cwd())
        if out:
            require(out.suffix.lower() in ('.html', '.htm'), 'Use an HTML output path')
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding='utf-8')
        else:
            sys.stdout.write(text)
    except (OSError, KeyError, ValueError) as problem:
        parser.error(str(problem))


if __name__ == '__main__':
    main()
