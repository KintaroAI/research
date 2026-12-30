"""Build the offline clean-copy and old-message comparison from open results.

python -B subword_copy_guide.py --data DATA --pin F314_SHA [--dual-pin F320_SHA] -o copy.html

For locally staged runs use --batch DIR instead of --data. Place the page beside
index.html and reports.html. Requires NumPy. No model loading or network access.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

FOLDERS = {257:'corpus', 263:'recursive', 292:'integrity', 296:'prevention', 314:'dose', 320:'tworeaders'}
PINS = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    259:'8ce558de50a0f46385a43b8570c4c4245c1efe4c14cb993088cdc9622ad7397b',
    263:'f1ca4a361f5b85e141e7624dada4a8668d67b93a3cfbdc4b2598c742bad6498b',
    292:'5d0835ee15a70d61fa316abcf4443879f25f0afbbcb31489febcb14fec8d1752',
    296:'0dc215651f1faec05756989ff99b19565e41ce002928cba42cfc9640dd3fcb5e',
}
RUNS = {'Mean':(263,0), 'Uniform':(296,1), 'Four':(314,4), 'Eight':(314,8), 'Dual':(320,8)}
VOCAB, ROWS, WIDTH, SEEN, PRIMARY = 10000, 2048, 64, 7808, 5239
LIMIT = 2_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, pin):
    require(isinstance(pin,str) and re.fullmatch('[0-9a-fA-F]{64}',pin), 'Expected a SHA-256 for '+path.name)
    h = sha256()
    with path.open('rb') as fp:
        for part in iter(lambda:fp.read(1<<20),b''):
            h.update(part)
    require(h.hexdigest()==pin.lower(), 'Digest mismatch for '+str(path))
    return path


def folder(root, batch, n):
    if batch is not None:
        parent = Path(batch).expanduser()/str(n)
    else:
        base = Path(root).expanduser()
        if base.name!='llm-fundamentals' and not (base/'exp_00257').is_dir():
            base /= 'llm-fundamentals'
        parent = base/f'exp_{n:05}'
    return parent/('001_'+FOLDERS[n])


def study(path, pin):
    report = checked(path/'verified.json',pin).read_bytes()
    require(report==(path/'scores.json').read_bytes(), 'Scores differ from verified result in '+str(path))
    data = json.loads(report)
    return data, json.loads(checked(path/'setup.json',data['setup']).read_bytes())


def check_inputs(settings, pins, reports):
    for n,deps in {263:[257,259],292:[257,259,263],296:[257,259,263,292],
                   314:[257,259,263,292,296],320:[257,259,263,292,296,314]}.items():
        if n==320 and n not in pins:
            continue
        for dep in deps:
            require(settings[n]['f'+str(dep)]==pins[dep], f'F{n} input differs at F{dep}')
    old = settings[296]
    require(settings[263]['starts']==old['starts'] and reports[296]['streams']['F259']['natural'][0]
            ==old['legacy'], 'Inconsistent opening schedule or old packets')
    require(reports[263]['arms']['Mean']==reports[296]['arms']['Reference']['report'],
            'The F263 and F296 reference scores differ')
    for n in (314,320):
        if n not in pins:
            continue
        for key in ['device','draws','legacy','rates','starts']:
            require(settings[n][key]==old[key], f'F{n} differs at {key}')
        for key in (('Four','Eight') if n==314 else ('Dual',)):
            require(settings[n]['updates'][key]['initial']==old['updates']['Uniform']['initial'],
                    'Unmatched starting weights for '+key)
    if 320 in pins:
        for key in ('positions','values'):
            require(settings[320][key]==settings[314][key], 'Dual changed '+key)
        require(settings[320]['prepared']['Dual']==settings[314]['prepared']['Eight'], 'Dual training rows differ')
        require(settings[320]['updates']['Dual']['ordinary']==settings[314]['updates']['Eight']['loss'],
                'Changed ordinary objective at start')


def ids(a, shape, desc):
    require(a.shape==shape and a.dtype.kind in 'iu' and a.min()>=0 and a.max()<VOCAB, 'Invalid IDs for '+desc)
    return a


def pack(a, fmt='<u2'):
    return b64encode(np.ascontiguousarray(a,dtype=fmt).tobytes()).decode('ascii')


def edits(truth, pred):
    """Store just the positions where the reader differs from the original."""
    require(truth.shape==pred.shape,'Unaligned readings')
    where = np.flatnonzero(pred!=truth)
    return [pack(where,'<u4'),pack(pred.ravel()[where])]


def panel(paths, reports, settings):
    vocab = json.loads(checked(paths[257]/'pieces.json',settings[257]['artifacts']['pieces.json']).read_bytes())
    pieces = [bytes.fromhex(x) for x in vocab]
    require(len(set(pieces))==len(pieces)==VOCAB and all(pieces) and pieces[8281]==b' Kate'
            and pieces[9451]==b'Kate', 'Wrong vocabulary')
    stream = np.fromfile(checked(paths[257]/'report.bin',reports[257]['splits']['report']['sha']),dtype='<u2')
    ids(stream,(2029270,),'F257 report')
    truth = stream[768*np.arange(ROWS)[:,None]+np.arange(WIDTH)]
    # The F292 probe uses complete groups of 256, then appends 22 extra Kate checks.
    short = stream[:len(stream)//256*256]
    seen, first = np.unique(short,return_index=True)
    kate = np.flatnonzero((short==8281)|(short==9451))
    require(len(seen)==SEEN and len(kate)==22,'Unexpected first occurrences')
    with np.load(checked(paths[292]/'panel.npz',reports[292]['raw']['panel']),allow_pickle=False) as p:
        require(np.array_equal(p['requests'],np.r_[first,kate]),'Unaligned F292 marker order')
        freq = p['freq']
        actors = ids(p['actors'],(16,),'actors')
        require(freq.shape==(VOCAB,) and freq.min()>=0 and freq.sum()==396669301,'Wrong training counts')
        require(np.array_equal(freq,reports[257]['splits']['train']['frequencies']),
                'F292 training frequencies differ from F257')
        eligible = np.setdiff1d(np.flatnonzero(freq>=1000),actors)
    primary = np.isin(seen,eligible)
    require(len(eligible)==5281 and primary.sum()==PRIMARY,'Unexpected primary panel')
    source = short[(first//8*8)[:,None]+np.arange(8)]
    markers = dict(leaves=pack(source),first=pack(first,'<u4'),primary=pack(primary,'u1'),
                   frequency=pack(freq[seen],'<u4'))
    return vocab,truth,seen,eligible,primary,markers,first,freq[seen]


def check_overlap(first,passages,natural):
    # The first-occurrence sample and the passage sample can contain the same read.
    rows,positions = divmod(first,768)
    overlap = (rows<ROWS)&(positions<WIDTH)
    require(overlap.sum()==588,'Wrong number of shared passage and marker positions')
    require(np.array_equal(passages[:,rows[overlap],positions[overlap]],natural[:,overlap]),
            'Overlapping passage and marker reads disagree')


def marker_bank(path, name, report, seen, primary, eligible):
    with np.load(checked(path/(name+'-markers.npz'),report['markers'][name]),allow_pickle=False) as z:
        real = ids(z['natural'],(1 if name=='F259' else 4,SEEN+22),'natural '+name)[:,:SEEN]
        legacy = ids(z['legacy'],(SEEN+22,), 'legacy '+name)[:SEEN]
        trials = ids(z['pred'],(VOCAB,4,8),'insertions '+name)
    hits = (trials.reshape(VOCAB,32)==np.arange(VOCAB)[:,None]).sum(1)
    if name=='F259':
        require(np.array_equal(real[0],legacy), 'Wrong F259 leaf reference')
    data = report['arms'][name]
    for group,mask,rows in [('all',np.ones(SEEN,bool),np.arange(VOCAB)),('primary',primary,eligible)]:
        facts = data['markers'][group]
        require(facts['observed']==mask.sum() and facts['ids']==len(rows) and
                facts['histogram']==np.bincount(hits[rows],minlength=33).tolist(), name+' insertion counts')
        for j,(pred,stats) in enumerate(zip(real,facts['natural'],strict=True)):
            require(stats['width']==8*2**j and stats['correct']==((pred==seen)&mask).sum(),
                    name+' natural markers')
        old = data['legacy'][group]
        require(old['n']==mask.sum() and old['correct']==((legacy==seen)&mask).sum(),name+' old markers')
    packet = dict(leaf=pack(real[0]),root=pack(real[-1]),old=pack(legacy),insert=pack(hits[seen],'u1'))
    stats = dict(leaf=int((real[0]==seen).sum()),root=int((real[-1]==seen).sum()),
                 old=int((legacy==seen).sum()),fresh=int(((real[0]==seen)&primary).sum()))
    return packet,stats,hits,legacy==seen,real


def transcription(path, key, info, expected, arm):
    with np.load(checked(path/(key+'.npz'),info['raw']),allow_pickle=False) as z:
        require(np.array_equal(ids(z['ids'],expected.shape,key),expected), 'Different clean passages for '+key)
        raw = ids(z['pred'],(4,4,ROWS,WIDTH),'transcripts '+key)
    correct = raw==expected
    for level in range(4):
        stats = arm['report']['levels'][level]
        for j,label in enumerate(('clean','shuffle','first','second')):
            ok = correct[level,j]
            exact = ok.reshape(-1,8<<level).all(1)
            require(stats[label]['acc']==ok.mean() and stats[label]['exact']==exact.mean(),
                    f'{key} accuracy mismatch at level {level} ({label})')
    return raw[:,0],correct[:,1]


def deltas(a,b):
    require(a.shape==b.shape and a.dtype==b.dtype==bool,'Invalid paired masks')
    return dict(base=int(a.sum()),correct=int(b.sum()),n=b.size,
                fixed=int((b&~a).sum()),damaged=int((a&~b).sum()))


def paired(reference, current, donor, saved):
    for level in range(4):
        k = 8<<level
        before,after = reference[level],current[level]
        tokens = dict(**deltas(before,after),donor=int(donor[level].sum()))
        spans = deltas(before.reshape(-1,k).all(1),after.reshape(-1,k).all(1))
        require(saved[str(k)]['spans']==spans and saved[str(k)]['all']==tokens,'Paired tally mismatch')


def retention(stats, baseline, passed):
    return dict(legacy=100*stats['old']>=95*SEEN, fresh=100*stats['fresh']>=99*PRIMARY,
                tokens=100*(baseline['correct']-stats['correct'])<=ROWS*WIDTH,
                exact=20*(baseline['exact']-stats['exact'])<=ROWS, original=passed)


def collect(root,pin,dual_pin=None,batch=None):
    pins = dict(PINS)
    pins[314] = pin.lower()
    if dual_pin is not None:
        pins[320] = dual_pin.lower()
    paths, reports, configs = {},{},{}
    for n in FOLDERS:
        if n in pins:
            paths[n] = folder(root,batch,n)
            reports[n],configs[n] = study(paths[n],pins[n])
    check_inputs(configs,pins,reports)
    vocab,truth,seen,eligible,primary,markers,first,freq = panel(paths,reports,configs)
    original,old,initial,archive,_ = marker_bank(paths[296],'F259',reports[296],seen,primary,eligible)
    payload = dict(pieces=vocab,truth=pack(truth),markers=markers,initial=original,old=old['old'],
                   models={},pins={str(n):pins[n] for n in paths})
    masks,legacy = {},{}
    for key,(n,count) in RUNS.items():
        if n not in paths:
            continue
        src,alias = (296,'Reference') if n==263 else (n,key)
        data = reports[src]
        arm = data['arms'][alias]
        info = reports[n]['updates'][key]
        require(info['history']['0']==reports[263]['updates']['Mean']['history']['0'],
                'Changed starting scores for '+key)
        require(info['steps']==30000 or (key=='Dual' and info['steps']==10000),'Unexpected updates for '+key)
        if count:
            require(data['exposure'][alias]['replacements']==info['steps']*32*count,
                    'Wrong replacement count for '+key)
        packet,stats,hits,legacy[key],natural = marker_bank(paths[src],alias,data,seen,primary,eligible)
        lost = eligible[(initial[eligible]>=24)&(hits[eligible]==0)]
        damage = data['damage'][alias]['primary']
        require(len(lost)==damage['lost'] and sorted(damage['lost_ids'])==lost.tolist(),'Wrong losses for '+key)
        readings,donor = transcription(paths[n],key,info,truth,arm)
        check_overlap(first,readings,natural)
        now = masks[key] = readings==truth
        paired(masks['Mean'],now,donor,arm['tokens'])
        if key in ('Four','Eight','Dual'):
            paired(masks['Uniform'],now,donor,arm['uniform'])
        stats.update(exact=int(now[3].all(1).sum()),correct=int(now[3].sum()),losses=len(lost),
                     donor=int(donor[3].sum()),steps=info['steps'])
        payload['models'][key] = dict(markers=packet,summary=stats,edits=edits(truth,readings[3]))
        if key in ('Uniform','Four','Eight','Dual'):
            zero = payload['models']['Mean']['summary']
            checks = dict(completed=stats['steps']==30000,losses=5*stats['losses']<=zero['losses'],
                          natural=stats['fresh']>=4978,
                          tokens=100*(zero['correct']-stats['correct'])<=ROWS*WIDTH,
                          exact=10*(zero['exact']-stats['exact'])<=ROWS,
                          donor=all(10*(int(a.sum())-int(b.sum()))>=3*a.size for a,b in zip(now,donor)))
            decision = data['judgments'][key]
            require(decision['checks']==checks and decision['decision']==('success' if all(checks.values())
                    else 'negative'), 'Wrong absolute decision for '+key)
    if 320 in paths:
        d = payload['models']['Dual']['summary']
        e = payload['models']['Eight']['summary']
        result = reports[320]
        verdict = retention(d,e,result['judgments']['Dual']['decision']=='success')
        require(verdict==result['retention'] and result['decision']==('success' if all(verdict.values()) else 'negative'),
                'Dual decision mismatch')
        few = (freq>=1)&(freq<100)
        require(few.sum()==126,'Wrong low-frequency panel')
        for n,reader,mask in ((296,'F259',archive),(320,'Dual',legacy['Dual'])):
            stats = reports[n]['arms'][reader]['legacy']['few']
            require(stats['n']==few.sum() and stats['correct']==mask[few].sum(), 'Wrong rare marker count')
        payload['rare'] = deltas(archive[few],legacy['Dual'][few])
        payload['retention'] = verdict
        payload['changes'] = dict(archive=deltas(archive,legacy['Dual']),
                                  old=deltas(legacy['Eight'],legacy['Dual']),
                                  text=deltas(masks['Eight'][3].all(1),masks['Dual'][3].all(1)))
    return payload


LABEL = {'Mean':'Zero', 'Uniform':'One', 'Four':'Four', 'Eight':'Eight', 'Dual':'Dual'}


def pct(a,b):
    return f'{a/b:.2%}'


def card(key,s):
    return f'''<button data-reader="{key}" aria-pressed="false">
    <b>{LABEL[key]}</b><strong>{pct(s["exact"],ROWS)}</strong>
    <span class="meter"><i style="width:{pct(s['exact'],ROWS)}"></i></span>
    <span>{s['exact']:,} exact</span></button>'''


def performance(key,s):
    return f'''<tr><th scope="row">{LABEL[key]}</th><td>{s['exact']:,}</td>
    <td>{pct(s['correct'],ROWS*WIDTH)}</td><td>{pct(s['donor'],ROWS*WIDTH)}</td><td>{s['losses']:,}</td></tr>'''


def messages(key,s):
    return f'''<tr><th scope="row">{LABEL[key]}</th>
    <td class="fresh">{s['leaf']:,}</td><td class="legacy">{s['old']:,}</td>
    <td>{s['root']:,}</td><td>{s['fresh']:,}</td></tr>'''


def dual(data):
    if 'retention' not in data:
        return ''
    verdict = data['retention']
    status = 'met all five requirements' if all(verdict.values()) else 'missed at least one requirement'
    d,e = [data['models'][k]['summary'] for k in ('Dual','Eight')]
    tests = [
        ('legacy', 'Read ≥95% of old markers', pct(d['old'],SEEN)),
        ('fresh', 'Read ≥99% of fresh primary markers', pct(d['fresh'],PRIMARY)),
        ('tokens', 'Lose ≤1 point on clean subwords vs Eight', f"{(d['correct']-e['correct'])*100/(ROWS*WIDTH):+.2f} pp"),
        ('exact', 'Lose ≤5 points on exact passages vs Eight', f"{(d['exact']-e['exact'])*100/ROWS:+.2f} pp"),
        ('original', 'Meet the original absolute requirements in F314', '6 checks'),
    ]
    items = ''.join(f'''<li class="{'pass' if verdict[k] else 'fail'}"><span>{t}</span><b>{n}</b>
      <strong>{'Pass' if verdict[k] else 'Fail'}</strong></li>''' for k,t,n in tests)
    old,archive,text = [data['changes'][key] for key in ('old','archive','text')]
    rare = data['rare']
    return f'''<aside id="dual">
    <div class="kicker">F320 · One extra read</div><h3>Can the same reader do both?</h3>
    <p>Dual followed Eight’s recipe and also read short messages made by the original F259 writer
    from the same altered text. That writer stayed frozen. Each extra read had a quarter of the
    weight of the ordinary text objective. This took extra work and weights during {d['steps']:,} updates.
    The frozen writer was absent at test time.</p>
    <div class="paired">
    <div><b>Old markers</b><strong>{d['old']:,} / {SEEN:,}</strong>
    <span>Dual gained {old['fixed']:,} and lost {old['damaged']:,} against Eight.</span></div>
    <div><b>Exact passages</b><strong>{d['exact']:,} / {ROWS:,}</strong>
    <span>Dual gained {text['fixed']:,} and lost {text['damaged']:,} against Eight.</span></div>
    </div>
    <p>Compared with the original F259 reader on its own messages, Dual gained {archive['fixed']:,}
    markers and lost {archive['damaged']:,}. For the {rare['n']} IDs seen only 1–99 times in the training
    corpus, it read {rare['correct']} old markers, up from {rare['base']} for F259.
    Checking a single position cannot establish whether Dual recovered all eight IDs.</p>
    <div class="actions interactive">
    <button id="showLoss">See {archive['damaged']:,} losses vs F259 ↓</button>
    <button id="showRare">Inspect rare IDs ↓</button>
    <button id="compareDual">Compare clean passages ↑</button>
    </div>
    <details><summary>Dual {status}</summary><p>Differences from Eight are in percentage points.</p>
    <ul>{items}</ul>
    <a href="reports.html#f320">Read F320</a></details>
    </aside>'''


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Copying the unexpected · Subword studies</title>
<style>__CSS__</style>
<noscript><style>.interactive{display:none!important}</style></noscript>
</head>
<body>
<a class="skip" href="#passage">Skip to passages</a>
<header>
<div class="frame">
<div class="head">
<a class="brand" href="index.html"><i aria-hidden="true"></i>Subword studies</a>
<nav aria-label="On this page"><a href="#passage">Passages</a><a href="#marker">Old messages</a>
<a href="reports.html#f314">F314 ↗</a>__NEXT__</nav>
</div>
<div class="hero">
<div class="kicker">Open report · 2,048 clean passages</div>
<h1>Copying the unexpected</h1>
<div class="lead"><p>Redrawing eight random subwords per training passage raised exact recovery of clean passages
from <b>__BASE__</b> to <b>__BEST__</b>. That reader struggled with messages saved by an earlier writer.__OPENING__</p>
<div class="inset"><a href="#marker">Old messages · 7,808 markers ↓</a>__BARS__</div></div>
</div>
</div>
</header>
<main class="frame">
<section id="passage">
<div class="kicker">01 · Copy a whole passage</div>
<h2>Which passages changed?</h2>
<p>Each passage contains 64 subwords. At test time the reader reconstructs all 64 from a single pair
of saved vectors. One wrong ID costs the entire passage. Choose a reader to compare with the baseline.</p>
<div class="cards interactive" role="group" aria-label="Select a reader by exact passage rate">__CARDS__</div>
<p class="note">Zero, One, Four and Eight count positions redrawn during training. Four was the primary test.
Both the input and the target included the random draws. Every passage below is clean.__DUAL_NOTE__</p>
<noscript><p>Enable JavaScript to browse individual predictions. The score tables below work offline without it.</p></noscript>
<div class="workspace interactive">
<div class="head">
<label>Baseline <select id="base">__READERS__</select></label>
<button id="swap" aria-label="Swap reader and baseline">⇄ Swap</button>
<label>Reader <select id="reader">__READERS__</select></label>
</div>
<div id="filters" role="group" aria-label="Compare exactness">
<button data-scope="repaired">Repaired <b></b></button>
<button data-scope="lost">Lost <b></b></button>
<button data-scope="miss">Both missed <b></b></button>
<button data-scope="exact">Both exact <b></b></button>
<button data-scope="all">All <b></b></button>
</div>
<div class="split">
<div>
<canvas id="map" width="1024" height="512" tabindex="0" role="img"
 aria-label="Map of 2,048 passages in 64 columns. Use arrow keys for neighboring passages."></canvas>
<p class="small">Each square is one passage. Pick any square or use the arrow keys.
Dim squares are outside the filter. Counts above include all passages before text search.</p>
<label for="find">Search original text</label>
<input id="find" type="search" placeholder="Try boatman" maxlength="96" autocomplete="off">
<div class="steps"><button id="prev" aria-label="Previous matching passage">←</button>
<span id="counter" role="status"></span><button id="next" aria-label="Next matching passage">→</button></div>
<div class="steps"><label for="jump">Go to passage</label>
<input id="jump" type="number" min="1" max="2048" inputmode="numeric"><button id="go">Go</button></div>
</div>
<div>
<p id="empty" hidden>No matches. Try another phrase or group.</p>
<div id="readings" tabindex="-1">
<div class="head"><strong id="where"></strong><b id="result"></b></div>
<div class="small" id="address"></div>
<button id="backToMarker" hidden>Return to this marker ↓</button>
<div id="text"></div>
<p class="small"><span class="bad">Underlined</span> pieces are incorrect.
<span class="fixed">Green</span> pieces are correct where the other reading failed.</p>
<details id="differences" open><summary id="mistakes"></summary>
<div id="changes"></div></details>
</div>
</div>
</div>
</div>
<details class="method" open><summary>Whole passages, single subwords and vocabulary losses</summary>
<p>“Exact” counts passages recovered without a single error. “Subwords” counts each position separately. “Swapped” measures subword accuracy when both saved vectors
come from another passage. “Losses” counts primary IDs that went from at least 24 of 32 correct
artificial insertions with F259 to zero with the current reader. The primary set excludes 16 names
and requires 1,000 occurrences in the training corpus.</p>
<table>
<caption>2,048 passages · 131,072 subwords · 5,281 eligible vocabulary IDs</caption>
<thead><tr><th>Reader</th><th>Exact</th><th>Subwords</th><th>Swapped</th><th>Losses</th></tr></thead>
<tbody>__PERFORMANCE__</tbody>
</table>
</details>
</section>
<section id="marker">
<div class="kicker">02 · Read one named position</div>
<h2>Can it read an old message?</h2>
<p>Every observed subword ID gets one vote. We mark its first occurrence in the open panel,
then read that position from
a fresh message covering eight subwords, from the original F259 bytes for the same eight, and from
a fresh message covering 64. Each test scores just the marked ID. F259’s own reader got <b>__ORIGINAL__</b>
of the 7,808 old markers right.</p>
<table id="totals">
<caption>All 7,808 markers in the first three columns · 5,239 primary markers in the last</caption>
<thead><tr><th>Reader</th><th class="fresh">Fresh 8</th><th class="legacy">Old 8</th><th>Fresh 64</th>
<th>Primary<br>fresh 8</th></tr></thead>
<tbody>__MESSAGES__</tbody>
</table>
__DUAL__
<div class="workspace interactive" id="lookup">
<div class="head">
<label for="word">Find a marked subword</label>
<button id="kate">Show Kate</button>
</div>
<div class="queries">
<input type="search" id="word" placeholder="Try Kate or #8281" maxlength="96" autocomplete="off">
<select id="group" aria-label="Filter markers">
<option value="all">All observed IDs</option>
<option value="overlap">Also in the 2,048 passages</option>
<option value="rare">1–99 training occurrences</option>
<option value="lost">Zero loses primary ID on insertions</option>
<option value="trouble">Eight reads fresh 8, misses old 8</option>
<option value="miss">Eight misses fresh 8</option>
<option value="root">Eight misses fresh 64</option>
__DUAL_OPTIONS__
</select>
</div>
<div class="steps"><button id="back" aria-label="Previous marker">←</button>
<span role="status" id="count"></span><button id="forward" aria-label="Next marker">→</button></div>
<div id="item">
<div class="head"><strong id="target"></strong><span id="primary"></span></div>
<div id="context"></div>
<div id="markerPlace" class="small"></div>
<button id="showPassage" hidden></button>
<table id="answers">
<caption>Predicted subword and ID at the marked position · ✓ correct · × wrong</caption>
<thead><tr><th>Reader</th><th>Fresh 8</th><th>Old 8</th><th>Fresh 64</th><th>Inserted</th></tr></thead>
<tbody></tbody>
</table>
<p class="small">This context shows the first occurrence. It can differ from the passage above.
The first row is the original eight-subword reader. “Inserted” counts correct readings
when the ID replaces each of eight positions in four fixed sentences. A dot (·) marks a space, ↵ a line break and ␉ a tab.
Isolated bytes that do not form UTF-8 are shown in hexadecimal.</p>
</div>
</div>
</section>
<section id="notes">
<div class="kicker">03 · How to read this comparison</div>
<h2>One start, two tests</h2>
<p>For zero through eight replacements the training schedule was the same, with 30,000 updates of
32 passages each. Each chosen position gets a uniform draw from all 10,000 subword IDs.
A draw can repeat the original ID. This changes both exposure to rare pieces and the amount of
predictable context. The experiment cannot isolate those effects.</p>
<p>The writer merges eight short messages into one pair of vectors. The reader expands the pair
through three levels to recover the passage. The saved pair uses <b>1,024 bytes</b>.
The literal IDs use 128 bytes as unsigned 16-bit integers or 112 bytes packed at 14 bits each.
The higher copying score alone establishes neither compression nor understanding.</p>
<p>Primary IDs occurred at least 1,000 times in the training corpus, excluding 16 space-prefixed names.
Of 5,281 eligible IDs, 5,239 occurred in complete 256-subword blocks of the open report.
We use one marked occurrence per observed ID, omitting 22 additional Kate probes.
The passage and marker tests overlap at 588 positions. Their predictions agree at all four message lengths
for every reader shown here. Report positions count from one.</p>
<details><summary>Sources and verification</summary>
<p>The passage predictions come from <a href="reports.html#f263">F263 Mean</a> (Zero),
<a href="reports.html#f296">F296 Uniform</a> (One) and <a href="reports.html#f314">F314</a> (Four and Eight).__ATTRIBUTION__
We use F296’s marker readings for the original <a href="reports.html#f259">F259</a> reader and Zero.
These use <a href="reports.html#f292">F292</a>’s panel on the same hardware as Four and Eight.
Zero had 813 losses here and 810 on the earlier card.</p>
<p>The page recomputes comparisons locally from the archived IDs. The builder checks the input files
and recounts the results. The hashes below identify the verified reports.</p>
__SOURCES__
</details>
</section>
<footer><a href="index.html">← All studies</a><a href="#passage">Back to passages ↑</a></footer>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>__SCRIPT__</script>
</body></html>'''


CSS = r'''
:root{
 color-scheme:light;
 --ink:#17293c;--deep:#142940;--sub:#465e70;--page:#f8f8f3;--paper:#fffefa;
 --line:#cdd8db;--sea:#00675e;--mist:#dff3eb;--blue:#365698;--rust:#9c371f;
 --sky:#e2ebfe;--sand:#f9e8dc;--lemon:#f8e77d;
 --sans:"Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
 --serif:Charter,"Bitstream Charter",Georgia,serif;
 --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:1rem}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.55 var(--sans);font-variant-numeric:tabular-nums}
.frame{width:min(100% - clamp(2rem,8vw,7rem),66rem);margin-inline:auto}
a{color:var(--sea);text-underline-offset:.23em;text-decoration-thickness:1px}
a:hover{color:var(--rust)}
:focus-visible{outline:3px solid #4876cf;outline-offset:3px}
.skip{position:absolute;left:-1000px;top:.5em;background:white;padding:.7em;z-index:1}
.skip:focus{left:1em}
header,aside{background:var(--deep);color:#fbfcfa}
.head,nav,footer,.steps,.brand,.controls{display:flex;gap:.5rem 1rem;align-items:center;flex-wrap:wrap;justify-content:space-between}
header .head{padding:1.25rem 0;border-bottom:1px solid #405366}
header a,aside a{color:inherit}
header a:hover,aside a:hover{color:var(--lemon)}
.brand{font-size:1.06rem;font-weight:750;text-decoration:none;gap:.7rem}
.brand i{width:1.4rem;height:1.3rem;transform:skewX(-12deg);border-left:.56rem solid #93e5c7;border-right:.56rem solid var(--lemon)}
nav{font-size:.86rem;color:#dce9f1}
.hero{padding:clamp(1.8rem,4vw,3.2rem) 0}
.kicker{font-size:.77rem;color:var(--sea);font-weight:770;letter-spacing:.105em;text-transform:uppercase}
.hero .kicker,aside .kicker{color:#94e5c7}
h1,h2,aside h3{font-family:var(--serif);font-weight:500;line-height:1.045;letter-spacing:-.033em}
h1{margin:.7rem 0 1rem;font-size:clamp(2.45rem,7vw,5rem)}
h2{font-size:clamp(2rem,4.5vw,3.15rem);margin:.65rem 0 1rem}
h3{font-size:.95rem;line-height:1.25;margin:.9rem 0 .4rem;font-weight:690}
p{max-width:77ch;margin:.65rem 0 1.1rem}
.hero p{max-width:69ch;font-size:clamp(1.04rem,2vw,1.21rem);color:#dce9f1;margin:.85rem 0 0}
.hero b{color:#fff}
section{padding:clamp(2.2rem,5vw,3.65rem) 0;border-bottom:1px solid var(--line)}
.note,.small,caption{font-size:.88rem;color:var(--sub)}
.note{max-width:90ch}
.small{font-size:.82rem}
button,input,select{border:1px solid #a0b2bd;background:var(--paper);color:var(--ink);font:inherit;
 font-size:.93rem;font-weight:620;padding:.48rem .76rem;border-radius:.44rem;max-width:100%;min-height:2.55rem}
input{font-weight:500}
input[type=search]{width:100%}
input[type=number]{width:5.3rem}
button,select,summary{cursor:pointer}
button:hover:enabled{border-color:var(--sea);background:var(--mist);color:var(--deep)}
button:disabled{opacity:.58;cursor:default}
label,summary{font-size:.96rem;font-weight:710}
label select{margin-left:.3rem}
.cards{display:flex;gap:.65rem;margin:1.3rem 0;flex-wrap:wrap}
.cards button{flex:1 0 8rem;text-align:left;padding:.9rem 1rem;background:var(--paper);font-size:.89rem;border-color:var(--line)}
.cards button[aria-pressed=true],.cards button[aria-pressed=true]:hover{color:white;background:var(--sea);border-color:var(--sea)}
.cards strong{display:block;font-size:clamp(1.46rem,3vw,2.05rem);letter-spacing:-.04em}
.cards span{font-weight:500}
.meter{display:block;height:.44rem;border-radius:.12rem;background:#dde6e6;margin:.5rem 0 .8rem;overflow:hidden}
.meter i{display:block;height:100%;background:var(--sea)}
[aria-pressed=true] .meter{background:#175453}
[aria-pressed=true] .meter i{background:#9ae9cc}
.workspace,aside{padding:clamp(1rem,2.7vw,1.75rem);border-radius:.85rem;margin-top:1.65rem}
.workspace{border:1px solid var(--line);background:var(--paper)}
#filters{display:flex;flex-wrap:wrap;gap:.4rem;margin:1.2rem 0}
#filters button{border-radius:.4rem;flex:1 1 auto;font-size:.86rem;padding-inline:.5rem}
#filters b{margin-inline-start:.2rem}
#filters button:before,#result:before{content:"";display:inline-block;background:var(--paint);width:.72rem;height:.72rem;border-radius:2px;margin-right:.42rem}
[data-scope=repaired]{--paint:#007c6c}
[data-scope=lost]{--paint:#be4627}
[data-scope=exact]{--paint:#a6b9cd}
[data-scope=miss]{--paint:#55467b}
[data-scope=all]{--paint:#303e50}
#filters button[aria-pressed=true]{background:#edf4fb;box-shadow:inset 0 0 0 2px var(--deep);border-color:var(--deep)}
.split{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:clamp(1.25rem,3vw,2rem);align-items:start}
#map{width:100%;height:auto;display:block;cursor:crosshair;box-shadow:0 0 0 1px var(--line)}
#find{margin:.35rem 0}
.steps{font-size:.88rem;margin:.65rem 0;gap:.35rem;flex-wrap:nowrap}
.steps button{font-size:1rem}
#counter,#count{text-align:center}
#readings>.head,#item>.head{padding-bottom:.58rem;border-bottom:1px solid var(--line);gap:.4em}
#result,#primary{font-size:.86rem}
.sample{white-space:pre-wrap;overflow-wrap:anywhere;font:1.17rem/1.48 var(--serif)}
.sample.bad,.bad{background:var(--sand);color:var(--rust);text-decoration:underline 2px;text-underline-offset:.16rem}
.fixed{color:var(--sea);background:var(--mist);font-weight:bold}
.sample mark{background:var(--lemon);color:var(--deep);font-weight:700}
#differences,#notes details{margin-top:1rem}
.method{margin-top:1.8rem}
details summary{color:var(--sea)}
table{width:100%;table-layout:fixed;border-collapse:collapse;text-align:right;overflow-wrap:anywhere;font-size:.97rem}
caption{text-align:left;margin:.8rem 0}
th,td{border-bottom:1px solid var(--line);padding:.52rem .6rem}
th:first-child,td:first-child{text-align:left}
thead th{font-size:.85rem;color:var(--sub);font-weight:680;background:#ecf0ef}
#changes table,#answers{font-size:.85rem}
#changes td,#changes th{padding:.35rem .22rem}
#changes th:first-child{width:10%}
#changes td,#answers td{vertical-align:top}
td code{display:block;font:600 .96rem/1.3 var(--mono);overflow-wrap:anywhere}
small{display:block;color:var(--sub);font-size:.8rem;font-weight:540}
.fresh,.yes{color:#00534b;background:#e5f5ec}
.legacy,.no{color:#872811;background:#fbede4}
aside h3{font-size:clamp(1.7rem,3.5vw,2.7rem);margin-top:.7rem}
aside p{color:#e2eff7}
aside ul{padding:0;list-style:none;margin:1.4rem 0}
aside li{display:grid;grid-template-columns:1fr auto 3em;align-items:center;gap:1rem;border-top:1px solid #455a6d;padding:.59rem 0}
aside li b{text-align:right;font-weight:570}
.pass strong{color:#94e5c7}.fail strong{color:#ffbf9c}
aside button{margin:.3rem .8rem;background:var(--lemon);border:0}
.queries{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:.6rem;margin-top:.9rem}
#item{margin-top:1rem}
#context{margin-top:.78rem}
#context .sample{font-size:1.36rem}
#address,#markerPlace{margin-top:.4rem}
#showPassage,#backToMarker{margin-top:.5rem}
#backToMarker{padding:.2rem .5rem;font-size:.8rem;min-height:2rem}
.highlight{box-shadow:0 .22em 0 #eac327,0 0 0 .08em #b69917;border-radius:.12em}
#changes button small{font-weight:600}
.lead{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr);align-items:center;gap:2rem}
.inset{font-size:.87rem;background:#1c3855;border:1px solid #425d78;padding:.85rem 1.1rem;border-radius:.65rem}
.inset a{display:block;margin-bottom:.6rem;text-underline-offset:.15rem}
.inset div{display:grid;grid-template-columns:3.25rem 1fr 2.9rem;align-items:center;gap:.4rem;margin:.25rem 0}
.inset .meter{margin:0;background:#395777;height:.51rem}
.inset i{background:#93e5c7}
.inset b{text-align:right}
.paired{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:1.35rem 0}
.paired div{padding-left:1rem;border-left:3px solid #94e5c7}
.paired strong{display:block;font-size:1.55rem;line-height:1.3}
.paired span{font-size:.86rem;color:#e2eff7}
.paired b{color:#94e5c7;font-size:.91rem}
.actions{display:flex;align-items:stretch;gap:.6rem;flex-wrap:wrap;margin-bottom:1.2rem}
.actions button{margin:0}
aside summary{color:#94e5c7}
#changes button{width:100%;min-height:2.25rem;padding:.15rem .24rem;color:var(--sea);background:var(--page);border-color:var(--line)}
#changes button code{text-decoration:underline;text-underline-offset:.14rem}
#notes code{font: .82rem var(--mono);overflow-wrap:anywhere}
#notes details div{margin:.4rem 0}
footer{padding:1.8rem 0 3rem}
@media(max-width:840px){
 .lead{grid-template-columns:1fr;gap:1.25rem}
 .cards{gap:.45rem}
 .cards button{flex-basis:7rem;padding:.7rem}
 .split{grid-template-columns:1fr}
 #map{max-width:31rem;margin:auto}
 label select{display:block;margin:.25rem 0 0}
 .workspace>.head{align-items:end}
 th,td{padding:.5rem .26rem}
}
@media(max-width:590px){
 .paired{grid-template-columns:1fr}
 .frame{width:calc(100% - 1.5rem)}
 .workspace,aside{padding:.82rem}
 .workspace label,.steps,.small,#filters button,nav{font-size:.8rem}
 .head{gap:.4rem}
 #swap,button,input,select{padding:.37rem .5rem;font-size:.87rem}
 .cards button{flex-basis:6.4rem}
 .cards strong{font-size:1.33rem}
 table,#answers,#changes table,thead th,#answers td code,#changes td code,small{font-size:clamp(.68rem,2.65vw,.84rem)}
 #answers th:first-child{width:16%}
 #answers th:last-child{width:16%}
 th,td,#changes td,#changes th{padding:.4rem .1rem}
 .queries{grid-template-columns:1fr}
 .sample{font-size:1.08rem}
 aside li{font-size:.83rem;gap:.5rem}
 aside button{display:block;margin:1rem 0 0}
}
@media(max-width:480px){
 #answers,#answers tbody,#answers tr,#answers caption{display:block;width:100%;font-size:.84rem}
 #answers thead{position:absolute;clip:rect(0,0,0,0);clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 #answers tr{display:grid;grid-template-columns:repeat(3,1fr);margin-top:.5rem;gap:.16rem}
 #answers th:first-child{grid-column:1 / 3;width:auto;font-size:.88rem}
 #answers td:last-child{grid-column:3;grid-row:1;white-space:nowrap;font-size:.78rem}
 #answers td:last-child:before{content:"Inserts ";font-size:.7rem}
 #answers td:not(:last-child){text-align:center;padding:.3rem .08rem}
 #answers td code,#answers small{font-size:.78rem}
 #answers td:not(:last-child):before{display:block;margin-bottom:.28rem;font-size:.72rem;color:var(--sub)}
 #answers td:nth-child(2):before{content:"Fresh 8"}
 #answers td:nth-child(3):before{content:"Old 8"}
 #answers td:nth-child(4):before{content:"Fresh 64"}
}
'''


SCRIPT = r'''
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('payload').textContent);
const names = __LABELS__;
const format = n => n.toLocaleString('en-US');

function unpack(str,size=2){
  const bytes=Uint8Array.from(atob(str),c=>c.charCodeAt(0));
  if(size===1) return bytes;
  const view=new DataView(bytes.buffer);
  const out=size===2?new Uint16Array(bytes.length/2):new Uint32Array(bytes.length/4);
  for(let i=0;i<out.length;i++)
    out[i]=size===2?view.getUint16(2*i,true):view.getUint32(4*i,true);
  return out;
}
function element(parent,tag,value,style){
  const el=document.createElement(tag);
  if(value!==undefined) el.textContent=value;
  if(style) el.className=style;
  parent.appendChild(el);
  return el;
}
const decoder=new TextDecoder('utf-8',{ignoreBOM:true,fatal:true});
const vocab=data.pieces.map(hex=>Uint8Array.from(hex.match(/../g),s=>parseInt(s,16)));
function decode(bytes){
  try{return decoder.decode(bytes)}
  catch{return Array.from(bytes,b=>'\\x'+b.toString(16).padStart(2,'0')).join('')}
}
const words=vocab.map(decode);
function combine(arr){
  const bytes=[];
  for(const id of arr) bytes.push(...vocab[id]);
  return decode(new Uint8Array(bytes));
}
function piece(id){
  return words[id].replaceAll(' ','·').replaceAll('\n','↵').replaceAll('\t','␉').replaceAll('\r','␍');
}
function cell(row,id,ok){
  const td=element(row,'td',undefined,ok===undefined?'':(ok?'yes':'no'));
  const label=ok===undefined?element(td,'button'):td;
  const flag=ok===undefined?'':(ok?'✓ ':'× ');
  element(label,'code',flag+piece(id));
  element(label,'small','#'+id);
  if(ok===undefined){
    label.title='Find this subword in the marker test';
    label.onclick=()=>{
      $('group').value='all';
      $('word').value='#'+id;
      filterWords();
      openMarkers();
    };
  }
}

const truth=unpack(data.truth);
const N=truth.length/64;
const slice=(a,i)=>a.subarray(64*i,64*i+64);
const original=Array.from({length:N},(_,i)=>combine(slice(truth,i)).toLowerCase());
const readers={};
for(const [key,record] of Object.entries(data.models)){
  const prediction=truth.slice();
  const [pos,ids]=record.edits;
  const at=unpack(pos,4), wrong=unpack(ids);
  const errors=new Uint8Array(N);
  at.forEach((i,k)=>{prediction[i]=wrong[k];errors[i>>6]++});
  readers[key]={prediction,errors};
}

let base='Mean', reader='Eight', scope='repaired', row=0, matches=[], categories=[], markedPosition=-1;
const scopes={repaired:'Repaired',lost:'Lost',miss:'Both missed',exact:'Both exact',all:'All'};
const buttons=[...document.querySelectorAll('#filters button')];
const paint=Object.fromEntries(buttons.map(el=>[el.dataset.scope,getComputedStyle(el).getPropertyValue('--paint').trim()]));
const cards=[...document.querySelectorAll('[data-reader]')];

function pair(a,b){
  if(a===b) throw Error('Choose two different readers');
  base=a;reader=b;
  $('base').value=base;
  $('reader').value=reader;
  for(const card of cards) card.setAttribute('aria-pressed',String(card.dataset.reader===reader));
  categories=Array.from({length:N},(_,i)=>{
    const left=readers[base].errors[i],right=readers[reader].errors[i];
    return left?(right?'miss':'repaired'):(right?'lost':'exact');
  });
  for(const btn of buttons){
    const tag=btn.dataset.scope;
    btn.querySelector('b').textContent=format(tag==='all'?N:categories.filter(c=>c===tag).length);
  }
  filterRows(true);
}
function pick(b){
  pair(b===base?reader:base,b);
}
$('base').onchange=()=>pair($('base').value,$('base').value===reader?base:reader);
$('reader').onchange=()=>pick($('reader').value);
$('swap').onclick=()=>{
  scope=({lost:'repaired',repaired:'lost'})[scope]||scope;
  pair(reader,base);
};
for(const card of cards) card.onclick=()=>pick(card.dataset.reader);
for(const btn of buttons) btn.onclick=()=>{scope=btn.dataset.scope;filterRows()};
$('find').oninput=()=>filterRows();
if($('compareDual')) $('compareDual').onclick=()=>{
  $('find').value='';
  scope='lost';
  pair('Eight','Dual');
  $('passage').scrollIntoView();
  $('reader').focus({preventScroll:true});
};
function filterRows(keep=false){
  const q=$('find').value.toLowerCase();
  matches=[];
  for(let i=0;i<N;i++)
    if((scope==='all'||scope===categories[i])&&original[i].includes(q)) matches.push(i);
  if(!keep||!matches.includes(row)) row=matches[0]??-1;
  for(const btn of buttons) btn.setAttribute('aria-pressed',String(scope===btn.dataset.scope));
  show();
}
function jump(i,highlight=-1){
  if(i<0||i>=N||!Number.isInteger(i)) return;
  markedPosition=highlight;
  row=i;
  if(!matches.includes(i)){
    scope='all';$('find').value='';filterRows(true);
  } else show();
}
$('go').onclick=()=>{
  if($('jump').reportValidity()) jump($('jump').valueAsNumber-1);
};
$('jump').onkeydown=event=>{if(event.key==='Enter') $('go').click()};
function step(amount){
  if(matches.length) jump(matches[(matches.indexOf(row)+matches.length+amount)%matches.length]);
}
$('prev').onclick=()=>step(-1);
$('next').onclick=()=>step(1);
$('map').onclick=event=>{
  const box=$('map').getBoundingClientRect();
  const x=Math.max(0,Math.min(63,Math.floor((event.clientX-box.left)*64/box.width)));
  const y=Math.max(0,Math.min(31,Math.floor((event.clientY-box.top)*32/box.height)));
  jump(x+64*y);
};
$('map').onkeydown=event=>{
  const shift={ArrowLeft:-1,ArrowRight:1,ArrowUp:-64,ArrowDown:64}[event.key];
  if(shift){
    event.preventDefault();
    jump(row<0?0:row+shift);
  }
};
function map(){
  const ctx=$('map').getContext('2d');
  ctx.clearRect(0,0,1024,512);
  const active=new Set(matches);
  for(let i=0;i<N;i++){
    ctx.fillStyle=paint[categories[i]];
    ctx.globalAlpha=active.has(i)?1:.18;
    ctx.fillRect((i%64)*16+1,Math.floor(i/64)*16+1,14,14);
  }
  ctx.globalAlpha=1;
  if(row<0) return;
  const x=(row%64)*16+8,y=Math.floor(row/64)*16+8;
  ctx.beginPath();ctx.arc(x,y,16,0,Math.PI*2);
  ctx.lineWidth=10;ctx.strokeStyle='#17293c';ctx.stroke();
  ctx.lineWidth=4;ctx.strokeStyle='#f8e77d';ctx.stroke();
}
function sample(parent,arr,styles,highlight=-1){
  const el=element(parent,'div',undefined,'sample');
  for(let i=0;i<arr.length;){
    const style=styles[i];
    let end=i+1;
    while(end<arr.length&&styles[end]===style&&i!==highlight&&end!==highlight) end++;
    const segment=arr.slice(i,end);
    const s=combine(segment);
    const node=element(el,style==='marked'?'mark':'span',s,style);
    if(i===highlight) node.classList.add('highlight');
    if(style||i===highlight){
      node.title=Array.from(segment,id=>piece(id)+' #'+id).join(' | ');
    }
    i=end;
  }
}
function show(){
  map();
  $('prev').disabled=$('next').disabled=matches.length<2;
  $('counter').textContent=matches.length?format(matches.indexOf(row)+1)+' of '+format(matches.length):'0 matches';
  $('empty').hidden=row>=0;
  $('readings').hidden=row<0;
  $('jump').value=row<0?'':row+1;
  if(row<0) return;
  $('where').textContent='Passage '+format(row+1);
  if(Math.floor(markedPosition/768)!==row) markedPosition=-1;
  const highlighted=markedPosition%768;
  $('address').textContent='Report positions '+format(768*row+1)+'–'+format(768*row+64)+
    (highlighted<0?'':' · Yellow outline at position '+(highlighted+1));
  $('backToMarker').hidden=highlighted<0;
  $('backToMarker').onclick=()=>{
    $('group').value='all';
    $('word').value='#'+truth[row*64+highlighted];
    filterWords();
    openMarkers();
  };
  $('result').textContent=scopes[categories[row]];
  $('result').dataset.scope=categories[row];
  const t=slice(truth,row),a=slice(readers[base].prediction,row),b=slice(readers[reader].prediction,row);
  const text=$('text');
  text.replaceChildren();
  element(text,'h3','Original');
  sample(text,t,[],highlighted);
  for(const [key,ids,other] of [[base,a,b],[reader,b,a]]){
    element(text,'h3',names[key]+' · '+(64-readers[key].errors[row])+' of 64');
    sample(text,ids,Array.from(ids,(v,j)=>v!==t[j]?'bad':other[j]!==t[j]?'fixed':''),highlighted);
  }
  const changes=$('changes');
  changes.replaceChildren();
  const misses=Array.from(t.keys()).filter(j=>a[j]!==t[j]||b[j]!==t[j]);
  $('differences').hidden=!misses.length;
  $('mistakes').textContent=misses.length+(misses.length===1?' position with an error':' positions with errors');
  if(!misses.length) return;
  const table=element(changes,'table');
  const h=element(element(table,'thead'),'tr');
  for(const name of ['Pos.','Original',names[base],names[reader]]) element(h,'th',name);
  const body=element(table,'tbody');
  for(const j of misses){
    const tr=element(body,'tr');
    element(tr,'th',j+1);
    cell(tr,t[j]);
    cell(tr,a[j],a[j]===t[j]);
    cell(tr,b[j],b[j]===t[j]);
  }
  element(changes,'p','Choose an original subword to see its marker test. Positions start at 1. A dot (·) shows a space, ↵ a line break and ␉ a tab.','small');
}

const leaves=unpack(data.markers.leaves), first=unpack(data.markers.first,4);
const frequency=unpack(data.markers.frequency,4), primary=unpack(data.markers.primary,1);
const targets=Array.from(first,(j,i)=>leaves[8*i+j%8]);
const overlaps=i=>first[i]%768<64&&first[i]<N*768;
const banks={};
function bank(key,payload){
  banks[key]={leaf:unpack(payload.leaf),old:unpack(payload.old),root:unpack(payload.root),insert:unpack(payload.insert,1)};
}
bank('F259',data.initial);
for(const [key,model] of Object.entries(data.models)) bank(key,model.markers);
let found=[], item=0;
function permitted(i,id){
  const e=banks.Eight, d=banks.Dual;
  switch($('group').value){
    case 'overlap': return overlaps(i);
    case 'rare': return frequency[i]>=1&&frequency[i]<100;
    case 'lost': return primary[i]&&banks.F259.insert[i]>=24&&banks.Mean.insert[i]===0;
    case 'trouble': return e.leaf[i]===id&&e.old[i]!==id;
    case 'miss': return e.leaf[i]!==id;
    case 'root': return e.root[i]!==id;
    case 'dual': return e.old[i]!==id&&d.old[i]===id;
    case 'still': return d.old[i]!==id;
    case 'before': return banks.F259.old[i]===id&&d.old[i]!==id;
    default: return true;
  }
}
function filterWords(){
  const q=$('word').value.toLowerCase();
  const asID=/^#\d+$/.test(q);
  found=[];
  for(let i=0;i<targets.length;i++){
    const id=targets[i];
    if(permitted(i,id)&&(asID?id===Number(q.slice(1)):words[id].toLowerCase().includes(q))) found.push(i);
  }
  item=0;showWord();
}
function showWord(){
  const n=found.length;
  $('count').textContent=n?format(item+1)+' of '+format(n):'No matches';
  $('back').disabled=$('forward').disabled=n<2;
  $('item').hidden=!n;
  if(!n) return;
  const i=found[item],id=targets[i];
  $('target').textContent=piece(id)+' · #'+id;
  $('primary').textContent=primary[i]?'Primary ID':'Outside primary group';
  $('context').replaceChildren();
  sample($('context'),leaves.slice(8*i,8*i+8),Array.from({length:8},(_,j)=>j===first[i]%8?'marked':''));
  $('markerPlace').textContent='Report position '+format(first[i]+1)+' · Slot '+(first[i]%8+1)+' of 8 · '+
    format(frequency[i])+' training occurrences';
  $('showPassage').hidden=!overlaps(i);
  if(overlaps(i)){
    const address=Math.floor(first[i]/768);
    $('showPassage').textContent='Open passage '+format(address+1)+' · position '+(first[i]%768+1)+' ↑';
    $('showPassage').onclick=()=>{
      jump(address,first[i]);
      $('readings').scrollIntoView();
      $('readings').focus({preventScroll:true});
    };
  }
  const body=$('answers').tBodies[0];
  body.replaceChildren();
  for(const [key,values] of Object.entries(banks)){
    const tr=element(body,'tr');
    element(tr,'th',names[key]||key);
    if(key==='F259'){
      element(tr,'td','—');
      cell(tr,values.old[i],values.old[i]===id);
      element(tr,'td','—');
    } else {
      for(const field of ['leaf','old','root']) cell(tr,values[field][i],values[field][i]===id);
    }
    element(tr,'td',values.insert[i]+'/32');
  }
}
$('word').oninput=filterWords;
$('group').onchange=()=>{$('word').value='';filterWords()};
$('back').onclick=()=>{item=(item+found.length-1)%found.length;showWord()};
$('forward').onclick=()=>{item=(item+1)%found.length;showWord()};
function openMarkers(){
  $('lookup').scrollIntoView();
  $('word').focus({preventScroll:true});
}
for(const [id,group] of [['showLoss','before'],['showRare','rare']]) if($(id)) $(id).onclick=()=>{
  $('group').value=group;
  $('word').value='';
  filterWords();
  openMarkers();
};
$('kate').onclick=()=>{
  $('group').value='all';
  $('word').value='';
  filterWords();
  item=targets.indexOf(8281);
  showWord();
};
pair(base,reader);
$('kate').click();
'''


def html(data):
    models=data['models']
    extra='Dual' in models
    sources=''.join(f'<div><a href="reports.html#f{n}">F{n}</a> <code>{escape(digest)}</code></div>'
                    for n,digest in data['pins'].items())
    controls=''.join(f'<option value="{k}">{LABEL[k]}</option>' for k in models)
    filters='''<option value="dual">Dual fixes Eight’s old marker</option>
      <option value="still">Dual misses old 8</option>
      <option value="before">F259 reads old 8 but Dual misses</option>'''
    old={'F259':data['old'],'Eight':models['Eight']['summary']['old']}
    if extra:
        old['Dual']=models['Dual']['summary']['old']
    bars=''.join(f'<div><span>{name}</span><span class="meter"><i style="width:{pct(n,SEEN)}"></i></span>'
                 f'<b>{n:,}</b></div>' for name,n in old.items())
    options={
        'CSS':CSS,
        'BASE':pct(models['Mean']['summary']['exact'],ROWS),
        'BEST':pct(models['Eight']['summary']['exact'],ROWS),
        'OPENING':' Dual added practice reading the old format.' if extra else '',
        'ATTRIBUTION':' <a href="reports.html#f320">F320</a> added Dual.' if extra else '',
        'BARS':bars,
        'NEXT':'<a href="reports.html#f320">F320 ↗</a>' if extra else '',
        'CARDS':''.join(card(k,m['summary']) for k,m in models.items()),
        'DUAL_NOTE':' Dual adds practice with old messages to Eight.' if extra else '',
        'READERS':controls,
        'PERFORMANCE':''.join(performance(k,m['summary']) for k,m in models.items()),
        'MESSAGES':''.join(messages(k,m['summary']) for k,m in models.items()),
        'ORIGINAL':f"{data['old']:,}",
        'DUAL':dual(data),
        'DUAL_OPTIONS':filters if extra else '',
        'SOURCES':sources,
        'DATA':json.dumps(data,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<',r'\u003c'),
        'SCRIPT':SCRIPT.replace('__LABELS__',json.dumps(LABEL)),
    }
    page=re.sub(r'__([A-Z_]+)__',lambda m:options[m[1]],PAGE)
    require(len(page.encode('utf-8'))<=LIMIT,'HTML exceeded two megabytes')
    return page


def main(argv=None):
    parser=ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data',type=Path,help='archived research directory')
    source.add_argument('--batch',type=Path,help='locally staged numbered folders')
    parser.add_argument('--pin',required=True,help='F314 verified.json SHA-256')
    parser.add_argument('--dual-pin',help='include F320 with this verified.json SHA-256')
    parser.add_argument('-o','--output',type=Path,required=True,help='write a standalone HTML page')
    args=parser.parse_args(argv)
    out=args.output
    if out.suffix.lower()!='.html' or out.name.lower() in {'index.html','reports.html'} or out.is_symlink():
        parser.error('Choose a separate .html page for the comparison')
    try:
        data=collect(args.data,args.pin,args.dual_pin,args.batch)
        page=html(data).encode('utf-8')
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(page)
        print(f'{out} · {len(page):,} bytes · {len(data["models"])} readers · '
              f'{ROWS:,} passages · {SEEN:,} markers · SHA-256 {sha256(page).hexdigest()}')
    except (ValueError,OSError,TypeError,KeyError,IndexError,EOFError,BadZipFile) as error:
        parser.error(str(error))


if __name__=='__main__':
    main()
