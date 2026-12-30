"""Offline F307 branch explorer, with F303 separate messages and the F290 animal panel.

    python -B subword_branch_guide.py --data ~/data/research --pin SHA256 -o branches.html

Use --batch /tmp/subtree-1230 to read unpublished verified scratch directories.
No model or network is required. Place the output beside the study index.html.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from html import escape
from itertools import permutations
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

RUNS = {307:'descent', 303:'samepacket', 290:'neighbors', 257:'corpus'}
MODELS = ('Both', 'Mean', 'Next')
ANIMALS = ('cat', 'dog', 'rabbit', 'horse', 'kitten', 'puppy', 'bunny', 'pony')
ORDER = np.array(list(permutations(range(4))))
ROUTES = {'Expanded':'Open both', 'Greedy':'Choose early', 'Stored':'Store four',
          'Retyped':'Read and rank', 'Told':'Given the half', 'RandomHalf':'Random half',
          'Uniform':'Random slot'}
DEFAULT = 'c876000bd54b0d25898a2d11f24f3a73ea5a172e39d18a5eaab7d5db66e60108'
EPS = 1e-9


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, name):
    require(np.allclose(x, y, rtol=0, atol=1e-12), name+' differs from the verified score')


def pack(x, dtype):
    return b64encode(np.ascontiguousarray(x, dtype=dtype).tobytes()).decode('ascii')


def pin_file(file, pin):
    require(re.fullmatch('[a-f0-9]{64}', pin), 'Expected a lowercase SHA256 digest')
    with file.open('rb') as f:
        actual = sha256()
        for block in iter(lambda:f.read(1 << 20), b''):
            actual.update(block)
    require(actual.hexdigest() == pin, f'Digest mismatch for {file.name}')
    return file


def folder(root, batch, n):
    if batch is not None:
        return Path(batch).expanduser()/str(n)/('001_'+RUNS[n])
    root = Path(root).expanduser()
    if root.name != 'llm-fundamentals' and not (root/f'exp_{n:05d}').is_dir():
        root = root/'llm-fundamentals'
    return root/f'exp_{n:05d}'/('001_'+RUNS[n])


def load(root, batch, pin):
    pins = {307:pin}
    paths, report, setup = {}, {}, {}
    for n in RUNS:
        d = paths[n] = folder(root, batch, n)
        p = pin_file(d/'verified.json', pins[n])
        report[n] = json.loads(p.read_bytes())
        require(json.loads((d/'scores.json').read_bytes()) == report[n], f'F{n} is not verified')
        setup[n] = json.loads(pin_file(d/'setup.json', report[n]['setup']).read_bytes())
        if n == 307:
            pins.update({m:setup[n][f'f{m}'] for m in (257, 290, 303)})
            obs = {x['group']:x for x in setup[n]['observations']}
            for key, minimum in dict(prior=6, orders=2016, known=4, stored=3, branches=3, erasure=3).items():
                require(obs[key]['value'] == 0 and obs[key]['count'] >= minimum, f'Failed F307 check {key}')
    for n in (290, 303):
        require(setup[n]['f257'] == pins[257], f'F{n} uses different subwords')
    require(setup[303]['f290'] == pins[290], 'F303 uses a different animal panel')
    for key in ('f263', 'f284', 'f289'):
        require(setup[303][key] == setup[307][key], 'Upstream data changed')
    for k in MODELS:
        require(setup[303]['frozen'][k] == setup[307]['frozen'][k], 'Model changed')
    return paths, report, setup, pins


def archive(paths, report, n, key):
    file = pin_file(paths[n]/(key+'.npz'), report[n]['raw'][key])
    return np.load(file, allow_pickle=False)


def check_ids(x, shape):
    require(x.shape == shape and x.dtype.kind in 'iu' and x.min() >= 0 and x.max() < 10000,
            'Expected ID array within the F257 vocabulary, shape '+str(shape))


def corpus(paths, report, setup):
    file = pin_file(paths[257]/'pieces.json', setup[257]['artifacts']['pieces.json'])
    vocab = json.loads(file.read_bytes())
    bank = [bytes.fromhex(x) for x in vocab]
    require(len(bank) == 10000 and all(bank), 'Expected the F257 vocabulary')
    with archive(paths, report, 290, 'panel') as f:
        rows, pos = f['ids'][0], f['pos']
        check_ids(rows, (336, 16))
        require(pos.shape == (336,) and pos.min() >= 0 and pos.max() < 16, 'Invalid marker positions')
        for i, (line, raw, at) in enumerate(zip(f['text'], rows, pos, strict=True)):
            require(b''.join(bank[j] for j in raw) == line.encode(), 'Rendered snippet differs from F290')
            require(bank[raw[at]].decode().strip() == ANIMALS[i%8], 'Wrong animal assignment')
    return vocab, rows, pos


def unit(wire, center):
    require(wire.dtype == np.uint8 and wire.shape[-1] == 1024, 'Expected FP16 packet bytes')
    x = np.ascontiguousarray(wire).view('<f2').astype('f8')-center
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.isfinite(x).all() and norm.min() > 0, 'Invalid centered key')
    return x/norm


def votes(sim):
    high = sim >= sim.max(-1, keepdims=True)-EPS
    return high/high.sum(-1, keepdims=True)


def routing(half, child, retyped, saved):
    """Destination slot is looked up only after ranking the actual physical order."""
    require(half.shape == (336, 24, 2) and child.shape == retyped.shape == (336, 24, 4),
            'Incomplete branch scores')
    require(saved.shape == (336, 4), 'Missing F303 scores')
    pos = np.argsort(ORDER, axis=1)[:, np.arange(336)%4].T
    row, order = np.indices(pos.shape)
    hop = votes(half)[row, order, pos//2]
    local = votes(child.reshape(336, 24, 2, 2))[row, order, pos//2, pos%2]
    return dict(Expanded=votes(child)[row, order, pos], Greedy=hop*local, Told=local,
                RandomHalf=local*.5, Uniform=np.full(pos.shape, .25),
                Retyped=votes(retyped)[row, order, pos],
                Stored=votes(saved)[row, np.arange(336)[:, None]%4]), hop


def check_episodes(x, rec, tag):
    require(x.shape == (336, 24), tag+' panel shape')
    rates = x.reshape(42, -1).mean(1)
    close(rates, rec['episodes'], tag)
    close(rates.mean(), rec['estimate'], tag)
    return rec['estimate']


def arm(paths, report, setup, name, rows, pos):
    stats = report[307]['arms'][name]
    with archive(paths, report, 307, name) as f:
        wire, center, center32 = f['query'][0], f['center16'], f['center32']
        require([sha256(x).hexdigest() for x in (center, center32)] == setup[307]['centers'][name],
                'Unexpected F307 calibration')
        q = unit(wire, center)
        def matrix(field, mean):
            table = unit(f[field][0], mean)
            return np.einsum('gsqd,gspkd->gsqpk', q, table).reshape(336, 24, -1)
        half, child, retyped = matrix('half', center32), matrix('child', center), matrix('retyped', center)
        opened = f['text'][0].reshape(84, 24, 4, 16)
    with archive(paths, report, 303, name) as f:
        require(np.array_equal(wire.reshape(336, 1024), f['wire'][:336]), 'F303 query packets differ')
        require(np.array_equal(f['center'], center), 'F303 center differs')
        separate = np.einsum('gsqd,gskd->gsqk', q, q[:, ::-1])
        close(separate, f['intact'], 'F303 cosines')
    with archive(paths, report, 303, name+'-read') as f:
        restored = f['decoded']
    check_ids(restored, (336, 16))
    check_ids(opened, (84, 24, 4, 16))
    scores, hop = routing(half, child, retyped, separate.reshape(336, 4))
    check_episodes(hop, stats['hop'], name+' half')
    rows_ix = np.arange(336)[:, None]
    target = rows_ix ^ 4
    slot = np.argsort(ORDER, axis=1)[:, np.arange(336)%4].T
    expected = rows[target]
    from_tree = opened[rows_ix//4, np.arange(24), slot] == expected
    from_stored = np.broadcast_to(restored[target] == expected, from_tree.shape)
    metrics = {}
    for route, credit in scores.items():
        reads = from_stored if route == 'Stored' else from_tree
        exact = reads.all(-1)
        marker = np.take_along_axis(reads, pos[target, None], axis=2)[..., 0]
        z = metrics[route] = {}
        for key, x in dict(address=credit, reading=exact, animal=marker,
                           joint=credit*exact, marker=credit*marker).items():
            z[key] = check_episodes(x, stats[route][key], name+' '+route+' '+key)
            if route == 'Stored' and key in ('address', 'joint', 'marker'):
                check_episodes(x, report[303]['returns'][name]['original'][key], 'F303 '+key)
        z['ci'] = {k:stats[route][k]['ci95'] for k in ('address', 'joint')}
    if name in ('Next', 'Mean'):
        with archive(paths, report, 290, name) as f:
            require(np.array_equal(wire.reshape(336, 1024), f['wire'][:336]), 'F290 query differs')
            close(separate, f['intact'], 'F290 cosines')
        with archive(paths, report, 290, 'detail') as f:
            companion = f['decoded']
            if name == 'Mean':
                require(np.array_equal(restored, companion), 'F290 detail and F303 Mean differ')
        intact = report[290]['views'][name]['full']['intact']
        companion_exact = (companion[target] == expected).all(-1)
        check_episodes(scores['Stored'], intact, 'F290 family score')
        check_episodes(scores['Stored']*companion_exact, intact['joint'], 'F290 companion return')
    return dict(scores=pack(np.concatenate([half, child, retyped], axis=-1), '<f8'),
                stored=pack(separate, '<f8'), text=pack(opened, '<u2'), singles=pack(restored, '<u2'),
                rates=metrics, hop=stats['hop']['estimate'], neutral=stats['neutral']['Expanded']['estimate'])


def collect(root, batch, pin):
    paths, report, setup, pins = load(root, batch, pin)
    require(report[307]['checks'] == dict(Expanded=True, Greedy=False)
            and report[307]['decision'] == 'success',
            'F307 decision changed. Review the guide before publishing.')
    vocab, rows, pos = corpus(paths, report, setup)
    models = {k:arm(paths, report, setup, k, rows, pos) for k in MODELS}
    return dict(arms=models, pins=pins, vocab=vocab, original=pack(rows, '<u2'), pos=pos.tolist(),
                animals=ANIMALS, order=ORDER.tolist(), routes=ROUTES,
                companion=report[290]['views']['Next']['full']['intact']['joint']['estimate'],
                pairs=report[307]['paired'], checks=report[307]['checks'])


def safe_json(data):
    text = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(',', ':'))
    return text.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')


STYLE = r"""
:root{color-scheme:light;--ink:#17293c;--deep:#142940;--sub:#465e70;--page:#f8f8f3;--paper:#fffefa;
 --line:#cdd8db;--sea:#00675e;--mist:#dff3eb;--blue:#365698;--rust:#96331c;--sky:#e2ebfe;--sand:#f9e8dc;
 --lemon:#f8e77d;--sans:"Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
 --serif:Charter,"Bitstream Charter",Georgia,serif;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.55 var(--sans);font-variant-numeric:tabular-nums}
html{scroll-padding-top:.9rem}
.frame{width:min(100% - clamp(2rem,8vw,7rem),66rem);margin-inline:auto}
header{background:var(--deep);color:#fbfcfa}
.top,.logo,.line,.heading,.mode,.presets,.queryhead,.tag,.status,footer,.legend{display:flex;align-items:center}
.top,.heading,.queryhead,footer,.line,.status{justify-content:space-between;gap:.5rem 1.1rem;flex-wrap:wrap}
.top{padding:1.1rem 0}
.logo{gap:.7rem;font-weight:750;font-size:1.07rem}
.seal{display:flex;gap:4px;transform:skewX(-12deg)}
.seal i{width:10px;height:22px;border-radius:2px;background:#93e5c7}
.seal i+i{background:var(--lemon)}
a{color:var(--sea);text-underline-offset:.2rem;text-decoration-thickness:1px}
a:hover,summary:hover{color:var(--rust)}
.top a{color:#d6f6ed;font-weight:670;font-size:.91rem}
.top a:hover{color:var(--lemon)}
:focus-visible{outline:3px solid #5285d4;outline-offset:3px;border-radius:.2rem;z-index:2}
.skip{position:absolute;left:-1000px;top:.4rem;background:white;padding:.75rem;z-index:10}
.skip:focus{left:1rem}
h1,h2,h3,p{margin:0}
h1,h2{font:normal clamp(2.2rem,5.2vw,4.05rem)/1.05 var(--serif);letter-spacing:-.035em;text-wrap:balance}
h2{font-size:clamp(1.8rem,3.45vw,2.45rem)}
h3{font-size:1.06rem;margin:1.25rem 0 .5rem}
p{max-width:78ch;margin:.6rem 0 .75rem}
.intro{padding:clamp(1.4rem,3vw,2rem) 0 .2rem}
.intro p{font-size:clamp(1.02rem,1.9vw,1.15rem);max-width:81ch;line-height:1.48}
.overline{font-size:.75rem;letter-spacing:.11em;text-transform:uppercase;font-weight:770;color:var(--sea);margin:0 0 .46rem}
.note,.small,.legend{font-size:.88rem;color:var(--sub);max-width:94ch}
.small{font-size:.81rem}
nav{display:flex;gap:.4rem 1.2rem;flex-wrap:wrap;font-size:.89rem;font-weight:650;padding:.3rem 0 1rem}
nav a{text-decoration:none}
nav a:hover{text-decoration:underline}
button,select{font:630 .95rem/1.32 var(--sans);color:var(--ink);background:var(--paper);
 padding:.47rem .6rem;min-height:2.72rem;border-radius:.47rem;cursor:pointer;border:1px solid #92a6ac;max-width:100%;min-width:0}
button:hover,select:hover{background:var(--mist);border-color:var(--sea)}
button[aria-pressed=true].pill{background:var(--sea);color:white;border-color:var(--sea)}
[hidden]{display:none!important}
.controls{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1.3fr) minmax(0,.94fr) minmax(0,1.32fr);
 gap:.6rem .9rem;align-items:end}
.controls label{display:grid;gap:.26rem;min-width:0;color:var(--sub);font-weight:680;font-size:.83rem}
.controls label select{width:100%}
.presets{gap:.25rem 1.2rem;flex-wrap:wrap;font-size:.89rem;margin:.82rem 0 1rem;font-weight:610}
.presets span{color:var(--sub);font-size:.84rem}
.presets a{padding:.18rem 0}
.query{background:var(--deep);padding:.9rem 1.15rem 1rem;border-radius:.7rem;color:white}
.queryhead{color:#9be7d4;font-size:.85rem;font-weight:680}
.queryhead a{color:white;font-size:.8rem}
.story{white-space:pre-wrap;overflow-wrap:anywhere;font:1.2rem/1.42 var(--serif);direction:ltr;unicode-bidi:plaintext}
.query .story{font-size:1.32rem;margin-top:.43rem}
mark .miss{background:none}
mark{background:#ffeb9c;color:var(--ink);border-radius:.13rem}
.mode{flex-wrap:wrap;gap:.5rem;margin:1.02rem 0 .45rem}
.mode button{flex:auto}
.mode button[aria-pressed=true] .number{color:white}
.number{font-family:var(--mono);margin-right:.4rem;color:var(--sub);font-size:.81rem}
.policy-row{display:flex;align-items:baseline;justify-content:space-between;gap:.2rem 1rem;flex-wrap:wrap;
 margin:.38rem 0 .76rem;color:var(--sub);font-size:.9rem}
#policy{max-width:74ch;margin:0}
#overall{font-size:.84rem;font-weight:620}
.tree{--stem:#91a4b0;--ht:1.35rem;--gap:1.1rem;--margin:.8rem}
.root{position:relative;color:var(--ink);font-weight:690;font-size:.92rem;margin:auto;background:#e6edf0;
 border-radius:2rem;width:max-content;max-width:100%;padding:.46rem 1.18rem;text-align:center}
.fork,.leaves{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:var(--gap);position:relative;padding-top:var(--ht)}
.fork::after,.leaves::after,.fork::before,.leaves::before{content:"";position:absolute;pointer-events:none}
.fork::before,.leaves::before{top:0;left:50%;height:calc(var(--ht)/2);border-left:2px solid var(--stem)}
.fork::after,.leaves::after{top:calc(var(--ht)/2);bottom:calc(100% - var(--ht));
 left:calc(25% - var(--gap)/4);right:calc(25% - var(--gap)/4);border:2px solid var(--stem);border-bottom:none;
 border-radius:.48rem .48rem 0 0}
.branch{padding:var(--margin);padding-top:.67rem;border:1px solid var(--line);background:#eef2ef;border-radius:.75rem}
.branch.toprank{background:#e0f2ed;border-color:#589f90}
.branch.pass{background:#f1f0eb}
.halfhead{display:flex;justify-content:space-between;align-items:center;gap:.35rem;flex-wrap:wrap;
 font-weight:680;font-size:.89rem;color:#384f62}
.halfhead .measure{font-weight:600}
.halfhead span{min-width:0}
.measure{font-family:var(--mono);font-weight:640;font-size:.91rem}
.leaves{--gap:.72rem;--ht:1.1rem;margin-top:.12rem}
.leaf{display:grid;grid-template-columns:1fr;grid-template-rows:auto auto 1fr;position:relative;align-content:start;
 text-align:left;border-color:#a2b3b7;gap:.18rem;padding:.57rem .66rem .65rem;min-height:6.25rem}
.leaf .kind{font:1.42rem/1.1 var(--serif);letter-spacing:-.012em;overflow-wrap:anywhere;display:block}
.leaf .line{gap:.1rem .38rem}
.leaf .tag{align-self:end;display:block;font-size:.8rem;font-weight:620;line-height:1.22}
.leaf .id{font:600 .78rem/1 var(--mono);color:var(--sub)}
.leaf.target{background:#fff4cb;border-color:#c1a246}
.leaf.chosen{background:var(--sea);color:white;border-color:var(--sea)}
.leaf.chosen .id{color:#c9f3e5}
.leaf.pass:not(.target){color:var(--sub);border-style:dashed}
.leaf[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:2px}
.leaf:focus-visible{outline:3px solid #5285d4;outline-offset:3px}
.leaf:hover{border-color:var(--deep);box-shadow:0 0 0 1px var(--deep)}
.tree.separate .fork,.tree.separate .leaves{padding-top:0}
.tree.separate .branch{border:none;background:none;padding:0}
.tree.separate .fork,.tree.separate .leaves{--gap:.72rem}
.tree.separate .fork{margin-top:.8rem}
.tree.separate .fork::after,.tree.separate .fork::before,.tree.separate .leaves::after,
.tree.separate .leaves::before,.tree.separate .halfhead{display:none}
.status{margin:.87rem 0 .55rem;padding:.82rem 1.05rem;border-radius:.65rem;background:var(--mist);color:#113f37}
.status .text{flex:1;min-width:min(100%,22rem)}
.status.error{background:var(--sand);color:#6d321e}
.status.soft{background:#fff0ca;color:#624e23}
.status strong,.status span{display:block}
.status span{font-size:.9rem;margin-top:.15rem}
.status button{font-size:.9rem}
#scores-note{margin:0;font-size:.84rem;color:var(--sub);max-width:100%}
.section{padding:clamp(1.6rem,3.8vw,2.6rem) 0;border-top:1px solid var(--line)}
#case{margin-bottom:1.5rem}
.heading{margin-bottom:.85rem}
.sheet{background:var(--paper);border:1px solid var(--line);border-radius:.73rem;overflow:hidden}
.compare{display:grid;grid-template-columns:10.8rem 1fr;align-items:center;border-bottom:1px solid var(--line);
 padding:.84rem 1.1rem;gap:1.2rem;min-width:0}
.compare:last-child{border:0}
.compare:first-child{background:#edf1f7}
.compare.current{background:#e8f3ee}
.compare>div{min-width:0}
.compare b,.compare span.label{display:block;font-size:.9rem}
.compare .small{display:block;font:.8rem/1.5 var(--mono);color:var(--sub)}
.miss{background:#fae0ca;color:#863217;text-decoration:underline dashed 1.2px;text-underline-offset:.16rem}
summary{font-weight:690;cursor:pointer;padding:.47rem .1rem;color:var(--sea)}
details{margin:.45rem 0 .3rem}
details[open]>summary{margin-bottom:.55rem}
table{width:100%;table-layout:fixed;border-collapse:collapse;overflow-wrap:anywhere}
thead{text-align:left;font-size:.82rem;background:#e5edee;color:var(--sub)}
th,td{padding:.62rem .77rem;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}
tbody tr:last-child th,tbody tr:last-child td{border:none}
td{font-size:.91rem}
.token-table th:first-child{width:2.8rem}
.token-table tbody td{font:1.01rem/1.42 var(--serif)}
.token-table small{display:block;font:.76rem/1.35 var(--mono);color:var(--sub)}
.token-table .changed{background:#fae7d8}
.orders{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:.45rem;margin:.38rem 0 .8rem}
.orders button{border:1px solid #abc1bd;padding:.44rem .14rem;font-size:.89rem}
.orders button[aria-pressed=true]{outline:2px solid var(--ink);outline-offset:1px}
.orders button:focus-visible{outline:3px solid var(--blue)}
.win{background:var(--mist);color:var(--sea)}
.loss{background:var(--sand);color:var(--rust)}
.partial{background:#fff1bb;color:#594313}
.tie{background:var(--sky);color:var(--blue)}
.legend{gap:.45rem 1.1rem;flex-wrap:wrap}
.legend b{padding:.15rem .32rem;border-radius:.3rem}
.rates tbody th{font-size:.92rem;font-weight:660}
.rates tbody tr.active{background:#eaf4f1}
.rates th:first-child{width:26%}
.rates td{font-family:var(--mono);font-size:.92rem}
.bar{display:block;margin-top:.3rem;background:#dce6e9;border-radius:2px;height:6px}
.bar i{display:block;height:100%;background:var(--sea);border-radius:2px}
td:nth-child(3) .bar i{background:#4266a3}
td:nth-child(4) .bar i{background:#a35c27}
.rates .divider{border-top:2px solid #a8bbbd}
.numbers{background:#eaf1ee;border-radius:.68rem;padding:1rem 1.1rem;margin:1.05rem 0}
.records{list-style:none;padding:0;font:normal .83rem/1.6 var(--mono)}
.records li{margin:.58rem 0}
code{font-family:var(--mono);overflow-wrap:anywhere}
footer{font-size:.9rem;padding:1rem 0 2rem;border-top:1px solid var(--line)}
@media(max-width:800px){
 .controls{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
 .orders{grid-template-columns:repeat(6,minmax(0,1fr))}
 .mode{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .tree{--gap:.7rem;--margin:.58rem}
 .leaves{--gap:.5rem}
 .leaf{padding:.57rem .46rem}
}
@media(max-width:635px){
 .leaves{grid-template-columns:1fr;padding-top:.42rem}
 .leaves::before,.leaves::after{display:none}
 .halfhead{display:grid;justify-items:start;gap:.1rem}
 .compare{grid-template-columns:1fr;padding:.72rem .84rem;gap:.32rem}
 .compare .line-label{display:flex;align-items:baseline;justify-content:space-between;gap:.45rem;flex-wrap:wrap}
 .leaf{min-height:5.84rem}
 .leaf .kind{font-size:1.24rem}
 .leaf .tag{font-size:.75rem}
 .query .story{font-size:1.2rem}
 .story{font-size:1.1rem}
 .query,.status{padding:.75rem .8rem}
 .status .text{min-width:100%}
 .queryhead,.mode button{font-size:.86rem}
 .orders button{font-size:.79rem}
 table th,table td{padding:.5rem .38rem;font-size:.78rem}
 .rates tbody th,.rates td{font-size:.79rem}
 .token-table th:first-child{width:1.55rem}
 .token-table tbody td{font-size:.88rem}
 .tree.separate .fork{--gap:.52rem}
 .controls select{font-size:.9rem}
}
@media(max-width:375px){
 .controls{gap:.46rem .55rem}
 .controls select{font-size:.82rem;padding-left:.3rem;padding-right:.1rem}
 .mode .number{display:none}
 .tree{--gap:.5rem;--margin:.44rem}
 .measure{font-size:.8rem}
 .presets{gap:.15rem .85rem}
 .rates tbody th,.rates td{font-size:.73rem}
 .rates th,.rates td{padding:.5rem .25rem}
}
@media print{.live,.skip,nav,footer a{display:none!important}header{color:var(--ink);background:white}}
"""


def pct(x):
    return f'{x*100:.2f}%'


def effect(record):
    lo, hi = record['ci95']
    return f'{100*record["estimate"]:+.2f} points [95% interval {100*lo:+.2f} to {100*hi:+.2f}]'.replace('-', '−')


def bars(arm):
    def bar(rate):
        require(0 <= rate <= 1, 'Invalid return rate')
        return f'<td>{pct(rate)}<span class="bar" aria-hidden="true"><i style="width:{pct(rate)}"></i></span></td>'
    out = []
    for tag, title in ROUTES.items():
        data = arm['rates'][tag]
        cells = ''.join(bar(data[key]) for key in ('address', 'joint', 'marker'))
        row_class = 'divider' if tag == 'Told' else ''
        out.append(f'<tr class="{row_class}" data-strategy="{tag}"><th scope="row">{title}</th>{cells}</tr>')
    return ''.join(out)


def static(payload):
    both = payload['arms']['Both']
    next_key = payload['arms']['Next']['rates']['Stored']
    a, b, c = [both['rates'][k] for k in ('Expanded', 'Greedy', 'Stored')]
    pairs = payload['pairs']
    records = ''.join(f'<li>F{n} · {RUNS[n]}<br><code>{escape(pin)}</code></li>'
                      for n, pin in payload['pins'].items())
    return f"""
<section class="section" id="findings" aria-labelledby="aggregate-title">
 <div class="overline">All 42 sets · both directions · every order</div>
 <h2 id="aggregate-title">Finding a match and keeping the words</h2>
 <p>Each search starts with four alternatives. A match means choosing the fragment
 about the related animal. Exact return also requires recovering every one of its 16 token IDs.
 Animal return checks only the animal ID at its original position, again requiring a match.</p>
 <div class="line"><h3 id="score-label">F289 Both</h3>
 <label class="live small">Compare model <select id="score-model" aria-label="Model for the aggregate scores"></select></label></div>
 <div class="sheet">
 <table class="rates" aria-labelledby="score-label"><thead><tr><th scope="col">Route</th>
 <th scope="col">Match</th><th scope="col">Exact return</th><th scope="col">Animal return</th></tr></thead>
 <tbody id="results">{bars(both)}</tbody></table>
 </div>
 <p id="hop-note" class="note">Both chose the right half {pct(both['hop'])} of the time. Replacing the
 animals on both sides with “pet” brought its open-both match rate down to {pct(both['neutral'])}.</p>
 <details><summary>What the extra comparisons mean</summary>
 <p>“Given the half” supplies the correct side before ranking the two snippets inside.
 “Random half” tosses a fair coin for the side, then ranks the two snippets.
 “Random slot” guesses among all four. All three use text recovered from the single root.</p>
 <p>“Read and rank” opens all four children, turns each recovered text back into
 a 16-token summary and compares those new summaries. We still score the first text recovery.</p>
 <p id="bounds" class="live note"></p></details>
 <h3>When should the reader decide?</h3>
 <p>With <strong>F289 Both</strong>, opening both halves found the related animal on
 {pct(a["address"])} of attempts. Choosing a half first reached {pct(b["address"])}.
 Early choice saves one expansion. It still computes four similarities, two for the
 halves and two for the remaining snippets. We simulated both search strategies without timing them. Opening both halves met
 the study’s success criteria. Early choice fell short of the 30% exact return threshold.</p>
 <p>Storing the four original summaries separately gave a similar match rate
 ({pct(c["address"])}). It preserved the full answer more often.
 Exact returns rose from {pct(a["joint"])} to {pct(c["joint"])}.
 Keeping four summaries costs 4,096 bytes. A single root costs 1,024 bytes.
 These sizes exclude model weights and temporary search keys.
 Storing all 64 original token IDs directly at 14 bits each takes only 112 bytes.</p>
 <details><summary>How large were the paired differences for Both?</summary>
 <ul>
 <li>Choosing early minus opening both, match rate<br><strong>{effect(pairs['Greedy']['Expanded_address'])}</strong></li>
 <li>Choosing early minus opening both, exact return<br><strong>{effect(pairs['Greedy']['Expanded_joint'])}</strong></li>
 <li>Opening both minus four stored summaries, match rate<br><strong>{effect(pairs['Expanded']['Stored_address'])}</strong></li>
 <li>Opening both minus four stored summaries, exact return<br><strong>{effect(pairs['Expanded']['Stored_joint'])}</strong></li></ul>
 <p class="note">We average the 24 orders and eight queries in each set before resampling
 42 whole sets, stratified by which side has an early animal word, 5,000 times. The 8,064 decisions per route
 come from 336 distinct questions. Reordering creates no new independent stories.</p></details>
 <h3>What is inside these models?</h3>
 <p><strong>Both</strong> learned to pair stories with short descriptions while continuing to
 read its own new messages and those from its predecessor. <strong>Mean</strong> is that
 predecessor, trained to reconstruct text. <strong>Next</strong> learned to match a passage
 with what follows. Both and Next apply a learned projection before comparing the summaries.</p>
 <p class="numbers">In F290, Next matched {pct(next_key["address"])} of the original queries.
 A separate Mean reader, with its own stored messages, returned the exact matching text on
 {pct(payload["companion"])} of attempts. F303 used the very same Next rankings and opened
 Next’s own messages. Exact returns fell to {pct(next_key["joint"])}.
 The reader can recognize a related fragment even after losing its exact words.</p>
 <p>F307 joined the four candidates from F303 into one artificial passage before predicting
 the branches. Each search already has the correct set of four. These results concern
 four familiar word pairs across short TinyStories fragments. The animal word alone
 may explain much of the match. Broader semantic understanding remains an open question.</p>
 <details id="sources"><summary>Verified sources and scoring</summary>
 <p>The words come from F257 token IDs. F290 supplies the original snippets, F303 supplies
 the four independent messages and F307 supplies the merged tree. The page replays
 recorded scores and text locally. It makes no network requests and loads no model.</p>
 <p>One 64-token passage becomes one stored summary. We discard the 64 input tokens
 and all intermediate summaries. The reader predicts the two halves from that single
 message, then predicts two shorter summaries inside each half. It decodes each of the
 four independently. The query decides which text to return and never changes the words
 the reader recovered. The half scores test a comparison between different lengths
 that the model never practiced directly.</p>
 <p>We center each key on validation examples, then compare directions using cosine
 similarity. Higher scores win. The scores use no animal labels or answer positions.
 Ties within 10⁻⁹ split credit at each choice. Scores on screen are rounded.
 The experiments used open examples, and the closed test stayed sealed.</p>
 <p class="small">SHA256 of each verified record</p><ul class="records">{records}</ul></details>
</section>"""


PAGE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · Search inside a summary</title>
<style>__STYLE__</style>
<noscript><style>.live{display:none!important}</style></noscript></head>
<body><a class="skip" href="#findings">Skip to results</a>
<header id="top"><div class="frame top"><div class="logo"><span class="seal" aria-hidden="true"><i></i><i></i></span>TinyStories</div>
<a href="index.html">← Study index</a></div></header>
<main class="frame">
<div class="intro">
 <div class="overline">Searching a tree · F303 and F307</div>
 <h1>A dog, a puppy and four stories</h1>
 <p>One story mentions a dog. Four other fragments share a single summary.
 Can a reader find the one about a puppy and recover its words?</p>
</div>
<nav aria-label="On this page"><a class="live" href="#case">Try a search</a>
<a class="live" href="#compare">Read the result</a><a class="live" href="#orders-section">Change the order</a>
<a href="#findings">All results ↓</a></nav>
<noscript><p>Enable JavaScript to inspect individual searches. The verified results are below.</p></noscript>
<section class="live" id="case" aria-label="Search inside the four stories">
 <div class="controls">
 <label>Story set<select id="group"></select></label>
 <label>Query and target<select id="pair"></select></label>
 <label>Order<select id="order"></select></label>
 <label>Model<select id="model"></select></label>
 </div>
 <div class="presets" id="examples">
 <span>Examples</span>
 <a href="#case?m=Both&amp;r=129&amp;o=0&amp;p=Greedy">Wrong branch</a>
 <a href="#case?m=Both&amp;r=32&amp;o=1&amp;p=Expanded">Kitten becomes “branch”</a>
 <a href="#case?m=Both&amp;r=22&amp;o=4&amp;p=Greedy">Early choice wins</a>
 <a href="#case?m=Both&amp;r=7&amp;o=2&amp;p=Expanded">Order matters</a>
 <a href="#case?m=Next&amp;r=129&amp;o=0&amp;p=Expanded">Lost words</a>
 </div>
 <div class="query">
 <div class="queryhead"><span id="query-label"></span><a id="bookmark" href="#case">Link to this example</a></div>
 <div id="query" class="story"></div>
 </div>
 <div class="mode" role="group" aria-label="How to search">
 <button class="pill" data-method="Expanded"><span class="number">01</span>Open both</button>
 <button class="pill" data-method="Greedy"><span class="number">02</span>Choose early</button>
 <button class="pill" data-method="Stored"><span class="number">03</span>Store four</button>
 <button class="pill" data-method="Retyped"><span class="number">04</span>Read and rank</button>
 </div>
 <div class="policy-row"><p id="policy"></p><a id="overall" href="#findings"></a></div>
 <div class="tree" id="tree">
 <div class="root" id="root"></div>
 <div class="fork" id="fork"></div>
 </div>
 <div class="status" id="status">
 <div class="text" role="status" aria-live="polite" aria-atomic="true"><strong id="verdict"></strong><span id="explain"></span></div>
 <button id="alternate"></button></div>
 <p id="scores-note">Higher cosine wins. These labels show the animals in the original fragments.
 Select a slot to inspect its recovered words below.</p>
</section>
<section class="live section" id="compare" aria-labelledby="inside">
 <div class="heading"><h2 id="inside"></h2><button id="focus-slot">Show target</button></div>
 <p id="inspect-note" class="note"></p>
 <div class="sheet">
 <div class="compare"><div class="line-label"><b>Original</b><span class="small">F290 · 16 tokens</span></div>
 <div id="original" class="story"></div></div>
 <div class="compare" id="tree-line"><div class="line-label"><b>From one root</b><span class="small" id="root-count"></span></div>
 <div id="recovered" class="story"></div></div>
 <div class="compare" id="stored-line"><div class="line-label"><b>Stored separately</b><span class="small" id="single-count"></span></div>
 <div id="separate" class="story"></div></div>
 <div class="compare" id="companion-line" hidden><div class="line-label"><b>F290 Mean reader</b>
 <span class="small" id="companion-count"></span></div>
 <div id="companion" class="story"></div></div>
 </div>
 <p class="note" id="companion-note" hidden>F290 paired Next’s search with a separate Mean reader.
 Mean read its own additional 1,024-byte message for this slot.
 Choose “Store four” to use exactly F290’s Next ranking.</p>
 <p class="note">Yellow marks the animal’s original position. <span class="miss">Underlining</span>
 shows changed tokens. Fragments can start or end in the middle of a sentence.</p>
 <details id="token-details"><summary>Compare all 16 token IDs</summary>
 <div class="sheet"><table class="token-table" aria-label="Subword comparison">
 <thead><tr><th scope="col">#</th><th scope="col">Original</th><th scope="col">One root</th><th scope="col">Separate</th></tr></thead>
 <tbody id="token-body"></tbody></table></div>
 <p class="note">A dot stands for a space. A replacement character can indicate a partial
 UTF-8 sequence when displaying a single token.</p></details>
 <a href="#case">Back to the tree ↑</a>
</section>
<section class="live section" id="orders-section" aria-labelledby="orders-title">
 <h2 id="orders-title">Same stories, different order</h2>
 <p id="stability"></p>
 <div class="orders" id="orders" role="group" aria-label="All 24 arrangements"></div>
 <div class="legend"><span><b class="win">✓</b> Match and exact text</span>
 <span><b class="partial">~</b> Match with errors</span><span><b class="loss">×</b> Miss</span>
 <span id="tie-legend"><b class="tie">≈</b> Tie</span></div>
 <p class="note">Select any order to rearrange the four fragments and see its recorded outcome.
 Returning to the same order always shows the same predictions.</p>
 <a id="back" href="#case">View this order in the tree ↑</a>
</section>
__STATIC__
</main>
<footer class="frame"><a href="index.html">← Study index</a><a href="#top">Top ↑</a></footer>
<script id="records" type="application/json">__DATA__</script>
<script>__SCRIPT__</script>
</body></html>"""


SCRIPT = r"""
(() => {
'use strict';
const D = JSON.parse(document.getElementById('records').textContent);
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const range = n => Array.from({length:n}, (_,i) => i);
const elem = (tag, className, text) => {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
};
const set = (id, text) => { $(id).textContent = text; };
const pressed = (e, active) => e.setAttribute('aria-pressed', String(active));
const shown = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(3);
const percent = x => (100*x).toFixed(2)+'%';
const fmt = x => Number.isInteger(x) ? String(x) : x.toFixed(2);
const title = s => s[0].toUpperCase()+s.slice(1);
const armNames = {Both:'F289 Both',Mean:'F263 Mean',Next:'F284 Next'};
const policies = {
  Expanded:'Rank all four predicted snippets. The half scores are shown for comparison only.',
  Greedy:'Compare the halves first. Open only the higher scoring half, then choose between its two snippets.',
  Stored:'Keep each snippet as its own summary. Rank the four original summaries directly.',
  Retyped:'Recover the words from each predicted snippet, summarize those words again and rank the new summaries.'
};
const halves = ['Left','Right'];
const initial = {m:'Both',r:129,o:0,p:'Expanded',s:null};
let state = {...initial};

function unpack(raw, bytes) {
  const data = Uint8Array.from(atob(raw), c => c.charCodeAt(0));
  const view = new DataView(data.buffer);
  if (bytes === 2) return Uint16Array.from({length:data.length/2}, (_,i) => view.getUint16(2*i,true));
  return Float64Array.from({length:data.length/8}, (_,i) => view.getFloat64(8*i,true));
}
const original = unpack(D.original,2);
for (const a of Object.values(D.arms)) {
  for (const k of ['text','singles','scores','stored']) a[k] = unpack(a[k],k === 'text' || k === 'singles' ? 2 : 8);
}
const pieces = D.vocab.map(h => Uint8Array.from(h.match(/../g), k => parseInt(k,16)));
const animal = row => D.animals[row%8];
const rowText = (ids,row) => ids.subarray(16*row,16*row+16);
const lookup = (r,o,k) => (r^4) - r%4 + D.order[o][k];
const display = (row,word) => 'Slot '+(row+1)+' · '+word;
const marker = row => D.pos[row];
const same = (a,b) => a.reduce((n,t,i) => n+Number(t === b[i]),0);

function story(id,original,restored,at) {
  const node = $(id);
  node.replaceChildren();
  const reader = new TextDecoder('utf-8',{ignoreBOM:true});
  restored.forEach((t,i) => {
    const part = reader.decode(pieces[t],{stream:i+1<restored.length});
    const leading = i === at ? part.match(/^\s*(?=\S)/) : null;
    const n = leading ? leading[0].length : 0;
    if (n) node.append(document.createTextNode(part.slice(0,n)));
    const text = elem('span', t === original[i] ? '' : 'miss',part.slice(n));
    if (i === at) {
      const mark = elem('mark');
      mark.append(text);
      node.append(mark);
    } else node.append(text);
  });
}
function table(orig,tree,alone,at) {
  const node = $('token-body');
  node.replaceChildren();
  const reader = new TextDecoder('utf-8',{ignoreBOM:true});
  orig.forEach((t,i) => {
    const tr = elem('tr');
    const th = elem('th','',i+1);
    th.scope = 'row';
    tr.append(th);
    for (const j of [t,tree[i],alone[i]]) {
      const td = elem('td',t === j ? '' : 'changed');
      const word = reader.decode(pieces[j]).replace(/ /g,'·').replace(/\n/g,'↵').replace(/\t/g,'⇥');
      td.append(elem(i === at ? 'mark' : 'span','',word),elem('small','',j));
      tr.append(td);
    }
    node.append(tr);
  });
}
function votes(scores) {
  const max = Math.max(...scores);
  const best = scores.map(v => Number(v >= max-1e-9));
  const n = best.reduce((a,b) => a+b,0);
  return best.map(v => v/n);
}
function readSlot(m,r,o,k) {
  const a = D.arms[m], dest = lookup(r,o,k);
  const raw = rowText(original,dest);
  const tree = rowText(a.text,(Math.floor(r/4)*24+o)*4+k);
  const alone = rowText(a.singles,dest);
  return {raw,tree,alone,dest};
}
function evaluate(m,r,o,p) {
  const a = D.arms[m];
  const saved = p === 'Stored', early = p === 'Greedy';
  const base = (r*24+o)*10;
  const half = Array.from(a.scores.subarray(base,base+2));
  const start = base + (p === 'Retyped' ? 6 : 2);
  const leaf = saved ? D.order[o].map(f => a.stored[r*4+f]) : Array.from(a.scores.subarray(start,start+4));
  const upper = votes(half);
  const lower = [votes(leaf.slice(0,2)),votes(leaf.slice(2))];
  const weights = early ? leaf.map((v,k) => upper[k>>1]*lower[k>>1][k%2]) : votes(leaf);
  const best = weights.indexOf(Math.max(...weights));
  const target = D.order[o].indexOf(r%4);
  const {raw,tree,alone} = readSlot(m,r,o,best);
  const count = same(raw,saved ? alone : tree);
  const hit = weights[target];
  const tie = weights.filter(x => x > 0).length > 1;
  const wanted = readSlot(m,r,o,target);
  const joint = same(wanted.raw,saved ? wanted.alone : wanted.tree) === 16 ? hit : 0;
  return {saved,early,half,leaf,upper,weights,best,target,count,hit,joint,tie};
}

const cards = range(2).map(h => {
  const box = elem('div','branch');
  const head = elem('div','halfhead');
  const label = elem('span','',halves[h]+' · 32 tokens');
  const score = elem('span','measure');
  head.append(label,score);
  const leaves = elem('div','leaves');
  const children = range(2).map(j => {
    const k = h*2+j;
    const b = elem('button','leaf');
    b.setAttribute('aria-controls','compare');
    const line = elem('span','line');
    const number = elem('span','id','Slot '+(k+1));
    const sim = elem('span','measure');
    line.append(number,sim);
    const name = elem('span','kind'), tag = elem('span','tag');
    b.append(line,name,tag);
    b.onclick = () => change({s:k});
    leaves.append(b);
    return {b,sim,name,tag,k};
  });
  box.append(head,leaves);
  $('fork').append(box);
  return {box,head,score,children};
});
function tree(x,k) {
  const {m,r,o,p} = state;
  $('tree').classList.toggle('separate',x.saved);
  set('root', x.saved ? 'Four roots · 16 tokens each · 4,096 bytes' : 'One root · 64 tokens · 1,024 bytes');
  set('policy', policies[p]);
  const rates = D.arms[m].rates[p];
  set('overall','All sets · '+percent(rates.address)+' match · '+percent(rates.joint)+' exact');
  cards.forEach(({box,score,children},h) => {
    const skip = x.early && x.upper[h] === 0;
    box.classList.toggle('pass',skip);
    box.classList.toggle('toprank',x.early && !skip);
    score.textContent = shown(x.half[h]);
    score.title = x.half[h].toPrecision(12);
    for (const {b,sim,name,tag,k:j} of children) {
      const word = animal(lookup(r,o,j));
      const chosen = x.weights[j] > 0;
      const target = x.target === j;
      b.classList.toggle('chosen',chosen);
      b.classList.toggle('target',target);
      b.classList.toggle('pass',skip);
      pressed(b,j === k);
      sim.textContent = skip ? '—' : shown(x.leaf[j]);
      sim.title = skip ? 'Skipped with an early choice' : x.leaf[j].toPrecision(12);
      name.textContent = word;
      const labels = [];
      if (chosen) labels.push(x.tie ? 'Tied' : 'Chosen');
      if (target) labels.push('Target');
      if (skip) labels.push('Skipped');
      tag.textContent = labels.join(' · ') || 'Inspect';
      b.setAttribute('aria-label',display(j,word)+' · '+sim.textContent+' · '+tag.textContent);
    }
  });
  const guess = animal(lookup(r,o,x.best)), want = animal(r^4);
  let verdict = '', note = '';
  if (x.tie) {
    verdict = 'Tie · '+percent(x.hit)+' match credit';
    note = 'The score splits ties at each choice. We show a slot with the largest share.';
  } else if (!x.hit) {
    verdict = 'Miss · '+guess+' instead of '+want;
    if (x.early && (x.best>>1) !== (x.target>>1)) {
      note = 'The first decision excluded the '+want+' fragment before either child could compete.';
    } else {
      note = 'The '+want+' fragment is in slot '+(x.target+1)+'. The reader chose slot '+(x.best+1)+'.';
    }
  } else {
    verdict = x.joint === 1 ? 'Match · all 16 tokens preserved' : 'Match · '+x.count+' of 16 tokens preserved';
    const {dest,tree,alone,raw} = readSlot(m,r,o,x.best), at = marker(dest);
    const lost = (x.saved ? alone : tree)[at] !== raw[at];
    if (lost) note = 'The reader found the right story. It failed to recover “'+want+'” at its original position.';
    else if (x.count < 16) note = 'The word “'+want+'” survived. Other details changed during recovery.';
    else if (p === 'Expanded' && x.upper[x.target>>1] === 0) note = 'The strongest snippet was in the lower scoring half. An early choice would have missed it.';
    else if (x.early && evaluate(m,r,o,'Expanded').hit === 0) note = 'The chosen half excluded a higher scoring distractor from the other branch.';
    else note = 'The reader found the '+want+' fragment and returned its exact text.';
  }
  $('status').className = 'status'+(x.hit === 0 ? ' error' : x.joint < 1 ? ' soft' : '');
  set('verdict',verdict);
  set('explain',note);
  const alternate = p === 'Expanded' ? 'Greedy' : 'Expanded';
  set('alternate','Try “'+D.routes[alternate]+'”');
  $('alternate').onclick = () => change({p:alternate});
}

function details(x,k) {
  const {m,r,o} = state;
  const {raw,tree,alone,dest} = readSlot(m,r,o,k);
  const at = marker(dest);
  set('inside',display(k,title(animal(dest))));
  const isTarget = k === x.target;
  const other = isTarget ? x.best : x.target;
  $('focus-slot').hidden = other === k;
  $('focus-slot').textContent = (isTarget ? 'Show choice' : 'Show target')+' · slot '+(other+1);
  $('focus-slot').onclick = () => change({s:other});
  let label = 'Inspecting a different fragment.';
  if (x.weights[k] > 0) label = x.tie ? 'One of the tied choices.' : 'The reader chose this slot.';
  if (x.early && x.upper[k>>1] === 0) label = 'This slot was skipped. Its recorded recovery is shown for comparison.';
  if (isTarget) label += ' This is the intended answer.';
  set('inspect-note',label+' The green row shows the selected storage method.');
  story('original',raw,raw,at);
  story('recovered',raw,tree,at);
  story('separate',raw,alone,at);
  set('root-count',same(raw,tree)+'/16 unchanged');
  set('single-count',same(raw,alone)+'/16 unchanged');
  $('tree-line').classList.toggle('current',!x.saved);
  $('stored-line').classList.toggle('current',x.saved);
  const companion = rowText(D.arms.Mean.singles,dest);
  $('companion-line').hidden = $('companion-note').hidden = m !== 'Next';
  story('companion',raw,companion,at);
  set('companion-count',same(raw,companion)+'/16 unchanged');
  table(raw,tree,alone,at);
}
const orderButtons = range(24).map(o => {
  const button = elem('button');
  button.onclick = () => change({o});
  $('orders').append(button);
  return button;
});
function stability() {
  const {m,r,o,p} = state;
  let hit = 0, joint = 0, ties = false;
  orderButtons.forEach((b,j) => {
    const x = evaluate(m,r,j,p);
    hit += x.hit;
    joint += x.joint;
    ties ||= x.tie;
    b.className = x.tie ? 'tie' : !x.hit ? 'loss' : x.joint ? 'win' : 'partial';
    const [sign,note] = {tie:['≈','Tie'],loss:['×','Miss'],win:['✓','Match and exact text'],partial:['~','Match with errors']}[b.className];
    b.textContent = (j+1)+' '+sign;
    b.title = range(4).map(i => animal(lookup(r,j,i))).join(' · ');
    b.setAttribute('aria-label','Order '+(j+1)+' · '+note+' · '+b.title);
    pressed(b,o === j);
  });
  $('tie-legend').hidden = !ties;
  set('stability',armNames[m]+' · '+D.routes[p]+' found the '+animal(r^4)+' fragment in '+fmt(hit)+
      ' of 24 orders. Exact returns occurred in '+fmt(joint)+' of 24.'+
      (p === 'Stored' ? ' The four separate summaries stay the same when rearranged.' : ' Each order produced its own root.')+
      (ties ? ' Credit splits at ties.' : ''));
}
function totals() {
  const {m,p} = state, a = D.arms[m];
  set('score-label',armNames[m]);
  all('#results tr').forEach(tr => {
    const method = tr.dataset.strategy;
    const row = a.rates[method];
    tr.classList.toggle('active',p === method);
    ['address','joint','marker'].forEach((key,i) => {
      const td = tr.cells[i+1];
      const rate = percent(row[key]);
      td.firstChild.nodeValue = rate;
      td.querySelector('i').style.width = rate;
    });
  });
  set('hop-note',armNames[m]+' chose the correct half '+percent(a.hop)+' of the time. With “pet” in place of each animal on both sides, opening both halves matched '+percent(a.neutral)+' of queries.');
  const ci = a.rates[p].ci;
  set('bounds',armNames[m]+' · '+D.routes[p]+' · 95% intervals across whole sets. Matches range from '+
      ci.address.map(percent).join(' to ')+', exact returns from '+ci.joint.map(percent).join(' to ')+'.');
}
function render() {
  const {m,r,o,p,s} = state;
  $('group').value = Math.floor(r/8);
  $('pair').value = r%8;
  $('order').value = o;
  $('model').value = $('score-model').value = m;
  const params = new URLSearchParams({m,r,o,p});
  if (s !== null) params.set('s',s);
  $('bookmark').href = '#case?'+params.toString();
  all('button[data-method]').forEach(b => pressed(b,b.dataset.method === p));
  set('query-label','Query · '+animal(r)+'   →   Find '+animal(r^4));
  const raw = rowText(original,r);
  story('query',raw,raw,marker(r));
  const result = evaluate(m,r,o,p);
  const slot = s === null ? result.best : s;
  tree(result,slot);
  details(result,slot);
  stability();
  totals();
}
function change(part) {
  state = {...state,s:null,...part};
  render();
}
function select(id,items,fn) {
  const menu = $(id);
  for (const [value,text] of items) menu.add(new Option(text,String(value)));
  menu.onchange = () => fn(menu.value);
}
select('group',range(42).map(i => [i,(i+1)+' of 42']),g => change({r:8*Number(g)+state.r%8}));
select('pair',range(8).map(i => [i,animal(i)+' → '+animal(i^4)]),i => change({r:8*Math.floor(state.r/8)+Number(i)}));
select('order',range(24).map(i => [i,(i+1)+' of 24']),o => change({o:Number(o)}));
for (const id of ['model','score-model']) select(id,Object.entries(armNames),m => change({m}));
all('button[data-method]').forEach(b => { b.onclick = () => change({p:b.dataset.method}); });

function restore(hash) {
  if (!hash.startsWith('#case?')) return false;
  const params = new URLSearchParams(hash.slice(6));
  const pick = (key,obj) => Object.keys(obj).includes(params.get(key)) ? params.get(key) : initial[key];
  const num = (key,n) => {
    const raw = params.get(key);
    return raw !== null && /^\d{1,3}$/.test(raw) && Number(raw)<n ? Number(raw) : initial[key];
  };
  change({m:pick('m',armNames),r:num('r',336),o:num('o',24),p:pick('p',policies),s:num('s',4)});
  $('case').scrollIntoView({block:'start'});
  return true;
}
all('#examples a, #bookmark').forEach(a => a.addEventListener('click',event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
  if (location.hash === a.hash) {
    event.preventDefault();
    restore(a.hash);
  }
}));
window.addEventListener('hashchange',() => restore(location.hash));
if (!restore(location.hash)) render();
})();
"""


def render(payload):
    return (PAGE.replace('__STYLE__', STYLE).replace('__STATIC__', static(payload))
            .replace('__SCRIPT__', SCRIPT).replace('__DATA__', safe_json(payload)))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--data', type=Path, default=Path.home()/'data/research',
                        help='Published data root, or its llm-fundamentals directory')
    source.add_argument('--batch', type=Path, help='Read verified scratch runs by number')
    parser.add_argument('--pin', default=DEFAULT, help='SHA256 of F307 verified.json')
    parser.add_argument('-o', '--output', type=Path, required=True, help='Standalone .html file')
    args = parser.parse_args(argv)
    out = args.output.expanduser()
    if out.suffix.lower() != '.html':
        parser.error('Output must be an .html file')
    try:
        page = render(collect(args.data, args.batch, args.pin))
    except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
        parser.error(str(error))
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = NamedTemporaryFile('w', dir=out.parent, encoding='utf-8', delete=False)
    path = Path(temp.name)
    try:
        with temp:
            temp.write(page)
        path.chmod(0o644)
        path.replace(out)
    finally:
        path.unlink(missing_ok=True)
    print(f'{out} · {out.stat().st_size:,} bytes · F307 {args.pin}')


if __name__ == '__main__':
    main()
