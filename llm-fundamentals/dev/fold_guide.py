"""Build an offline guide to the frozen Fold128 and immutable-tree experiments.

Standard library only (Python 3.10+). This reads verified JSON and the pinned
F235 stopped setup. It never loads a model or checkpoint. Serve the result from disk or under the data root.
Relative evidence links work on both. Missing experiments remain visibly pending.

    python3 -B fold_guide.py --data ~/data/research -o ~/data/research/2026-12-29-fold/index.html
    python3 -B fold_guide.py --batch /tmp/ftree-1229 -o /tmp/ftree-1229/guide/index.html
    python3 -B fold_guide.py --run 233=rerun/001_depth --pin 233=SHA256 --require 233 -o view.html

An explicit --run overrides the input path. Additional experiments may specify
--run N=path --title N="New test" to appear in the evidence list. Their verified
files must use this campaign's setup and score digest conventions.
"""
from argparse import ArgumentParser
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

DATA = Path.home()/'data/research'
STARTS = ('1461','1462')
RUNS = {
    227: ('place','Move both mentions later'),
    228: ('scatter','Scatter fresh stories across 32 pages'),
    229: ('forest','Replay branch choices on saved attention'),
    230: ('canopy','Replace age bands with a fixed tree'),
    231: ('tune','Continue Dense and Fold128 training'),
    232: ('stream','Measure single-byte streaming'),
    233: ('depth','Restore exact layers one at a time'),
    234: ('window','Spend the same budget on a wider window'),
    235: ('deep','Hide the full name from every direct read'),
    236: ('paths','Search the last layer’s archived keys'),
    237: ('archive','Retain merged children on the host'),
}
PINS = {
    227:'dfea49d5816aefb3aac95004a2c3e4d4c922db07995649704af10bef760d211b',
    228:'fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489',
    229:'9211bb61db7ba598011cc9374abd53db830351ec724d3006b5ccddc1cb139e67',
    230:'b39ab33e11def190b178b7fd32e654ec1157f955126cb549259f7fa403a45573',
    231:'4a622785b78c3162c655d9dce97f1f72e27efd1a5aa1217bdedfe8dc8d0d5bbc',
    232:'113c1f5172b192a3e3bcbcba37fbd7db5efe8c8fb70415f52c7890e01dc4ff15',
    233:'489e48bf41e74891550ec300cd16c8a79bb5b082501a53b72bd97592a28b88d1',
    234:'1868e6708816231a718e78af333bcfc5e0d2b9c8fa410f754a87a91e2f03c81f',
    236:'8f26450e88df712f67b6f2a47709a2ec0362b8aaa3cc1cfb025cfa1dc26bd4ae',
    237:'a789245d08f5ddc5b51a607ebfbc803166e933e46054d9d2c642982899f24cdc',
}
STOPPED = '3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def verified(folder,pin=None):
    """Read one complete result. Never promote an unverified scores file."""
    file = folder/'verified.json'
    if not file.is_file():
        return None
    raw = file.read_bytes()
    sha = sha256(raw).hexdigest()
    data = json.loads(raw)
    require(pin is None or sha==pin,f'{file} differs from its pinned digest')
    require(data['setup']==digest(folder/'setup.json'),f'{file} setup hash mismatch')
    require(digest(folder/'scores.json')==data.get('saved',sha),f'{file} scores hash mismatch')
    return data,sha


def ranges(count):
    """Active Recent groups after count retirements. Older children are archived separately."""
    if not isinstance(count,int) or count<0:
        raise ValueError(count)
    live = []
    archive = []
    for i in range(count):
        live.append((i,1))
        if (i+1).bit_count()==1:
            continue
        for k,((a,w),(b,v)) in enumerate(zip(live,live[1:])):
            if w==v and a%(w*2)==0:
                archive.extend([(a,w),(b,v)])
                live[k:k+2] = [(a,w*2)]
                break
        require(len(live)==(i+1).bit_length(),'incorrect active count')
    return dict(live=live,archive=archive)


def score(row,gap=None):
    """Recount strict paired preferences before displaying any ratio."""
    cell = row[gap] if gap else row
    items = row['scores']
    if gap:
        require(len(items)==256,'expected two sets of 128 pairs')
        items = items[:128] if gap=='medium' else items[128:]
    n = len(items)
    require(n and cell['n']==n,'candidate denominator mismatch')
    require(all(math.isfinite(x) for matrix in items for pair in matrix for x in pair),'invalid cost')
    wins = sum(a>b and d>c for ((a,b),(c,d)) in items)
    require(wins==cell['both'],'candidate decision mismatch')
    return [wins,n]


def pair_rows(data):
    return {s:{a:{g:score(item,g) for g in ('medium','far')}
               for a,item in data['results'][s].items()} for s in STARTS}


def extract(number,d):
    """Keep only plot values and denominators. No stories or checkpoint contents in the page."""
    if number in (227,228,230,234):
        cases = pair_rows(d)
        for s,row in cases.items():
            for arm,entry in row.items():
                original = d['results'][s][arm]
                if 'text' in original:
                    entry['loss'] = original['text']['bpb']
                if number==230:
                    entry['speed'] = d['timings'][s]['summary'][arm]['speedup']
        if number==234:
            cases['covered'] = len(d['groups']['far']['single_first'])
        return cases
    if number==229:
        result = {}
        for s in STARTS:
            case = d['cases']['report-'+s]
            result[s] = {a:case['arms'][a]['errors']['late'] for a in ('Roots','Mass3','Recent3')}
            result[s]['n'] = case['counts']['late']
        return result
    if number==231:
        return {s:{step:{a:dict(loss=r['text']['bpb'],**{p:{g:score(r[p],g) for g in ('medium','far')}
                             for p in ('shift','scatter')}) for a,r in arms.items()}
                   for step,arms in d['results'][s].items()} for s in STARTS}
    if number==232:
        clock = d['clock']['summary']
        return dict(ratio=clock['gain'],**{a:dict(us=clock[a]['us'],
                         mib=d['records'][a]['counts']['kv']/2**20,
                         delta=d['records'][a]['max']) for a in ('Dense','Recent')})
    if number==233:
        parts = pair_rows(d)
        for s,arms in parts.items():
            for arm,r in arms.items():
                row = d['results'][s][arm]
                detail = d['analysis'][s]['arms'][arm]
                r.update(loss=row['text']['bpb'],slots=row['slots'],rescue=detail['net'],
                         older=detail['groups']['older'],ci=detail['far']['ci'])
        return parts
    if number in (235,236):
        result = {s:{a:dict(far=score(r),bits=r['correct_bits']) for a,r in d['results'][s].items()}
                  for s in STARTS}
        if number==236:
            for s,items in result.items():
                for arm,measurements in items.items():
                    row=d['results'][s][arm]
                    pooled=row['base_pooled']
                    measurements.update(pooled=[pooled['both'],pooled['count']],ci=row['vs']['Base']['ci'])
                    if 'cost' in row:
                        cost=row['cost']
                        measurements.update(dots=cost['dots']/cost['heads'],padded=cost['padded']/cost['heads'],
                                            heads=cost['heads'],queries=cost['queries'])
        return result
    if number==237:
        clock = d['clock']['summary']
        return dict(host=d['checks']['metrics']['host']/2**20,ratio=clock['ratio'],
                    **{k:clock[k]['median'] for k in ('leaf','path','gather','read')})
    return {}


def example(data,stories):
    """Find one illustrative jointly rescued case. Never count this selection as extra evidence."""
    for i,row in enumerate(stories[128:],128):
        sample = {}
        for s in STARTS:
            sample[s] = {a:r['scores'][i] for a,r in data['results'][s].items()}
        def win(s,a):
            ((x,y),(w,z)) = sample[s][a]
            return x>y and z>w
        if all(win(s,'DDDD') and win(s,'FFFD') and not win(s,'FFFF') for s in STARTS):
            require(all(n.isascii() and n.isalpha() for n in row['pair']),'invalid candidate')
            return dict(names=row['pair'],gap=row['gap'],story=i-127,raw=sample)
    return None


def collect(data=DATA,batch=None,runs=None,pins=None,titles=None,required=()):
    runs,titles = runs or {},titles or {}
    known = dict(PINS)
    known.update(pins or {})
    source,plots = [],{}
    docs = {}
    root = data if data.name=='llm-fundamentals' or any(data.glob('exp_00*')) else data/'llm-fundamentals'
    for n in sorted(set(RUNS)|set(runs)):
        key,title = RUNS.get(n,('',f'Study {n}'))
        path = root/f'exp_{n:05}'/('001_'+key)
        if batch:
            staged = batch/str(n)/('001_'+key)
            if (staged/'verified.json').is_file() or (n==235 and (staged/'setup.json').is_file()):
                path = staged
        path = runs.get(n,path)
        record = dict(id=n,title=titles.get(n,title))
        available = verified(path,known.get(n))
        if available:
            d,sha = available
            docs[n] = path
            plots[n] = extract(n,d)
            record.update(sha=sha,file=path/'verified.json',
                          verdict=d.get('decision',d.get('summary',{}).get('decision','verified')))
        elif n==235 and (path/'setup.json').is_file():
            # This is a pinned stopped setup. Do not admit arbitrary setup-only data.
            file = path/'setup.json'
            require(digest(file)==STOPPED,'F235 stopped setup differs from the pinned record')
            setup = json.loads(file.read_bytes())
            plots[n] = {s:dict(Dense=dict(far=score(setup['dense'][s]))) for s in STARTS}
            require(any(plots[n][s]['Dense']['far'][0]<48 for s in STARTS),'F235 gate was expected to fail')
            plots['stopped'] = True
            record.update(sha=STOPPED,file=file,verdict='blocked at setup')
        source.append(record)
    missing = set(required)-set(docs)
    require(not missing,f'Unverified experiments {sorted(missing)}')
    for left,right in ((227,230),(228,234)):
        if left in docs and right in docs:
            for seed in STARTS:
                for a in ('Dense','Fold128'):
                    for gap in ('medium','far'):
                        require(plots[left][seed][a][gap]==plots[right][seed][a][gap],
                                f'F{left} and F{right} disagree on {a} control counts')
    if 233 in docs and 228 in docs:
        setup = json.loads((docs[233]/'setup.json').read_bytes())
        require(setup['f228']==digest(docs[228]/'verified.json'),'F233 uses a different F228 fixture')
        stories = json.loads((docs[228]/'setup.json').read_bytes())['rows']
        plots['example'] = example(json.loads((docs[233]/'verified.json').read_bytes()),stories)
    plots['cover'] = [ranges(i) for i in range(17)]
    return plots,source


def index(source,base):
    out = []
    for record in source:
        title = escape(record['title'])
        status = '<span class="pending">Awaiting verification</span>'
        if 'sha' in record:
            url = quote(os.path.relpath(record['file'].absolute(),start=base.absolute()))
            sha = record['sha']
            verdict = escape(str(record['verdict']))
            status = (f'<a href="{url}" title="SHA-256 {sha}">{verdict} ↗</a>'
                      f'<code title="{sha}">{sha[:12]}</code>')
        out.append(f'<li><b>F{record["id"]}</b><span>{title}</span><div>{status}</div></li>')
    return ''.join(out)


STYLE = r"""
:root{
 --paper:#f7f6ef;--surface:#fffefa;--line:#d5ddd5;--ink:#122f35;--aux:#516864;
 --sea:#067060;--mist:#c8eddd;--pale:#e3f3eb;--tangerine:#a84825;--sand:#f7deca;
 --slab:#102f35;--moon:#bfdfd8;--accent:#cdf49b;--gold:#ffd49c;
 --sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
 --mono:ui-monospace,"SFMono-Regular",Consolas,"Liberation Mono",monospace;
 --serif:Georgia,"Times New Roman",serif;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:88px}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans);font-variant-numeric:tabular-nums}
a{color:var(--sea);text-underline-offset:4px}
a:hover{text-decoration-thickness:2px}
a:focus-visible,button:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #ab6117;outline-offset:3px}
button,input{font:inherit;color:inherit;cursor:pointer}
button{background:transparent;border:1px solid var(--line);padding:9px 14px;border-radius:8px;
 font-size:.86rem;line-height:1.25;font-weight:650;min-height:40px}
button:not(:disabled):hover{border-color:var(--sea)}
button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
button:disabled{opacity:.5;cursor:default}
input[type=range]{accent-color:var(--sea);width:100%;min-height:34px;margin:0}
p,h1,h2,h3,h4,ul,figure{margin:0}
p+p{margin-top:.7em}
p{max-width:72ch}
small,.small{font-size:.84rem;line-height:1.5;color:var(--aux)}
strong{font-weight:700}
em{font-family:var(--serif);font-weight:400}
h1,h2{font-family:var(--serif);font-weight:400;line-height:1.04;letter-spacing:-.042em;text-wrap:balance}
h1{font-size:clamp(3rem,5.7vw,5.1rem)}
h2{font-size:clamp(2rem,3.95vw,3.3rem)}
h3{font-size:1.16rem;line-height:1.32;letter-spacing:-.025em}
code,.code,.eyebrow,.index b{font-family:var(--mono);font-size:.8rem}
.eyebrow{text-transform:uppercase;font-size:.74rem;letter-spacing:.085em;font-weight:650;color:var(--sea)}
.wrap{width:min(1130px,92vw);margin:auto}
.top{position:sticky;top:0;z-index:8;background:var(--paper);border-bottom:1px solid var(--line)}
.top .wrap,.actions,.between,.brand,nav,.legend,.line,.choice{display:flex;align-items:center;gap:10px}
.top .wrap,.between{justify-content:space-between}
.top .wrap{min-height:68px}
.brand{font-size:1rem;font-weight:720;color:var(--ink);letter-spacing:-.04em;text-decoration:none}
.brand svg{width:29px;height:31px}
nav{gap:19px}
nav a{font-size:.84rem;color:var(--ink);text-decoration:none}
nav a:hover{text-decoration:underline}
.choice,.actions,.between{flex-wrap:wrap}
.choice{gap:5px}
.smallchoice{padding:3px;border:1px solid var(--line);border-radius:10px;gap:2px}
.smallchoice button{min-height:32px;border-color:transparent;padding:5px 10px;border-radius:6px}
.smallchoice button:not([aria-pressed=true]):hover{background:var(--pale)}
.hero{display:grid;grid-template-columns:1.05fr 1fr;align-items:center;gap:6%;padding:58px 0 54px}
.hero h1{margin:15px 0 20px}
.hero .intro{font-size:1.1rem;line-height:1.55;max-width:42ch;color:var(--aux)}
.hero .intro b{color:var(--ink)}
.hero .jump{margin-top:22px;font-size:.91rem;font-weight:bold}
.sample{background:var(--slab);color:var(--surface);padding:28px 30px;border-radius:20px;
 box-shadow:0 8px 0 #c9dece;position:relative;overflow:hidden}
.sample .eyebrow{color:var(--accent)}
.sample .small{color:var(--moon);font-size:.81rem}
.sample button{border:1px solid #6e9796;font-size:1rem;min-width:73px}
.sample button[aria-pressed=true]{color:var(--ink);background:var(--accent);border-color:var(--accent)}
.sample button:focus-visible{outline-color:var(--gold)}
.gap{display:flex;align-items:center;text-align:center;color:var(--moon);font:12px var(--mono);gap:10px;margin:20px 0}
.gap:before,.gap:after{content:"";flex:1;height:16px;background:repeating-linear-gradient(90deg,#507877 0 2px,transparent 2px 6px)}
.response{display:grid;grid-template-columns:1.08fr 1fr;gap:12px;align-items:center;padding:15px 0;border-top:1px solid #375c60}
.response>div+div{text-align:right}
.response strong{display:block;font:1.98rem/1.05 var(--serif)}
.good{color:var(--accent)}
.bad{color:var(--gold)}
.examplefoot{border-top:1px solid #375c60;padding-top:12px}
section{padding:58px 0;border-top:1px solid var(--line)}
.section-head{display:grid;grid-template-columns:1fr .8fr;gap:6%;align-items:end;margin-bottom:26px}
.section-head p{color:var(--aux);font-size:1rem}
.section-head .eyebrow{margin-bottom:11px;display:block}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:17px;padding:26px}
.panel+.panel,.space{margin-top:18px}.cols .panel+.panel{margin-top:0}
.split,.cols{display:grid;gap:18px;grid-template-columns:repeat(2,minmax(0,1fr))}
.split{grid-template-columns:1.45fr 1fr}
.line{flex-wrap:wrap}
.stack{display:grid;gap:16px;align-content:start;min-width:0}
.hint,.tip{background:var(--pale);color:var(--ink);font-size:.92rem;border-radius:11px;padding:15px 18px}
.tip{background:var(--sand)}
.hint strong,.tip strong{display:block;margin-bottom:3px}
.empty{border:1px dashed var(--line);padding:24px;color:var(--aux);border-radius:13px}
[hidden]{display:none!important}
.layers{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:14px 0}
.layer{background:var(--pale);padding:14px 6px;text-align:center;border-radius:10px;color:var(--sea)}
.layer.full{background:var(--slab);color:var(--surface)}
.layer small{color:inherit;display:block;font:11px var(--mono);letter-spacing:.04em;margin-bottom:6px}
.layer b{font-size:.94rem}
.layers svg{width:90%;max-width:75px;display:block;margin:2px auto 7px}
.big{font:2.85rem/1 var(--serif);letter-spacing:-.04em}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin:18px 0;padding:17px 0;
 border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.stat strong{display:block;font:1.92rem/1.2 var(--serif);letter-spacing:-.04em}
.stat small{display:block;font-size:.78rem}
.bar{display:grid;grid-template-columns:105px 1fr 62px;align-items:center;font-size:.86rem;gap:10px;min-height:33px}
.bar>b{text-align:right}
.rail{background:#e7ece6;border-radius:4px;height:13px;position:relative}
.rail>i{height:100%;display:block;background:var(--sea);border-radius:4px}
.rail.reference>i{background:#668686}
.rail.highlight>i{background:var(--tangerine)}
.rail.focus>i{background:var(--ink)}
.limit{position:absolute;top:-4px;height:21px;width:0;border-left:2px solid #1d3435}
.bar .sel{color:var(--sea);font-weight:700}
.note{margin-top:16px;font-size:.87rem;color:var(--aux)}
"""
STYLE += r"""
.legend{gap:10px 18px;flex-wrap:wrap;color:var(--aux);font-size:.8rem}
.legend i{display:inline-block;width:12px;height:12px;background:var(--sea);border-radius:3px;margin-right:6px;vertical-align:-1px}
.legend i.archive{background:var(--sand);border:1px solid #bf774c}
.legend i.exact{background:#9bcbc1}
.legend i.faded{background:white;border:1px dashed #758580}
.legend i.orange{background:var(--tangerine)}
.strip{display:flex;gap:3px;align-items:stretch;height:33px;margin-top:4px}
.strip>span{min-width:0;background:#e8eee8;color:#4b635d;border-radius:5px;
 font:12px var(--mono);display:flex;align-items:center;justify-content:center}
.strip .live{background:var(--sea);color:white}
.strip .arch{background:var(--sand);color:#7b3213;border:1px solid #d69060}
.strip .gone{background:transparent;border:1px dashed #889a98;color:#687c78}
.strip .exact{background:#b9e4db;color:var(--ink)}
.strip .blank{background:transparent}
.strip .curr{background:linear-gradient(90deg,var(--ink) var(--filled),#ecf0ea var(--filled));border:1px solid var(--ink)}
.strip .latest{box-shadow:inset 0 0 0 2px var(--slab),inset 0 0 0 4px #cdefa4}
.path-strip .strip{margin-top:5px;height:29px}
.path-strip .strip>span{flex:1;border:1px solid #d4dfd5;font:13px var(--mono);letter-spacing:.12em}
.path-strip .strip>.chose{background:var(--ink);color:white}
.path-strip .strip>.read{background:var(--sand);color:var(--tangerine)}
.path-strip>span{display:block;margin-top:12px}
.forest{display:grid;grid-template-columns:64px 1fr;align-items:center;margin:12px 0}
.forest>b{font:12px var(--mono);color:var(--aux);padding-top:4px}
.forest .strip{height:35px}
.forest .strip:last-child{height:20px}
.strip.numbers span{background:none;color:var(--aux);font-size:11px}
.archive-info{background:#ecefe5;border-radius:13px;padding:20px}
.archive-info .stats{margin:12px 0}
.chart{margin-top:10px;width:100%;display:block}
.chart text{font:12px var(--mono);fill:var(--aux)}
.chart text.dark{fill:var(--ink);font-weight:700}
.chart .grid{stroke:var(--line)}
.chart .value{font:600 12px var(--sans)}
.facts{border-collapse:collapse;width:100%;font-size:.88rem;text-align:right}
.facts th,.facts td{padding:9px 4px;border-bottom:1px solid var(--line)}
.facts th{font-size:.81rem;color:var(--aux)}
.facts tr>:first-child{text-align:left}
.facts tr.active{background:var(--pale)}
.index{padding:0;list-style:none}
.index li{padding:14px 0;border-bottom:1px solid var(--line);display:grid;
 grid-template-columns:61px 1fr auto;gap:10px;align-items:center}
.index b{color:var(--aux)}
.index a,.pending{font-size:.86rem}
.index li div{display:flex;gap:16px;align-items:center}
.index code{color:var(--aux);font-size:.72rem}
.pending{color:var(--aux)}
details{margin-top:15px}
summary{cursor:pointer;color:var(--sea);font-weight:670;font-size:.9rem}
details p{color:var(--aux);font-size:.91rem;margin:9px 0}
footer{padding:22px 0 40px;border-top:1px solid var(--line);font-size:.82rem;color:var(--aux)}
@media(max-width:930px){nav{gap:10px}nav a{font-size:.78rem}.hero{gap:4%}.sample{padding:23px}
 .split{grid-template-columns:1.2fr 1fr}.panel{padding:19px}.stat strong{font-size:1.7rem}}
@media(max-width:820px){
 nav{display:none}.hero,.section-head,.split,.cols{grid-template-columns:1fr;gap:20px}
 .hero{padding:38px 0 42px}.hero h1{max-width:16ch;font-size:clamp(2.9rem,9vw,4.3rem)}
 .hero .intro{max-width:62ch;font-size:1rem}.hero .jump{display:none}
 .section-head{gap:14px;margin-bottom:20px}section{padding:39px 0}
 .panel{padding:22px}.top .wrap{min-height:58px}.index code{display:none}}
@media(max-width:520px){
 .wrap{width:92vw}.top .smallchoice button{min-height:34px}
 .brand{font-size:.92rem;gap:6px}.brand svg{width:23px}.intro{font-size:.97rem}
 .top .actions{gap:4px}.top .small{font-size:.78rem}
 .hero{padding:28px 0 37px}.hero h1{margin:9px 0 15px}
 .panel,.sample{padding:16px}.sample{border-radius:16px}.response{padding:12px 0}
 .sample .small{font-size:.76rem}.eyebrow{font-size:.69rem}.gap{margin:15px 0}
 button{padding:9px 10px;font-size:.81rem}.bar{grid-template-columns:78px 1fr 56px;gap:7px;font-size:.8rem}
 .stat strong{font-size:1.48rem}.stat small{font-size:.73rem}.stats{gap:9px}
 .forest{grid-template-columns:42px 1fr}.forest>b{font-size:10px}
 .strip{gap:2px}.strip span,.strip.numbers span{font-size:10px}
 .archive-info{padding:14px}.legend{font-size:.76rem;gap:8px}.hint,.tip{padding:13px;font-size:.87rem}
 .index li{grid-template-columns:40px 1fr;gap:3px 8px;font-size:.92rem}
 .index div{grid-column:2}.index code{display:inline;font-size:.68rem}.layer b{font-size:.77rem}
 .layer small{font-size:.63rem}.layer{padding:10px 1px}.layers{gap:4px}
 .facts{font-size:.79rem}.facts th{font-size:.73rem}.facts th,.facts td{padding:8px 2px}
 .chart text{font-size:14px}.chart .value{font-size:13px}
}
@media(max-width:370px){.top .small{display:none}.hero h1{font-size:2.46rem}
 .stats{gap:6px}.stat strong{font-size:1.22rem}.stat small{font-size:.69rem}
 .forest{grid-template-columns:32px 1fr}.forest>b{font-size:9px}
 .sample button{min-width:55px}.panel{padding:12px}.headercode{display:none}
 .legend{font-size:.69rem}.bar{grid-template-columns:70px 1fr 52px;font-size:.76rem}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{.top{position:static}.hero,.panel,figure{break-inside:avoid}
 .strip, .sample,.layer,.rail{print-color-adjust:exact}nav{display:none}}
"""

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Where did the name go? · Long memory</title>
<style>__STYLE__</style></head>
<body id="top">
<header class="top"><div class="wrap">
<a class="brand" href="#top">
<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 25H29M3 21V16H10V21M16 21V16H29V21M6.5 14V8H22.5V14M14.5 8V3"
 stroke="#067060" stroke-width="2.5" fill="none"/><circle fill="#aa4425" cx="14.5" cy="3" r="3"/></svg>
Long memory</a>
<nav aria-label="Sections"><a href="#layers">Layers</a><a href="#pages">Pages</a>
<a href="#tests">Recall</a><a href="#training">Training</a><a href="#evidence">Evidence</a></nav>
<div class="actions"><span class="small">Seed</span><div class="choice smallchoice" role="group" aria-label="Model seed">
<button data-set="seed" data-v="1461">1461</button><button data-set="seed" data-v="1462">1462</button></div></div>
</div></header>
<main class="wrap">
<div class="hero">
<div>
<div class="eyebrow">TinyStories · 8,192 bytes · F227–237</div>
<h1>Where did the name go?</h1>
<p class="intro" id="lede">We asked a four-layer Transformer to carry one name across a long story while compressing its past.</p>
<p class="jump"><a href="#layers">Change the last layer ↓</a></p>
</div>
<div class="sample" id="sample">
<div class="between"><span class="eyebrow">Change the first name</span>
<div class="choice" id="spellings" role="group" aria-label="First spelling"></div></div>
<div class="gap" id="gap"></div>
<div id="responses" aria-live="polite"></div>
<p class="small examplefoot" id="examplefoot"></p></div>
</div>

<section id="layers">
<div class="section-head"><div><span class="eyebrow">01 / Intervention · F233</span>
<h2>Give one layer the full story.</h2></div>
<p>Choose where to restore full attention. Every setting starts with the same weights for the selected seed.
A story earns one point only if the reader prefers the matching name for <b>both</b> earlier spellings.</p></div>
<div id="layerlab">
<div class="panel">
<div class="between"><h3>Full attention in</h3>
<div class="choice" role="group" aria-label="Which layers use full attention?">
<button data-set="arm" data-v="FFFF">None</button><button data-set="arm" data-v="DFFF">1</button>
<button data-set="arm" data-v="FDFF">2</button><button data-set="arm" data-v="FFDF">3</button>
<button data-set="arm" data-v="FFFD">4</button><button data-set="arm" data-v="DDDF">1–3</button>
<button data-set="arm" data-v="DDDD">All</button>
</div></div>
<div class="split space">
<div>
<div class="layers" id="model"></div>
<div class="stats" id="layerstats" aria-live="polite"></div>
<p class="small">One token here is one byte. Fold128 averages older keys and values into 128 groups per age band. Dense reads each past position separately. Even one Dense layer makes a full pass quadratic.</p></div>
<div class="stack">
<h3>Far names <span class="small">· 640+ intervening bytes</span></h3>
<div id="layerbars"></div>
<div class="hint" id="finding"></div>
</div></div>
<details><summary>What counts as a recovery?</summary>
<p>First give the reader one earlier spelling and compare both complete second names by summing the log probabilities of their bytes. Repeat with the other spelling. The cost in bits is lower for a more likely answer. This is a forced choice between two names.</p>
<p>Net recovery is the increase in far wins over all-Fold128 divided by the gap from all-Fold128 to Dense.
A reader can recover old wins and gain new ones. We also checked 128 medium stories with gaps of 256–511 bytes. Ordinary loss averages 32 passages of 8,192 bytes. A lower loss means better next-byte prediction.</p>
<p id="layerextra"></p></details>
</div></div>
<div class="panel space" id="pathlab">
<div class="between"><h3>What if the last layer opens just a few paths?</h3>
<span class="eyebrow">F236 · Same 128 far stories</span></div>
<div class="split space"><div>
<p class="small">Switch to Recent, a tree that keeps its children available. In layer four, each head ranks summary keys and follows a limited number of paths toward the original entries. Choose the search budget per head.</p>
<div class="choice space" role="group" aria-label="Number of opened paths">
<button data-set="budget" data-v="Base">None</button><button data-set="budget" data-v="Key4">4</button>
<button data-set="budget" data-v="Key16">16</button><button data-set="budget" data-v="Key32">32</button>
<button data-set="budget" data-v="Full">Full read</button></div>
<div id="pathstats" class="stats" aria-live="polite"></div>
<div id="patheffect" class="hint"></div>
</div>
<div class="archive-info">
<div class="between"><h3>One example path</h3><small>Illustration</small></div>
<div class="path-strip">
<span class="small">The query favors the right child first.</span>
<div class="strip"><span class="chose">ABCDEFGH</span></div>
<div class="strip"><span>ABCD</span><span class="chose">EFGH</span></div>
<div class="strip"><span style="flex:2">ABCD</span><span style="flex:1" class="chose">EF</span><span style="flex:1">GH</span></div>
<div class="strip"><span style="flex:4">ABCD</span><span style="flex:1" class="read">E</span><span style="flex:1" class="read">F</span><span style="flex:2">GH</span></div>
</div>
<p class="note">Each split replaces the parent with both children. The bottom row counts each byte once. E and F are now individual entries. ABCD and GH remain averages.</p>
</div></div>
<details><summary>How much work does search add?</summary>
<p id="pathcost"></p><p>The first three layers process the entire prompt with Recent. The last layer evaluates only the queries needed to score the names. No timing result follows from these counts. The registered comparison used 32 paths. Four and 16 are additional checks.</p></details>
</div>
</section>

<section id="pages">
<div class="section-head"><div><span class="eyebrow">02 / Streaming · F230, F232, F237</span><h2>What happens when one more byte arrives?</h2></div>
<p><b>Recent</b> builds a tree from fixed pages. It keeps the newest bytes exact and combines older pages on a schedule. Existing summaries stay unchanged. Fold128 uses a different grouping that moves with the window.</p></div>
<div class="panel">
<div class="between">
<h3>Retired pages <span id="nlabel" class="code"></span></h3>
<div class="choice" role="group" aria-label="Retired pages">
<button data-set="retired" data-v="7">7</button><button data-set="retired" data-v="8">8</button>
<button data-set="retired" data-v="9">9</button><button data-set="retired" data-v="11">11</button></div></div>
<input type="range" id="retired" min="0" max="16" step="1" value="8" aria-label="Number of retired pages">
<div class="split">
<div class="stack">
<div class="between"><span class="small">Earlier → later</span><div class="choice smallchoice" role="group" aria-label="Archive mode">
<button data-set="archive" data-v="on">Keep children</button><button data-set="archive" data-v="off">Discard</button>
</div></div>
<div id="forest" class="forest" aria-label="Stored groups by size"></div>
<div class="legend"><span><i></i>Active</span><span id="storagekey"></span><span class="small">One leaf = 128 bytes</span></div>
<div id="mergenote" class="hint" aria-live="polite"></div>
</div>
<div class="archive-info">
<div class="between"><h3>Exact window</h3>
<div class="choice smallchoice" role="group" aria-label="Which layer’s window?">
<button data-set="layer" data-v="1">1–3</button><button data-set="layer" data-v="4">4</button>
</div></div>
<div id="exactbar" class="space"></div>
<label class="small" for="byte">Current page <b id="bytelabel"></b></label>
<input id="byte" type="range" min="1" max="128" value="37" aria-label="Current byte on page">
<p id="exactnote" class="small"></p>
<div class="stats" id="pagestats"></div>
<p class="small">This layer only. Each byte produces a key and a value in every attention head. An active page and an archived page each hold 128 positions, or 0.25 MiB in FP32.</p>
</div></div>
<details><summary>How can 256 entries fit into 128?</summary>
<p>Join two neighboring pages. Average adjacent pairs of keys, and do the same for values. A parent still stores 128 entries in order. If one entry represents <em>c</em> bytes, add <em>log(c)</em> to its attention score to preserve multiplicity. Similar values at different positions keep different addresses.</p>
<p>With <em>n</em> retired pages, Recent uses the number of binary digits in <em>n</em> active groups, or zero for no history. There is at most one sibling merge per retired page in each layer. This gives logarithmic live history and O(n log n) attention over a stream at fixed width. Preserving children separately costs linear storage. Reading every old entry for every query would bring back quadratic work.</p></details>
</div>
<div class="cols space"><div class="panel" id="stream"></div><div class="panel" id="backing"></div></div>
</section>

<section id="tests">
<div class="section-head"><div><span class="eyebrow">03 / Recall · F227–230, F234–236</span><h2>How far away is the evidence?</h2></div>
<p>Each comparison uses the same stories for all readers. The tests vary placement and sometimes the stories themselves. A difference between tests cannot isolate position alone.</p></div>
<div class="panel">
<div class="between">
<div class="choice" id="probes" role="group" aria-label="Question">
<button data-set="probe" data-v="shift">Shifted</button><button data-set="probe" data-v="scatter">Scattered</button>
<button data-set="probe" data-v="deep">Beyond the window</button><button data-set="probe" data-v="paths">Reopen keys</button></div>
<div class="choice smallchoice" id="recallgaps" role="group" aria-label="Recall distance">
<button data-set="gap" data-v="medium">Medium</button><button data-set="gap" data-v="far">Far</button></div></div>
<div class="split space"><div>
<h3 id="recalltitle"></h3><div id="recallbars" class="space" aria-live="polite"></div>
<p class="note" id="recallnote"></p></div>
<div class="archive-info stack" id="context"></div></div>
<details><summary>What does each policy see?</summary>
<p><b>Dense</b> reads all past keys. <b>Fold64</b> and <b>Fold128</b> average adjacent entries within each age band. <b>Front64</b> shifts more slots toward the newest band. <b>Roots</b> keeps the binary forest roots. <b>Recent</b> and <b>Old</b> split nodes from opposite ends until they meet the budget.</p>
<p><b>Window</b> spends Recent’s entire budget on the latest exact keys. <b>Leaves</b> masks the pooled parts of Recent before attention. <b>Base</b> is Recent before a search. <b>Key</b> ranks candidate keys. <b>Near</b> prefers the newest, <b>Shift</b> moves the selected paths and <b>Given</b> uses the known name address. <b>Full</b> restores the final layer’s whole history. Given is a diagnostic with privileged information.</p></details>
</div>
<div class="cols space"><div id="replay" class="panel"></div><div id="prompt" class="panel"></div></div>
</section>

<section id="training">
<div class="section-head"><div><span class="eyebrow">04 / Continued training · F231</span><h2>Does reading more stories fix recall?</h2></div>
<p>Start Dense and Fold128 from the same weights. Train both on the same TinyStories bytes. Compare ordinary next-byte prediction and controlled name choices at four checkpoints.</p></div>
<div id="trainlab" class="panel">
<div class="between">
<div class="legend"><span><i></i>Dense</span><span><i class="orange"></i>Fold128</span></div>
<div class="actions">
<div class="choice smallchoice" role="group" aria-label="Training test">
<button data-set="trainset" data-v="shift">Shifted</button><button data-set="trainset" data-v="scatter">Scattered</button></div>
<div class="choice smallchoice" role="group" aria-label="Training distance">
<button data-set="traingap" data-v="medium">Medium</button><button data-set="traingap" data-v="far">Far</button></div>
</div></div>
<div class="cols space">
<div><h3>Ordinary loss</h3><span class="small">Bits per byte · lower is better · 32 passages</span><div id="lossplot"></div></div>
<div><h3>Paired name wins</h3><span class="small" id="traincaption"></span><div id="nameplot"></div></div>
</div>
<div class="between"><span class="small">Training updates</span><div class="choice" role="group" aria-label="Training checkpoint" id="steps">
<button data-set="step" data-v="0">0</button><button data-set="step" data-v="500">500</button>
<button data-set="step" data-v="2000">2,000</button><button data-set="step" data-v="5000">5,000</button>
</div></div>
<div id="checkpoint" class="hint space" aria-live="polite"></div>
<details><summary>All checkpoint measurements for this test</summary><div id="trainnumbers"></div></details>
</div></section>

<section id="evidence">
<div class="section-head"><div><span class="eyebrow">05 / Sources</span><h2>Inspect the evidence.</h2></div>
<p id="snapshot"></p></div>
<ul class="index" id="index">__INDEX__</ul>
<p class="note">Labels describe each study’s registered decision. The visible codes are SHA-256 prefixes. The plots and controls work offline. Opening a source link requires the accompanying data folder.</p>
</section></main>
<footer class="wrap between"><span>Open research probes · TinyStories · 29 December 2026</span><a href="#top">Back to the start ↑</a></footer>
<noscript>Turn on JavaScript to explore the local plots. Study files remain linked above.</noscript>
<script id="data" type="application/json">__PLOTS__</script>
<script>__SCRIPT__</script></body></html>"""

SCRIPT = r"""
'use strict';
const byId = id => document.getElementById(id);
const data = JSON.parse(byId('data').textContent);
const state = {seed:'1461',arm:'FFFD',budget:'Key4',spell:'1',retired:'8',byte:'37',layer:'4',archive:'on',
               probe:'scatter',gap:'far',trainset:'scatter',traingap:'far',step:'5000'};
const fmt = (n,p=1) => Number(n).toFixed(p);
const pct = (n,p=1) => fmt(100*n,p)+'%';
const thousand = n => Number(n).toLocaleString('en-US');
const pending = id => '<div class="empty">'+id+' is awaiting verification. Rebuild this page after the study is verified.</div>';
function put(id,value){byId(id).innerHTML=value}
function stat(value,label){return '<div class="stat"><strong>'+value+'</strong><small>'+label+'</small></div>'}
function bar(label,value,n,cls='',marker=null){
  const tick=marker===null?'':'<i class="limit" style="left:'+pct(marker,3)+'"></i>';
  return '<div class="bar"><span>'+label+'</span><div class="rail '+cls+'"><i style="width:'+
    pct(value/n,4)+'"></i>'+tick+'</div><b>'+value+'/'+n+'</b></div>';
}
function drawSample(){
  const e = data.example;
  if(!e){put('sample','A paired example will appear once the F228 and F233 files are available together.');return}
  if(!byId('spellings').children.length)
    put('spellings',e.names.map((v,i)=>'<button data-set="spell" data-v="'+i+'">'+v+'</button>').join(''));
  const j=+state.spell;
  const raw=e.raw[state.seed];
  put('gap',thousand(e.gap)+' intervening bytes');
  const compare = [['FFFF','Fold128 throughout'],['FFFD','Full attention in layer 4']];
  put('responses',compare.map(([a,label])=>{
    const pair=raw[a][j],k=pair[0]>pair[1]?0:1;
    const good=k===j, costs=pair.map(v=>fmt(-v,2));
    return '<div class="response"><div><b>'+label+'</b><div class="small">'+e.names[0]+' '+costs[0]+
      ' · '+e.names[1]+' '+costs[1]+'</div></div><div class="'+(good?'good':'bad')+'"><strong>'+e.names[k]+
      '</strong><span class="small">'+(good?'Matches':'Mismatch')+'</span></div></div>';
  }).join(''));
  put('examplefoot','Lower cost in bits wins. F228 far story '+e.story+' was selected to show a recovery in both seeds. The chart below counts all 128.');
}
function icon(full){
  let lines='';
  for(let i=0;i<5;i++)for(let j=0;j<=i;j++){
    const x=4+j*13+Math.max(0,4-i)*6.5;
    lines+='<rect x="'+x+'" y="'+(i*6+1)+'" width="'+(full||i-j<2?11:5)+'" height="4" rx="1.5" fill="currentColor" opacity="'+(full||i-j<2 ? .9 : .45)+'"/>';
  }
  return '<svg viewBox="0 0 70 32" aria-hidden="true">'+lines+'</svg>';
}
function layerLab(){
  if(!data[233]){put('layerlab',pending('F233'));return}
  const s=state.seed, arm=state.arm, rows=data[233][s], item=rows[arm], f=rows.FFFF, full=rows.DDDD;
  put('lede','Across 128 distant names, Fold128 lost <b>'+(full.far[0]-f.far[0])+
      ' paired wins</b> versus full attention. Restoring just the last layer recovered <b>'+pct(rows.FFFD.rescue,0)+
      ' of that gap</b> on seed '+s+'.');
  put('model',arm.split('').map((kind,i)=>'<div class="layer '+(kind==='D'?'full':'')+'"><small>LAYER '+(i+1)+'</small>'+
    icon(kind==='D')+'<b>'+(kind==='D'?'Dense':'Fold128')+'</b></div>').join(''));
  put('layerstats',stat(item.far.join('/'),'Far wins')+stat(fmt(item.loss,5),'Bits per byte')+
    stat(fmt(item.slots/1e6,2)+'M','Scores per head'));
  const names={FFFF:'All Fold128',DFFF:'Layer 1',FDFF:'Layer 2',FFDF:'Layer 3',FFFD:'Layer 4',DDDF:'Layers 1–3',DDDD:'All Dense'};
  put('layerbars',Object.keys(names).map(key=>bar((key===arm?'<b>'+names[key]+'</b>':names[key]),...rows[key].far,
    key===arm?'highlight':key==='DDDD'?'focus':'reference')).join(''));
  const delta=item.far[0]-f.far[0];
  const comparison=arm==='FFFF' ? 'Reference for recovery' :
    (delta<0?'Lost '+(-delta)+' more':'Recovered '+delta)+' paired wins on net';
  put('finding','<strong>'+comparison+'</strong>Medium names '+item.medium.join('/')+
    '. Of the '+item.older.n+' names ending before the nearest individual entries, this setting solved '+item.older.wins+'.');
  put('layerextra','Net gain for this setting versus all Fold128, with a 95% interval from 5,000 paired story draws within page groups, is '+
    fmt(100*delta/item.far[1],2)+' percentage points ['+item.ci.map(v=>fmt(v*100,2)).join(', ')+
    ']. Attention scores count legal entries over four layers per head, excluding padding and group computation.');
}
function paths(){
  if(!data[236]){put('pathlab',pending('F236'));return}
  const p=data[236][state.seed],selected=p[state.budget],baseline=p.Base;
  put('pathstats',stat(selected.far.join('/'),'All far names')+
     stat(selected.pooled.join('/'),'Pooled subset')+stat(fmt(selected.bits,2),'Bits per name'));
  const work=selected.dots/baseline.dots;
  const gain=selected.far[0]-baseline.far[0];
  const title=state.budget==='Base'?'No extra reads':(gain+' more wins than Recent alone');
  put('patheffect','<strong>'+title+'</strong>Recent won '+baseline.far.join('/')+
     ' without search. The pooled subset contains the '+baseline.pooled[1]+
     ' stories where at least one query lacked individual access to the entire earlier name.');
  put('pathcost','This choice scores '+fmt(selected.dots,1)+' keys per query and head on average ('+
     fmt(work,3)+'× the base). Counting padding gives '+fmt(selected.padded,1)+
     '. These averages include '+thousand(selected.queries)+' scored queries across four heads. The 95% paired interval for the change in wins is ['+
     selected.ci.map(v=>fmt(100*v,1)).join(', ')+'] percentage points versus the base.');
}
function stripCell(width,css,text,title){
  return '<span class="'+css+'" style="flex:'+width+' 1 0" title="'+title+'">'+text+'</span>';
}
function forest(){
  const n=+state.retired, exact=+state.layer, byte=+state.byte, archive=state.archive==='on';
  const {live,archive:consumed}=data.cover[n];
  const prior=n?data.cover[n-1]:null;
  const merged=prior && consumed.length>prior.archive.length;
  put('nlabel',String(n));
  const counts=live.map(v=>v[1]).join(' + ')||'0';
  let html='';
  for(let w=16;w>=1;w/=2){
    const nodes=[...live.map(([x,k])=>[x,k,true]),...consumed.map(([x,k])=>[x,k,false])].filter(v=>v[1]===w).sort((a,b)=>a[0]-b[0]);
    if(!nodes.length)continue;
    let end=0, row='';
    for(const [start,width,on] of nodes){
      if(start>end)row+=stripCell(start-end,'blank','','');
      const action=on?'Active':archive?'Archived':'Discarded';
      const label=width===1?String(start+1):(start+1)+'–'+(start+width);
      const created=on&&prior&&!prior.live.some(([x,k])=>x===start&&k===width);
      row+=stripCell(width,(on?'live':archive?'arch':'gone')+(created?' latest':''),
         on||archive?(width===1?'•':label):'×',action+' · page '+label);
      end=start+width;
    }
    if(end<n)row+=stripCell(n-end,'blank','','');
    html+='<b>'+w+'×</b><div class="strip">'+row+'</div>';
  }
  const labels=Array.from({length:n},(_,i)=>stripCell(1,'',i+1,'Retired page '+(i+1)));
  put('forest',n?html+'<b>Page</b><div class="strip numbers">'+labels.join('')+'</div>':'<span class="small">Empty</span>');
  put('storagekey','<i class="'+(archive?'archive':'faded')+'"></i>'+(archive?'Archived children':'Unavailable'));
  let update='All visible pages still fit in the exact window.';
  if(n>0&&!merged)update='Append page '+n+'. A power of two allows another active group. No merge is due.';
  if(merged){
    const [at,w]=consumed[consumed.length-2];
    update='Merge pages '+(at+1)+'–'+(at+2*w)+' into one parent. Append page '+n+' in the freed slot.';
  }
  put('mergenote','<strong>Active widths · '+counts+'</strong>'+update+
    (n>1?' Outlines mark new groups.':''));
  put('bytelabel',byte+' / 128');
  put('exactbar','<div class="strip">'+Array.from({length:exact},()=>stripCell(1,'exact','128','Previous full page')).join('')+
    '<span class="curr" style="flex:1;--filled:'+pct(byte/128,3)+'" title="Current page, '+byte+' bytes visible"></span></div>');
  put('exactnote',exact+' full previous '+(exact===1?'page':'pages')+' plus '+byte+' current bytes. '+
    thousand(exact*128+byte)+' exact positions and '+thousand(128*live.length)+' older entries are visible at this query.');
  put('pagestats',stat(live.length,'Older groups')+stat(fmt((live.length+exact+1)/4,2),'MiB active')+
      stat(fmt(archive?consumed.length/4:0,2),'MiB archived'));
}
"""
SCRIPT += r"""
function costs(){
  const stream=data[232], keep=data[237];
  if(stream){
    put('stream','<div class="eyebrow">F232 · Single-byte decoding</div><h3 class="space">Four layers at 8,192 bytes</h3>'+
       '<div class="stats">'+stat(fmt(stream.Dense.mib,0),'MiB Dense')+stat(fmt(stream.Recent.mib,2),'MiB Recent')+
       stat(fmt(stream.ratio,2)+'×','Throughput')+'</div><p>Recent took '+fmt(stream.Recent.us,0)+' μs per byte versus '+
       thousand(Math.round(stream.Dense.us))+' μs for Dense. This version discarded merged children.</p>'+
       '<p class="small">One passage, seed 1461, batch one, RTX 3090. Median of six synchronized runs per reader. Counts are key and value storage only.</p>');
  }else put('stream',pending('F232'));
  if(keep){
    put('backing','<div class="eyebrow">F237 · Retaining children</div><h3 class="space">The price of keeping every page</h3>'+
       '<div class="stats">'+stat(fmt(keep.host,2),'MiB on host')+stat(fmt(keep.ratio,3)+'×','Write time ratio')+
       stat(fmt(keep.read,0)+' μs','Full read')+'</div>'+
       '<p>The archive adds host storage to the active GPU cache. Streaming with copies took '+fmt(keep.ratio,3)+
       ' times the elapsed time without them. Fetching one leaf took '+fmt(keep.leaf,1)+' μs and opening a path took '+fmt(keep.path,1)+' μs.</p>'+
       '<p class="small">Medians on the F232 passage. Full read includes gathering the last layer and attending once. Reopening restores this reader’s past states. The earlier layers still used Recent.</p>');
  }else put('backing','<div class="eyebrow">F237 · Storage calculation</div><h3 class="space">The price of keeping every child</h3>'+
    '<p class="space">Across four layers, 64 pages each give 256 original pages. After 221 merges, 35 remain active. Keeping both consumed children per merge adds 442 pages, or 110.50 MiB, to host storage.</p>'+
    '<p class="small">This is a calculation for the proposed archive. Retrieval measurements are awaiting verification.</p>');
}
function testPanel(){
  const p=state.probe,s=state.seed;
  const multi=p==='shift'||p==='scatter';
  const g=multi?state.gap:'far';
  byId('recallgaps').hidden=!multi;
  const ids={shift:[227,230],scatter:[228,234],deep:[235],paths:[236]}[p];
  const found=ids.filter(n=>data[n]);
  const pool=Object.assign({},...found.map(n=>data[n][s]));
  const names={shift:'Shifted names',scatter:'Scattered names',deep:'Deep names',paths:'Final layer search'};
  put('recalltitle',names[p]+' · '+(g==='medium'?'256–511':p==='deep'?'1,281+':'640+')+' bytes between mentions');
  if(!pool.Dense){
    put('recallbars',pending(ids.map(i=>'F'+i).join(' and ')));
    put('recallnote','');
    put('context',p==='paths'?'A query can follow child summaries into the archived history. The test checks if the search finds the right earlier bytes.':'No measured comparison is available.');
    return;
  }
  const [ref,n]=pool.Dense[g];
  const order={shift:['Dense','Fold64','Front64','Fold128','Roots','Old','Recent'],
    scatter:['Dense','Fold128','Front64','Leaves','Window','Recent'],
    paths:['Dense','Base','Near','Shift','Key4','Key16','Key32','Given','Full'],deep:['Dense','Fold128','Window','Recent']}[p];
  const blocked=p==='deep'&&data.stopped;
  const tick=(blocked ? .5 : (p==='paths'?null:.8*ref/n));
  put('recallbars',order.filter(k=>pool[k]).map(k=>bar(k,...pool[k][g],
      k==='Dense'?'focus':['Recent','Key32'].includes(k)?'highlight':'',tick)).join(''));
  put('recallnote',found.map(v=>'F'+v).join(' + ')+' · Seed '+s+' · One win requires two matching preferences.'+
    (blocked?' The mark is the 48-pair admission floor.':tick?' Mark = 80% of Dense’s win count, or at least '+Math.ceil(4*ref/5)+' pairs.':' Given receives the earlier address.'));
  let message;
  if(p==='shift'){
    message='<h3>Both mentions move together.</h3><p>Prepend 6,144 ordinary bytes without changing the gap. A later position also changes the surrounding text.</p>';
    if(data[230])message+='<p class="small">In the far test, 115 of 128 names have individual entries in Recent’s last layer at the first answer query. This can let a reader succeed without using pooled history.</p>';
  }else if(p==='scatter'){
    message='<h3>Same gap rules, fresh stories.</h3><p>Place the first mention on one of 32 earlier pages, four cases per page. The position is hidden from the reader.</p>';
    if(data[234]){
      const nSeen=data[234].covered;
      message+='<p class="small">For '+nSeen+' of 128 far pairs, Recent still has individual entries for the whole name at the first answer query. Window spends the same budget on the latest exact keys. Their ordinary losses are '+
        fmt(pool.Recent.loss,3)+' and '+fmt(pool.Window.loss,3)+' bits per byte respectively.</p>';
    }
  }else if(p==='deep'){
    if(blocked){
      message='<h3>Stopped at the Dense check.</h3><p>Dense won '+data[235]['1461'].Dense.far.join('/')+' and '+data[235]['1462'].Dense.far.join('/')+
        ' on the two seeds. Both had to reach 48. The first missed by one, so we stopped before testing the compressed readers on these 96 stories.</p>';
    }else message='<h3>Every source byte is hidden.</h3>';
    message+='<p class="small">All source bytes are outside ten preceding pages at every answer query. The bounded policies have no direct individual entry for those bytes. Earlier layers could still pass information onward.</p>';
  }else {
    message='<h3>Can the query find the page?</h3><p>Recent processes the first three layers. In the final layer, open 4, 16 or 32 paths per head, following larger key scores.</p>'+
      '<p class="small">Compare Key32 to shifted paths, a known address and the complete final-layer read. Dense uses full attention in all four layers. Full would cost quadratic work at every position.</p>';
  }
  put('context',message);
}
function baselines(){
  const replay=data[229]?.[state.seed], prompt=data[230]?.[state.seed];
  if(replay){
    put('replay','<div class="eyebrow">F229 · Saved attention</div><h3 class="space">Which branch to open first?</h3>'+
        '<div class="stats">'+stat(fmt(replay.Roots,3),'Closed')+stat(fmt(replay.Mass3,3),'Largest mass')+stat(fmt(replay.Recent3,3),'Newest')+
        '</div><p>Opening three nodes with the largest estimated attention mass reduced relative error by '+pct(1-replay.Mass3/replay.Roots)+
        ' versus keeping the roots closed. Opening the newest eligible nodes did slightly better.</p>'+
        '<p class="small">Lower is better. Relative output error over '+replay.n+' late queries for seed '+state.seed+'. The replay holds the recorded keys, values and queries fixed.</p>');
  }else put('replay',pending('F229'));
  if(prompt){
    put('prompt','<div class="eyebrow">F230 · Whole prompts</div><h3 class="space">What changed on ordinary text?</h3>'+
      '<div class="stats">'+['Dense','Fold128','Recent'].map(k=>stat(fmt(prompt[k].loss,4),k)).join('')+'</div>'+
      '<p>Recent processed these prompts at '+fmt(prompt.Recent.speed,2)+'× Dense throughput. Fold128 reached '+fmt(prompt.Fold128.speed,2)+'×.</p>'+
      '<p class="small">Bits per byte on 32 passages. Lower is better. FP32 full-prompt inference on an RTX 4090. The streaming measurement above uses a different device and workload.</p>');
  }else put('prompt',pending('F230'));
}
"""

SCRIPT += r"""
const steps=[0,500,2000,5000], variants=['Dense','Fold128'];
function chart(source,metric){
  const ordinary=metric==='loss';
  const name=ordinary?'Ordinary bits per byte':'Paired story wins';
  const get=(a,k)=>ordinary?source[k][a].loss:source[k][a][state.trainset][state.traingap][0];
  const vals=variants.flatMap(a=>steps.map(k=>get(a,k)));
  const low=ordinary?Math.floor(Math.min(...vals)*100)/100:0;
  const high=ordinary?Math.ceil(Math.max(...vals)*100)/100:128;
  const x=k=>54+391*k/5000, y=v=>210-184*(v-low)/(high-low);
  const tick=v=>ordinary?fmt(v,3):fmt(v,0);
  let svg='<svg class="chart" viewBox="0 0 474 252" role="img" aria-label="'+name+' across four checkpoints">'+
    '<rect x="'+(x(+state.step)-10)+'" y="17" width="20" height="202" rx="6" fill="#e6f2e8"/>';
  for(let j=0;j<=4;j++){
    const v=low+j*(high-low)/4;
    svg+='<line x1="54" x2="445" y1="'+y(v)+'" y2="'+y(v)+'" class="grid"/>'+
         '<text x="45" y="'+(y(v)+4)+'" text-anchor="end">'+tick(v)+'</text>';
  }
  for(const k of steps)svg+='<text class="'+(k===+state.step?'dark':'')+'" x="'+x(k)+'" y="237" text-anchor="middle">'+thousand(k)+'</text>';
  for(const a of variants){
    const col=a==='Dense'?'#067060':'#a84825';
    const points=steps.map(k=>[x(k),y(get(a,k))]);
    svg+='<polyline fill="none" stroke="'+col+'" stroke-width="3" points="'+points.map(v=>v.join(',')).join(' ')+'"/>';
    for(const k of steps){
      const r=k===+state.step?6:4;
      const title='<title>'+a+' · '+thousand(k)+' updates · '+fmt(get(a,k),ordinary?5:0)+'</title>';
      const attrs=' fill="'+col+'" stroke="white" stroke-width="1.3"';
      if(a==='Dense')svg+='<circle cx="'+x(k)+'" cy="'+y(get(a,k))+'" r="'+r+'"'+attrs+'>'+title+'</circle>';
      else svg+='<rect x="'+(x(k)-r)+'" y="'+(y(get(a,k))-r)+'" width="'+(2*r)+'" height="'+(2*r)+'"'+attrs+'>'+title+'</rect>';
    }
  }
  return svg+'</svg>';
}
function training(){
  if(!data[231]){put('trainlab',pending('F231'));return}
  const rows=data[231][state.seed];
  const details=(k,a)=>rows[k][a][state.trainset][state.traingap];
  put('lossplot',chart(rows,'loss'));
  put('nameplot',chart(rows,'wins'));
  put('traincaption',(state.trainset==='shift'?'Shifted':'Scattered')+' · '+state.traingap+' · higher is better · 128 stories');
  const report=variants.map(a=>a+' won '+details(state.step,a).join('/')+' at '+fmt(rows[state.step][a].loss,5)+' bits per byte.').join(' ');
  const both=['1461','1462'].every(s=>{
    const last=data[231][s]['5000'];
    return last.Fold128.loss<last.Dense.loss && 5*last.Fold128.scatter.far[0]<4*last.Dense.scatter.far[0];
  });
  const conclusion=both?' At 5,000 updates, Fold128 had lower ordinary loss than Dense on both seeds and still missed the scattered far-name target.':'';
  put('checkpoint','<strong>Seed '+state.seed+' · '+thousand(state.step)+' updates</strong>'+report+conclusion);
  const rowHtml=steps.map(k=>'<tr class="'+(k==state.step?'active':'')+'"><td>'+thousand(k)+'</td>'+
      variants.map(a=>'<td>'+fmt(rows[k][a].loss,5)+'</td><td>'+details(k,a).join('/')+'</td>').join('')+'</tr>');
  put('trainnumbers','<table class="facts"><thead><tr><th>Updates</th><th>Dense<br>loss</th><th>Dense<br>wins</th>'+
      '<th>Fold128<br>loss</th><th>Fold128<br>wins</th></tr></thead><tbody>'+rowHtml.join('')+'</tbody></table>');
}
function render(){
  drawSample();layerLab();paths();forest();costs();testPanel();baselines();training();
  for(const b of document.querySelectorAll('button[data-set]')){
    b.setAttribute('aria-pressed',String(state[b.dataset.set]===b.dataset.v));
  }
  const total=document.querySelectorAll('#index li').length;
  const available=document.querySelectorAll('#index li a').length;
  put('snapshot',(available-(data.stopped?1:0))+' verified studies'+(data.stopped?', one stopped setup':'')+
    ' and '+(total-available)+' pending. All results use open development examples. Changing a seed selects a separate model initialization.');
}
document.addEventListener('click',e=>{
  const b=e.target.closest('button[data-set]');
  if(!b)return;
  state[b.dataset.set]=b.dataset.v;
  if(b.dataset.set==='retired')byId('retired').value=b.dataset.v;
  render();
});
for(const name of ['retired','byte'])byId(name).addEventListener('input',e=>{
  state[name]=e.target.value;forest();
  if(name==='retired')for(const b of document.querySelectorAll('button[data-set=retired]'))
      b.setAttribute('aria-pressed',String(state.retired===b.dataset.v));
});
render();
"""


def html(plots,source,base):
    # Keep HTML-safe JSON even if metadata includes a literal script end tag.
    encoded = json.dumps(plots,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return (PAGE.replace('__STYLE__',STYLE).replace('__SCRIPT__',SCRIPT)
            .replace('__PLOTS__',encoded).replace('__INDEX__',index(source,base)))


def assignments(fields):
    result = {}
    for item in fields:
        key,val=item.split('=',1)
        n = int(key.removeprefix('F'))
        require(n not in result and val,f'Bad or duplicate override {key}')
        result[n]=val
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--batch',type=Path)
    parser.add_argument('--run',action='append',default=[],metavar='NUMBER=PATH')
    parser.add_argument('--pin',action='append',default=[],metavar='NUMBER=SHA256')
    parser.add_argument('--title',action='append',default=[],metavar='NUMBER=LABEL')
    parser.add_argument('--require',action='append',default=[],type=int,metavar='NUMBER')
    parser.add_argument('-o','--out',type=Path)
    args = parser.parse_args()
    runs={n:Path(v) for n,v in assignments(args.run).items()}
    plots,source=collect(args.data,args.batch,runs,assignments(args.pin),assignments(args.title),args.require)
    page=html(plots,source,args.out.parent if args.out else Path.cwd())
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(page,encoding='utf-8')
    else:
        print(page)


if __name__=='__main__':
    main()
