"""Build the standalone TinyStories companion from published CPU-readable archives.

    python -B subword_edit_guide.py -o edits.html --main index.html
    python -B subword_edit_guide.py --batch /tmp/subtree-1230 -o edits.html

Requires NumPy. Never loads model weights. Optional --repair adds F295
after verification, with the same case selector for all reader interventions.
"""
from argparse import ArgumentParser
from base64 import b64decode, b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import sys

import numpy as np

PINS = {
    257: '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    288: '8e8f77d2f125240a5ab9b40327a729aef57a2fe0c8c7a24b175294f86919693f',
    292: '5d0835ee15a70d61fa316abcf4443879f25f0afbbcb31489febcb14fec8d1752',
}
REPAIR_PIN = 'a17d048417cad75b3873f302a453a1f5105a2a40115cebac9a2777c05e2b78b6'
RUNS = {257:'001_corpus',288:'001_edits',292:'001_integrity',295:'001_rowrepair'}
READERS = dict(F259Mean=1,F259Vector=1,F263Mean=4,F263Vector=4,F279Mean=6)
CHAINS = dict(Mean=('F259Mean','F263Mean'),Vector=('F259Vector','F263Vector'),
              Deep=('F263Mean','F279Mean'))
STEPS = ['Plain',*[f't{i}' for i in range(1,8)],'Direct']
METHODS = ('Plain','Direct','Analogy','Position','Swap','Unrelated','Inverse','Anti','Target')
KATE = (8281,9451)


def require(flag, message):
    if not flag:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as fp:
        h = sha256()
        for chunk in iter(lambda:fp.read(1<<20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def signed(folder, pin):
    path = folder/'verified.json'
    require(digest(path)==pin,f'{path} digest mismatch')
    data = load(path)
    require(data==load(folder/'scores.json'),f'Unverified scores in {folder}')
    setup = folder/'setup.json'
    require(digest(setup)==data['setup'],f'{setup} digest mismatch')
    return data,load(setup)


def arrays(folder, data, name):
    path = folder/(name+'.npz')
    require(digest(path)==data['raw'][name],f'{path} digest mismatch')
    return np.load(path,allow_pickle=False)


def packed(values, dtype='<u2'):
    return b64encode(np.ascontiguousarray(values,dtype=dtype).tobytes()).decode('ascii')


def check_ids(x, shape):
    require(x.dtype.kind in 'iu' and x.shape==shape and x.min()>=0 and x.max()<10000,
            f'Invalid subword IDs for {shape}')


def edits(folder, data):
    with arrays(folder,data,'panel') as table:
        src,ref = table['test'],table['ref']
        labels = np.indices((5,2,2,2,8,8)).reshape(6,-1).T
        np.testing.assert_array_equal(labels,table['labels'])
    rows = np.arange(2560)
    pos = labels[:,3]+3
    reverse = rows^128
    keep = np.arange(8)!=pos[:,None]
    for x in src,ref:
        check_ids(x,(2560,8))
        np.testing.assert_array_equal(x==x[reverse],keep)
    target = src[reverse]
    # Only F263 Mean has the seven intermediate steps. Endpoints exist for all readers.
    arms = {}
    for key,report in data['arms'].items():
        methods = {}
        with arrays(folder,data,key) as bank:
            plain = bank['Plain']
            np.testing.assert_array_equal(bank['Target'],plain[reverse])
            for policy in (*METHODS,*(STEPS[1:-1] if key=='F263Mean' else [])):
                pred = bank[policy]
                check_ids(pred,src.shape)
                ok = pred==target
                metrics = dict(noun=ok[rows,pos],surround=(ok|~keep).all(1),exact=ok.all(1),
                               source=(pred==src)[rows,pos])
                n = {k:int(v.sum()) for k,v in metrics.items()}
                for name,count in n.items():
                    require(count/len(src)==report['scores'][policy][name]['estimate'],
                            f'{key} {policy} {name} count mismatch')
                methods[policy] = dict(ids=packed(pred),**n)
            require((plain==src).all(1).mean()==report['evaluation']['exact']['estimate'],
                    f'{key} unedited accuracy mismatch')
            if key=='F263Mean':
                wrong = np.flatnonzero((plain!=src).any(1))
                np.testing.assert_array_equal(wrong,np.flatnonzero(src[:,0]==8281))
                np.testing.assert_array_equal(np.flatnonzero((bank['Direct']!=target)[rows,pos]),
                                              np.arange(2328,2336))
        arms[key] = dict(policies=methods,eligible=report['qualified'],
                         intact=int((plain==src).all(1).sum()))
    return dict(src=packed(src),ref=packed(ref),arms=arms)


def integrity(folder, data, frequencies, stream):
    with arrays(folder,data,'panel') as table:
        freq,actors = table['freq'],table['actors']
        markers = table['requests']
        np.testing.assert_array_equal(freq,frequencies)
        ids,first = np.unique(stream,return_index=True)
        kate = np.flatnonzero(np.isin(stream,KATE))
        np.testing.assert_array_equal(markers,np.r_[first,kate])
        require(len(ids)==7808 and len(markers)==7830,'Wrong story panel')
        expected = stream[markers]
        leaf = stream.reshape(-1,8)[markers//8]
        np.testing.assert_array_equal(table['rows'].ravel()[table['offset']],expected)
    bands = dict(primary=(freq>=1000)&~np.isin(np.arange(10000),actors),
                 unused=freq==0,few=(freq>0)&(freq<100),hundreds=(freq>=100)&(freq<1000),
                 thousands=(freq>=1000)&(freq<10000),common=freq>=10000,all=freq>=0)
    counts,arms,comparisons = {},{},{}
    for key,depth in READERS.items():
        with arrays(folder,data,key) as bank:
            pred,nat = bank['pred'],bank['natural']
            check_ids(pred,(10000,4,8))
            check_ids(nat,(depth,len(markers)))
        n = counts[key] = (pred==np.arange(10000)[:,None,None]).sum((1,2))
        group = {}
        for band,mask in bands.items():
            report = data['arms'][key][band]
            found = mask[ids]
            hits = (nat[:,:len(ids)]==ids)[:,found].sum(1)
            require(mask.sum()==report['ids'] and found.sum()==report['observed'] and
                    n[mask].mean()/32==report['accuracy'] and (n[mask]==0).sum()==report['missed'],
                    f'{key} marker recount failed')
            np.testing.assert_array_equal(hits,[item['correct'] for item in report['natural']])
            group[band] = dict(inserted=report['accuracy'],missed=report['missed'],
                               count=report['ids'],observed=report['observed'],hits=hits.tolist())
        for token in KATE:
            idx = np.flatnonzero(expected[len(ids):]==token)+len(ids)
            np.testing.assert_array_equal(nat[:,idx],data['arms'][key][str(token)]['chosen'])
        arms[key] = dict(count=packed(n,'u1'),natural=packed(nat),depth=depth,group=group)
    for name,(a,b) in CHAINS.items():
        loss = (counts[a]>=24)&(counts[b]==0)
        gain = (counts[b]>=24)&(counts[a]==0)
        lost = {}
        for band,mask in bands.items():
            entry = data['paired'][name][band]
            np.testing.assert_array_equal(np.flatnonzero(mask&loss),entry['lost_ids'])
            require(int((mask&gain).sum())==entry['gained'] and
                    (mask&loss)[ids].sum()==entry['represented'],f'{name} {band} transition mismatch')
            lost[band] = {k:entry[k] for k in ('lost','gained','represented','confirmed')}
        comparisons[name] = dict(start=a,end=b,bands=lost)
    return dict(arms=arms,comparisons=comparisons,frequency=freq.tolist(),
                actors=actors.tolist(),markers=markers.tolist(),targets=expected.tolist(),leaf=packed(leaf))


def repairs(folder,data,panel):
    """F295 is optional. Current choices must agree with F292 even for Kate."""
    result = dict(verdict=data['decision'],arms={},examples={})
    truth = np.asarray(panel['targets'][:7808])
    eligible = (np.asarray(panel['frequency'])[truth]>=1000)&~np.isin(truth,panel['actors'])
    address = np.asarray(panel['markers'][:7808])
    for arm in ('Mean','Vector'):
        out = result['arms'][arm] = {}
        with arrays(folder,data,arm) as bank:
            prior = panel['arms']['F263'+arm]['natural']
            original = np.frombuffer(b64decode(prior),dtype='<u2').reshape(4,7830)[[0,3]]
            np.testing.assert_array_equal(original,bank['Current'][:,:7830,0])
            before = original[:,:7808]==truth
            f259 = np.frombuffer(b64decode(panel['arms']['F259'+arm]['natural']),dtype='<u2')[:7808]
            regressed = eligible&~before[0]&(f259==truth)
            for method,summary in data['arms'][arm].items():
                reads = bank[method][:,:7830,0]
                check_ids(reads,(2,7830))
                row = out[method] = dict(ids=packed(reads))
                for i,path in enumerate(('leaf','root')):
                    stats = summary[path]
                    correct = reads[i]==panel['targets']
                    require(correct[:7808].sum()==stats['first']['all']['correct'],
                            f'F295 {arm} {method} {path} recount failed')
                    after = correct[:7808]
                    for key,mask in [('regressed',regressed),('primary',eligible)]:
                        values = stats['first'][key]
                        fixed = mask&~before[i]&after
                        damaged = mask&before[i]&~after
                        require(values['n']==mask.sum() and values['fixed']==fixed.sum() and
                                values['damaged']==damaged.sum() and values['correct']==after[mask].sum(),
                                f'F295 {arm} {method} {key} paired count mismatch')
                        if arm=='Mean' and method=='NormInput' and i==0 and key=='primary':
                            for label,events in [('rescued',fixed),('damaged',damaged)]:
                                where = np.flatnonzero(events)
                                result['examples'][label] = int(truth[where[np.argmin(address[where])]])
                    row[path] = [stats['first']['regressed'],stats['first']['primary'],
                                 stats['fresh']['primary'],stats['report']['all'],stats['report']['spans']]
    return result


def collect(root,batch=False,repair_pin=None):
    root = Path(root).expanduser()
    if not batch and (root/'llm-fundamentals').is_dir():
        root /= 'llm-fundamentals'
    pins = dict(PINS)
    if repair_pin:
        require(re.fullmatch('[a-f0-9]{64}',repair_pin),'Invalid F295 digest')
        pins[295] = repair_pin
    directories = {n:root/(str(n) if batch else f'exp_{n:05d}')/RUNS[n] for n in pins}
    records = {}
    for n,folder in directories.items():
        records[n],setup = signed(folder,pins[n])
        if n==257:
            require(digest(folder/'pieces.json')==setup['artifacts']['pieces.json'] and
                    digest(folder/'report.bin')==records[n]['splits']['report']['sha'],
                    'F257 piece table or report mismatch')
            vocab = [bytes.fromhex(x).decode('utf8','backslashreplace') for x in load(folder/'pieces.json')]
            require(len(vocab)==10000 and [vocab[i] for i in KATE]==[' Kate','Kate'],'Bad vocabulary')
            src = np.fromfile(folder/'report.bin',dtype='<u2')
        else:
            require(setup['f257']==pins[257] and (n!=295 or setup['f292']==pins[292]),'Upstream mismatch')
    f288 = edits(directories[288],records[288])
    f292 = integrity(directories[292],records[292],records[257]['splits']['train']['frequencies'],
                     src[:len(src)//256*256])
    f295 = repairs(directories[295],records[295],f292) if repair_pin else None
    return dict(vocab=vocab,edits=f288,integrity=f292,pins=pins,repair=f295)


def encode(data):
    return json.dumps(data,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')


CSS = r"""
:root{color-scheme:light;--ink:#17293c;--deep:#142940;--sub:#465e70;--page:#f8f8f3;--paper:#fffefa;
 --line:#cdd8db;--sea:#00675e;--mist:#dff3eb;--blue:#365698;--rust:#9c371f;--sky:#e2ebfe;
 --sand:#fae6d9;--lemon:#f8e77d;--sans:"Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
 --serif:Charter,"Bitstream Charter",Georgia,serif;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
html{scroll-padding-top:1rem}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.55 var(--sans);font-variant-numeric:tabular-nums}
.frame{width:min(100% - clamp(2rem,8vw,7rem),66rem);margin:auto}
a{color:var(--sea);text-underline-offset:.24em}
:focus-visible{outline:3px solid #4074c0;outline-offset:3px}
.skip{position:absolute;top:-10em;background:white;padding:.75rem}.skip:focus{top:0}
header{background:var(--deep);color:#fbfcfa;padding-bottom:clamp(1.35rem,3.5vw,2.4rem)}
.bar,.brand,nav,.row,.head,.jump{display:flex;gap:.6rem;align-items:center;flex-wrap:wrap}
.bar,.head{justify-content:space-between}
.bar{border-bottom:1px solid #435a70;padding:1.1rem 0}
.brand{font-size:1.04rem;font-weight:760}.brand i{display:inline-block;width:10px;height:22px;border-radius:2px;
 background:#93e5c7;transform:skewX(-12deg)}.brand i+i{background:var(--lemon);margin-left:-.29rem}
header a,header small{color:#d6e6ed;font-size:.84rem}header p{color:#d9e6f2;max-width:65ch;font-size:1.08rem;margin-bottom:0}
h1,h2{font-family:var(--serif);font-weight:500;line-height:1.06;letter-spacing:-.032em}
h1{font-size:clamp(2.55rem,6vw,4.6rem);margin:1.3rem 0 .7rem}
h2{font-size:clamp(2rem,4.4vw,3rem);margin:.5rem 0 .7rem}
h3{margin:1.4rem 0 .5rem;font-size:1.13rem}p{max-width:76ch;margin:.65rem 0 1rem}
nav{padding:.8rem 0;gap:.5rem 1.4rem;border-bottom:1px solid var(--line)}
nav a,.perma{font-weight:680;font-size:.88rem}nav a{text-decoration:none;padding:.12rem 0}nav a:hover{text-decoration:underline}
section{padding:clamp(1.9rem,4vw,3.2rem) 0;border-bottom:1px solid var(--line)}
.kicker{font-size:.76rem;color:var(--sea);font-weight:760;letter-spacing:.1em;text-transform:uppercase}
.controls,.card,.matrix,.box,.guide{border-radius:.8rem;border:1px solid var(--line);background:var(--paper)}
.controls{padding:1rem;margin-top:1rem}
.card{padding:clamp(.9rem,2vw,1.4rem)}
.note,small,.legend,label{font-size:.87rem;color:var(--sub)}
.note{max-width:90ch}.note:last-child{margin-bottom:0}.legend{display:flex;align-items:center;gap:.35rem .8rem;flex-wrap:wrap}
code{font-family:var(--mono);font-size:.95em;overflow-wrap:anywhere}
select,button,input[type=search]{min-width:0;max-width:100%;min-height:2.75rem;font:640 .98rem/1.32 var(--sans);
 color:var(--ink);background:var(--paper);border:1px solid #91a6ae;border-radius:.5rem;padding:.5rem .7rem}
button,select,input[type=range]{cursor:pointer}
button:hover,select:hover,.hot{background:var(--mist);border-color:var(--sea)}
button[aria-pressed=true]{background:var(--deep);border-color:var(--deep);color:white}
button:disabled{opacity:.65;cursor:not-allowed}
label{display:grid;gap:.35rem;font-weight:680;min-width:0}
label>*{width:100%}
.grid{display:grid;grid-template-columns:1.3fr .9fr 1fr 1fr;gap:.8rem;margin-bottom:1rem}
.row,.jump{margin:.95rem 0;gap:.45rem}
.jump button{border-radius:2rem;font-size:.86rem;min-height:2.35rem;padding:.37rem .8rem}
.jump small{margin-right:.15rem}
.coarse{display:flex;align-items:center;justify-content:space-between;gap:.6rem;flex-wrap:wrap}
#baseline,#wish,.phrase{font-family:var(--serif);font-size:1.14rem;overflow-wrap:anywhere}
.box{padding:clamp(.9rem,2.5vw,1.6rem);border:0;background:#eaf3ef}
#sentence{margin:.45rem 0 .85rem;font:500 clamp(1.8rem,4.3vw,3.1rem)/1.2 var(--serif);letter-spacing:-.02em;overflow-wrap:anywhere}
.source,.target,.other,.error,.selected{border-radius:.22em;padding:0 .07em;color:var(--ink)}
.source{background:#d1e1ff;color:#234479}.target{background:#b3e8d6;color:#004c44}
.other,.selected{background:var(--lemon)}.error{background:#ffdbce;text-decoration:underline .07em var(--rust);text-underline-offset:.13em}
.tick{font:630 .82rem var(--mono)}.intent{color:var(--sea);font-weight:690;letter-spacing:.02em}
#verdict{font-size:.9rem;font-weight:640}
input[type=range]{accent-color:var(--sea);width:100%;margin:.28rem 0;min-height:2.2rem}
#steps{display:grid;grid-template-columns:repeat(9,minmax(0,1fr));gap:.38rem}
#steps button{padding:.4rem .12rem;overflow-wrap:anywhere;font-size:.97rem;min-height:3.85rem;border-width:1px 1px 4px}
#steps span{display:block;font-size:.75rem;opacity:.88;margin-bottom:.2rem}
#steps .start{border-bottom-color:#5f80c2}#steps .goal{border-bottom-color:#05957b}#steps .else{border-bottom-color:#ce9825}
#steps [aria-pressed=true]{box-shadow:0 0 0 2px #142940}
#steps button[aria-pressed=true] span{color:#fff}
#strength{font-size:1.05rem;font-weight:720}
.gauge{height:.95rem;border-radius:.3rem;margin:.5rem 0;display:flex;overflow:hidden;background:var(--line)}
.gauge i:nth-child(1){background:#5c7fc2}.gauge i:nth-child(2){background:#ebc453}.gauge i:nth-child(3){background:var(--sea)}
#step-rate{margin-top:1.1rem;font-size:.9rem;display:flex;align-items:center;gap:.4rem;flex-wrap:wrap}
.legend span{padding:.08rem .36rem}
details{margin-top:1rem}summary{color:var(--sea);font-weight:690;cursor:pointer}
.callout{padding:1rem 1.15rem;margin-top:1.1rem;max-width:none;background:#e9f3ed;color:#1b403b;border-left:.25rem solid var(--sea)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:.9rem}
#policies{margin-top:.55rem}
.line{display:grid;grid-template-columns:11rem minmax(0,1fr) 9rem;padding:.95rem 1.1rem;gap:.5rem 1rem;
 align-items:center;border-bottom:1px solid var(--line)}
.line:last-child{border:0}.line:nth-child(2){background:#eaf5f0}.line:nth-child(3){background:#fff6df}
.line:first-child{border-radius:.8rem .8rem 0 0}.line strong small,.line aside small{display:block}
.line aside{text-align:right;font-size:.89rem;font-weight:650}.line aside small{font-weight:500}
.line strong{font-size:.93rem}.line strong small{font-size:.8rem;font-weight:510}
.line .phrase{font-size:1.3rem}.yes{color:var(--sea)}.no{color:var(--rust)}
.matrix{overflow:auto;overscroll-behavior-inline:contain;margin:1rem 0}
table{border-collapse:collapse;width:100%;text-align:right;font-size:.91rem}
th,td{padding:.65rem .82rem;border-bottom:1px solid #dfe5e4;white-space:nowrap}
th[scope=row],th:first-child{text-align:left;font-weight:640}
thead th{font-size:.8rem;color:var(--sub)}
tbody tr:last-child>*{border:none}tbody tr:hover{background:#f1f7f5}
tbody tr.chosen{background:#e5f3ed}
table small{font-weight:500;display:block;font-size:.77rem}
.matrix .bad{color:var(--rust)}.matrix .good{color:var(--sea);background:#ecf6f0;font-weight:720}
#focus-word{margin-top:.45rem;font:500 clamp(1.6rem,3.8vw,2.3rem)/1.3 var(--serif)}
#excerpt{font-size:1.53rem;min-height:2rem;margin:.4rem 0;overflow-wrap:anywhere}
#matches{width:100%}.row label{min-width:0;flex:1 1 12rem}
#word-card small{display:block}#word-card .head{margin-bottom:.5rem}
#record[hidden]{display:none}#word-card{background:#edf4f2;margin-top:.8rem;border:0}
#totals{display:grid;grid-template-columns:repeat(3,1fr);gap:.7rem;margin:1.25rem 0}
#totals article{border-left:.22rem solid var(--sea);padding-left:.7rem}#totals strong{display:block;font:500 2rem var(--serif)}
.barcell{display:grid;grid-template-columns:minmax(3rem,1fr) 4.6rem;align-items:center;gap:.65rem}
.track{height:.78rem;border-radius:.25rem;overflow:hidden;background:#e8ecec}
.track i{display:block;height:100%;background:var(--sea)}.before i{background:#5876b2}
#breakdown{margin:1rem 0}.group{display:grid;grid-template-columns:8rem minmax(0,1fr) 12rem;align-items:center;
 gap:.6rem 1.25rem;padding:.9rem 1rem;border-bottom:1px solid var(--line)}
.group:last-child{border:none}.group strong,.group small{display:block}.group small{font-size:.8rem}
.sides{display:grid;gap:.34rem;font-size:.86rem}.sides .barcell{text-align:right}
.band-jump{font-size:.86rem;font-weight:660;border:none;background:none;color:var(--sea);text-decoration:underline;padding:.2rem 0;min-height:1.8rem}
.group .side{font-size:.89rem}.lead{font-weight:690}
footer{padding:1.5rem 0 3rem}footer p{font-size:.87rem;color:var(--sub)}
#proof code{overflow-wrap:anywhere}#proof li{margin:.3rem 0}
:disabled{color:var(--sub)}[hidden]{display:none!important}
@media(max-width:820px){
 .matrix tr>*:first-child{position:sticky;left:0;background:var(--paper);box-shadow:2px 0 #e0e6e7}
 .grid{grid-template-columns:1fr 1fr;gap:.65rem}.pair{grid-template-columns:1fr}
 .line{grid-template-columns:minmax(0,1fr) auto}.line .phrase{grid-column:1/-1;grid-row:2}.line aside{align-self:start}
 td,th{padding:.55rem .65rem}
 .group{grid-template-columns:7rem minmax(0,1fr);gap:.4rem .9rem}
 .group .side{grid-column:1/-1;display:flex;align-items:center;gap:.2rem .7rem;flex-wrap:wrap}
}
@media(max-width:670px){
 #steps{grid-template-columns:repeat(3,minmax(0,1fr))}#steps button{min-height:2.7rem;font-size:.92rem}
 #steps span{display:inline;font-size:.74rem;margin-right:.35rem}
 .bar{padding:.85rem 0}nav{gap:.2rem .95rem}nav a{font-size:.83rem}
 .brand{font-size:.94rem}.controls{padding:.75rem}.card,.box{padding:.78rem}.line{padding:.8rem}
 .group{padding:.8rem;grid-template-columns:6rem minmax(0,1fr);gap:.3rem .45rem}
 .track{height:.68rem}.barcell{grid-template-columns:minmax(1.3rem,1fr) 3.9rem;gap:.2rem}
 #totals{grid-template-columns:1fr;gap:.7rem}#totals strong{font-size:1.7rem}
 .jump{gap:.35rem}.jump button{font-size:.81rem}.frame{width:calc(100% - 1.6rem)}
 h1{margin-top:1rem}header p{font-size:1rem}select,input[type=search]{padding:.45rem .3rem;font-size:.94rem}
}
@media(max-width:735px){
 table,tbody{display:block}
 thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));align-items:stretch;
   padding:.75rem .65rem;gap:.35rem;border-bottom:1px solid var(--line)}
 .matrix tbody tr>*:first-child{grid-column:1/-1;position:static;background:none;box-shadow:none;
   font-size:.97rem;text-align:left;padding:.1rem 0 .25rem;border:0}
 .matrix tbody tr td{text-align:center;white-space:normal;overflow-wrap:anywhere;border:0;border-radius:.3rem;
    font-size:.85rem;padding:.24rem .08rem;background:#f0f3f2}
 .matrix tbody tr td.good{background:#dbf4e9}
 .matrix tbody tr td::before{content:attr(data-label);display:block;font-size:.75rem;color:var(--sub)}
 #single tr th:first-child{grid-column:span 2;align-self:center}
 #repair-rows tr td:nth-child(2){grid-column:span 2}
 th[scope=row] small{float:right}
 .grid{grid-template-columns:repeat(5,minmax(0,1fr));gap:.6rem}
 .grid label:nth-child(1),.grid label:nth-child(4){grid-column:span 3}
 .grid label:nth-child(2),.grid label:nth-child(3){grid-column:span 2}
}
@media(max-width:365px){
 #steps button{display:grid;align-content:center}.line strong small,.line aside small{font-size:.75rem}
 .grid{gap:.55rem .4rem}.grid select{font-size:.82rem}
}
@media print{
 body,header{background:white;color:var(--ink)}header p,header small{color:var(--ink)}
 nav,button,.perma,.jump{display:none}.matrix{overflow:visible}table,td,th{font-size:8pt;padding:.2rem}
 section{break-inside:avoid}
}
"""


PAGE = """<!doctype html>
<html lang="en" id="top"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · From dog to cat</title>
<style>__CSS__</style><noscript><style>.live{display:none}</style></noscript></head>
<body><a class="skip" href="#edit">Skip to the first example</a>
<header><div class="frame">
<div class="bar"><div class="brand"><i></i><i></i>TinyStories</div>__MAIN__</div>
<h1>From dog to cat</h1>
<p>Move a stored sentence toward a new noun and watch what comes back.
Then follow one missing name through five readers trained on the same vocabulary.</p>
</div></header>
<main class="frame">
<nav aria-label="In this guide"><a href="#edit">01 · Edit a noun</a><a href="#transfer">02 · Try an analogy</a>
<a href="#word">03 · Find Kate</a><a href="#loss">04 · Count lost words</a>__REPAIR_NAV__</nav>
<noscript>Enable JavaScript for the slider and full vocabulary. The first example and key comparisons appear below.</noscript>

<section id="edit">
<div class="head"><span class="kicker">01 · F288 · Two vectors for eight subwords</span><a class="perma live" id="edit-link" href="#edit">Link to this edit</a></div>
<h2>What comes halfway?</h2>
<p>Drag through nine saved readings from F263 Mean. We added a little more of the same change each time.
The model chose the most likely subword at each position.</p>
<div class="live">
<div class="jump"><small>Try</small>
<button data-case="0,4">Max’s dog</button><button data-case="32,8">Missing Kate</button>
<button data-case="128,3">Reverse it</button><button data-case="2328,8">A failed edit</button>
<button data-case="256,8">Puppy → kitten</button></div>
<div class="controls">
<div class="grid">
<label>Change<select id="pair"></select></label><label>Noun position<select id="place"><option value="0">4th token</option><option value="1">5th token</option></select></label>
<label>Name<select id="name"></select></label><label>Ending<select id="end"></select></label>
</div>
<div class="box">
<div class="coarse"><span><small>Input</small> <span id="baseline"></span></span><span class="tick" id="address"></span></div>
<div aria-live="polite" aria-atomic="true"><div id="sentence"></div><div id="verdict"></div></div>
</div>
<div class="head" style="margin-top:1rem"><label for="strength-slider">Fraction of the full edit</label>
<output id="strength" for="strength-slider"></output></div>
<input id="strength-slider" type="range" min="0" max="8" step="1" value="4">
<div id="steps" role="group" aria-label="Saved steps and their decoded nouns"></div>
<div id="step-rate"></div><div class="gauge" id="composition" aria-hidden="true"><i></i><i></i><i></i></div>
<div id="shares" class="legend"></div>
</div>
<details><summary>Where did the change come from?</summary>
<p>We compared 64 pairs of reference sentences. The two sentences in each pair differed in one noun.
Subtracting the two stored vectors from their counterparts gave a change for each pair. We averaged those changes.</p>
<div class="pair"><article class="card"><small>One reference pair</small><div class="phrase" id="example-a"></div><div class="phrase" id="example-b"></div></article>
<article class="card"><small>New sentence and its requested result</small><div class="phrase" id="test-a"></div><div class="phrase" id="test-b"></div></article></div>
<p>For each step we added that fraction of the average change to the new sentence’s original vectors,
restored each vector to unit length and saved both in 16-bit precision. The reader received only those bytes.
The full edit uses 512 numbers and takes 4,096 bytes in 64-bit precision. The two-vector sentence takes 1,024 bytes.</p>
</details>
</div>
<noscript><p>Max found a dog in the woods. Halfway through the edit he found a girl. At full strength he found a cat.</p></noscript>
<p class="note">The edit came from paired examples with different names, verbs and endings.
Moving smoothly in the model’s representation can produce sudden changes in the text. All results here come from saved model decisions.</p>
</section>

<section id="transfer">
<div class="head"><span class="kicker">02 · F288 · Transfer</span><a class="perma live" id="transfer-link" href="#transfer">Link to these readings</a></div>
<h2>Can a puppy teach us about a dog?</h2>
<p>Both original F259 readers made all 2,560 direct edits perfectly. They never got the whole requested sentence by borrowing the change from a related pair. One word’s position mattered too.</p>
<div class="live">
<div class="row"><label>Reader<select id="reader"></select></label>
<label>Compare<select id="mode"><option value="methods">Directions on one reader</option><option value="readers">Readers on one direction</option></select></label>
<label id="policy-label" hidden>Direction<select id="policy"></select></label></div>
<div class="head"><div><small>Requested result</small><div id="wish"></div></div><a id="backlink" href="#edit">Change sentence ↑</a></div>
<div class="guide" id="policies"></div>
<p class="note">Each row uses a complete edit where applicable. The percentage counts exact matches to the requested eight IDs across all 2,560 inputs.
<span class="error">Underlines</span> mark errors outside the requested noun. Some were already present in the unedited reading.</p>
<details><summary>How do the controls work?</summary>
<p><b>Direct</b> uses the same noun pair in a new sentence. <b>Analogy</b> borrows a related pair in the same position.
<b>Moved</b> estimates the change one position away, across the boundary between slots.
<b>Moved + swap</b> also exchanges the two halves of that change.
<b>Unrelated</b> matches the length of the direct change using two other groups.
The two reverse tests subtract the named change. <b>Given target</b> starts with the requested sentence as input, so it only tests reading.</p>
<p><b>Mean</b> summarizes each half by averaging contextual vectors. <b>Vector</b> uses two learned requests.
F259 trained on eight-token groups. F263 continued training with merges up to 64 tokens.
F264 G4 uses eight dictionary codes in 12 bytes and must choose new codes after each change.</p>
</details>
<h3>All five readers on the same edits</h3>
<div class="matrix" tabindex="0" role="region" aria-label="Overall edit results"><table>
<thead><tr><th>Reader</th><th>Unedited</th><th>Noun</th><th>Direct</th><th>Unrelated</th><th>Moved</th><th>Analogy</th></tr></thead>
<tbody id="overall"></tbody></table></div>
<p class="note">Unedited compares with the source. Noun counts just the requested ID after the direct edit.
The remaining columns require the complete requested sentence.</p>
</div>
<p class="callout"><b>F288’s primary result was inconclusive.</b> The F263 Mean reader already missed 320 of 2,560 sentences before editing. Every one began with Kate.
Both F263 readers missed the 90% minimum for reading the whole sentence. Only the two F259 readers met every prerequisite.</p>
</section>

<section id="word">
<div class="head"><span class="kicker">03 · F292 · Follow a subword</span><a class="perma live" id="word-link" href="#word">Link to this subword</a></div>
<h2>What happened to Kate?</h2>
<p>The tokenizer uses two different IDs for Kate. One includes a leading space, shown as <code>·</code>.
F259 read all 19 instances with a space and all three without. Both F263 readers and F279 missed all 22, even from eight-token packets.</p>
<div class="live">
<div class="jump"><button data-id="8281">·Kate</button><button data-id="9451">Kate</button><button data-id="5872">·Fifi</button>
<button data-id="6725">·Wally</button><button data-id="514">·dog</button><button data-id="262">·the</button></div>
<div class="row">
<label>Search all 10,000 IDs<input type="search" id="search" autocomplete="off" placeholder="Text or an ID number"></label>
<label><span id="match-label">Matching subwords</span><select id="matches"></select></label>
<label id="record">Story occurrence<select id="occurrence"></select></label>
</div>
<div id="word-card" class="card" aria-live="polite">
<div class="head"><div><small>Subword</small><div id="focus-word"></div></div><div id="word-frequency"></div></div>
<small id="where"></small><div class="phrase" id="excerpt"></div>
</div>
<div class="matrix" tabindex="0" role="region" aria-label="Selected subword by reading depth">
<table><thead><tr><th>Reader</th><th>Inserted</th><th>8</th><th>16</th><th>32</th><th>64</th><th>128</th><th>256</th></tr></thead>
<tbody id="single"></tbody></table></div>
<p class="note"><b>Inserted</b> counts copies of this ID across 32 controlled trials. The numbers 8–256 indicate packet length. Each cell shows the actual subword returned at the highlighted position when the reader starts from a packet covering that many tokens.
A check marks an exact ID match. A dash means there was no test. Only Kate has a full list of occurrences. Other IDs use the first occurrence in the open text, when available.</p>
</div>
</section>

<section id="loss">
<div class="head"><span class="kicker">04 · F292 · Vocabulary coverage</span><a class="perma live" id="loss-link" href="#loss">Link to this comparison</a></div>
<h2>One vote per subword</h2>
<p>A model can copy nearly all the running text and still miss many distinct words. F263 Mean copied 98.28% of token occurrences in the F263 sample from 64-token roots. In this different sample it copied 73.58% of eligible first occurrences at the same depth.</p>
<div class="live">
<div class="row"><label>Compare checkpoints<select id="chain"><option value="Mean">F259 Mean → F263 Mean</option>
<option value="Vector">F259 Vector → F263 Vector</option><option value="Deep">F263 Mean → F279 Mean</option></select></label>
<label>Count this group<select id="band"></select></label></div>
<div id="totals"></div>
<p class="note">We put each ID into all eight positions of four test sentences. A loss requires at least 24 copies in 32 trials before and zero afterward. A gain requires the reverse. Story confirmation requires the first natural example to go from correct to incorrect when read from an eight-token packet.</p>
<h3>How often did each reader copy the inserted ID?</h3>
<div class="legend" id="bar-key"></div>
<div class="guide" id="breakdown"></div>
<p class="note">Training counts are for each ID in the training corpus. The five bands include every ID.
The primary group takes IDs seen at least 1,000 times and excludes all 16 space-prefixed names used in F288.
Select a loss count to inspect examples.</p>
<div class="row"><label id="lost-label"><span>Lost subwords in the selected group</span><select id="lost-list"></select></label>
<button id="inspect">Inspect this subword ↑</button></div>
<h3>First occurrence in a story</h3>
<p id="natural-label" class="note"></p>
<div class="matrix" tabindex="0" role="region" aria-label="Natural first occurrence accuracy by depth">
<table><thead><tr><th>Reader</th><th>8</th><th>16</th><th>32</th><th>64</th><th>128</th><th>256</th></tr></thead>
<tbody id="natural"></tbody></table></div>
</div>
<p class="callout"><b>For F259 Mean → F263 Mean, 810 of 5,281 eligible IDs met the loss criterion.</b>
Of the 776 represented in stories, 763 also went from correct to wrong there. The checkpoints differed in training time, objectives and sampling, so this comparison cannot isolate the effect of recursion.</p>
</section>
__REPAIR__
</main>
<footer class="frame"><div class="head"><strong>TinyStories · Open report examples</strong><a href="#top">Back to top ↑</a></div>
<p>All controls work offline. The examples use subword IDs. A piece can include a space or only part of a word. Incomplete UTF-8 bytes are shown with escapes. The closed exam stayed sealed.</p>
<details><summary>Verified input records</summary><ul id="proof">__PINS__</ul></details>
</footer>
<script id="payload" type="application/json">__PAYLOAD__</script><script>__SCRIPT__</script>
</body></html>
"""


REPAIR = """<section id="repair" class="live">
<div class="head"><span class="kicker">05 · F295 · Restoring the text table</span><a id="repair-link" class="perma" href="#repair">Link to this intervention</a></div>
<h2>Can the old vocabulary bring it back?</h2>
<p>Freeze the F263 reader. Replace its text table with the earlier F259 version on the way in, on the way out, or both.
Change all 10,000 rows together. Try restoring just the length or direction of each vector.</p>
<div class="row"><label>Reader<select id="arm"><option>Mean</option><option>Vector</option></select></label>
<label>Packet size<select id="path"><option value="leaf">8 tokens</option><option value="root">64 tokens</option></select></label>
<label>Group<select id="subset"><option value="0">Lost at the leaf</option><option value="1" selected>Eligible first occurrences</option>
<option value="2">Other contexts</option><option value="3">All running tokens</option><option value="4">Exact 64-token passages</option></select></label></div>
<p id="repair-label"></p>
<div class="jump"><small>Old input lengths · Mean · 8 tokens</small>
<button id="rescued">Show a rescue</button><button id="damaged">Show new damage</button></div>
<div id="repair-example" class="phrase"></div>
<div class="matrix" tabindex="0" role="region" aria-label="Changes versus the unchanged text table">
<table><thead><tr><th>Table change</th><th id="current-word">Chosen ID</th><th>Accuracy</th><th>Repaired</th><th>Damaged</th><th>Net</th></tr></thead>
<tbody id="repair-rows"></tbody></table></div>
<p class="note">The column with the subword follows the <a id="repair-case" href="#word">selected story example</a> above, independent of the group. Repaired and damaged count changes from the unchanged F263 reader in that group.
The lost group contains first occurrences that F259 copied and F263 missed at the eight-token leaf.
The other contexts use separate blocks of the same open split. All running tokens and exact passages use the original F263 sample.</p>
<p id="repair-result" class="callout"></p>
</section>"""


SCRIPT = r"""
"use strict";
(()=>{
 const $=name=>document.getElementById(name);
 const {vocab,edits:E,integrity:I,repair:R}=JSON.parse($('payload').textContent);
 const el=(tag,value,style)=>{
   const x=document.createElement(tag);
   if(value!=null)x.textContent=value;
   if(style)x.className=style;
   return x;
 };
 const unpack=(str,small=false)=>{
   const bytes=Uint8Array.from(atob(str),c=>c.charCodeAt(0));
   if(small)return bytes;
   const view=new DataView(bytes.buffer);
   return Uint16Array.from({length:bytes.length/2},(_,i)=>view.getUint16(i*2,true));
 };
 const N=2560, row=(items,i)=>items.subarray(8*i,8*i+8);
 const source=unpack(E.src),reference=unpack(E.ref),leaf=unpack(I.leaf);
 for(const a of Object.values(E.arms))for(const p of Object.values(a.policies))p.ids=unpack(p.ids);
 for(const a of Object.values(I.arms)){a.count=unpack(a.count,true);a.natural=unpack(a.natural)}
 if(R)for(const a of Object.values(R.arms))for(const p of Object.values(a))p.ids=unpack(p.ids);
 const pretty=k=>k==='G4'?'F264 G4':k.slice(0,4)+' '+k.slice(4);
 const pct=(a,b)=>b?(100*a/b).toFixed(2)+'%':'—';
 const num=n=>n.toLocaleString('en-US');
 const visible=i=>vocab[i].replaceAll(' ','·').replaceAll('\n','↵').replaceAll('\r','␍').replaceAll('\t','⇥');
 const token=i=>vocab[i].trim()||visible(i);
 const change=(name,fn)=>$(name).addEventListener('change',fn);
 const entries=(name,items)=>$(name).replaceChildren(...items.map(([value,title])=>new Option(title,value)));
 const choose=(name,value)=>{
   if([...$(name).options].some(o=>o.value===String(value)))$(name).value=value;
 };
 const status=(n,k)=>num(n)+' / '+num(k);
 const addRow=(target,title,cells,selected=false)=>{
   const tr=el('tr',null,selected?'chosen':'');
   const th=el('th',title);th.scope='row';tr.append(th);
   const headings=$(target).parentElement.tHead.rows[0].cells;
   cells.forEach((cell,i)=>{
     const td=cell instanceof Node?cell:el('td',cell);
     td.dataset.label=headings[i+1].textContent;
     tr.append(td);
   });
   $(target).append(tr);
   return th;
 };
 const href=(name,args)=>'#'+name+'?'+new URLSearchParams(args);
 const link=(name,args)=>$(name+'-link').setAttribute('href',href(name,args));
 const label=(id,value)=>{$(id).textContent=value};
 const nounPos=i=>3+(i>>6&1);
 const noun=(x,i)=>x[8*i+nounPos(i)];
 const pair=(i,x=source)=>token(noun(x,i))+' → '+token(noun(x,i^128));
 const methods=['Plain','Direct','Analogy','Position','Swap','Unrelated','Inverse','Anti','Target'];
 const names=['Unedited','Direct','Analogy','Moved','Moved + swap','Unrelated','Reverse direct','Reverse analogy','Given target'];
 const traces=['Plain','t1','t2','t3','t4','t5','t6','t7','Direct'];
 const readers=['F259Mean','F259Vector','F263Mean','F263Vector','G4'];
 const classify=(v,i)=>v===noun(source,i)?'source':v===noun(source,i^128)?'target':'other';
 function sentence(parent,ids,i,compare=true){
   parent.replaceChildren();
   const original=row(source,i);
   ids.forEach((k,j)=>{
     const what=j===nounPos(i)?classify(k,i):compare&&original[j]!==k?'error':'';
     const word=vocab[k];
     if(j>0&&word.startsWith(' '))parent.append(' ');
     const span=el('span',word.replace(/^ /,''),what);
     if(!span.textContent)span.textContent=visible(k)||'∅';
     span.title='Position '+(j+1)+' · ID '+k;
     parent.append(span);
   });
 }
 function referencePair(i){
   const r=i&~63;
   sentence($('example-a'),row(reference,r),i,false);
   sentence($('example-b'),row(reference,r^128),i,false);
   sentence($('test-a'),row(source,i),i);
   sentence($('test-b'),row(source,i^128),i);
 }
 function draw(i,s){
   const fields=E.arms.F263Mean.policies, step=fields[traces[s]], pred=row(step.ids,i);
   sentence($('baseline'),row(source,i),i);
   sentence($('sentence'),pred,i);
   label('address','Example '+num(i+1)+' of 2,560');
   const x=pred[nounPos(i)], key=classify(x,i);
   const kept=Array.from(pred).filter((v,j)=>j!==nounPos(i)&&v===source[i*8+j]).length;
   label('verdict',pair(i)+'  ·  '+({source:'Original noun',target:'Requested noun',other:'A different subword'})[key]+
         '  ·  '+kept+' of 7 surrounding tokens correct');
   label('strength',s+' / 8 · '+(s/8*100)+'%');
   $('strength-slider').setAttribute('aria-valuetext',s+' eighths, reads '+token(x));
   const buttons=$('steps').children;
   traces.forEach((name,k)=>{
     const v=noun(fields[name].ids,i), b=buttons[k];
     b.className=({source:'start',target:'goal',other:'else'})[classify(v,i)];
     b.setAttribute('aria-pressed',s===k);
     b.setAttribute('aria-label','Step '+k+' of 8, '+token(v));
     b.replaceChildren(el('span',k+'/8'),token(v));
   });
   const n=step.source,y=step.noun,counts=[n,N-n-y,y];
   Array.from($('composition').children).forEach((b,j)=>{b.style.width=100*counts[j]/N+'%'});
   $('shares').replaceChildren(...counts.map((v,j)=>el('span',
          ['Original','Other','Requested'][j]+' '+pct(v,N),['source','other','target'][j])));
   $('step-rate').replaceChildren(el('b',status(step.exact,N)),'sentences match the complete request at this step.');
   referencePair(i);
   link('edit',{row:i+1,step:s});
 }
 function direction(i,method){
   const rev=pair(i^128),other=pair(i^256),different=i^64;
   let a=512*((Math.floor(i/512)+1)%5)+(i&256),b=512*((Math.floor(i/512)+2)%5)+(i&256);
   if(i&128)[a,b]=[b,a];
   return {Plain:'No change',Direct:pair(i),Analogy:other,Position:pair(i)+' at '+(nounPos(different)+1),
           Swap:pair(i)+' at '+(nounPos(different)+1),Unrelated:token(noun(source,a))+' → '+token(noun(source,b)),
           Inverse:rev,Anti:pair(i^384),Target:'Read the answer'}[method];
 }
 function compare(i){
   const reader=$('reader').value, mode=$('mode').value, method=$('policy').value;
   const single=mode==='methods';
   $('reader').parentElement.hidden=!single;
   $('policy-label').hidden=single;
   sentence($('wish'),row(source,i^128),i);
   $('policies').replaceChildren();
   for(const [k,p] of single?methods.map(p=>[reader,p]):readers.map(k=>[k,method])){
     const choices=E.arms[k].policies[p], pred=row(choices.ids,i);
     const hits=pred.reduce((n,v,j)=>n+(v===source[(i^128)*8+j]),0);
     const item=el('div',null,'line');
     const title=el('strong',single?names[methods.indexOf(p)]:pretty(k));
     title.append(el('small',direction(i,p)));
     const txt=el('div',null,'phrase');
     sentence(txt,pred,i);
     const tally=el('aside',hits+'/8 correct',hits===8?'yes':'');
     tally.append(el('small',pct(choices.exact,N)+' exact overall'));
     item.append(title,txt,tally);
     $('policies').append(item);
   }
   $('overall').replaceChildren();
   for(const key of readers){
     const a=E.arms[key],p=a.policies;
     const th=addRow('overall',pretty(key),[a.intact,p.Direct.noun,p.Direct.exact,p.Unrelated.exact,
       p.Position.exact,p.Analogy.exact].map(n=>pct(n,N)),key===reader&&single);
     th.append(el('small',a.eligible?'Qualified':'Below threshold'));
   }
   link('transfer',{row:i+1,reader,mode,policy:method});
   $('backlink').href=$('edit-link').getAttribute('href');
 }
 function ending(j){
   const old=$('end').value;
   entries('end',Array.from({length:8},(_,k)=>[k,Array.from(row(source,64*j+k).slice(4+j,7),x=>vocab[x]).join('').trim()]));
   choose('end',old);
 }
 function sentenceIndex(){
   return +$('pair').value*128 + +$('place').value*64 + +$('name').value*8 + +$('end').value;
 }
 function render(){
   const i=sentenceIndex();
   draw(i,+$('strength-slider').value);compare(i);
 }
 function setCase(i,s){
   $('pair').value=i>>7;
   $('place').value=(i>>6)&1;
   $('name').value=(i>>3)&7;
   ending((i>>6)&1);
   $('end').value=i&7;
   $('strength-slider').value=s;
   render();
 }
 entries('pair',Array.from({length:20},(_,j)=>[j,pair(128*j)]));
 entries('name',Array.from({length:8},(_,j)=>[j,token(source[j*64])]));
 entries('reader',readers.map(k=>[k,pretty(k)]));$('reader').value='F263Mean';
 entries('policy',methods.map((k,j)=>[k,names[j]]));$('policy').value='Analogy';
 for(let n=0;n<9;n++){
   const b=el('button');
   b.addEventListener('click',()=>{$('strength-slider').value=n;render()});
   $('steps').append(b);
 }
 document.querySelectorAll('[data-case]').forEach(b=>b.addEventListener('click',()=>setCase(...b.dataset.case.split(',').map(Number))));
 for(const key of ['pair','name','end','reader','mode','policy'])change(key,render);
 change('place',()=>{ending(+$('place').value);render()});
 $('strength-slider').addEventListener('input',render);
 setCase(0,4);
 // Each ID has 32 inserted trials, a first natural occurrence if present,
 // and for the two Kate IDs a separate exhaustive list of occurrences.
 const all=Array.from({length:10000},(_,x)=>x);
 const firstIndex=new Map(I.targets.slice(0,7808).map((id,k)=>[id,k]));
 const kate=[8281,9451];
 const idTitle=i=>visible(i)+' · ID '+i;
 let chosen=8281,addr=0;
 function cell(value,truth){
   if(value==null)return el('td','—');
   const hit=value===truth;
   const c=el('td',visible(value)+(hit?' ✓':' ×'),hit?'good':'bad');
   c.title='ID '+value+(hit?' · correct':' · incorrect');
   return c;
 }
 function present(){
   const i=chosen;
   const onStory=addr>=0;
   label('focus-word',idTitle(i));
   const inPrimary=I.frequency[i]>=1000&&!I.actors.includes(i);
   label('word-frequency',num(I.frequency[i])+' training occurrences · '+(inPrimary?'Eligible':'Outside primary group'));
   label('where',onStory?'Source · 8 tokens · offset '+num(I.markers[addr])+' · position '+(1+I.markers[addr]%8):
         'This ID has no occurrence in the open story panel. Only the inserted trials are available.');
   $('excerpt').replaceChildren();$('excerpt').hidden=!onStory;
   if(onStory){
     const ids=row(leaf,addr);
     ids.forEach((x,j)=>{
       const text=vocab[x],at=j===I.markers[addr]%8;
       if(text.startsWith(' ')&&j>0)$('excerpt').append(' ');
       const part=el('span',text.trim()||visible(x),at?'selected':'');
       part.title='ID '+x;
       $('excerpt').append(part);
     });
   }
   $('single').replaceChildren();
   for(const [key,a] of Object.entries(I.arms)){
     const values=[a.count[i]+'/32'];
     for(let j=0;j<6;j++)values.push(cell(onStory&&j<a.depth?a.natural[j*7830+addr]:null,i));
     addRow('single',pretty(key),values);
   }
   document.querySelectorAll('[data-id]').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.id===i));
   link('word',{id:i,at:addr});
   if(R)repair();
 }
 function selectID(i,at){
   chosen=i;
   const cases=kate.includes(i)?I.targets.map((x,j)=>x===i&&j>=7808?j:-1).filter(j=>j>=0):[firstIndex.get(i)??-1];
   addr=cases.includes(at)?at:cases[0];
   $('record').hidden=cases.length<2;
   entries('occurrence',cases.map((j,n)=>[j,(n+1)+' of '+cases.length+' · '+num(I.markers[j]??0)]));
   $('occurrence').value=addr;
   present();
 }
 function options(query){
   const q=query.trim().toLowerCase();
   const matches=all.filter(i=>q===String(i)||vocab[i].toLowerCase().includes(q)||visible(i).toLowerCase().includes(q));
   function rank(i){return q===String(i)?0:vocab[i].trim().toLowerCase()===q?1:2}
   matches.sort((a,b)=>rank(a)-rank(b)||I.frequency[b]-I.frequency[a]);
   label('match-label',matches.length>100?'First 100 of '+num(matches.length):num(matches.length)+' matches');
   entries('matches',matches.slice(0,100).map(i=>[i,idTitle(i)]));
   $('matches').disabled=!matches.length;
   if(!matches.length)entries('matches',[['','No match · showing prior choice']]);
   else selectID(matches[0]);
 }
 function openID(i,at){
   $('search').value='';
   label('match-label','Selected subword');
   entries('matches',[[i,idTitle(i)]]);
   $('matches').disabled=false;
   selectID(i,at);
 }
 $('search').addEventListener('input',()=>options($('search').value));
 change('matches',()=>selectID(+$('matches').value));
 change('occurrence',()=>{addr=+$('occurrence').value;present()});
 document.querySelectorAll('[data-id]').forEach(b=>b.addEventListener('click',()=>openID(+b.dataset.id)));
 const bands={primary:'Primary group',all:'All IDs',unused:'0',few:'1–99',hundreds:'100–999',thousands:'1,000–9,999',common:'10,000+'};
 const intervals=Object.keys(bands).slice(2);
 const byBand=i=>{
   const f=I.frequency[i];
   return f===0?'unused':f<100?'few':f<1000?'hundreds':f<10000?'thousands':'common';
 };
 function includes(i,band){
   if(band==='primary')return I.frequency[i]>=1000&&!I.actors.includes(i);
   return band==='all'||byBand(i)===band;
 }
 function gauge(value,style){
   const b=el('div',null,'barcell '+style), t=el('div',null,'track');
   const fill=el('i');fill.style.width=(100*value)+'%';
   t.append(fill);b.append(t,pct(value,1));return b;
 }
 function losses(){
   const chain=$('chain').value,band=$('band').value;
   const comp=I.comparisons[chain], a=I.arms[comp.start], b=I.arms[comp.end];
   const x=comp.bands[band], group=a.group[band];
   const metrics=[[status(x.lost,group.count),'IDs lost'],[num(x.gained),'IDs gained'],
       [x.represented?status(x.confirmed,x.represented):'—','Losses confirmed in stories']];
   $('totals').replaceChildren(...metrics.map(([score,title])=>{
     const box=el('article');box.append(el('strong',score),el('span',title));return box;
   }));
   $('bar-key').replaceChildren('Training occurrences per ID',el('span','Top · '+pretty(comp.start),'source'),
                               el('span','Bottom · '+pretty(comp.end),'target'));
   for(const category of intervals){
     const row=$('bars-'+category),left=a.group[category],right=b.group[category],res=comp.bands[category];
     row.querySelector('small').textContent=num(left.count)+' IDs';
     const bars=row.querySelector('.sides');
     bars.replaceChildren(gauge(left.inserted,'before'),gauge(right.inserted,'after'));
     const side=row.querySelector('.side');
     side.querySelector('small').textContent=num(left.missed)+' → '+num(right.missed)+' never copied';
     const button=side.querySelector('button');
     button.textContent=num(res.lost)+' lost · '+num(res.gained)+' gained';
     button.setAttribute('aria-label',bands[category]+' training occurrences, '+button.textContent);
     row.style.backgroundColor=category===band?'#edf4f2':'';
   }
   const lost=all.filter(i=>a.count[i]>=24&&b.count[i]===0&&includes(i,band))
                 .sort((j,k)=>I.frequency[k]-I.frequency[j]);
   const list=lost.map(i=>[i,idTitle(i)+' · '+num(I.frequency[i])+' training occurrences']);
   entries('lost-list',list.length?list:[['','No losses under this criterion']]);
   $('lost-list').disabled=$('inspect').disabled=!lost.length;
   label('natural-label',num(group.observed)+' of '+num(group.count)+' IDs in the selected group appeared in the story panel. Each represented ID gets one vote.');
   $('natural').replaceChildren();
   for(const key of [comp.start,comp.end]){
     const line=I.arms[key].group[band],values=line.hits.map(n=>pct(n,line.observed));
     while(values.length<6)values.push('—');
     addRow('natural',pretty(key),values);
   }
   link('loss',{chain,band});
 }
 entries('band',Object.entries(bands).map(([k,t])=>[k,t+(intervals.includes(k)?' training occurrences':'')]));
 for(const category of intervals){
   const box=el('div',null,'group'), name=el('div'), side=el('div',null,'side');
   name.append(el('strong',bands[category]),el('small'));
   const b=el('button',null,'band-jump');
   b.addEventListener('click',()=>{
     $('band').value=category;losses();
     if($('lost-list').disabled)$('band').focus();else $('lost-list').focus();
   });
   side.append(b,el('small'));
   box.id='bars-'+category;
   box.append(name,el('div',null,'sides'),side);
   $('breakdown').append(box);
 }
 change('chain',losses);change('band',losses);
 $('inspect').addEventListener('click',()=>{
   openID(+$('lost-list').value);
   $('word').scrollIntoView();
   $('search').focus({preventScroll:true});
 });
 function repair(){
   const arm=$('arm').value,path=$('path').value,k=+$('subset').value;
   const methods=['Current',...['Old','Norm','Direction'].flatMap(x=>['Both','Input','Output'].map(y=>x+y))];
   const what={Old:'Old table',Norm:'Old lengths',Direction:'Old directions'};
   const group=R.arms[arm], unchanged=group.Current[path][k];
   label('current-word',visible(chosen)+' · ID '+chosen);
   const duplicate=$('excerpt').cloneNode(true);
   duplicate.removeAttribute('id');
   duplicate.hidden=false;
   if(addr<0)duplicate.textContent='No natural occurrence available.';
   $('repair-example').replaceChildren(...duplicate.childNodes);
   label('repair-label',status(unchanged.correct,unchanged.n)+' correct before intervention. Changes below are measured on the same sample.');
   $('repair-case').href=$('word-link').getAttribute('href');
   $('repair-rows').replaceChildren();
   for(const m of methods){
     const r=group[m][path][k], x=group[m].ids[addr+(path==='leaf'?0:7830)];
     const words=m.match(/^(Old|Norm|Direction)(Both|Input|Output)$/);
     const delta=r.fixed-r.damaged;
     addRow('repair-rows',words?what[words[1]]+' · '+words[2].toLowerCase():'Unchanged',
       [cell(addr<0?null:x,chosen),pct(r.correct,r.n),num(r.fixed),num(r.damaged),
        el('td',(delta>0?'+':'')+num(delta),delta<0?'bad':delta>0?'good':'')],m==='OldBoth');
   }
   const main=R.arms.Mean.OldBoth.leaf;
   label('repair-result','The primary test restored the old table on both sides of Mean. It repaired '+
       num(main[0].fixed)+' of '+num(main[0].n)+' lost first occurrences and damaged '+num(main[1].damaged)+
       ' previously correct eligible readings. It '+(R.verdict==='success'?'passed':'failed')+
       ' the combined test for recovery, collateral damage and reading ordinary text.');
   link('repair',{arm,path,subset:k,id:chosen,at:addr});
 }
 if(R){
   for(const key of ['arm','path','subset'])change(key,repair);
   for(const [id,word] of Object.entries(R.examples)){
     label(id,(id==='rescued'?'Rescued · ':'Damaged · ')+visible(word));
     $(id).addEventListener('click',()=>{
       $('arm').value='Mean';$('path').value='leaf';$('subset').value=1;
       openID(word);
     });
   }
 }
 openID(8281);losses();
 function restore(){
   const [key,args]=location.hash.slice(1).split('?');
   if(!args)return;
   const params=new URLSearchParams(args);
   const safe=(name,lo,hi,otherwise)=>{
     const v=Number(params.get(name));
     return params.has(name)&&Number.isInteger(v)&&v>=lo&&v<=hi?v:otherwise;
   };
   if(key==='edit'||key==='transfer'){
     for(const name of ['reader','mode','policy'])choose(name,params.get(name));
     setCase(safe('row',1,N,1)-1,safe('step',0,8,4));
   }else if(key==='word'||(key==='repair'&&R)){
     if(key==='repair')for(const name of ['arm','path','subset'])choose(name,params.get(name));
     openID(safe('id',0,9999,8281),safe('at',0,7829,-1));
   }else if(key==='loss'){
     choose('chain',params.get('chain'));choose('band',params.get('band'));losses();
   }else return;
   $(key).scrollIntoView();
 }
 window.addEventListener('hashchange',restore);
 restore();
})();
"""


def html(data, main=None):
    header = '<small>Offline companion</small>'
    if main:
        require(re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9._-]*\.html?',main),'Use a sibling HTML filename for --main')
        header = f'<a href="{escape(main)}">← Main guide</a>'
    repair = data.get('repair') is not None
    hashes = ''.join(f'<li>F{n} · verified.json<br><code>{escape(pin)}</code></li>' for n,pin in data['pins'].items())
    return (PAGE.replace('__CSS__',CSS).replace('__MAIN__',header).replace('__PINS__',hashes)
            .replace('__REPAIR_NAV__','<a class="live" href="#repair">05 · Test repairs</a>' if repair else '')
            .replace('__REPAIR__',REPAIR if repair else '').replace('__SCRIPT__',SCRIPT)
            .replace('__PAYLOAD__',encode(data)))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--batch',type=Path,help='Staged numbered folders')
    inputs.add_argument('--data',type=Path,default=Path.home()/'data/research',help='Published data root')
    parser.add_argument('--main',help='Local filename of the main guide, e.g. index.html')
    repair = parser.add_mutually_exclusive_group()
    repair.add_argument('--repair',dest='repair_pin',action='store_const',const=REPAIR_PIN,help='Include F295')
    repair.add_argument('--repair-pin',help='Explicitly supply a trusted SHA256 of F295 verified.json')
    parser.add_argument('-o','--out',type=Path,help='Output HTML file, default stdout')
    args = parser.parse_args(argv)
    try:
        data = collect(args.batch or args.data,bool(args.batch),args.repair_pin)
        result = html(data,args.main)
        if args.out:
            require(args.out.suffix.lower() in ('.htm','.html'),'Expected HTML output')
            args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(result,encoding='utf8')
        else:
            sys.stdout.write(result)
    except (OSError,KeyError,ValueError,AssertionError) as e:
        parser.error(str(e))


if __name__=='__main__':
    main()
