"""Verified offline examples spanning F405, F410 and F412 on the same open questions."""
import base64
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from site_core import checked,experiment,layout,read,require

HERE = Path(__file__).resolve().parent
F405 = '43df276c48a1f653f946df3b853f6c62a25d792f9cef3a8211c1fc5e4195dba4'
F410 = '82e6d5e50162c34b212e4173e67ddaa3ce088a757aeca1acf957ef6a3a0aa93e'
F412 = '8702169297f971f10127df824d8f8abecdc61c1f699a418065fa324af067f722'
CASES = 4096


def pack(x,dtype='<u2'):
    return base64.b64encode(np.ascontiguousarray(x,dtype=dtype)).decode('ascii')


def build(base):
    old,baseline,first = experiment(base,405,'bankread',F405)
    run,dense,second = experiment(base,410,'rerank',F410)
    final,sparse,cfg = experiment(base,412,'packetbeam',F412)
    require(cfg['f405']==F405 and cfg['f410']==F410,'Unexpected earlier runs')
    require(cfg['draws']==first['draws']==second['draws'],'Changed records')
    corpus,_,meta = experiment(base,257,'corpus',cfg['f257'])
    pieces = read(checked(corpus/'pieces.json',meta['artifacts']['pieces.json']))
    panel,_,source = experiment(base,348,'gap',cfg['f348'])
    witness = read(checked(panel/'source.json',source['source']))
    with np.load(checked(panel/'panel.npz',witness['panels']['source'])) as z:
        ids = np.ascontiguousarray(z['windows'][z['arrival'].ravel()[512:],:128],dtype='i8')
    require(sha256(ids).hexdigest()==cfg['draws']['report'],'Different source')
    records = ids.reshape(-1,16)
    at = np.arange(len(records))
    require(sparse['queries']==dense['queries']==baseline['queries']==len(records)==65536,'Different panel sizes')
    source,prior,_ = experiment(base,398,'twinroots',cfg['f398'])
    with np.load(checked(source/'Hybrid-audit.npz',prior['raw']['Hybrid-audit.npz'])) as z:
        expanded = z['pred'].reshape(-1,16)[:,8:]
    examples = {}
    for arm in ('Three','Hybrid','Shuffled'):
        with np.load(checked(old/(arm+'.npz'),baseline['raw'][arm+'.npz'])) as z:
            levels = z['ranks'][:,:,1]
            for index,width in enumerate((2,16,128,1024,16384)):
                for k in (1,16,128):
                    ok = levels[:,index]<=k
                    expected = baseline['lookup'][arm][str(width)][str(k)]
                    require(expected['all']==int(ok.sum()),'Ranking counts changed')
            if arm=='Hybrid':
                ranks = levels[:,-1]
                point,words = z['ChosenAddress'],z['ChosenWords']
    def add(tag,z,stats,offered,cost):
        pos = z[tag+'Address']
        pred = z[tag+'Words']
        np.testing.assert_array_equal(pred,expanded[pos])
        log = z[tag+'Scores']
        decisions = log.argmax(-1)
        np.testing.assert_array_equal(pos%4,2*decisions[:,0]+decisions[:,1])
        correct = pos==at
        hit = pred==records[:,8:]
        quote = (records[pos,:8]==records[:,:8]).all(1)
        joint = correct&hit.all(-1)
        require(len(pos)==len(records) and 0<=int(pos.min())<=int(pos.max())<len(records),'Invalid passage address')
        metrics = dict(found=correct,exact=hit.all(-1),joint=joint,ids=hit,quote=quote,half=pos//4==at//4)
        for k,v in metrics.items():
            require(int(v.sum())==stats[k],f'{tag} {k} differs')
        require(not np.any(correct&~offered),'Hit outside list')
        examples[tag] = dict(address=pack(pos[:CASES]),words=pack(pred[:CASES]),
                             quote=pack(records[pos[:CASES],:8]),offered=pack(offered[:CASES],'u1'),
                             supplied=int(offered.sum()),stats=stats,cost=cost)
        return joint
    with np.load(checked(run/'results.npz',dense['raw'])) as z:
        np.testing.assert_array_equal(point,z['Sum1Address'])
        np.testing.assert_array_equal(words,z['Sum1Words'])
        for k in (1,4,16,128):
            offered = ranks<=k
            top = z['shortlist'][:,:k]
            np.testing.assert_array_equal(offered,(top==at[:,None]//4).any(1))
            tag = 'Sum'+str(k)
            joint = add(tag,z,dense['rows'][tag],offered,16384+(2*k if k>1 else 0))
            if k==16:
                original = joint
                comparison = top
        for tag in ('Child','Damaged'):
            add(tag,z,dense['rows'][tag],ranks<=16,16416)
    for kind in ('Grouped','Arrival'):
        name = kind+'.npz'
        with np.load(checked(final/name,sparse['raw'][name])) as z:
            for w in (4,16,64):
                k = kind+str(w)
                top = z[k+'Short']
                check = sparse['search'][k]
                offered = (top==at[:,None]//4).any(1)
                require(int(offered.sum())==check['included'],'Candidate opportunity changed')
                overlap = (top[:,:,None]==comparison[:,None]).any(2).sum()
                require(int(overlap)==check['overlap'],'Changed shortlist overlap')
                for tag in ([k,kind+'Child'] if w==16 else [k]):
                    joint = add(tag,z,sparse['rows'][tag],offered,check['total'])
                    require(int((original&joint).sum())==sparse['rows'][tag]['common'],'Changed common hits')
    require(sparse['decision']=='negative' and not sparse['checks']['retained'],'Changed comparison')
    return dict(pieces=pieces,n=CASES,questions=pack(records[:CASES]),answers=examples,
                rank=pack(ranks[:CASES]),lookup=baseline['lookup'],count=len(records),literal=dense['literal'],
                full=baseline['rows']['HybridGivenHalf'],checks=sparse['checks'],search=sparse['search'])


if __name__=='__main__':
    obj = build(Path(sys.argv[1]))
    page = layout('How far can one quote take us?','F405, F410, F412 · Searching 8,192 stories',
                  (HERE/'bank.html').read_text(),obj,(HERE/'bank.js').read_text())
    Path(sys.argv[2]).write_text(page,encoding='utf-8')
