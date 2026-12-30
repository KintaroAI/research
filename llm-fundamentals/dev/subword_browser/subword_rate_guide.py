"""Build a standalone reading, compression and search guide from verified artifacts.

    python -B subword_rate_guide.py --data ~/data/research -o rates-v1.html
    python -B subword_rate_guide.py --batch /tmp/subtree-1230 -o rates-v1.html

NumPy and Python only. The optional F291 panel requires a trusted result digest.
No model loading, internet, training, or closed examples.
"""
from argparse import ArgumentParser
from base64 import b64encode
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np


PINS = {
    257: '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    259: '8ce558de50a0f46385a43b8570c4c4245c1efe4c14cb993088cdc9622ad7397b',
    262: '16e7ff04cd9853136815d180555de96132c8630daecdf6136b57e750b71d63f6',
    263: 'f1ca4a361f5b85e141e7624dada4a8668d67b93a3cfbdc4b2598c742bad6498b',
    264: '62021ff58ed2825433d63a42538c095642bfa37b2d07536a9484927bcba01ce4',
    270: '24a5c69fabe5149bbe127b822d62860a391c1641147ec1daa268a285c2ee7c8b',
    272: 'ad3df4af1a447d69dd0e8ddb7390f1eebf2debfb4ce79583ff7ae79336c4dff6',
    274: '3adad49bee1ae34808962272de6b6767cdfa6c057a7afceee37f89ffe6f1b068',
    278: '01501d0615df982250854f3f46538e6b8c62e32e100b3071e8fc98bbc163421d',
    280: 'ca86310e3812189f5e137ef6a292a5b842516b105ac64c1720d6a7ec61bec189',
    286: '67db2b2fe1821419fa6596a828b55462779c2a63732041bd1e2b36240c637dd4',
}
RUNS = {257:'corpus',259:'slots',262:'bits',263:'recursive',264:'rate',270:'binary',
        272:'categorical',274:'protected',278:'expanded',280:'trits',286:'keyrate',291:'dictionary'}
# Every common starting offset on the 120-ID and 768-ID report grids.
TREE_ROWS = np.arange(0,2048,5)
LEAF_ROWS = TREE_ROWS*768//120
SIZES = (8,16,32,64)
FAMILIES = {270:dict(Sign=64,Ramp=64,Two=128),280:dict(Hybrid=96,Trit=103),
            291:dict(Hybrid=96,Fixed=96,Learned=96)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def checked(path, digest):
    h = sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(1<<20),b''):
            h.update(block)
    require(h.hexdigest()==digest,f'Unexpected digest for {path}')
    return path


def packed(values, dtype='<u2'):
    return b64encode(np.ascontiguousarray(values,dtype=dtype).tobytes()).decode('ascii')


def integer_ids(x, shape):
    require(x.shape==shape and x.dtype.kind in 'iu' and x.min()>=0 and x.max()<10000,
            f'Invalid ID panel, expected {shape}')


class Archives:
    """Bind the same verified setup, score and example files on either data layout."""
    def __init__(self, root, batch, dictionary_pin):
        root = Path(root).expanduser()
        if not batch and (root/'llm-fundamentals').is_dir():
            root /= 'llm-fundamentals'
        self.pins = dict(PINS)
        if dictionary_pin is not None:
            require(re.fullmatch('[0-9a-f]{64}',dictionary_pin),'Bad F291 digest')
            self.pins[291] = dictionary_pin
        self.paths,self.data,self.setups = {},{},{}
        for n,pin in self.pins.items():
            folder = root/(str(n) if batch else f'exp_{n:05d}')/('001_'+RUNS[n])
            self.paths[n] = folder
            data = self.data[n] = load(checked(folder/'verified.json',pin))
            require(data==load(folder/'scores.json'),f'F{n} has unverified scores')
            setup = self.setups[n] = load(checked(folder/'setup.json',data['setup']))
            for dep,expected in self.pins.items():
                if (dep==257 and n!=257) or f'f{dep}' in setup:
                    require(setup[f'f{dep}']==expected,f'F{n} mixed inputs at F{dep}')
        table = self.file(257,'pieces.json',self.setups[257]['artifacts']['pieces.json'])
        self.pieces = [bytes.fromhex(x) for x in load(table)]
        require(len(self.pieces)==10000,'Expected 10,000 subwords')
        report = self.file(257,'report.bin',self.data[257]['splits']['report']['sha'])
        ids = np.fromfile(report,dtype='<u2')
        self.short = ids[np.arange(16384)[:,None]*120+np.arange(8)]
        self.long = ids[np.arange(2048)[:,None]*768+np.arange(64)]
        np.testing.assert_array_equal(self.short[LEAF_ROWS],self.long[TREE_ROWS,:8])

    def file(self,n,name,digest=None):
        if digest is None:
            digest = self.data[n]['raw'][name]
        return checked(self.paths[n]/name,digest)

    def panel(self,n,arm):
        data = self.data[n]
        if n in (272,274):
            path = self.file(n,'results.npz',data['raw'])
        elif n==278:
            path = self.file(n,arm+'.npz')
        else:
            sha = data['raw'][arm] if n in (280,291) else data['updates'][arm]['raw']
            path = self.file(n,arm+'.npz',sha)
        return np.load(path,allow_pickle=False)


def symbols(packet):
    """Two 12-bit choices per three bytes. One field in each slot uses each triple."""
    require(packet.dtype==np.uint8 and packet.ndim==2 and packet.shape[1]%3==0,'Expected byte triples')
    groups = packet.reshape(len(packet),-1,3).astype('<u2')
    return np.stack((groups[:,:,0]+256*(groups[:,:,1]%16),groups[:,:,1]//16+16*groups[:,:,2]),axis=1)


def identity(ids,wire):
    """Keep the earliest two distinct inputs for each ambiguous packet in report order."""
    require(len(ids)==len(wire) and len(ids)>0,'Mismatched packet and input counts')
    groups = {}
    for i,(packet,x) in enumerate(zip(wire,ids,strict=True)):
        key = bytes(packet)
        if key not in groups:
            groups[key] = [i,None,Counter()]
        entry = groups[key]
        value = bytes(x)
        if entry[2] and value not in entry[2] and entry[1] is None:
            entry[1] = i
        entry[2][value] += 1
    pairs = [[a,b] for a,b,_ in groups.values() if b is not None]
    ceiling = sum(max(c.values()) for _,_,c in groups.values())
    top = max(sum(c.values()) for _,_,c in groups.values())
    return dict(unique=len(groups),clashes=len(pairs),largest=top,lookup=ceiling),pairs


def matched(a):
    """F262 controls separate a capacity limit from an optimization failure."""
    report = {}
    for arm in ('Hard','Direct','Spread','Bits'):
        n = 259 if arm=='Hard' else 262
        info = a.data[n]['updates'][arm]
        with np.load(a.file(n,arm+'-updates.npz',info['log']),allow_pickle=False) as f:
            starts,rates = f['starts'][:5000],f['rates'][:5000]
        if arm=='Hard':
            require(starts.shape==(5000,256) and rates.shape==(5000,),'Bad checkpoint range')
            prior = starts,rates
        else:
            np.testing.assert_array_equal(starts,prior[0])
            np.testing.assert_array_equal(rates,prior[1])
        report[arm] = {k:info['history'][k] for k in ('0','500','2000','5000')}
    require(report['Hard']['0']==report['Spread']['0'],'Mismatched initial validation')
    require(all(report['Hard'][step]['pairs']==1 for step in ('500','2000','5000')) and
            report['Spread']['5000']['pairs']==2006,
            'Bad validation checkpoints')
    return report


def leaves(a):
    bank,stats,clashes = {},{},{}
    ids = a.short
    cases = set(LEAF_ROWS.tolist()) | {0,1}
    sources = len(set(map(bytes,ids)))
    require(sources==15829,'Incorrect distinct leaf inputs')
    for n,reader in [(259,k) for k in ('Hard','Mean','Vector')]+[(264,k) for k in ('G1','G2','G4')]:
        record = a.data[n]['arms'][reader]
        with a.panel(n,reader) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            wire,pred = f['wire'],f['pred']
            width = record['wire_bytes']
            require(wire.shape==(len(ids),width) and wire.dtype==np.uint8,'Wrong leaf width')
            integer_ids(pred,(5,16384,8))
            if width<1024:
                codes = f['codes'].reshape(len(ids),2,-1)
                np.testing.assert_array_equal(symbols(wire),codes)
            else:
                require(np.isfinite(wire.view('<f2')).all(),'Invalid FP16 payload')
        if reader=='Hard':
            require((pred[0]==a.pieces.index(b'.')).all(),'Unexpected collapsed reading')
        hits = pred[0]==ids
        np.testing.assert_array_equal(pred[1],np.roll(pred[0],len(ids)//2,axis=0))
        info,pairs = identity(ids,wire)
        np.testing.assert_allclose([record['pairs'],record['colliding_pairs'],record['top'],record['ceiling'],
                                    record['clean']['acc'],record['clean']['exact'],record['shuffle']['acc']],
                                   [info['unique'],info['clashes'],info['largest']/len(ids),info['lookup']/len(ids),
                                    hits.mean(),hits.all(1).mean(),(pred[1]==ids).mean()],rtol=0,atol=1e-12)
        # Verify both sides of each displayed collision actually read identically.
        for i,j in pairs:
            require((ids[i]!=ids[j]).any() and (wire[i]==wire[j]).all(),'Bad collision pair')
            np.testing.assert_array_equal(pred[0,i],pred[0,j])
            cases.update([i,j])
        if reader in ('G1','G2'):
            clashes[reader] = pairs
        stats[reader] = dict(**info,study=n,width=width,count=int(hits.sum()),exact=int(hits.all(1).sum()),
                             donor=record['shuffle']['acc'],steps=a.data[n]['updates'][reader]['steps'])
        bank[reader] = pred[0],wire
    require(stats['Hard']['unique']==1 and stats['G4']['clashes']==0,'Unexpected leaf identity')
    rows = sorted(cases)
    for reader,(pred,wire) in bank.items():
        stats[reader].update(pred=packed(pred[rows]),wire=packed(wire[rows],'u1'))
    out = dict(rows=rows,proper=sources,ids=packed(ids[rows]),examples=clashes,arms=stats)
    return out,tuple(v[LEAF_ROWS] for v in bank['G4'])


def metrics(ids,pred,donor,wire,size):
    """At each depth all 64 output positions are read, from 64/size independent packets."""
    integer_ids(pred,ids.shape)
    integer_ids(donor,ids.shape)
    np.testing.assert_array_equal(donor,np.roll(pred,len(pred)//2,axis=0))
    require(ids.size%size==0 and wire.dtype==np.uint8 and len(wire)==ids.size//size,'Wrong tree size')
    ok = ids==pred
    distribution = Counter(map(bytes,wire))
    return dict(span=size,each=wire.shape[1],packets=64//size,cost=64//size*wire.shape[1],
                unique=len(distribution),largest=max(distribution.values()),total=len(wire),
                correct=int(ok.sum()),accuracy=float(ok.mean()),leaf=float(ok.reshape(-1,8).all(1).mean()),
                exact=float(ok.reshape(-1,size).all(1).mean()),complete=int(ok.all(1).sum()),
                donor=float((donor==ids).mean()),pred=packed(pred[TREE_ROWS]))


def resemblance(guess,actual,expected):
    """Check each continuous child against both the intended packet and its sibling."""
    def unit(x):
        v = x.view('<f2').astype('f8')
        radius = np.linalg.norm(v,axis=1,keepdims=True)
        require(np.all(radius>0) and np.isfinite(radius).all(),'Invalid real-valued child')
        return v/radius
    x,y = unit(guess),unit(actual)
    pair = np.column_stack([(x*y).sum(1),(x*y[np.arange(len(y))^1]).sum(1)])
    np.testing.assert_allclose(pair.mean(0),[expected['cosine'],expected['swapped']],rtol=0,atol=1e-11)
    return dict(hit=expected['cosine'],sibling=expected['swapped'],
                pair=packed(pair.reshape(2048,-1)[TREE_ROWS],'<f8'))


def tree(a,anchor):
    readers = {}
    for n,name in ((263,'Mean'),(263,'Vector'),(272,'Joint'),(274,'Protected')):
        discrete = n!=263
        record = a.data[n] if discrete else a.data[n]['arms'][name]
        levels = []
        with a.panel(n,name) as f:
            ids = f['ids']
            np.testing.assert_array_equal(a.long,ids)
            pred = f['pred']
            if discrete:
                donor = f['donor']
            else:
                pred,donor = pred[:,0],pred[:,1]
            wires = [f['wire'+str(j)] for j in range(4)]
            if n==274:
                # Same source bytes and recovered text from the protected G4 reader.
                for compound,leaf in zip((pred[0,:,:8],wires[0][::8]),anchor,strict=True):
                    np.testing.assert_array_equal(compound[TREE_ROWS],leaf)
            for depth,size in enumerate(SIZES):
                wire = wires[depth]
                row = metrics(ids,pred[depth],donor[depth],wire,size)
                require(row['each']==(12 if discrete else 1024),'Unexpected packet length')
                target = record['levels'][depth]
                measures = target if discrete else target['clean']
                reference = target['donor'] if discrete else target['shuffle']['acc']
                np.testing.assert_allclose([row['accuracy'],row['leaf'],row['exact'],row['donor']],
                                           [measures['acc'],measures['leaf' if discrete else 'leaves'],
                                            measures['exact'],reference],rtol=0,atol=1e-12)
                if discrete:
                    require(row['unique']==target['unique'],'Unique packet mismatch')
                    row['wire'] = packed(wire.reshape(2048,-1)[TREE_ROWS],'u1')
                    row['steps'] = []
                    for j in range(depth):
                        guess = f['down'+str(depth)+str(j)]
                        match = symbols(guess)==symbols(wires[j])
                        exact = float(match.all((1,2)).mean())
                        step = target['expand'][str(j)]
                        np.testing.assert_allclose([match.mean(),exact],[step['symbol'],step['whole']],rtol=0,atol=1e-12)
                        row['steps'].append(dict(hit=step['symbol'],whole=step['whole'],
                                                 wire=packed(guess.reshape(2048,-1)[TREE_ROWS],'u1')))
                else:
                    row['steps'] = [resemblance(f[f'down{depth}{j}'],wires[j],record['descent'][f'{depth}{j}'])
                                    for j in range(depth)]
                levels.append(row)
        readers[name] = dict(study=n,levels=levels)
    return dict(ids=packed(a.long[TREE_ROWS]),bytes=[sum(len(a.pieces[i]) for i in row) for row in a.long[TREE_ROWS]],
                rows=TREE_ROWS.tolist(),leaves=LEAF_ROWS.tolist(),arms=readers)


def discrete_root(wire,name):
    """Unpack genuine bytes to measure occupancy in the root channel."""
    if name in ('Learned','Fixed'):
        return symbols(wire).reshape(len(wire),64)
    if name=='Trit':
        digits = ((wire[:,:,None]//(3**np.arange(5)))%3).reshape(len(wire),515)
        require(wire.max()<243 and not digits[:,512:].any(),'Incorrect ternary padding')
        return digits[:,:512]
    fields = np.unpackbits(wire,axis=1,bitorder='little')
    if name=='Hybrid':
        data = fields.reshape(len(wire),256,3)
        return np.stack((data[:,:,0],data[:,:,1]+2*data[:,:,2]),axis=2).reshape(len(wire),512)
    if name=='Two':
        return fields[:,::2]+2*fields[:,1::2]
    require(name in ('Sign','Ramp') and fields.shape[1]==512,'Unexpected binary channel')
    return fields


def roots(a):
    records = {}
    ids = a.long
    for n,arms in FAMILIES.items():
        if n not in a.data:
            continue
        study = a.data[n]
        for name,width in arms.items():
            result = study['arms'][name]
            with a.panel(n,name) as f:
                wire = f['wire']
                row = metrics(ids,f['pred'],f['donor'],wire,64)
                direct,uncut = f['leaf'],f['unconstrained']
                ablate = (f['replaced']==ids).mean((1,2))
                integer_ids(direct,ids.shape)
                integer_ids(uncut,ids.shape)
            fields = discrete_root(wire,name)
            constant = int((fields.min(0)==fields.max(0)).sum())
            require(row['cost']==width==result['bytes'] and row['unique']==result['unique'] and
                    constant==result['constant'],f'F{n} {name} payload mismatch')
            np.testing.assert_allclose([row['accuracy'],row['leaf'],row['exact'],row['donor'],
                                        (ids==direct).mean(),(ids==uncut).mean(),*ablate],
                                       [result[k] for k in ['acc','leaves','exact','shuffle','leaf','uncut']]+
                                       result['replace'],atol=1e-12,rtol=0)
            if n==270:
                before = a.setups[n]['baseline']['2' if name=='Two' else '1']
            else:
                before = study['frozen'][name]['acc']
                with a.panel(n,'Frozen'+name) as f:
                    require((f['pred']==ids).mean()==before,'Frozen reference mismatch')
            row.update(study=n,arm=name,baseline=before,uncut=result['uncut'],
                       constant=constant,wire=packed(wire[TREE_ROWS],'u1'))
            records[f'F{n}{name}'] = row
    return records


def ballots(sim,truth,rival):
    """Accuracy and fractional credit. Rows are queries, columns are the four passages."""
    n = len(truth)
    require(sim.shape==(n,4,4) and np.isfinite(sim).all(),'Invalid retrieval matrices')
    target = np.asarray([truth,np.argsort(truth,axis=1)])
    scores = np.asarray([sim,sim.transpose(0,2,1)])
    if rival is not None:
        other = np.asarray([rival,np.argsort(rival,axis=1)])
        allowed = (np.arange(4)==target[...,None]) | (np.arange(4)==other[...,None])
        scores = np.where(allowed,scores,-np.inf)
    wins = scores>=scores.max(3,keepdims=True)-1e-9
    votes = wins/wins.sum(3,keepdims=True)
    credit = np.take_along_axis(votes,target[...,None],axis=3)[...,0]
    return votes,credit


def search_scores(sim,target,rival,report,prior=None):
    weights,score = ballots(sim,target,rival)
    verify = report['score']['four' if rival is None else 'two']
    np.testing.assert_allclose([score.mean(),score[0].mean(),score[1].mean()],
                               [verify[k] for k in ('estimate','forward','backward')],rtol=0,atol=1e-12)
    if prior is not None:
        overlap = np.minimum(prior,weights).sum(3).mean()
        np.testing.assert_allclose(overlap,report['agreement']['two'],rtol=0,atol=1e-12)
    return weights


def search_cosine(pair):
    """Recreate a hard gallery from the two decoded sets of search keys."""
    views = []
    for side in pair:
        norms = np.linalg.norm(side,axis=1,keepdims=True)
        require(np.isfinite(norms).all() and (norms>0).all(),'Invalid key norm')
        views.append((side/norms).reshape(-1,4,side.shape[1]))
    require(len(views)==2 and views[0].shape==views[1].shape,'Incompatible search panels')
    return views[0]@views[1].transpose(0,2,1)


def search(a):
    data = a.data[286]
    with a.panel(278,'labels') as f:
        truth,rival,random = f['hard_truth'],f['hard_rival'],f['random_truth']
        require(truth.shape==rival.shape==(128,4) and random.shape==(512,4),'F278 shape mismatch')
        for values in truth,rival,random:
            require((np.sort(values,axis=1)==np.arange(4)).all(),'Non-bijective label mapping')
        require((truth!=rival).all(),'F278 invalid comparison')
    with a.panel(278,'inputs') as f:
        question,passage = f['hard_queries'],f['hard_passages']
        integer_ids(question,(128,4,16))
        integer_ids(passage,(128,4,64))
    keys = ['Raw']+[method+str(bits) for bits in (24,96,384) for method in ('Fit','Sample','Sketch')]
    costs = data['costs']
    readers = {}
    for arm in ('Synopsis','Next'):
        bank = readers[arm] = {}
        raw = None
        centers = np.fromfile(a.file(286,arm+'-centers.f64'),dtype='<f8').reshape(2,512)
        for key in keys:
            record = data['views'][arm][key]
            size = costs[key]
            width = size['bytes_per_key']
            field = record['hard']
            scores = field['score']
            tag = f'{arm}-{key}'
            hard = np.fromfile(a.file(286,tag+'-hard.f64'),dtype='<f8').reshape(128,4,4)
            easy = np.fromfile(a.file(286,tag+'-random.f64'),dtype='<f8').reshape(512,4,4)
            hard_votes = search_scores(hard,truth,rival,field,raw)
            search_scores(hard,truth,None,field)
            search_scores(easy,random,None,record['random'])
            if key=='Raw':
                raw = hard_votes
                baseline = hard
            if key.startswith(('Fit','Sample')):
                table = np.fromfile(a.file(286,tag+'-dict.f16'),dtype='<f2').reshape(width*2//3,4096,-1)
                require(table.nbytes==size['dictionary']==4194304,'Expected a shared 4 MiB dictionary')
                require(size['break_even']==size['dictionary']//(1024-width)+1,'Incorrect break-even cost')
            if key.startswith('Sketch'):
                require(size['projection']==width*8*512*4,'Wrong projection size')
            keys_for_browser = {}
            decoded = []
            for i,side in enumerate(('q','p')):
                path = a.file(286,tag+'-hard-'+side+'.bin')
                packets = np.fromfile(path,dtype='u1').reshape(512,width)
                require(len(set(map(bytes,packets)))==field['spread'][side]['unique'],'Incorrect key count')
                if key=='Raw':
                    # First three FP16 numbers per slot for the expandable preview.
                    decoded.append(packets.view('<f2').astype(float)-centers[i])
                    preview = packets.reshape(512,2,512)[:,:,:6]
                else:
                    preview = packets
                    if key.startswith('Sketch'):
                        bits = np.unpackbits(packets,axis=1,bitorder='little')
                        require(bits.shape[1]==width*8,'Incorrect sign budget')
                        decoded.append(bits.astype(float)-.5)
                    else:
                        fields = symbols(packets).transpose(0,2,1).reshape(len(packets),-1)
                        occupancy = field['spread'][side]['occupancy']
                        decoded.append(table[np.arange(len(table)),fields].reshape(512,512).astype(float))
                        used = [len(np.unique(col)) for col in fields.T]
                        require(np.mean(used)==occupancy['mean_used'],'Alias in key fields')
                keys_for_browser[side] = packed(preview,'u1')
                length = a.file(286,tag+'-random-'+side+'.bin').stat().st_size
                require(length+packets.nbytes==width*2560,'Wrong number of keys')
            np.testing.assert_allclose(search_cosine(decoded),hard,rtol=0,atol=1e-12)
            centered = [(x-x.mean((1,2),keepdims=True)).ravel() for x in (baseline,hard)]
            similarity = np.corrcoef(*centered)[0,1]
            np.testing.assert_allclose(similarity,field['correlation'],rtol=0,atol=1e-12)
            require(width*2560+size['dictionary']==size['index'] and size['centers']==centers.nbytes,
                    'Incorrect index cost')
            bank[key] = dict(keys=keys_for_browser,hard=scores['two']['estimate'],four=scores['four']['estimate'],
                             random=record['random']['score']['four']['estimate'],
                             overlap=field['agreement']['two'],similarity=field['correlation'],
                             unique=field['spread']['p']['unique'],scores=packed(hard,'<f8'),
                             ci=field['paired']['Raw']['two']['ci95'] if key!='Raw' else [0.,0.])
    require(data['verdict']['Synopsis']['passed']==[384] and not data['verdict']['Next']['passed'],
            'Unexpected search verdict')
    return dict(query=packed(question),passage=packed(passage),target=truth.tolist(),rival=rival.tolist(),
                views=readers,costs=costs,lexical=a.data[278]['lexical']['hard']['trigram']['two']['estimate'])


def collect(root,batch=False,dictionary_pin=None):
    a = Archives(root,batch,dictionary_pin)
    leaf,anchor = leaves(a)
    forest = tree(a,anchor)
    channel = roots(a)
    gallery = search(a)
    return dict(leaf=leaf,tree=forest,roots=channel,search=gallery,matched=matched(a),
                pieces=[v.decode('utf8','backslashreplace') for v in a.pieces],
                pins=a.pins,dictionary=dict(decision=a.data[291]['decision'],effects=a.data[291]['paired']['Learned'])
                if 291 in a.data else None)


def encode(data):
    return json.dumps(data,separators=(',',':'),allow_nan=False,ensure_ascii=True).replace('<',r'\u003c')


def main(argv=None):
    from rate_view import page
    parser = ArgumentParser(description=__doc__)
    root = parser.add_mutually_exclusive_group()
    root.add_argument('--batch',type=Path,help='Staged folders NUMBER/001_...')
    root.add_argument('--data',type=Path,default=Path.home()/'data/research',help='Published data root')
    parser.add_argument('--dictionary-pin',help='Include F291 using a trusted SHA256 of verified.json')
    parser.add_argument('--main',default='index.html',help='Filename of the adjacent main guide')
    parser.add_argument('-o','--out',type=Path,help='HTML destination, default stdout')
    args = parser.parse_args(argv)
    try:
        require(re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9._-]*\.html?',args.main),'Use a local HTML filename')
        data = collect(args.batch or args.data, bool(args.batch), args.dictionary_pin)
        result = page(encode(data),args.main)
        if args.out:
            require(args.out.suffix.lower() in ('.html','.htm'),'Expected HTML file')
            args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(result,encoding='utf8')
        else:
            sys.stdout.write(result)
    except (ValueError,KeyError,AssertionError,OSError) as problem:
        parser.error(str(problem))


if __name__=='__main__':
    main()
