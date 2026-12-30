"""F285. Factorial handoffs, passage offsets, field checks and contamination counts."""
from itertools import product
import numpy as np
from tokenizers import Tokenizer

from audit257 import load

ACTORS = 'Tim Tom Ben Sam Max Bob Joe Alex Jack Dan Rob Jim Fred Leo Adam Ted'.split()
NOUNS = ('rabbit bunny rock stone bicycle bike picture photo hat cap cup mug bag sack dish plate '
         'dog puppy cat kitten flower rose bird parrot toy doll fruit banana coin penny insect beetle '
         'instrument flute tool hammer animal mouse snack cookie gem diamond plant cactus vegetable carrot '
         'container box').split()
BACKGROUND = ['The sun was shining in the sky and the wind was blowing through the leaves.',
              'Some children were running on the grass and others were playing by the big tree.',
              'There were a few clouds high in the sky and the grass was very green.']
SIZES = dict(q=(768,16),r=(768,16),p=(3072,64),e=(1536,16))
PANELS = dict(main='qp',repeat='rp',event='qe',repeat_event='re')
SEED = 2851


def texts(a,b,q,p,i,j,k):
    def short(noun):
        if i:
            return f'Today {b} got a small {noun} from {a} while they were playing at the park.'
        return f'Today {a} gave a small {noun} to {b} while they were playing at the park.'
    if j:
        line = f'At the park, {b} received a little {p} from {a} during their game today.'
    else:
        line = f'At the park, {a} handed a little {p} to {b} during their game today.'
    story = ' '.join(BACKGROUND[:k]+[line]+BACKGROUND[k:])
    return dict(q=short(q),r=short(p),p=story,e=(' ' if k else '')+line)


def generate(f257):
    """Only q,r,p,e reach writers. Each distinct string has its own row."""
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(v) for v in load(f257/'pieces.json')]
    rng = np.random.default_rng(SEED)
    bank = {s:{} for s in SIZES}
    refs = {s:[] for s in SIZES}
    cells,oq,op,locations = [],[],[],{}
    for h,n,i,j,k in product(range(12),range(8),range(2),range(2),range(4)):
        cells.append((h,n,i,j,k))
        canonical = {s:[] for s in SIZES}
        for role,object_id in product(range(2),repeat=2):
            a,b = ACTORS[2*n:2*n+2][::1-2*role]
            offset = 4*h+2*object_id
            q,p = NOUNS[offset:offset+2]
            for s,text in texts(a,b,q,p,i,j,k).items():
                idx = bank[s].setdefault(text,len(bank[s]))
                canonical[s].append(idx)
                if s=='p':
                    assert locations.setdefault(idx,k)==k
        oq.append(rng.permutation(4))
        op.append(rng.permutation(4))
        for s,v in canonical.items():
            refs[s].append(np.array(v)[oq[-1] if s in 'qr' else op[-1]])
    panel = dict(cells=np.array(cells),oq=np.array(oq),op=np.array(op),
                 positions=np.array([locations[z] for z in range(len(locations))]))
    for s,shape in SIZES.items():
        strings = list(bank[s])
        rows = np.array([x.ids for x in tok.encode_batch_fast(strings)],dtype='<u2')
        assert rows.shape==shape and len(set(map(bytes,rows)))==len(rows)
        assert all(text.encode()==b''.join(pieces[t] for t in ids)
                   for ids,text in zip(rows,strings,strict=True))
        panel[s] = rows
        panel[s+'i'] = np.array(refs[s])
    return panel,pieces


def event(panel,side,rows):
    if side=='p':
        assert rows.shape==SIZES['p']
        return rows.reshape(-1,4,16)[np.arange(len(rows)),panel['positions']]
    return rows


class Parser:
    """Parse the five content slots of a complete event, independent of the renderer."""
    def __init__(self,pieces):
        lookup = {v:i for i,v in enumerate(pieces)}
        self.id = {s:lookup[(' '+s).encode()] for s in
                   ACTORS+NOUNS+'gave to got from handed received'.split()}
        self.actor = np.array([self.id[s] for s in ACTORS])
        self.noun = np.array([self.id[s] for s in NOUNS])

    def fields(self,side,x):
        assert x.ndim==2 and x.shape[1]==16
        short = side in 'qr'
        vals = x[:,1:8] if short else x[:,4:11]
        first,verb,word,prep,last = vals[:,[0,1,4,5,6]].T
        forward = (verb==self.id['gave' if short else 'handed']) & (prep==self.id['to'])
        reverse = (verb==self.id['got' if short else 'received']) & (prep==self.id['from'])
        valid = (forward|reverse) & np.isin(first,self.actor) & np.isin(last,self.actor)
        valid &= (first!=last) & np.isin(word,self.noun)
        return np.column_stack([np.where(reverse,last,first),np.where(reverse,first,last),word]),valid

    def check(self,panel):
        h,n,i,j,k = panel['cells'].T
        assert np.array_equal(panel['cells'],np.indices((12,8,2,2,4)).reshape(5,-1).T)
        for a in (panel['op'],panel['oq']):
            assert np.array_equal(a.argsort(1).argsort(1),a)
        check = {}
        for s in SIZES:
            rows = event(panel,s,panel[s])
            args,valid = self.fields(s,rows)
            assert valid.all()
            addr = panel[s+'i']
            order = panel['oq' if s in 'qr' else 'op']
            assert len(np.unique(addr))==len(rows) and np.all(np.diff(np.sort(addr,1),axis=1)>0)
            actor = 2*n[:,None]+order//2
            obj = 4*h[:,None]+2*(order%2)+int(s!='q')
            target = np.stack([self.actor[actor],self.actor[actor^1],self.noun[obj]],axis=2)
            np.testing.assert_array_equal(args[addr],target)
            first = rows[addr,1 if s in 'qr' else 4]
            active = (i if s in 'qr' else j)[:,None]==0
            np.testing.assert_array_equal(first,np.where(active,target[:,:,0],target[:,:,1]))
            full = panel[s][addr]
            sort_by_label = np.take_along_axis(full,order.argsort(1)[:,:,None],axis=1)
            # The role reversal can have no bag-of-words cue, even at the subword level.
            np.testing.assert_array_equal(np.sort(sort_by_label[:,:2],2),
                                          np.sort(sort_by_label[:,2:],2))
            check[s] = rows[addr]
        assert np.array_equal(check['e'],check['p'])
        assert np.all(panel['positions'][panel['pi']]==k[:,None])
        for location in range(4):
            seq = panel['p'][panel['positions']==location].reshape(-1,4,16)
            other = np.delete(seq,location,axis=1)
            assert np.all(other==other[0]) and len(seq)==768
        sample = panel['q'][:1]
        original = self.fields('q',sample)[0]
        for cols,vals,expect in [([1,7],sample[0,[7,1]],'swap'),([5],[self.noun[-1]],'noun'),
                                 ([2],[0],'invalid')]:
            other = sample.copy()
            other[:,cols] = vals
            args,valid = self.fields('q',other)
            assert valid[0]==(expect!='invalid')
            if expect=='swap':
                np.testing.assert_array_equal(args,original[:,[1,0,2]])
            if expect=='noun':
                assert args[0,2]!=original[0,2]


def novelty_sets(panel,pieces):
    ids = {piece:i for i,piece in enumerate(pieces)}
    groups = {s:set(map(bytes,panel[s])) for s in 'qre'}
    for s in 'qr':
        lead = panel[s].copy()
        assert np.all(lead[:,0]==ids[b'Today'])
        lead[:,0] = ids[b' Today']
        groups['lead_'+s] = set(map(bytes,lead))
    assert sum(map(len,groups.values()))==len(set.union(*groups.values()))==4608
    return groups


def hits(block,lookup,allowed):
    """A first-token filter followed by complete byte comparisons, including final offsets."""
    windows = np.lib.stride_tricks.sliding_window_view(block,16,axis=-1)
    rows = windows[allowed[windows[...,0]]]
    return lookup.intersection(np.ascontiguousarray(rows).view('V32').ravel().tolist())


def overlap(f257,f281,panel,pieces):
    groups = novelty_sets(panel,pieces)
    queries = set.union(*groups.values())
    first = np.zeros(65536,dtype=bool)
    first[np.frombuffer(b''.join(queries),dtype='<u2')[::16]] = True
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    sets = {k:set() for k in ('F257','F281train','F281held')}
    chunk = 1<<22
    for start in range(0,len(train)-15,chunk):
        sets['F257'].update(hits(train[start:start+chunk+15],queries,first))
    with np.load(f281/'pairs.npz') as f:
        a,b,c = (np.asarray(f[s],dtype='<u2') for s in ['Passage','Next','Synopsis'])
    assert a.shape==(1040,256,64) and b.shape==c.shape==(1040,256,16)
    for i in range(0,1040,16):
        sl = slice(i,i+16)
        for ids in (np.concatenate([a[sl],b[sl]],axis=-1),c[sl]):
            sets['F281held' if i==0 else 'F281train'].update(hits(ids,queries,first))
    return {k:{s:len(xs&v) for s,v in groups.items()} for k,xs in sets.items()}
