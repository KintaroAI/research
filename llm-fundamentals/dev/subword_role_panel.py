"""F271. Cross two actor panels with three transfer grammars, keeping direction paired."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import re

import numpy as np

from audit257 import load
import subword_events as events
import subword_return as old


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00259-subword-roles.json'
NAMES = dict(Familiar=old.TRAIN,
             New='Tommy Benny Teddy Sammy Fred Nemo Freddy Remy Peter Jerry Mimi Lisa'.split())
TEMPLATES = (
    'Then {a} gave the {o} to {b}.',
    'Then {b} got the {o} from {a}.',
    'Then {a} handed the {o} to {b}.',
    'Then {b} received the {o} from {a}.',
    'Then {a} sent the {o} to {b}.',
    'Then {b} took the {o} from {a}.',
    'Then {a} gave {b} the {o} again.',
    '{b} was given the {o} by {a}.',
)
# All frames and both directions target an original F265 frame. Exclude same lexical pair.
Q, R, D = np.array([(q, r, d) for q,r,d in product(range(8),range(4),range(2))
                    if q//2 != r//2]).T
CASES = dict(original=Q<4, verbs=(Q>=4)&(Q<6), bare=Q>=6)
ORDERS = dict(same=Q%2==R%2, opposite=Q%2!=R%2)
ARMS = ('Vector', *old.ARMS)
TOL = 1e-9


@dataclass
class Panel:
    groups: list
    source: np.ndarray
    order: np.ndarray
    consequence: np.ndarray
    counts: dict


def render(names, pieces, tokenizer, counts):
    groups = [(a,b,o) for a,b in combinations(names,2) for o in events.OBJECTS]
    lex = {piece:i for i,piece in enumerate(pieces)}
    sources, order, consequence = [],[],[]
    for a,b,o in groups:
        for j,pattern in enumerate(TEMPLATES):
            for donor,recipient in ((a,b),(b,a)):
                sources.append(' '+pattern.format(a=donor,b=recipient,o=o))
                first,last = (recipient,donor) if j%2 else (donor,recipient)
                order.append(f' Later {first} passed the {o} to {last}.')
                consequence.append(f' Later {recipient} passed the {o} to {donor}.')
    assert len(set(sources))==len(sources)==len(groups)*16
    assert sorted(order)==sorted(consequence)

    def encode(sentences):
        enc = tokenizer.encode_batch_fast(sentences,add_special_tokens=False)
        x = np.array([it.ids for it in enc],dtype='<i8')
        assert x.shape==(len(sentences),8)
        for row,s in zip(x,sentences,strict=True):
            tokens = [piece.encode() for piece in re.findall(r' \w+|\.',s)]
            assert b''.join(tokens)==s.encode()
            assert tokens == [pieces[k] for k in row]
        return x.reshape(len(groups),8,2,8)

    freq = {name:counts[lex[(' '+name).encode()]] for name in names}
    return Panel(groups,encode(sources),encode(order),encode(consequence),freq)


def scan(cache, inputs, chunk=8<<20):
    """All three open F146 byte streams, preserving matches across I/O boundaries."""
    patterns = [
        (b'then ', re.compile(rb'then (?=([a-z]+ (?:gave|handed|sent|took|got|received) the [a-z]+ (?:to|from) [a-z]+\.))')),
        (b'then ', re.compile(rb'then (?=([a-z]+ gave [a-z]+ the [a-z]+ again\.))')),
        (b'later ',re.compile(rb'later (?=([a-z]+ passed the [a-z]+ to [a-z]+\.))')),
    ]
    # Include the first actor in a passive clause without a leading 'Then'.
    passive = re.compile(rb' was given the (?=([a-z]+ by [a-z]+\.))')
    hits = {}
    for part,item in inputs.items():
        seen,tail,h,count = set(),b'',sha256(),0
        with (cache/(part+'.bin')).open('rb') as f:
            while raw := f.read(chunk):
                count += len(raw)
                h.update(raw)
                block = tail+raw.lower()
                for prefix,pattern in patterns:
                    seen.update(prefix+match for match in pattern.findall(block))
                for match in passive.finditer(block):
                    end = i = match.start()
                    while i and 97<=block[i-1]<=122:
                        i -= 1
                    if i<end:
                        seen.add(block[i:end]+b' was given the '+match[1])
                tail = block[-128:]
        assert h.hexdigest()==item['sha'] and count==item['nbytes']
        hits[part] = seen
    return hits


def build(f257, cache):
    from tokenizers import Tokenizer
    known = set(events.PEOPLE+events.PILOT_PEOPLE+old.VALID)
    assert set(NAMES['Familiar']).isdisjoint(known)
    assert set(NAMES['New']).isdisjoint(known|set(old.TRAIN))
    assert len(set(sum(NAMES.values(),[])))==24
    pieces = [bytes.fromhex(p) for p in load(f257/'pieces.json')]
    counts = load(f257/'verified.json')['splits']['train']['frequencies']
    tokenizer = Tokenizer.from_file(str(f257/'tokenizer.json'))
    hits = scan(cache, load(f257/'setup.json')['inputs'])
    panels,meta = {},{}
    for label,names in NAMES.items():
        p = panels[label] = render(names,pieces,tokenizer,counts)
        assert len(p.groups)==528 and len(set(g[:2] for g in p.groups))==66
        summary = meta[label] = dict(counts=p.counts,groups=len(p.groups),ids={},overlap={})
        for k,x in (('source',p.source),('order',p.order),('consequence',p.consequence)):
            strings = {b''.join(pieces[i] for i in row).lstrip().lower() for row in x.reshape(-1,8)}
            assert max(map(len,strings))<128
            summary['ids'][k] = old.sha(x)
            summary['overlap'][k] = {part:len(strings & s) for part,s in hits.items()}
            assert not any(strings & s for s in hits.values()),{k:sorted(strings & set.union(*hits.values()))}
    ratios = [panels['New'].counts[b]/panels['Familiar'].counts[a]
              for a,b in zip(*NAMES.values(),strict=True)]
    assert all(.7 < r < 1.41 for r in ratios)
    return panels,meta


def ranking(query, gallery):
    """Choose between two physical addresses from keys alone. A tie physically opens zero."""
    assert query.shape[:3]==(len(query),8,2)
    assert gallery.shape==(len(query),4,2,query.shape[-1])
    # Split into blocks to bound peak working memory on large panels.
    right = []
    for offset in range(0,len(query),32):
        chunk = slice(offset,offset+32)
        q = query[chunk][:,Q,D]
        c = gallery[chunk][:,R]
        right.append(events._compare(events._cos(q,c[:,:,1])-events._cos(q,c[:,:,0])))
    votes = np.concatenate(right)
    return 16*np.arange(len(query))[:,None]+2*R+(votes>0),votes


def vectors(keys, text):
    assert text.shape==(2048,1024)
    center = old.values(text).mean(axis=0,dtype='f8')
    return (old.values(keys)-center).reshape(-1,8,2,512)


def controls():
    """Exercise both orders and a shortcut using analytically known keys."""
    d = np.tile(np.arange(2),(1,8,1))
    mention = d ^ (np.arange(8)[:,None]%2)
    results = {}
    for name,index in (('role',d),('mention',mention),('marker',d),('bag',d*0)):
        z = np.eye(2)[index]
        if name=='marker':
            z[:,6:] = .5
        pos,v = ranking(z,z[:,:4])
        swapped,reverse = ranking(z,z[:,:4,::-1])
        assert np.array_equal(v,-reverse)
        assert np.array_equal(pos!=swapped,v!=0)
        accuracy = .5+.5*v*(2*D-1)
        expected = dict(role=1.,mention=(Q%2==R%2),marker=np.where(Q<6,1.,.5),bag=.5)[name]
        assert np.all(accuracy==expected)
        results[name] = {k:{o:float(accuracy[:,m&use].mean()) for o,use in ORDERS.items()}
                         for k,m in CASES.items()}
    return results


def lexical(p,pieces):
    """Derive the four analytic controls from literal IDs, independently of role labels."""
    lookup = {word:i for i,word in enumerate(pieces)}
    people = {name for g in p.groups for name in g[:2]}
    inputs = p.source
    names = np.isin(inputs,[lookup[(' '+a).encode()] for a in people])
    assert np.all(names.sum(-1)==2)
    first,last = inputs[names].reshape(*inputs.shape[:-1],2).transpose(3,0,1,2)
    markers = {w:(inputs==lookup[w]).any(-1) for w in (b' to',b' from',b' by')}
    donor = np.where(markers[b' from']|markers[b' by'],last,first)
    assert np.array_equal(donor,p.consequence[...,6])
    values = dict(role=donor,mention=first,bag=np.minimum(first,last),
                  marker=np.where(markers[b' to']|markers[b' from'],donor,-1))
    result = {}
    for k,ids in values.items():
        same = ids[:,Q,D]==ids[:,R,D]
        other = ids[:,Q,D]==ids[:,R,1-D]
        scores = .5+.5*same-.5*other
        result[k] = {c:{o:float(scores[:,m&u].mean()) for o,u in ORDERS.items()}
                     for c,m in CASES.items()}
    assert result==controls()
    return result


def direct(x,y,gate=True):
    """Score complete rows, plus literal actor positions even when other words fail."""
    assert x.shape==y.shape and x.shape[1:]==(8,2,8)
    correct = (x==y).all(-1)
    first,last = [1]*7+[0],[6]*6+[3,6]
    actors = np.stack([(y[:,j,:,[i,k]]==x[:,j,:,[i,k]]).all(0)
                       for j,(i,k) in enumerate(zip(first,last,strict=True))],1)
    assert actors.shape==correct.shape and np.all(correct<=actors)
    report = dict(exact=float(correct.mean()),both_actors=float(actors.mean()),
                frame_direction=correct.mean(0).tolist(),actors=actors.mean(0).tolist())
    if gate:
        assert np.min(correct.mean(0))>=.90 and np.min(actors.mean(0))>=.95,report
    return report


def forecast(guess,truth):
    assert guess.shape==truth.shape
    hits = guess==truth
    return dict(exact=hits.all(-1).mean((0,2)).tolist(),
                actors=hits[...,[1,6]].all(-1).mean((0,2)).tolist(),
                first=hits[...,1].mean((0,2)).tolist(),last=hits[...,6].mean((0,2)).tolist(),
                object=hits[...,4].mean((0,2)).tolist())


def summarize(panel,values):
    """F260 pair bootstrap. One column per grammar and order stratum."""
    masks = {(k,o):m&u for k,m in CASES.items() for o,u in ORDERS.items()}
    by_group = np.stack([values[:,mask].mean(1) for mask in masks.values()],1)
    intervals = events._confidence(panel,by_group,5000,260)
    return dict(zip(masks,intervals,strict=True))


def measure(p,direct_y,votes,opened):
    """An opening is correct only if all eight original candidate IDs agree."""
    x = p.source
    assert votes.shape==(len(p.groups),48)
    target = x[:,R,D]
    truth = (direct_y==x).all(-1)
    clean = truth[:,Q,D] & truth[:,R,D] & truth[:,R,1-D]
    near = (opened==target).all(-1)
    far = (direct_y[np.arange(len(votes))[:,None],R,1-(votes>0)]==target).all(-1)
    margin = (near.astype('i1')-far)*(votes!=0)
    wins = votes*(2*D-1)
    acc = .5+.5*wins
    precision,benefit = summarize(p,acc),summarize(p,margin)
    out = {}
    for k,m in CASES.items():
        out[k] = {}
        for order,mask in ORDERS.items():
            u = m & mask
            y,good = wins[:,u],clean[:,u]
            out[k][order] = dict(n=int(y.size),half_credit=precision[k,order],
                near_minus_far=benefit[k,order],ties=int((y==0).sum()),strict=float((y>0).mean()),
                both=float((y.reshape(-1,2)>0).all(-1).mean()),
                opened_exact=float(((y>0)&near[:,u]).mean()),
                intact=int(good.sum()),intact_accuracy=float(acc[:,u][good].mean()) if good.any() else None,
                frames={str(j):float(acc[:,u&(Q==j)].mean()) for j in np.unique(Q[u])})
    return out,acc


def decide(arm,paired):
    for item in arm.values():
        h = item['half_credit']
        if (h['estimate']<.60 or h['ci95'][0]<=.50 or item['near_minus_far']['ci95'][0]<=0
                or min(item['frames'].values())<=.50):
            return False
    return paired['estimate']>=.10 and paired['ci95'][0]>0


def compare(p,high,low):
    delta = summarize(p,high-low)
    return {case:{o:delta[case,o] for o in ORDERS} for case in CASES}



def name_shift(familiar,reference,new):
    """Equal-index pairs substitute frequency-matched names and leave objects unchanged."""
    return {arm:compare(familiar,new[arm],reference[arm]) for arm in ARMS}
