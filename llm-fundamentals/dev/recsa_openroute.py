"""F528. Locate candidates from visible views, then read the selected source."""
import torch
import numpy as np
import recsa_index as tree
import recsa_hitcheck as scoring
import recsa_mentions as corpus
import recsa_keyscore as static
import recsa_priorrank as prior
import recsa_transferage as read
import recsa_deliver as reader
from subword_common import load,digest

EQ = np.testing.assert_array_equal
METHODS = ('HardFullRaw','HardFullKey','HardGroupRaw','HardGroupKey')


def models(f441,f520,f526):
    base,hard = tree.embed(f441),tree.embed(f441)
    hard.load_state_dict(torch.load(f520/'Hard-2048.pt',map_location='cpu',weights_only=True))
    model = static.Prior(hard).cuda().eval()
    rec = load(f526/'verified.json')['training']
    assert rec['checkpoint']==4096 and digest(f526/'prior-4096.pt')==rec['weights'][-1]
    model.load_state_dict(torch.load(f526/'prior-4096.pt',map_location='cpu',weights_only=True))
    assert torch.equal(base.words,hard.words) and torch.equal(hard.words,model.words)
    return base,hard,model


def visible(panel,lex):
    x,q = panel['ids'].astype('i8'),panel['q']
    position,key,query,borders = corpus.panel(x,q,lex,True)
    assert np.diff(borders).min()>=8
    return dict(positions=position,key=key,query=query,borders=borders)


def known_ids(inp,cue):
    # Only for the positive-control bank and support checks.
    where = inp['positions']==np.repeat(cue,np.diff(inp['borders']))
    ids = np.flatnonzero(where)
    assert len(ids)==len(cue) and np.all((ids>=inp['borders'][:-1])&(ids<inp['borders'][1:]))
    return ids


def rank(models,inp):
    # Does not accept cue, question location, stratum or targets.
    base,hard,model = models
    keys,questions,ends = inp['key'],inp['query'],inp['borders']
    value = static.encode(model,keys).cpu().numpy()
    result = dict(value=value)
    for arm,net in [('Hard',hard),('Base',base)]:
        row = scoring.rank(net,keys,questions,ends)
        z = row['remote'].astype(float)/.07
        raw = prior.full(ends,z,value,np.zeros_like(value))
        EQ(raw[0],row['Scan'])
        ids = row['Group']
        dot = (row['keys'][ids].astype(float)@row['queries'][...,None])[...,0]
        short = prior.fixed(ids,dot/.07,value,np.zeros_like(value))
        EQ(short[0],ids)
        result.update({arm+'_'+key:row[key] for key in ('remote','work','keys','queries')})
        for i,tag in enumerate(('Raw','Key','Alone','Displaced')):
            result[arm+'Full'+tag] = raw[i]
            result[arm+'Group'+tag] = short[i]
    return result


def common_bank(inp,ranks,cue):
    ids = known_ids(inp,cue)
    extra = ranks['value'][ids]
    out = dict(common=ids)
    for name in ('Hard','Base'):
        dot = ranks[name+'_queries'].astype(float)@ranks[name+'_keys'][ids].T
        for tag,z in [('Raw',dot/.07),('Key',dot/.07+extra),('Alone',np.broadcast_to(extra,dot.shape))]:
            order = np.argsort(-z,axis=1,kind='stable')[:,:8]
            if tag=='Alone':
                assert (order[:,0]==np.arange(len(cue))).sum()==1
            out['Common'+name+tag] = order
    return out


def replay(hard,prior_model,f257,f441,f452,f514,f520,f526):
    lex = dict(np.load(f441/'pairs.npz'))
    views,fields = scoring.stories(f452,f514,f257,lex)
    value = static.encode(prior_model,views[0]).cpu().numpy()
    z = scoring.rank(hard,*views)
    with np.load(f520/'outputs.npz') as orig,np.load(f526/'outputs.npz') as ref:
        EQ(z['remote'],orig['Hard_remote'])
        EQ(value,ref['bank'])
        full = prior.full(fields['borders'],z['remote'].astype(float)/.07,value,np.zeros_like(value))
        EQ(full[:4],ref['HardFull'][:4])
        for idx,n in enumerate([157,192,57,113]):
            assert np.sum(fields['positions'][full[idx,:,0]]//8==fields['cue']//8)==n


def address(q,position):
    return read.intervention(q,position,'Scan')


def requests(panel,proposals,pilot):
    q,cue = panel['q'],panel['cue']
    selected = dict(Oracle=address(q,cue))
    if pilot:
        selected['Wrong'] = address(q,cue^64)
        assert np.all(selected['Wrong'][:,0]!=selected['Oracle'][:,0])
    else:
        selected['Age4'] = np.column_stack((q*0,q-128,q*0-1))
        for name in METHODS:
            selected[name] = address(q,proposals[name])
    return selected


@torch.no_grad()
def forecasts(model,panel,selections):
    # Reuse only when story and effective address agree, including inactive reads.
    lookup,rows,ids = {},[],{}
    for name,slots in selections.items():
        ids[name] = []
        for i,(src,dst,parent) in enumerate(slots):
            key = (i,src,dst,parent) if parent>=0 else (i,0,dst,-1)
            if key not in lookup:
                lookup[key] = len(rows)
                rows.append(key)
            ids[name].append(lookup[key])
    n = len(rows)
    if n%2:
        rows.append(rows[-1])
    print('logical and unique story reads',len(selections)*len(panel['q']),n,flush=True)
    tokens = torch.as_tensor(panel['ids'].astype('i8'),device='cuda')
    target = torch.as_tensor(panel['tgt'].astype('i8'),device='cuda')
    q = torch.as_tensor(panel['q'],device='cuda')
    scores,first = [],[]
    for part in torch.as_tensor(np.array(rows),device='cuda').split(2):
        idx = part[:,0]
        x = tokens[idx].reshape(4,16384)
        slots = part[:,1:].repeat_interleave(2,0)
        logits,_ = reader.forward(model,x,q[idx].repeat_interleave(2,0),slots)
        y = target[idx].repeat_interleave(2,0)
        scores.append(logits.double().log_softmax(-1).gather(1,y)/np.log(2))
        first.append(logits.argmax(1))
        if len(first)%128==0:
            print('evaluated',2*len(first),'stories',flush=True)
    z = torch.cat(scores).reshape(-1,2,2).cpu().numpy()
    top = torch.cat(first).reshape(-1,2).cpu().numpy()
    assert np.isfinite(z).all()
    out = dict(unique=np.int64(n))
    for name,picks in ids.items():
        out[name+'_scores'] = z[picks]
        out[name+'_first'] = top[picks]
        out[name+'_slots'] = selections[name]
    return out
