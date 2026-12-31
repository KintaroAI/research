"""F539. Use frozen causal language likelihood to rank fixed masked candidates."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import recsa_mentions as views
from subword_common import stream

MASK = views.MASK
eq = np.testing.assert_array_equal


def join(bank,query):
    """48-ID candidate without center and 32-ID observed question. No labels."""
    n = len(query)
    assert bank.shape==(n,8,48) and query.shape==(n,32)
    words = np.empty((n,8,81),dtype=np.int32)
    words[:,:,:24],words[:,:,24],words[:,:,25:49] = bank[:,:,:24],MASK,bank[:,:,24:]
    words[:,:,49:] = query[:,None]
    assert words.min()>=0 and words.max()<=MASK
    return words


def state(model,words):
    keep = words!=MASK
    neutral = model.table.weight[:MASK].mean(0)
    return torch.where(keep[...,None],model.table(words.masked_fill(~keep,0)),neutral)


def terms(model,x):
    # Q[4] at index 53 uses the hidden state at 52. Q[31] uses 79.
    h = model.hidden(state(model,x))[:,52:80].contiguous()
    logits = model.read(h)
    target = x[:,53:]
    ok = target!=MASK
    lp = logits.double().log_softmax(-1)
    per = lp.gather(2,target.masked_fill(~ok,0).unsqueeze(2))[:,:,0].masked_fill(~ok,0.)
    return h,per


def evidence(model,words,archive):
    """Full vocabulary scoring, including logits at discarded masked positions."""
    pieces,states = [],[]
    x = torch.as_tensor(words.reshape(-1,81),dtype=torch.long,device='cuda')
    with sdpa_kernel(SDPBackend.MATH):
        for part in x.split(64):
            h,t = terms(model,part)
            pieces.append(t.cpu().numpy())
            if archive:
                states.append(h.cpu().numpy())
    lp = np.concatenate(pieces).reshape(-1,8,28)
    assert np.isfinite(lp).all() and np.all(lp<=0)
    assert (lp[words[:,:,53:]==MASK]==0).all()
    row = dict(terms=lp)
    if archive:
        row['states'] = np.concatenate(states).reshape(-1,8,28,256)
    return row


def signal(lp):
    value = lp.sum(axis=2,dtype=np.float64)
    return value-value.mean(1,keepdims=True)


def familiar(paths):
    text = stream(paths[257],'train')
    with np.load(paths[441]/'pairs.npz') as z:
        a,b = z['pairs'][:512].astype(int).T
        labels = dict(labels=z['labels'])
    assert (labels['labels'][text[a]]>0).all() and (b-a>=58).all()
    eq(labels['labels'][text[a]],labels['labels'][text[b]])
    key = views.mask(text[a[:,None]+views.OFFSETS],labels)
    query = views.mask(text[b[:,None]+views.QUERY],labels)
    # Consecutive banks seen once per query. Rotate only which query is scored.
    bank = np.repeat(key.reshape(-1,8,48),8,axis=0)
    return join(bank,query)


def control(model,paths):
    words = familiar(paths)
    row = evidence(model,words,False)
    rank = signal(row['terms']).argmax(1)
    own = np.arange(512)%8
    correct = int((rank==own).sum())
    exchanged = int((np.roll(rank.reshape(64,8),1,axis=1).ravel()==own).sum())
    print('Familiar sources and exchanged',correct,exchanged,flush=True)
    assert correct*5>=len(own) and correct>exchanged
    # Test a neutral center, an additional mask, direct prefix scoring and hidden suffix changes.
    x = torch.as_tensor(words[:4,0],device='cuda',dtype=torch.long)
    x[:,53] = MASK
    x[:,54:58] = torch.arange(4,device='cuda')+1
    with sdpa_kernel(SDPBackend.MATH):
        initial = state(model,x)
        masked = initial[x==MASK]
        assert torch.equal(masked,model.table.weight[:MASK].mean(0).expand_as(masked))
        _,lp = terms(model,x)
        assert torch.equal(lp[:,0],torch.zeros_like(lp[:,0]))
        for pos in range(54,58):
            h = model.hidden(state(model,x[:,:pos]))
            expected = model.read(h[:,-1]).double().log_softmax(-1)
            value = expected.gather(1,x[:,pos:pos+1])[:,0]
            torch.testing.assert_close(value,lp[:,pos-53],atol=2e-4,rtol=1e-5)
        alt = x.clone()
        alt[:,58:] = (alt[:,58:]+421)%MASK
        h1,l1 = terms(model,x)
        h2,l2 = terms(model,alt)
        assert torch.equal(h1[:,:6],h2[:,:6]) and torch.equal(l1[:,:5],l2[:,:5])
    return [correct,exchanged]


def propose(dot,value,true,wrong):
    """Return the index of the selected finalist in deterministic original order."""
    scores = dict(Raw=dot,Key=dot+value,Prior=value,Evidence=dot+.25*true,
                  Exchanged=dot+.25*wrong,Combined=dot+value+.25*true,
                  CombinedExchanged=dot+value+.25*wrong,
                  Alone=true,AloneExchanged=wrong)
    return {k:np.argmax(v,axis=1) for k,v in scores.items()}
