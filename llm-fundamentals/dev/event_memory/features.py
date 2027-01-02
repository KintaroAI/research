"""F671. Replace only the word interface in the event writer with frozen features."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from subword_model import Reader
from . import geometry, panel, writer
from .common import LENGTHS, configure, dump, objective, sha, targets

ARMS = ('local_words','local_context','e5_words','e5_context')
LOCAL = '9b493b9a5d4ff9907e4a6a0fc0be1887efe522e7ca8baf46b92fce653b384b9b'


def digest(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


class Lookup(nn.Module):
    """A fixed cache keyed by literal eight-token input, independent of row and role."""
    def __init__(self,ids,states):
        super().__init__()
        vocab = np.unique(ids)
        assert len(vocab)<128
        lex = np.full(10000,-1,dtype=np.int64)
        lex[vocab] = np.arange(len(vocab))
        factors = 128**np.arange(8)
        keys = lex[ids]@factors
        order = keys.argsort()
        assert np.all(np.diff(keys[order])>0)
        for name,x in [('lex',targets(lex)),('factors',targets(factors)),
                       ('keys',targets(keys[order])),('vectors',states[targets(order)])]:
            self.register_buffer(name,x,persistent=False)
        assert torch.equal(self(targets(ids)),states.float())

    def forward(self,x):
        key = (self.lex[x]*self.factors).sum(-1)
        ix = torch.searchsorted(self.keys,key)
        # Reject missing rows, even if a caller supplies a new 8-gram after setup.
        torch._assert_async((self.keys[ix]==key).all(),'Missing frozen leaf')
        return self.vectors[ix].float()


class FeatureWriter(writer.Writer):
    def __init__(self,lookup):
        super().__init__()
        d = lookup.vectors.shape[-1]
        self.table = nn.Sequential(lookup,nn.LayerNorm(d,elementwise_affine=False),
                                   nn.Linear(d,self.width))


def distinct(arrays):
    # Sorting bytes instead of 8 columns is quicker. No role metadata is read.
    x = np.ascontiguousarray(np.concatenate([x.reshape(-1,8) for x in arrays]),dtype='<i2')
    return np.unique(x.view('V16')).view('<i2').reshape(-1,8).astype(np.int64)


def e5_inputs(tok,enc,ids,additional=None):
    from e5_memory.encode import P
    words = panel.vocab(tok)
    words.update(additional or {})
    by_id = {v:w for w,v in words.items()}
    assert len(by_id)==len(words)
    lex = np.full(10000,-1,dtype=np.int64)
    for word,t in words.items():
        lex[t] = enc.tok.convert_tokens_to_ids(word.lower())
    assert (lex[ids]>0).all() and len(set(lex[list(by_id)]))==len({w.lower() for w in words})
    assert enc.tok.unk_token_id not in lex[list(by_id)]
    # Confirm the mapping on every complete clause, not just the dictionary.
    prefix = [enc.tok.cls_token_id] + enc.pre[P]
    suffix = [enc.tok.sep_token_id]
    assert len(prefix)==3
    for off in range(0,len(ids),2048):
        sentences = [P+' '.join(by_id[t] for t in x).replace(' .','.') for x in ids[off:off+2048]]
        expected = [prefix+r.tolist()+suffix for r in lex[ids[off:off+2048]]]
        assert expected==enc.tok(sentences,return_attention_mask=False)['input_ids']
    return targets(lex[ids]),prefix,suffix


@torch.no_grad()
def features(base,e5,ids,source,additional=None):
    if source=='local':
        path = base/'exp_00258/001_dense/terminal.pt'
        assert sha(path)==LOCAL
        net = Reader()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        net = net.cuda().eval().requires_grad_(False)
        x = targets(ids)
        def both(z):
            word = net.table(z)
            return word,net.hidden(word)
    else:
        from e5_memory.encode import Encoder
        enc = Encoder(e5)
        x,prefix,suffix = e5_inputs(base/'exp_00257/001_corpus',enc,ids,additional)
        def both(z):
            full = torch.cat([targets(prefix).expand(len(z),-1),z,
                              targets(suffix).expand(len(z),-1)],1)
            return (enc.net.get_input_embeddings()(z),
                    enc.net(input_ids=full).last_hidden_state[:,len(prefix):-1])
    blocks = [[],[]]
    for batch in x.split(512):
        for i,t in enumerate(both(batch)):
            assert torch.isfinite(t).all() and not t.requires_grad
            blocks[i].append(t.half())
    check = both(x[:512])
    for i,label in enumerate(('words','context')):
        z = torch.cat(blocks[i])
        assert torch.equal(check[i].half(),z[:512])
        assert z.shape[:2]==(len(ids),8)
        yield source+'_'+label, Lookup(ids,z),digest(z)


def sources(base,e5,ids,additional=None):
    for source in ('local','e5'):
        yield from features(base,e5,ids,source,additional)


def check(roots,base,e5,out,spec):
    configure(670)
    tok = base/'exp_00257/001_corpus'
    study = writer.inputs(roots,'study')
    cases = {k:np.concatenate([np.flatnonzero(row['pos']==i)[:256] for i in range(k//8)])
             for k,row in study.items()}
    ids = distinct([r['x'][cases[k]] for k,r in study.items()])
    observations = []
    for arm,lookup,_ in sources(base,e5,ids):
        net = FeatureWriter(lookup).cuda()
        for k,row in study.items():
            idx = cases[k]
            net.zero_grad(set_to_none=True)
            x = targets(row['x'][idx])
            y = targets(row['y'][idx])
            z = net.write(x)
            logits = net.read(z)
            assert torch.equal(logits,net.read(z.half().detach()))
            objective(logits,y).backward()
            assert lookup.vectors.grad is None
            grad = net.table[-1].weight.grad
            assert torch.isfinite(grad).all() and torch.norm(grad)>0
        observations.append(('feature',arm,sum(map(len,cases.values())),1))
        print('checked',arm,len(ids))
    writer.setup(roots,tok,out,spec,670,lambda:FeatureWriter(lookup),observations)


def compare(out,study):
    row = study[64]
    result = {}
    for source in ('local','e5'):
        vals = [np.load(out/(source+'_'+mode)/'answers64.npz')['writer']
                for mode in ('words','context')]
        left,right = [(pred==row['y']).all(1) for pred in vals]
        metrics = result[source] = {}
        for name,take in geometry.cells(64,row['family'],row['pos']):
            a,b = left[take],right[take]
            diff = (b.astype(int)-a).reshape(96,-1).mean(1)
            samples = np.random.default_rng(671).choice(diff,(2000,96)).mean(1)
            metrics[name] = dict(gained=int((~a&b).sum()),lost=int((a&~b).sum()),
                                 interval=np.quantile(samples,[.025,.975]).tolist())
        print(source,metrics['all'])
    return result


def run(cmd,roots,base,e5,out,spec):
    if cmd=='check':
        return check(roots,base,e5,out,spec)
    assert cmd in ('fit','audit')
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    configure(670)
    geometry.verify(roots)
    tok = base/'exp_00257/001_corpus'
    train = writer.inputs(roots,'train')
    study = writer.inputs(roots,'study')
    ids = distinct([r['x'] for r in (*train.values(),*study.values())])
    info = {}
    for arm,lookup,signature in sources(base,e5,ids):
        print(cmd,arm,len(ids),signature)
        folder = out/arm
        build = lambda:FeatureWriter(lookup)
        net = build()
        info[arm] = dict(leaf_count=len(ids),parameters=sum(v.numel() for v in net.parameters()),
                         feature_sha=signature,common_seed=670)
        if cmd=='fit':
            folder.mkdir()
            writer.fit(roots,folder,670,build,study,train)
            dump(out/'features.json',info)
        else:
            assert info[arm]==json.loads((out/'features.json').read_text())[arm]
            writer.audit(roots,tok,folder,670,build,study)
    assert tuple(info)==ARMS
    report = compare(out,study)
    if cmd=='fit':
        dump(out/'deltas.json',report)
    else:
        assert json.loads((out/'deltas.json').read_text())==report


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
