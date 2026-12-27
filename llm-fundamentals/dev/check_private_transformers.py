"""F00062. Independent reference with all query positions and a triangular mask."""
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn


class Triangular(nn.Module):
    def __init__(self, flat):
        super().__init__()
        self.tokens = nn.Embedding(27,16)
        self.positions = nn.Embedding(8,16)
        self.ln1 = nn.LayerNorm(16)
        self.attend = nn.MultiheadAttention(16,1,dropout=0,batch_first=True)
        self.ln2 = nn.LayerNorm(16)
        self.feed = nn.Sequential(nn.Linear(16,52),nn.GELU(),nn.Linear(52,16))
        self.ln3 = nn.LayerNorm(16)
        self.head = nn.Linear(16,27)
        self.to(dtype=flat.dtype,device=flat.device)
        self.install(flat)

    @torch.no_grad()
    def install(self, flat):
        offset = 0
        for p in self.parameters():
            p.copy_(flat[offset:offset+p.numel()].view_as(p))
            offset += p.numel()
        assert offset == len(flat) == 3935

    def forward(self, tokens, explain=False):
        positions = torch.arange(8,device=tokens.device)
        state = self.tokens(tokens) + self.positions(positions)
        mask = positions[:,None] < positions[None,:]
        qkv = self.ln1(state)
        attended, weights = self.attend(qkv,qkv,qkv,attn_mask=mask,need_weights=True)
        state = state + attended
        state = state + self.feed(self.ln2(state))
        logits = self.head(self.ln3(state))
        return (logits,weights) if explain else logits


@torch.inference_mode()
def full_probe(weights, ids, data, recorded):
    """Evaluate every saved target via standard triangular attention on CPU."""
    import torch.nn.functional as F
    model = Triangular(weights[0]).eval()
    order = np.argsort(ids,kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(ids[order]))+1)
    check = np.empty(len(ids))
    for take in groups:
        which = ids[take[0]]
        assert np.all(ids[take] == which)
        model.install(weights[which])
        rows = torch.from_numpy(data[take])
        logits = model(rows[:,:8])[:,-1]
        check[take] = F.cross_entropy(logits,rows[:,8],reduction='none').double().numpy()/math.log(2)
    error = np.abs(recorded-check)
    assert np.isfinite(error).all()
    return dict(targets=len(ids), routed_models=len(groups), max_error=float(error.max()),
                mean_error=float(error.mean()), above_tolerance=int((error>.0002).sum()))


def check_counts(train,probe,prior):
    """Direct tally, independent of F00042's online additive counts."""
    import network_overlap as overlap
    counts = np.zeros((27**4,27),np.int64)
    worst = 0.
    for stage in 'SG':
        data = train[stage]
        codes = 27*overlap.code(data,4)+data[:,8]
        more = np.bincount(codes,minlength=counts.size).reshape(counts.shape)
        for epoch,n in ((1,1),(4,3)):
            counts += n*more
            for k in 'SG':
                rows = probe[k]
                lookup = counts[overlap.code(rows,4)]
                actual = (lookup[np.arange(len(rows)),rows[:,8]]+.1)/(2.7+lookup.sum(1))
                saved = prior['counts']['checks'][stage+str(epoch)][k]
                worst = max(worst,abs(saved+float(np.log2(actual).mean())))
    assert worst < 1e-12
    return worst


def partitions(train, data, table):
    """F00042 overlap groups. Pick two examples per group by position before looking at scores."""
    from network_overlap import code
    g = train['G']
    g4, g8 = code(g,4), code(g,8)
    q4, q8 = code(data,4), code(data,8)
    visited = np.isin(table[q4],table[g4])
    tail = np.isin(q4,g4)
    context = np.isin(q8,g8)
    answer = np.isin(q8*27+data[:,8],g8*27+g[:,8])
    return dict(no_G_update=~visited,hash_collision_only=visited & ~tail,
                same_four_unseen_eight=tail & ~context, same_eight_unseen_answer=context & ~answer,
                same_eight_seen_answer=answer)


def cases(train, probe, table):
    from network_overlap import code
    samples = []
    history = {k:code(train[k],8) for k in 'SG'}
    probe_id = code(probe['S'],8)
    for label, take in partitions(train,probe['S'],table).items():
        for index in np.flatnonzero(take)[:2]:
            row = probe['S'][index]
            text = ''.join(' abcdefghijklmnopqrstuvwxyz'[c] for c in row)
            # Training answers per pass, only for this exact eight-character history.
            targets = {}
            for k in 'SG':
                counts = np.bincount(train[k][history[k] == probe_id[index],8],minlength=27)
                targets[k] = {chr(96+i) if i else ' ':int(c) for i,c in enumerate(counts) if c}
            samples.append(dict(group=label,index=int(index),history=text[:8],
                                answer=text[8],models={},targets=targets))
    return samples


@torch.inference_mode()
def observe(examples, weights, ids, stage, probe, records):
    n = len(weights)
    model = Triangular(weights[0]).eval()
    for example in examples:
        j = example['index']
        model_id = int(ids[j])
        slot = example['models'].setdefault(str(n),dict(id=model_id,events={
            k:int(records['counts-'+k][model_id]) for k in 'SG'}))
        model.install(weights[model_id])
        logits, attention = model(torch.tensor(probe[j:j+1,:8]),explain=True)
        probability = logits[0,-1].double().softmax(-1)
        focus = attention[0,-1].double()
        assert abs(float(focus.sum())-1.) < 1e-6
        cost = float(records[stage+'-S'][j])
        assert abs(float(probability[probe[j,8]].log2()) + cost) < .0002
        slot[stage] = dict(steps=int(records[stage+'-steps'][model_id]),loss=cost,
                           probabilities=probability.tolist(),attention=focus.tolist())


def audit(folder, prior):
    """Full CPU replay of switch and final frozen probes. No model updates."""
    import matched_text as mt
    import network_overlap as overlap
    torch.set_num_threads(1)
    info = json.loads((folder/'summary.json').read_text())
    assert prior['arms'] == info['mlp'] and prior['counts'] == info['counts']
    train, probe, meta = mt.corpora()
    assert meta == info['data'] == prior['data']
    train = {k:overlap.windows(train[k]) for k in 'SG'}
    probe = {k:overlap.windows(probe[k]) for k in 'SG'}
    table = np.random.default_rng(2742).permutation(27**4)%20000
    assert hashlib.sha256(table.tobytes()).hexdigest() == info['table']
    examples = cases(train,probe,table)
    report = dict(count_max_error=check_counts(train,probe,prior),checks={},examples=examples)
    for n in (200,20000):
        label = str(n)
        branch = info['arms'][label]
        ids = {k:table[overlap.code(rows,4)]//(20000//n) for k,rows in probe.items()}
        with np.load(folder/f'{n}.npz',allow_pickle=False) as saved:
            records = {k:saved[k] for k in saved.files}
        for tag,checks in branch['checks'].items():
            for k in 'SG':
                assert checks[k] == float(records[tag+'-'+k].mean())
        for k in 'SG':
            expected = np.bincount(table[overlap.code(train[k],4)]//(20000//n),minlength=n)
            np.testing.assert_array_equal(records['counts-'+k],expected)
        report['checks'][label] = {}
        for tag in ('S4','G4'):
            if tag not in branch['checks']:
                continue
            saved = torch.load(folder/f'{n}-{tag}.pt',map_location='cpu',weights_only=True)
            assert set(saved) == {'weights','steps'} and saved['weights'].shape == (n,3935)
            for key, tensor in saved.items():
                assert hashlib.sha256(tensor.numpy()).hexdigest() == branch['state'][tag][key]
            np.testing.assert_array_equal(saved['steps'].numpy(),records[tag+'-steps'])
            weights = saved['weights']
            if tag == 'S4':
                idle = records['counts-G']==0
                initial = weights[idle].clone()
            else:
                assert torch.equal(initial,weights[idle])
                test_idle = idle[ids['S']]
                np.testing.assert_array_equal(records['S4-S'][test_idle],records['G4-S'][test_idle])
            for k in 'SG':
                result = full_probe(weights,ids[k],probe[k],records[tag+'-'+k])
                report['checks'][label][tag+'-'+k] = result
                print('CPU triangular',n,tag,k,result,flush=True)
            observe(examples,weights,ids['S'],tag,probe['S'],records)
            del weights, saved
    if all(arm['complete'] for arm in info['arms'].values()):
        report['overlap'] = overlap.recount(folder)
    report['targets'] = sum(x['targets'] for arm in report['checks'].values() for x in arm.values())
    report['max_error'] = max((x['max_error'] for arm in report['checks'].values()
                              for x in arm.values()),default=0.)
    assert report['max_error'] <= .0002
    (folder/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('CPU audit passed',report['targets'],'predictions. Largest loss difference',report['max_error'])
