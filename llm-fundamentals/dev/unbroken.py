"""F00047. Remove artificial cuts at fixed source identity and switch times."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import endings_in_context as ec
from endings_in_context import text, sn

CONDITIONS = ('both','chunks','ordered')


def continuous(version, probes, labels):
    """Consume one source-local stream per label. Labels stay outside prediction."""
    assert version in CONDITIONS[1:] and set(labels)=={0,1}
    out = np.empty(len(labels), dtype=np.uint8)
    offsets = np.empty(len(labels), dtype=np.int64)
    for i,k in enumerate('SG'):
        mask = labels==i
        raw = text.permuted(k,probes[k]) if version=='chunks' else probes[k][1:]
        out[mask] = np.frombuffer(raw, np.uint8)
        offsets[mask] = np.arange(len(raw))
    switch = np.r_[False, labels[1:]!=labels[:-1]]
    seam = switch.copy()
    if version=='chunks':
        seam |= offsets % text.BLOCK == 0
    intact = ec.intact_windows(seam)
    # Independent check with complete nine-character windows of source and chunk IDs.
    ids = labels.astype(np.int64)
    if version=='chunks':
        ids = 2*(offsets//text.BLOCK)+ids
    windows = np.lib.stride_tricks.sliding_window_view(ids, 9)
    np.testing.assert_array_equal(intact,(windows==windows[:, :1]).all(1))
    return out.tobytes(),dict(label=labels[8:], offset=offsets[8:].astype(np.uint16),
                              switch=switch[8:], intact=intact)


def summarize(d):
    diff = d['Hybrid'] - d['Pair']
    def group(mask):
        assert mask.any()
        return dict(n=int(mask.sum()), fraction=float(mask.mean()),
                    loss={k:float(d[k][mask].mean()) for k in ec.ARMS},
                    margin=float(diff[mask].mean()), contribution=float(diff[mask].sum()/len(diff)))
    row = dict(all=group(np.ones(len(diff),bool)), cut=group(~d['intact']),
               intact=group(d['intact']), switches=int(d['switch'].sum()),
               S=group(d['label']==0), G=group(d['label']==1))
    assert abs(row['all']['margin']-row['cut']['contribution']-row['intact']['contribution'])<1e-12
    return row


def decision(cases):
    gains = {}
    for k,case in cases.items():
        first,middle,last = [case[v]['all']['margin'] for v in CONDITIONS]
        gains[k] = dict(change=last-first, removing_visit_cuts=middle-first,
                        removing_chunk_cuts=last-middle, final=last)
        assert case['both']['switches']==case['chunks']['switches']==case['ordered']['switches']
    assert len(gains)==2
    return dict(orders=gains,
                passed=all(v['final']>=.02 and v['change']>=.015 for v in gains.values()),
                skip=all(v['change']<=0 for v in gains.values()))


def record(path, data, read):
    if read:
        with np.load(path, allow_pickle=False) as src:
            assert set(src.files)==set(data)
            for k,v in data.items():
                np.testing.assert_array_equal(src[k],v)
    else:
        np.savez(path,**data)


def original(scale, first, probes, train_g, table, nets, counts, prior, reference):
    name = f"{scale}-{'SG'[first]}"
    raw, labels, splice = text.stream('SG',probes,scale,first)
    rows = sn.samples(raw)
    results = ec.predictions(ec.frozen(rows,table,nets,counts))
    results.update(ec.geometry(scale,first,labels,splice))
    results['raw'] = np.frombuffer(raw,np.uint8)
    s = (results['label']==0)&results['intact']
    results['group'] = np.zeros(len(rows),dtype=np.uint8)
    results['group'][s] = ec.classify(rows[s],train_g,table)
    record(prior/(name+'.npz'),results,True)
    case = ec.summarize(results)
    case['stream_sha256'] = text.digest(raw)
    assert reference['cases'][name]==case
    return labels,results


def run(a):
    verify = a.action=='verify'
    if not verify:
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    probes, train_g, table, nets, counts, parity, inputs = ec.load_base(a.base)
    ref = json.loads((a.prior/'summary.json').read_text())
    assert ref['parity']==parity and ref['inputs']==inputs
    report = dict(cases={},decisions={},previous=ec.digest(a.prior/'summary.json'),inputs=inputs,
                  script=ec.digest(Path(__file__)),version=str(torch.__version__))
    for scale in (512,64):
        cases = {}
        for first,key in enumerate('SG'):
            labels, initial = original(scale,first,probes,train_g,table,nets,counts,a.prior,ref)
            seen = np.bincount(initial['raw'])
            case = dict(both=summarize(initial))
            for version in CONDITIONS[1:]:
                raw, meta = continuous(version,probes,labels)
                out = ec.predictions(ec.frozen(sn.samples(raw),table,nets,counts))
                out.update(meta)
                out['raw'] = np.frombuffer(raw,np.uint8)
                np.testing.assert_array_equal(np.bincount(out['raw']),seen)
                for k in ('label','switch'):
                    np.testing.assert_array_equal(out[k],initial[k])
                for i in (0,1):
                    mask = labels==i
                    np.testing.assert_array_equal(np.bincount(out['raw'][mask]),np.bincount(initial['raw'][mask]))
                record(a.out/f'{scale}-{key}-{version}.npz',out,verify)
                case[version] = summarize(out)
            cases[key] = case
        verdict = decision(cases)
        report['cases'][str(scale)] = cases
        report['decisions'][str(scale)] = verdict
        print(scale,verdict,flush=True)
        if verdict['skip']:
            break
    if verify:
        assert report==json.loads((a.out/'summary.json').read_text())
    else:
        (a.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    for k in ('base','prior','out'):
        p.add_argument('--'+k,type=Path,required=True)
    a = p.parse_args()
    if a.action=='page':
        from unbroken_page import render
        render(a)
    else:
        torch.set_num_threads(min(4,torch.get_num_threads()))
        run(a)
