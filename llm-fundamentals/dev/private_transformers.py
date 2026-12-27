"""F00062. Same dispatch, text, standard of evidence and local Adam as F00042."""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import private_decoder as decoder
import small_networks as f42
from small_networks import te

REFERENCE = '4e9eaf09fd086c275073ef376e167eeaa3a1a88cc39944788fbf63b49c75ab01'
TRAFFIC = {200:'05e96e1e0d42c59de3b6f95189305583d782537a9982e4c25917a68ac3368583',
           20000:'29e87730608cd094520eac15ba8365dd4ce7fc13fb120eb4da693d7b72cd14ed'}


def source(folder):
    raw = (folder/'summary.json').read_bytes()
    assert te.digest(raw) == REFERENCE
    d = json.loads(raw)
    assert d['seed'] == f42.SEED == 2742
    for file, expected in d['code'].items():
        assert te.digest(Path(__file__).with_name(file).read_bytes()) == expected
    for n,digest in TRAFFIC.items():
        assert te.digest((folder/f'{n}.npz').read_bytes()) == digest
    return d


def fit(args, n, train, held, table, orders, initial, ref):
    net = decoder.Bank(n, seed=f42.SEED, device='cuda')
    assert net.weights.shape == (n,3935) and net.weights.dtype == torch.float32
    assert torch.equal(net.weights,net.weights[0].expand_as(net.weights))
    allocated = {k:f42.assign(x,table,n) for k,x in train.items()}
    usage, hist = f42.occupancy(allocated,n)
    assert usage == ref['usage']
    data = {k:f42.tensor(x) for k,x in train.items()}
    ids = {k:f42.tensor(x) for k,x in allocated.items()}
    tests = {k:f42.tensor(x) for k,x in held.items()}
    test_ids = {k:f42.tensor(f42.assign(x,table,n)) for k,x in held.items()}
    result = dict(complete=False,n=n,params=n*decoder.PARAMS,usage=usage,passes={},checks={},state={},age={})
    evidence = {'counts-'+k:v for k,v in hist.items()}
    with np.load(args.source/f'{n}.npz', allow_pickle=False) as old:
        for key,values in evidence.items():
            np.testing.assert_array_equal(old[key],values)
        past = {key:old[key] for key in old.files if key.endswith('-steps')}

    def check(tag):
        if tag != 'start':
            assert all(bool(torch.isfinite(t).all()) for t in (net.weights,net.m,net.v))
            result['state'][tag] = f42.checkpoint(args,n,tag,net)
        result['checks'][tag] = {}
        for k in 'SG':
            bits = f42.outputs(net,tests[k],test_ids[k])
            assert len(bits) == 65529
            if tag == 'start':
                np.testing.assert_array_equal(bits,initial.setdefault(k,bits))
            evidence[tag+'-'+k] = bits
            result['checks'][tag][k] = float(bits.mean())
        print(n,tag,result['checks'][tag],flush=True)

    check('start')
    expected = np.zeros(n,np.int64)
    for i, order in enumerate(orders):
        start = time.monotonic()
        k, epoch = ('S' if i<4 else 'G'), i%4+1
        tag = k+str(epoch)
        places = np.unique(np.arange(len(order))//f42.BATCH*n+allocated[k][order])
        fresh = np.bincount(places%n,minlength=n)
        expected += fresh
        np.testing.assert_array_equal(expected,past[tag+'-steps'])
        errors = []
        total = torch.zeros((),dtype=torch.float64,device='cuda')
        for take in f42.tensor(order).split(f42.BATCH):
            rows = data[k][take]
            losses = net.step(rows[:,:8],rows[:,8],ids[k][take])
            assert losses.shape == (len(rows),) and not losses.requires_grad
            errors.append(losses.double().sum())
            if len(errors) == 256:
                total += torch.stack(errors).sum()
                assert bool(torch.isfinite(total))
                errors.clear()
        if errors:
            total += torch.stack(errors).sum()
        assert bool(torch.isfinite(total))
        np.testing.assert_array_equal(net.steps.cpu().numpy(),expected)
        evidence[tag+'-steps'] = expected.copy()
        result['age'][tag] = dict(total=int(expected.sum()),one=int((expected==1).sum()),
                                  first_pass_one=int((fresh==1).sum()),median=float(np.median(expected)))
        assert result['age'][tag] == ref['age'][tag]
        result['passes'][tag] = float(total)/len(order)/math.log(2)
        print(n,tag,'pre-update bits',result['passes'][tag],'seconds',round(time.monotonic()-start,2),
              flush=True)
        if epoch in (1,4):
            check(tag)
            if epoch == 1 and result['checks'][tag][k] >= math.log2(27):
                result['stop'] = tag
                break
    else:
        result['complete'] = True
        result['damage'] = result['checks']['G4']['S'] - result['checks']['S4']['S']
    path = args.out/f'{n}.npz'
    if args.action == 'run':
        np.savez(path,**evidence)
    else:
        with np.load(path,allow_pickle=False) as old:
            assert set(evidence) == set(old.files)
            for key,values in evidence.items():
                np.testing.assert_array_equal(old[key],values)
    return result


def experiment(args):
    te.configure()
    if args.action=='run':
        args.out.mkdir(parents=True,exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Use a new output directory')
    prior = source(args.source)
    train, probe, metadata = f42.text.corpora()
    assert metadata == prior['data']
    train = {k:f42.samples(train[k]) for k in 'SG'}
    probe = {k:f42.samples(probe[k]) for k in 'SG'}
    assert all(x.shape==(786425,9) for x in train.values())
    assert all(x.shape==(65529,9) for x in probe.values())
    table = f42.dispatch()
    orders = list(f42.schedule(len(train['S'])))
    assert prior['table'] == te.digest(table.tobytes())
    assert prior['schedule'] == [te.digest(order.tobytes()) for order in orders]
    report = dict(source=REFERENCE, arms={}, data=metadata, seed=f42.SEED, table=prior['table'],
                  schedule=prior['schedule'], device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), counts=prior['counts'], mlp=prior['arms'],
                  code={f:te.digest(Path(__file__).with_name(f).read_bytes()) for f in
                        ('independent_mlp.py','small_networks.py','private_decoder.py',
                         'private_transformers.py')})
    print('Data and schedules match F00042.',report['device'],flush=True)
    initial = {}
    for n in TRAFFIC:
        report['arms'][str(n)] = fit(args,n,train,probe,table,orders,initial,prior['arms'][str(n)])
        gc.collect()
        torch.cuda.empty_cache()
    report['decision'] = f42.decisions(report['arms'])
    if args.action=='run':
        te.save_json(args.out,report)
    else:
        assert report == json.loads((args.out/'summary.json').read_text())
    print(args.action,report['decision'],flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['run','verify','audit','page'])
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--source',type=Path,required=True)
    args = cli.parse_args()
    if args.action == 'page':
        from private_transformers_page import render
        render(args.out)
    elif args.action == 'audit':
        from check_private_transformers import audit
        audit(args.out,source(args.source))
    else:
        experiment(args)
