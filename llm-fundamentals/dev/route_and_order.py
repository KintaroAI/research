"""F00044. Cross the order of two character streams with two routing partitions."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import small_networks as sn
from small_networks import te,text

CASES=((2742,'SG'),(2742,'GS'),(31702,'SG'),(31702,'GS'))


def table(seed):
    assert seed in (2742,31702)
    return np.random.default_rng(seed).permutation(sn.NGRAM)%20000


def paired(material,order,schedule):
    """Inside sn.fit, 'S' is the first phase and 'G' the second. Move the orders too."""
    assert order in ('SG','GS') and len(schedule)==8
    return {k:material[src] for k,src in zip('SG',order)},(
        schedule if order=='SG' else schedule[4:]+schedule[:4])


def row(arm):
    r=arm['checks']
    counts=arm['usage']
    result=dict(complete=arm['complete'],used_first=counts['S']['used'],used_last=counts['G']['used'],
                both=counts['overlap'],top_first=counts['S']['top_one_percent'],
                top_last=counts['G']['top_one_percent'])
    if arm['complete']:
        result.update(first=r['S4']['S'],retained=r['G4']['S'],new=r['G4']['G'],
                      damage=arm['damage'],updates=arm['age']['G4']['total'])
    return result


def compare_cells(seed,order,arms,suffix):
    verdict=sn.decisions(arms)
    return dict(partition=seed,order=order,decision=verdict,models={k:row(arms[k]) for k in ('200','20000')},
                suffix=dict(first=suffix['S4']['S'],retained=suffix['G4']['S'],new=suffix['G4']['G']))


def experiment(a):
    te.configure()
    src=json.loads((a.base/'summary.json').read_text())
    train,probe,meta=text.corpora()
    assert src['data']==meta and src['seed']==2742
    for f,h in src['code'].items():
        assert te.digest(Path(__file__).with_name(f).read_bytes())==h
    train={k:sn.samples(train[k]) for k in 'SG'}
    probe={k:sn.samples(probe[k]) for k in 'SG'}
    schedule=list(sn.schedule(len(train['S'])))
    assert [te.digest(p.tobytes()) for p in schedule]==src['schedule']
    assert te.digest(table(2742).tobytes())==src['table']
    if a.action=='run':
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(exist_ok=True,parents=True)
    cells=[compare_cells(2742,'SG',src['arms'],src['counts']['checks'])]
    assert cells[0]['decision']==src['decision'] and cells[0]['decision']['passed']
    report=dict(cells=cells,baseline=te.digest((a.base/'summary.json').read_bytes()),
                code=te.digest(Path(__file__).read_bytes()),device=torch.cuda.get_device_name(),
                torch=str(torch.__version__))
    ref=src['counts']['checks']
    for seed,order in CASES[1:]:
        code=f'{seed}-{order}'
        p=SimpleNamespace(action=a.action,out=a.out/code)
        if a.action=='run':
            p.out.mkdir()
        x,orders=paired(train,order,schedule)
        held,_=paired(probe,order,schedule)
        dispatch=table(seed)
        counts=sn.count_baseline(x,held,orders)
        for alias,source in zip('SG',order):
            assert counts['checks']['G4'][alias]==ref['G4'][source]
        initial={}
        with np.load(a.base/'200.npz') as base:
            for alias,source in zip('SG',order):
                initial[alias]=base['start-'+source]
        details=dict(order=order,partition=seed,table=te.digest(dispatch.tobytes()),
                     schedule=[te.digest(x.tobytes()) for x in orders],counts=counts,arms={})
        for size in (200,20000):
            print(code,size,flush=True)
            details['arms'][str(size)]=sn.fit(p,size,x,held,dispatch,orders,initial)
            gc.collect()
            torch.cuda.empty_cache()
        if a.action=='run':
            te.save_json(p.out,details)
        else:
            assert details==json.loads((p.out/'summary.json').read_text())
        cell=compare_cells(seed,order,details['arms'],counts['checks'])
        print(code,cell['decision'],flush=True)
        cells.append(cell)
        if not cell['decision']['passed']:
            break
    report['passed']=len(cells)==4 and all(c['decision']['passed'] for c in cells)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('base','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from partition_page import render
        render(args.out)
    else:
        experiment(args)
