"""F00074. Introduce one reversible spelling conflict in the third source."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import third_text as original
from third_text import te, ex, ROWS

TABLE=bytes.maketrans(b'ae',b'ea')


def swap(rows):
    table=torch.tensor(list(TABLE),device=rows.device,dtype=torch.long)
    return table[rows]


def reverse_blocks(arr):
    assert np.array_equal(arr[1:,0],arr[:-1,-1])
    return arr[0,:1].tobytes()+arr[:,1:].tobytes()


def check_split(stream,tests,seed):
    train,probe,_=ex.mt.corpora()
    fresh,_,_=ex.corpus()
    tape=te.starts(len(train['H']),ROWS//te.BATCH,seed+2).flatten()
    ordered=stream.cpu().numpy().astype(np.uint8)[torch.argsort(tape).numpy()]
    raw=reverse_blocks(ordered)
    new=reverse_blocks(tests['H'].cpu().numpy().astype(np.uint8))
    assert raw.translate(TABLE)==train['H'] and new.translate(TABLE)==probe['H']
    seen={'H':raw}
    for i,k in enumerate('SG'):
        seen[k]=train[k]
        order=np.random.default_rng(2740+i).permutation(ex.ROWS)
        continuous=fresh[k][np.argsort(order)].tobytes()
        assert te.digest(continuous)==ex.CHECK[k]
        seen['return-'+k]=continuous
        for old_test in [probe[k],tests['end-'+k].cpu().numpy().astype(np.uint8).tobytes()]:
            assert not ex.mt.matches(old_test,{'H':raw})
    assert not ex.mt.matches(new,seen)
    def record(raw):
        return dict(length=len(raw),diff=raw[1:].count(b'a')+raw[1:].count(b'e'),digest=te.digest(raw))
    return dict(train=record(raw),probe=record(new))


def compare(v,base):
    # The two training trajectories can end early at different checkpoints.
    for p,cell in v['initial'].items():
        if p!='H':
            assert cell==base['initial'][p]
    pairs={}
    for t,entry in v['at'].items():
        if t in base['at']:
            pairs[t]=dict(original=base['at'][t]['result'],changed=entry['result'])
    assert pairs
    return pairs


def experiment(a):
    te.configure()
    previous=(a.plain/'summary.json').read_bytes()
    reference=json.loads(previous)
    assert reference['passed'] and reference['script']==te.digest(Path(original.__file__).read_bytes())
    first=(a.base/'summary.json').read_bytes()
    assert te.digest(first)==reference['source']
    prior=json.loads(first)
    seed=reference['seed']
    raw,tests,tape,metadata=original.data(seed)
    assert metadata==reference['data']
    stream=swap(raw)
    assert torch.equal(swap(stream),raw)
    tests['H']=swap(tests['H'])
    changed=check_split(stream,tests,seed)
    if a.action=='run':
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    summary=dict(source=te.digest(first),plain=te.digest(previous),script=te.digest(Path(__file__).read_bytes()),
                 torch=str(torch.__version__),device=torch.cuda.get_device_name(),data=metadata,seed=seed,
                 changed=changed,arms={},matched={})
    for key in ('SG','GS'):
        arms={}
        matched={}
        for mode in original.MODES:
            initial=arms['frozen']['initial'] if arms else None
            arm,trace=original.run(a,key,mode,prior['arms'][key]['winner'],seed,stream,tests,tape,initial)
            if mode=='frozen':
                fixed=trace
            for col in ('live','saved','routed'):
                assert trace[col][0]==fixed[col][0]
            arm['online_gain']=float(fixed['routed'][:arm['end']].mean()-arm['both'])
            matched[mode]=compare(arm,reference['arms'][key][mode])
            arms[mode]=arm
        summary['arms'][key]=arms
        summary['matched'][key]=matched
    summary['passed']=all(v['winner']['passed'] for v in summary['arms'].values())
    if a.action=='run':
        te.save_json(a.out,summary)
    else:
        assert summary==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for flag in ('out','base','plain'):
        cli.add_argument('--'+flag,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from third_text_page import render
        render(args.out)
    else:
        experiment(args)
