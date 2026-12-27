"""F00085. Change the starting pair and shuffle. Keep the branching rule fixed."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np
import torch

import copy_window
from third_branch import bg, te, pair, run, swapped
import third_branch as branch


def screen(prefix,plain,altered):
    events={}
    for k,trace in [('plain',plain),('altered',altered)]:
        loss=np.minimum(trace['live'],trace['saved'])
        first,margin=bg.evaluate(np.r_[prefix,loss])
        offset=len(prefix)
        delay=None if first is None else first-offset
        ok=first is None if k=='plain' else first is not None and 4<=delay<=16
        events[k]=dict(first=first,delay=delay,passed=ok,offset=offset,
                       crossings=int((margin[offset:]>0).sum()),margins=margin[offset:].tolist())
    return dict(passed=all(r['passed'] for r in events.values()),**events)


def parent_check(trace,delay):
    diff=(trace['live']-trace['saved'])[delay-4:delay]
    assert len(diff)==4
    return dict(last=int(diff[-1]>0),recent=int(diff.mean()>0),difference=float(diff.mean()))


def references(a):
    paths={k:(getattr(a,k)/'summary.json').read_bytes() for k in ('base','prior','pilot')}
    base,prior,pilot=[json.loads(paths[k]) for k in ('base','prior','pilot')]
    audit=json.loads((a.pilot/'audit.json').read_text())
    assert audit['current']==te.digest(paths['pilot'])
    assert audit['script']==te.digest(Path(copy_window.__file__).read_bytes())
    assert pilot['gate']==te.digest(Path(bg.__file__).read_bytes())
    assert pilot['script']==te.digest(Path(branch.__file__).read_bytes())
    assert base['passed'] and pilot['passed']
    assert base['seed']==2841 and pilot['seed']==prior['seed']==2701
    hashes={k:te.digest(v) for k,v in paths.items()}
    assert pilot['source']['second']==hashes['base']
    assert pilot['source']['altered']==hashes['prior']
    return base,prior,hashes


def experiment(a):
    te.configure()
    base,prior,hashes=references(a)
    seed=base['seed']
    if a.action=='run':
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    raw,tests,tape,meta=pair.data(seed)
    x=swapped.swap(raw)
    probes=dict(tests,H=swapped.swap(tests['H']))
    changed=swapped.check_split(x,probes,seed)
    assert changed==prior['changed']
    assert meta['base']==prior['data']['base'] and meta['order']!=prior['data']['order']
    record=dict(source=hashes,seed=seed,data=meta,changed=changed,device=torch.cuda.get_device_name(),
                script=te.digest(Path(__file__).read_bytes()),torch=str(torch.__version__),
                controls={},checks={},arms={})
    traces={}
    for label,rows,evaluation in [('plain',raw,tests),('altered',x,probes)]:
        b=copy(a)
        b.out=a.out/label
        if a.action=='run':
            b.out.mkdir()
        record['controls'][label]={}
        for k in ('SG','GS'):
            state=base['arms'][k]['winner']
            ref,log=pair.run(b,k,'winner',state,seed,rows[:512],evaluation,tape[:512])
            assert ref['end']==512
            record['controls'][label][k]=ref
            traces[label,k]=log
    for k in ('SG','GS'):
        marks=screen(bg.read(a.base,k),traces['plain',k],traces['altered',k])
        record['checks'][k]=marks
        print(k,'control',marks['passed'],marks['plain']['delay'],marks['altered']['delay'],flush=True)
    ok=all(r['passed'] for r in record['checks'].values())
    record['screen_passed']=ok
    if ok:
        a.altered=a.out/'altered'
        for k in ('SG','GS'):
            gate=record['checks'][k]['altered']
            parent=parent_check(traces['altered',k],gate['delay'])
            record['checks'][k]['parent']=parent
            state=base['arms'][k]['winner']
            control=record['controls']['altered'][k]
            arm=run(a,k,seed,state,control,x,probes,gate,parent_selector=copy_window.recent)
            assert parent['recent']==arm['split']['parent']
            np.testing.assert_allclose(arm['split']['margins'],gate['margins'][:gate['delay']],atol=1e-12,rtol=0)
            record['arms'][k]=arm
    record['passed']=ok and all(v['passed'] for v in record['arms'].values())
    if a.action=='run':
        te.save_json(a.out,record)
    else:
        assert record==json.loads((a.out/'summary.json').read_text())


def page(args):
    data=json.loads((args.out/'summary.json').read_text())
    if data['screen_passed']:
        from third_branch_page import render
        render(args,'F00085','last four excerpts')
    else:
        from html import escape
        controls=escape(json.dumps(data['checks'],indent=2))
        (args.out/'comparison.html').write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>F00085 · Screen</title>'
            '<style>body{max-width:720px;margin:auto;padding:16px;font:16px system-ui}'
            'pre{overflow:auto}</style><h1>F00085 · Stopped at the screen</h1>'
            '<p>Four consecutive warnings should occur within 16 excerpts on the swapped vowels '
            'and stay silent through 512 on ordinary stories. No new learner was created.</p>'
            '<details open><summary>Inspect both orders</summary><pre>'+controls+'</pre></details></html>')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('base','prior','pilot','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        page(args)
    else:
        experiment(args)
