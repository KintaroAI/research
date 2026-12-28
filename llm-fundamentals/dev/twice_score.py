"""F131. Separate the eight selection streams from two independent initializations."""
import json
from pathlib import Path
import sys

import numpy as np

from twice_learn import TRIALS, SEEDS, read, save
from rolling_score import evaluate, decision, OFFSETS, N, LIVE
from rare_passages import flag, losses


def verdict(a,offset,first,quiet,require):
    # The F125 gate expects two detectors. Evaluate Twice in its Rolling slot.
    g=decision(dict(a,Rolling=a['Twice'],Loss=a['Twice']),{'Rolling':quiet,'Loss':quiet},offset)['Rolling']
    v,r=a['Twice'],a['Rolling']
    g['timely']=g['timely'] and v['trigger']>=first
    g['saved']=g['saved'] and g['timely']
    g['rolling']=not require or (
        all(v['online'][k]['pair']<=r['online'][k]['pair']+.03 for k in LIVE)
        and all(v['probes'][str(N)][k]['pair']<=r['probes'][str(N)][k]['pair']+.03 for k in ('story','play')))
    g['passed']=all(g.values())
    return g


def main(old,abrupt,gradual,new,timing,root):
    report=read(timing/'summary.json')
    assert report['chosen']=='Twice'
    cases,choices,labels={}, {}, {}
    for o,k in TRIALS:
        key=o+'/'+k
        prior=new if o in SEEDS else gradual if k=='Gradual' else abrupt
        name='Fresh' if k=='Gradual' else k
        off=OFFSETS[name]
        data=read(prior/'summary.json')
        base=(data if k=='Gradual' else data['cases'])[key]
        arms={s:base['arms'][s] for s in ('Single','Permanent','Rolling')}
        active=(base['gates'] if k=='Gradual' else base['gates']['Rolling'])['passed']
        with np.load(prior/'data.npz') as z:
            flags=z['labels' if k=='Gradual' else 'fresh_labels' if k=='Fresh' else 'shakespeare']
        labels[key]=''.join(map(str,flags.astype(int)))
        first=off+int(np.flatnonzero(flags)[0])+1
        arms['Twice']=evaluate(root/o/k/'Twice',name,flags)
        ctrl=old/o/'Plain' if k in ('Early','Late') else prior/o/'Control'
        with np.load(ctrl/'Monitor'/'trace.npz') as z:
            crossing=np.flatnonzero(flag(losses(z['online'][:,:,0]))['Twice'])
        quiet=int(crossing[0]+1) if len(crossing) else None
        if o not in SEEDS:
            assert arms['Twice']['trigger']==report['cases'][key]['hits']['Twice']
        choices[key]={}
        for s in arms:
            path=root if s=='Twice' else old if k in ('Early','Late') and s!='Rolling' else prior
            with np.load(path/o/k/s/'trace.npz') as z:
                choices[key][s]=''.join(map(str,z['updates']))
        gates=verdict(arms,off,first,quiet,active)
        cases[key]=dict(offset=off,first=first,control=quiet,comparison=active,arms=arms,gates=gates)
        print(key,arms['Twice']['trigger'],quiet,gates)
    result=dict(cases=cases)
    save(root/'summary.json',result)
    template=Path(__file__).with_suffix('.html.in').read_text()
    payload=dict(result=result,choices=choices,labels=labels)
    (root/'comparison.html').write_text(template.replace('@DATA@',json.dumps(payload,allow_nan=False)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
