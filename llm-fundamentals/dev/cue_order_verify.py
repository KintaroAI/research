"""F155. Rebuild the permutations independently and audit decisions from weights."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rare_cue_verify import rebuild, audit_work
from thin_cue_verify import reader, replay, metrics, acquisition
from verify_crossed import shapes, require

DEV = Path(__file__).resolve().parent
ORDERS = ('Thin','Swap','Mix')
SEEDS = (1471,1472,1551,1552)
TIMES = (0,480,960,1440,1920,2400)


def read(file):
    return json.loads(file.read_text())


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def save(path,value):
    if path.exists():
        require(read(path)==value,'changed verification '+str(path))
    else:
        path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def data_check(setup):
    probes = {}
    for w in ('1','16','128'):
        x, signature = rebuild(w,155999,False,True)
        require(signature == setup['probes'][w], 'probe changed')
        require((x[:,:,-640:]==x[:,:1,-640:]).all(),'suffix leak')
        if probes:
            require((x[:,:,-640:]==probes['1'][:,:,-640:]).all(),'filler mismatch')
        probes[w] = x
    unique = {row[-640:].tobytes() for row in probes['1'][:,0]}
    for old in (145900,145903,145999,147900,147999,150900,150999):
        prior,_ = rebuild('1',old,old==145903,True)
        require(unique.isdisjoint(row[-640:].tobytes() for row in prior[:,0]),'reused probe')
    verified = {}
    for seed in SEEDS:
        require(reader('Cross',seed)[1]==setup['starts'][str(seed)],'initial weights changed')
        chunks = []
        for j,w in enumerate(('128','16','1','1','1')):
            x,_ = rebuild(w,seed+10000*j,False,False)
            unique.update(row[-640:].tobytes() for row in x[:,0])
            blocks = (x[:,0]<56).argmax(1)//128
            require(np.array_equal(np.sort(blocks),np.repeat([0,4,8],160)), 'distance counts')
            chunks.append(x)
        inputs = np.concatenate(chunks)
        direct = np.arange(2400)
        swap = np.r_[480:960,0:480,960:2400]
        mix = direct.copy()
        mix[:960:2] = direct[:480]
        mix[1:960:2] = direct[480:960]
        for name,order in zip(ORDERS,(direct,swap,mix)):
            require(np.array_equal(np.sort(order[:960]),direct[:960])
                    and np.array_equal(order[960:],direct[960:]),'order')
            signatures = []
            exposure = 0
            for j,idx in enumerate(np.split(order,5)):
                batch = inputs[idx]
                labels = batch.min(-1).astype(np.int64)-48
                signatures.append(sha256(batch.tobytes()+labels.tobytes()).hexdigest())
                exposure += int((batch<56).sum())
                if j==1:
                    require(exposure==552960,'early dose')
            require(exposure==564480,'full dose')
            verified[f'{name}-{seed}'] = signatures
    require(len(unique)==9792,'suffix reused across training or probe')
    require(verified==setup['inputs'],'wrong order, content or label')
    return probes


def load(model,file,signature,arm):
    require(sha(file)==signature,'changed weights '+str(file))
    state = torch.load(file,map_location='cpu',weights_only=True)
    require(shapes(arm)=={k:tuple(v.shape) for k,v in state.items()} and
            all(w.dtype==torch.float32 and torch.isfinite(w).all() for w in state.values()),
            'invalid checkpoint '+str(file))
    model.load_state_dict(state)


def audit_prior(out,prior,setup,probes):
    require(sha(prior/'results.sha256')==setup['prior'],'prior manifest')
    hashes = {p:h for h,p in (s.split() for s in (prior/'results.sha256').read_text().splitlines())}
    x = torch.tensor(probes['1'],device='cuda',dtype=torch.long)
    stats = {}
    for seed in SEEDS[:2]:
        for order,arm,t in [('Thin','Dense',2400),('Thin','Exact',2400),('Thin','Local',2400),
                            ('Thin','Cross',960),('Thin','Cross',2400),('Direct','Cross',2400)]:
            folder = f'{order}-{seed}-{arm}'
            file = f'./001_thin_cue/{folder}/{t}.pt'
            model,_ = reader(arm,seed)
            load(model,prior/file,hashes[file],arm)
            model.cuda().eval()
            for erase in ([False,True] if arm=='Cross' else [False]):
                key = f'{folder}-{t}' + ('-erased' if erase else '')
                check = setup['controls'][key]
                require(check['weights']==hashes[file],'control identity')
                replay(model,x,probes['1'],arm,check,erase)
                stats[key] = metrics(dict(step=t,**check))
    require(stats.keys()==setup['controls'].keys(),'missing prior control')
    def observe(metric,group,value,count):
        setup['observations'].append(dict(metric=metric,group=group,value=value,count=count))
    for i,b in enumerate((1,5,9)):
        for arm,t in [('Dense',2400),('Exact',2400),('Cross',960),('Cross',2400)]:
            hits = [stats[f'Thin-{s}-{arm}-{t}']['blocks'][i] for s in SEEDS[:2]]
            name = arm if arm!='Cross' else f'Cross {t}'
            observe('minimum hits',f'{name} block {b}',min(hits),len(hits))
        controls = [v['blocks'][i] for k,v in stats.items() if 'Local' in k or k.endswith('erased')]
        observe('shortcut errors',f'block {b}',sum(n!=64 for n in controls),len(controls))
    observe('mismatch','permutations',0,len(setup['inputs']))
    observe('mismatch','independent data and scoring',0,sum(map(len,setup['inputs'].values())))
    save(out/'prior.json',stats)
    save(out/'setup.json',setup)
    print('Verified archived controls on 155999 and all 12 streams')


def audit_fit(folder,setup,held,order,seed):
    stem = f'{order}-{seed}'
    path = folder/stem
    record = read(path/'record.json')
    model,signature = reader('Cross',seed)
    require((record['order'],record['seed'],record['arm'])==(order,seed,'Cross') and
            record['initial_hash']==signature==setup['starts'][str(seed)],'start or order '+stem)
    require(record['work']==audit_work('Cross') and
            record['params']==sum(w.numel() for w in model.parameters()),'cost')
    require(record['inputs']==setup['inputs'][stem] and record['probes']==setup['probes']
            and record['sources']==setup['sources'],'trace identity')
    require([r['step'] for r in record['history']]==list(range(40,2401,40))
            and all(math.isfinite(r[k]) for r in record['history'] for k in ('loss','norm')),
            'training history')
    snapshots = record['checks']
    require(tuple(row['step'] for row in snapshots)==TIMES,'checkpoint schedule')
    model.cuda().eval()
    def score(check,w='1',erase=False):
        data,x = held[w]
        replay(model,x,data,'Cross',check,erase)
        return metrics(dict(check,step=t))
    curve = []
    for row in snapshots:
        t = row['step']
        if t:
            require(0 < row['seconds'] < math.inf,'update timing')
            load(model,path/f'{t}.pt',row['weights'],'Cross')
        singleton = score(row)
        require(('erased' in row)==(t in (960,2400)) and ('repeated' in row)==(t in (480,960)),
                'intervention coverage')
        if 'erased' in row:
            singleton['erased'] = score(row['erased'],erase=True)
        if 'repeated' in row:
            singleton['repeated'] = {w:score(row['repeated'][w],w) for w in ('16','128')}
        curve.append(singleton)
    print(stem,'singleton',[s['total'] for s in curve],'repeated at 960',
          [v['total'] for v in curve[2]['repeated'].values()])
    return dict(curve=curve,sustained=acquisition(curve),
                seconds=sum(row['seconds'] for row in snapshots[1:]))


def decide(scores):
    complete = set(scores)==set(map(str,SEEDS))
    repeated = {seed:{order:all(c['passed'] for c in row['curve'][2]['repeated'].values())
                      for order,row in cases.items()} for seed,cases in scores.items()}
    verdict = dict(complete=complete,acquired_repeated=repeated,
                   all_acquired=all(all(r.values()) for r in repeated.values()))
    for t,i in [(960,2),(2400,5)]:
        cells = {seed:{order:row['curve'][i] for order,row in cases.items()}
                 for seed,cases in scores.items()}
        repeat = all(cells[str(s)]['Thin']['passed'] for s in SEEDS[:2])
        reliable = [o for o in ORDERS if complete and all(rows[o]['passed'] for rows in cells.values())]
        wins = [o for o in reliable if all(rows[o]['total'] - rows[other]['total'] >= 154
                for rows in cells.values() for other in ORDERS if o!=other)]
        verdict[str(t)] = dict(reproduced=repeat,reliable=reliable if complete else None,
                               descending_unnecessary=any(o!='Thin' for o in reliable) if complete else None,
                               advantage=wins[0] if wins else None)
    return verdict


def audit_main(out,setup,probes):
    held = {w:(data,torch.tensor(data,device='cuda',dtype=torch.long)) for w,data in probes.items()}
    starts = SEEDS
    if (out/'budget.json').exists():
        budget = read(out/'budget.json')
        require(budget['omitted']==1552 and budget['deadline']-budget['stopped']<360,
                'unexpected budget stop')
        starts = starts[:-1]
    names = {f'{order}-{seed}' for seed in starts for order in ORDERS}
    require({f.parent.name for f in out.glob('*/record.json')}==names,'fit inventory')
    require({str(p.relative_to(out)) for p in out.glob('*/*.pt')}==
            {f'{key}/{t}.pt' for key in names for t in TIMES[1:]},'weight inventory')
    scores = {str(seed):{name:audit_fit(out,setup,held,name,seed) for name in ORDERS}
              for seed in starts}
    decision = decide(scores)
    save(out/'scores.json',scores)
    save(out/'decision.json',decision)
    print(json.dumps(decision,indent=2))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--prior',type=Path)
    args = parser.parse_args()
    setup = read(args.out/('pilot.json' if args.prior else 'setup.json'))
    require(torch.cuda.get_device_name()==setup['gpu'] and torch.__version__==setup['torch']
            and np.__version__==setup['numpy'],'different environment')
    for file,expected in setup['sources'].items():
        require(sha(DEV/file)==expected,'source changed '+file)
    probes = data_check(setup)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.prior:
            audit_prior(args.out,args.prior,setup,probes)
        else:
            audit_main(args.out,setup,probes)
    print('Checkpoint audit passed.')


if __name__=='__main__':
    main()
