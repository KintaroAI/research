"""F155. Move complete F150 batches among the first 960 updates."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import rare_cue as base
import thin_cue as thin
from crossed_run import optimizer, save
from tiny_experts import digest, model_hash

DEV = Path(__file__).resolve().parent
SPEC = DEV.parent/'tasks/00143-cue-order.json'
ARCHIVE = '4fb0621154a54bebb8561b56f9beedaf5d33290293c6bd7ea8a90f300f804ade'
SEEDS = (1471,1472,1551,1552)
ORDERS = ('Thin','Swap','Mix')
PROBE = 155999
SIZE = 480


def sources():
    return {**thin.sources(), **{name:digest((DEV/name).read_bytes()) for name in
                                 ('cue_order.py','cue_order_verify.py','thin_cue_verify.py')}}


def archive(path):
    manifest = (path/'results.sha256').read_bytes()
    if digest(manifest) != ARCHIVE:
        raise ValueError('different F150 archive')
    hashes = {p:h for h,p in (line.split(maxsplit=1) for line in manifest.decode().splitlines())}
    def checked(name):
        rel = './001_thin_cue/'+name
        file = path/rel
        if digest(file.read_bytes()) != hashes[rel]:
            raise ValueError('changed prior '+rel)
        return file
    return checked


def chunk(order,seed,j):
    if j >= 2 or order == 'Thin':
        return thin.chunk('Thin',seed,j)
    if order == 'Swap':
        return thin.chunk('Thin',seed,1-j)
    if order != 'Mix':
        raise ValueError(order)
    left, right = [thin.chunk('Thin',seed,i) for i in range(2)]
    half = slice(j*240, (j+1)*240)
    def mix(a,b):
        return np.stack((a[half],b[half]),axis=1).reshape(a.shape)
    return base.Cases(mix(left.x,right.x),mix(left.y,right.y),
                      mix(left.block,right.block),None)


def probes():
    return {str(w):base.cases(str(w),PROBE,False,held=True) for w in (1,16,128)}


def fixtures(prior):
    held = probes()
    obs = {}
    for w,test in held.items():
        obs.update(base.check_inputs(test,w))
    fresh = {row.tobytes() for row in held['1'].x[:,0,-640:]}
    if len(fresh) != 192:
        raise ValueError('duplicate held fillers')
    for old in (145900,145903,145999,147900,147999,150900,150999):
        if not fresh.isdisjoint(row.tobytes() for row in thin.probe(old).x[:,0,-640:]):
            raise ValueError('previously tested filler')
    hashes = {w:test.identity() for w,test in held.items()}
    starts, inputs = {}, {}
    used = set(fresh)
    for seed in SEEDS:
        initial = model_hash(base.reader('Cross',seed))
        starts[str(seed)] = initial
        original = []
        for j,width in enumerate((128,16,1,1,1)):
            data = chunk('Thin',seed,j)
            thin.check_chunk(data,width)
            suffixes = {row.tobytes() for row in data.x[:,0,-640:]}
            if len(suffixes) != SIZE or not used.isdisjoint(suffixes):
                raise ValueError('repeated filler')
            used.update(suffixes)
            original.append(data.identity())
        if seed in thin.MAIN:
            if (initial != prior['starts'][str(seed)]['Cross'] or
                    original != [prior['inputs'][f'Thin-{seed}-{j}'] for j in range(5)]):
                raise ValueError('cannot reproduce F150 inputs')
        for name in ORDERS:
            hashes5 = []
            for j in range(5):
                data = chunk(name,seed,j)
                widths = (data.x < 56).sum(2)
                expected = (1 if j>=2 else (128,16)[j] if name=='Thin' else
                            (16,128)[j] if name=='Swap' else np.tile([128,16],240)[:,None])
                if not np.all(widths==expected) or not np.array_equal(base.read_first(data.x),data.y):
                    raise ValueError('changed answer or width')
                hashes5.append(data.identity())
            if hashes5[2:] != original[2:]:
                raise ValueError('changed singleton practice')
            inputs[f'{name}-{seed}'] = hashes5
    obs['overlap','held suffixes'] = 0,len(fresh)
    obs['mismatch','original starts and batches'] = 0,12
    return dict(starts=starts, inputs=inputs, probes=hashes), obs


@torch.no_grad()
def controls(checked):
    original = thin.probe(thin.MAIN_PROBE)
    fresh = probes()['1']
    x,y = [torch.as_tensor(p.x,device='cuda',dtype=torch.long) for p in (original,fresh)]
    results = {}
    for seed in thin.MAIN:
        cases = [('Thin',arm,2400) for arm in ('Dense','Exact','Local','Cross')]
        cases.extend([('Thin','Cross',960),('Direct','Cross',2400)])
        for name,arm,step in cases:
            stem = f'{name}-{seed}-{arm}'
            record = json.loads(checked(stem+'/record.json').read_text())
            file = checked(f'{stem}/{step}.pt')
            model = base.reader(arm,seed)
            model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            model.cuda().eval()
            row = record['checks'][step//SIZE]
            if record['held'] != original.identity() or digest(file.read_bytes()) != row['weights']:
                raise ValueError('prior identity')
            for erase in ((False,True) if arm=='Cross' else (False,)):
                if not (erase and step==960):
                    actual = base.evaluate(model,x,original,erase=erase)
                    expected = record['erased'] if erase else row
                    if any(actual[k]!=expected[k] for k in actual):
                        raise ValueError('previous decisions changed')
                result = base.evaluate(model,y,fresh,erase=erase)
                key = f'{stem}-{step}' + ('-erased' if erase else '')
                results[key] = dict(weights=row['weights'], **result)
                print('Fresh',key,[g['correct'] for g in result['groups']])
    return results


def preflight(folder,prior):
    from test_crossed import checks
    folder.mkdir(parents=True,exist_ok=True)
    checked = archive(prior)
    setup = json.loads(checked('setup.json').read_text())
    if not ('3090' in torch.cuda.get_device_name() == setup['gpu']
            and torch.__version__ == setup['torch'] and np.__version__ == setup['numpy']
            and setup['sources'] == thin.sources()):
        raise ValueError('changed F150 environment')
    data,obs = fixtures(setup)
    p,a = checks()
    obs['max error','projection'] = max(p),len(p)
    obs['max error','attention'] = max(a),len(a)
    x = probes()['1'].x[0]
    errors = [base.causality(arm,x) for arm in base.ARMS]
    obs['future influence','GPU'] = max(errors),len(errors)
    old = controls(checked)
    obs['mismatch','archived decisions'] = 0,16
    observations = [dict(metric=m,group=g,value=v,count=n) for (m,g),(v,n) in obs.items()]
    save(folder/'pilot.json',dict(**data, prior=ARCHIVE, controls=old,
         spec_sha256=digest(SPEC.read_bytes()),sources=sources(),torch=torch.__version__,
         numpy=np.__version__,gpu=torch.cuda.get_device_name(),observations=observations))


def validate(folder):
    sys.path.insert(0,str(DEV.parents[1]))
    from research_lab.preflight import Requirement, assess
    setup = json.loads((folder/'setup.json').read_text())
    spec = json.loads(SPEC.read_text())
    checks = [Requirement(**r) for k in ('input','control','measurement') for r in spec[k]]
    values = {(r['metric'],r['group']):(r['value'],r['count']) for r in setup['observations']}
    if not (setup['prior']==ARCHIVE and setup['spec_sha256']==digest(SPEC.read_bytes())
            and setup['sources']==sources() and setup['torch']==torch.__version__
            and setup['numpy']==np.__version__ and setup['gpu']==torch.cuda.get_device_name()
            and assess(spec['claim'],checks,values)['passed']):
        raise ValueError('setup rejected')
    return setup


def fit(folder,setup,order,seed,held):
    key = f'{order}-{seed}'
    path = folder/key
    path.mkdir(exist_ok=True)
    model = base.reader('Cross',seed)
    if model_hash(model) != setup['starts'][str(seed)]:
        raise ValueError('different start')
    expected = dict(order=order,seed=seed,arm='Cross',initial_hash=model_hash(model),
                    sources=setup['sources'],probes=setup['probes'],inputs=setup['inputs'][key],
                    params=sum(p.numel() for p in model.parameters()),work=base.work('Cross'))
    model.cuda()
    opt = optimizer(model,.001)
    row = thin.restore(path,expected,model,opt)
    def evaluate(width='1',erase=False):
        test, x = held[width]
        return base.evaluate(model,x,test,erase=erase)
    if not row:
        row = dict(**expected,history=[],checks=[dict(step=0,**evaluate())])
    for j in range(len(row['checks'])-1,5):
        data = chunk(order,seed,j)
        if data.identity() != row['inputs'][j]:
            raise ValueError('changed update stream')
        seconds,history = thin.train_chunk(model,opt,data,SIZE*j)
        row['history'].extend(history)
        t = (j+1)*SIZE
        checkpoint = path/f'{t}.pt'
        thin.atomic_checkpoint(checkpoint,model.state_dict())
        current = dict(step=t,seconds=seconds,weights=digest(checkpoint.read_bytes()),**evaluate())
        if t in (480,960):
            current['repeated'] = {w:evaluate(w) for w in ('16','128')}
        if t in (960,2400):
            current['erased'] = evaluate(erase=True)
        row['checks'].append(current)
        print(key,t,'hits',[g['correct'] for g in current['groups']],
              'nats',round(history[-1]['loss'],5),'seconds',round(seconds,3))
        if j<4:
            thin.atomic_checkpoint(path/'resume.pt',dict(record=row,optimizer=opt.state_dict()))
    save(path/'record.json',row)
    (path/'resume.pt').unlink(missing_ok=True)


def run(folder,deadline):
    setup = validate(folder)
    tests = probes()
    if {w:p.identity() for w,p in tests.items()} != setup['probes']:
        raise ValueError('changed held examples')
    held = {w:(p,torch.as_tensor(p.x,device='cuda',dtype=torch.long)) for w,p in tests.items()}
    for i,seed in enumerate(SEEDS):
        if i==3 and deadline and deadline-time.time()<360:
            print('Fourth start omitted by registered budget guard')
            save(folder/'budget.json',dict(deadline=deadline,stopped=time.time(),omitted=seed))
            break
        j = i % len(ORDERS)
        for order in ORDERS[j:] + ORDERS[:j]:
            fit(folder,setup,order,seed,held)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','run'])
    parser.add_argument('out',type=Path)
    parser.add_argument('prior',type=Path,nargs='?')
    parser.add_argument('--deadline',type=float,default=0)
    args = parser.parse_args()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if args.action == 'preflight':
            preflight(args.out,args.prior)
        else:
            run(args.out,args.deadline)
