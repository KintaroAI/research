"""F98. Decide whether to retain the parent of a trial learner every 32 updates."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import early_branch as eb
from early_branch import te, pair, fork, MARGIN, SEED

DRAW = 2931
STARTS = (16, 48, 80)
POLICIES = ('incoming', 'exam')
FILES = {
    'GS-prefix.npz': '0e6f815bb8eaf8f5a9b3902e8193f49e1c6cd0802071c2d4a8db014b176bebba',
    'SG-prefix.npz': '1679f26034d081daa8ef775016f026938dc4dd23f55c990362e09349829a56ec',
    'GS-earlier.pt': '0e75dfbedc7ce318abddcbc39fb0d2f3aeefd45e68de322b911e96672ba82796',
    'SG-earlier.pt': 'a4943e63b3977ed40e5d4bc8aaee8aef864ae0e60713b5464524fa415213e8f8',
}


def transform(rows, change):
    if change == 'repeat':
        result = rows.clone()
        result[:, :33] = ord('z')
        return result
    if change == 'io':
        return eb.shifts.change(rows, 'io')
    assert change == 'plain'
    return rows


def data():
    ex, mt = pair.ex, pair.ex.mt
    fresh, tests, _ = ex.corpus()
    train, probe, _ = mt.corpora()
    seen = {f'{name}-{k}': v for name, d in [('train',train),('probe',probe)] for k,v in d.items()}
    for i,k in enumerate('SG'):
        shuffle = np.random.default_rng(2740+i).permutation(ex.ROWS)
        seen[k] = fresh[k][np.argsort(shuffle)].tobytes()
        seen['end-'+k] = tests['end-'+k].tobytes()
    assert all(te.digest(seen[k]) == v for k,v in ex.CHECK.items())
    source, held = mt.stories('data03',25000), mt.stories('data03',30000)
    material, meta = {}, {}
    for i,(key,raw,n) in enumerate([('G',source['G'],72),('H',source['H'],512),
                                    ('test',held['H'],512)]):
        clean, audit = mt.clean_probe(raw, seen, n*128+1)
        ex.verify(key, clean, seen)
        seen['new-'+key] = clean
        perm = np.random.default_rng(DRAW+i).permutation(n)
        material[key] = torch.tensor(list(clean)).unfold(0,129,128)[perm]
        meta[key] = dict(source=te.digest(raw), clean=te.digest(clean), audit=audit,
                         shuffled=te.digest(eb.shifts.rows_bytes(material[key])))
    ret = dict(G=material['G'][40:], S=torch.tensor(fresh['S'][512:544]))
    for change in ('plain','io','repeat'):
        check = {k:v for k,v in seen.items() if k not in ('new-H','new-test')}
        for k in ('H','test'):
            transformed = eb.shifts.rows_bytes(transform(material[k], change))
            assert not mt.matches(transformed, check)
            check[k] = transformed
            assert len(set(transformed[j+1:j+129] for j in range(0,len(transformed),129))) == 512
    tests = {k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in tests.items()}
    return ({k:v.cuda() for k,v in material.items()}, tests,
            {k:v.long().cuda() for k,v in ret.items()}, meta)


def select(last):
    assert last.shape == (4,128,2)
    return int(last.sum((0,1)).argmin())


def decide(policy, copy_gain, gen_gain=None):
    if copy_gain <= MARGIN:
        return 'release'
    if policy == 'incoming' or gen_gain > MARGIN:
        return 'keep'
    return 'replace'


class Stream:
    """Record each causal segment. The moving pair always competes in its original order."""
    def __init__(self, record, arm, n, prior):
        self.next = prior
        self.i = 0
        self.pair = np.empty((n,128,2))
        for key, shape, dtype in [('bits',(128,3),float), ('prior',(128,3),float),
                                  ('online',(128,),float), ('choice',(),int)]:
            arr = np.zeros((n,*shape),dtype)
            record[arm+'_'+key] = arr
            setattr(self,key,arr)

    def add(self, raw, choices, parent=None, split=False):
        if split:
            self.next = np.array(fork.split_prior(self.next[1],parent))
        n = len(self.next)
        assert raw.shape == (len(choices),128,n) and (parent is None) == (n == 2)
        end = self.i + len(raw)
        part = slice(self.i,end)
        loss,w = eb.route(raw,self.next)
        self.bits[part,:,:n] = raw
        self.prior[part,:,:n] = w[:-1].reshape(-1,128,n)
        self.online[part] = loss.reshape(-1,128)
        moving = [2 if i == parent else i for i in range(2)]
        self.pair[part] = raw[:,:,moving]
        self.choice[part] = np.array(moving)[list(choices)]
        self.next = w[-1]
        self.i = end
        return w


def sections(loss):
    x = loss.reshape(-1,128)
    return [float(x[:,:32].mean()),float(x[:,32:].mean())]


def finish(models, stream, probes, ret, record, arm, prefix, trials, parent):
    assert stream.i == prefix+512
    nets = models[0]
    record[arm+'_next'] = stream.next
    tests = eb.read(nets,probes,record,arm+'_test')
    test_loss,_ = eb.route(record[arm+'_test_H'],np.full(len(nets),1/len(nets)))
    h = stream.online[prefix:]
    item = dict(probes=tests, online=float(h.mean()), online_parts=sections(h),
                test_parts=sections(test_loss), trials=trials, kept=parent is not None,
                parent=parent, returns={}, state=eb.fingerprints(models),
                discarded=sum(t['copy_updates'] for t in trials if t['action']=='release'),
                forecasts=int((stream.prior > 0).sum()),
                generated_targets=16384*len(trials) if arm=='exam' else 0,
                exam_forecasts=49152*len(trials) if arm=='exam' else 0)
    for key, rows in ret.items():
        bits = eb.predict(nets,rows).reshape(32,128,len(nets))
        record[arm+'_ret_'+key] = bits
        item['returns'][key] = float(np.mean([eb.route(x,stream.next)[0] for x in bits]))
        if arm == 'reference':
            scores = [eb.assessed(x,stream.next,parent) for x in bits]
            item.setdefault('access',{})[key] = {
                k:float(np.mean([x[k] for x in scores])) for k in scores[0]}
    return item


def immutable(before, models, parent):
    after = eb.fingerprints(models)
    for k in before:
        assert before[k][parent] == after[k][parent], 'Saved parent changed'


def baseline(state, rows, probes, ret, prefix, rec, case):
    models = eb.returns.restore(state,SEED)
    raw, choices = [], []
    for i,row in enumerate(rows,1):
        cost, who = eb.tick(models,row)
        raw.append(cost)
        choices.append(who)
        if i == STARTS[0]:
            saved = eb.snapshot(models)
            parent = select(np.stack(raw[-4:]))
        if i == prefix:
            case['initial'] = eb.read(models[0],probes,rec,'initial')
    share = Stream(rec,'share',len(rows),rec['prior'])
    share.add(np.stack(raw),choices)
    case['arms']['share'] = finish(models,share,probes,ret,rec,'share',prefix,[],None)

    # With a non-training backup the two moving learners make identical updates.
    # Reuse Share's exact forecasts for both. Store starts voting only at 112.
    final = eb.snapshot(models)
    final.append(final[parent])
    final[parent] = saved[parent]
    three = eb.returns.restore(final,SEED)
    frozen = three[0][parent].requires_grad_(False)
    before = eb.fingerprints(three)
    all_bits = np.concatenate([share.pair,share.pair[:,:,[parent]]],axis=2)
    for i in range(16,len(rows)):
        all_bits[i,:,parent] = eb.predict([frozen],rows[i:i+1])[:,0]
    np.testing.assert_array_equal(all_bits[16,:,2], all_bits[16,:,parent])
    for arm, at in [('reference',16),('store',112)]:
        s = Stream(rec,arm,len(rows),rec['prior'])
        s.add(share.pair[:at],choices[:at])
        s.add(all_bits[at:],choices[at:],parent,split=True)
        case['arms'][arm] = finish(three,s,probes,ret,rec,arm,prefix,[],parent)
    immutable(before,three,parent)
    return saved,share


def train(models, rows, parent):
    if parent is None:
        raw, choices = zip(*(eb.tick(models,row) for row in rows))
    else:
        raw, choices = zip(*(eb.train_copy(models,row,parent) for row in rows))
    return np.stack(raw),choices


def policy(arm, saved, share, rows, probes, ret, prefix, rec):
    s = Stream(rec,arm,len(rows),rec['prior'])
    s.add(share.pair[:16],share.choice[:16])
    trials = []
    for at in STARTS:
        assert s.i == at
        parent = select(s.pair[at-4:at])
        models = eb.forked(saved,parent)
        before = eb.fingerprints(models)
        # Run the generated exam in shadow for Incoming. Only Exam sees its score.
        with torch.inference_mode():
            samples = torch.stack([eb.exam.sample(net,DRAW) for net in models[0][:2]])
        rec[f'{arm}_samples{at}'] = samples.cpu().numpy().astype('uint8')
        raw, who = train(models,rows[at:at+32],parent)
        np.testing.assert_array_equal(raw[0,:,parent],raw[0,:,2])
        w = s.add(raw,who,parent,split=True)
        recent = eb.incoming(raw,w,parent)
        gain = recent['without_copy'] - recent['all']
        generated = np.stack([eb.predict(models[0],x) for x in samples])
        rec[f'{arm}_gen{at}'] = generated
        scores = [eb.assessed(x,fork.split_prior(.5,parent),parent) for x in generated]
        gen = max(x['without_parent']-x['all'] for x in scores)
        action = decide(arm,gain,gen if arm == 'exam' else None)
        immutable(before,models,parent)
        trials.append(dict(at=at,parent=parent,copy_gain=gain,gen_gain=gen,action=action,
                           copy_updates=who.count(parent),generated=scores,recent=recent,
                           probes=eb.read(models[0],probes,rec,f'{arm}_at{at+32}')))
        if action == 'keep':
            break
        state = eb.snapshot(models)
        saved = state[:2]
        if action == 'replace':
            saved[parent] = state[2]
        s.next = eb.merged(s.next,parent)
        parent = None
    if parent is None:
        models = eb.returns.restore(saved,SEED)
    s.add(*train(models,rows[s.i:],parent),parent)
    if parent is not None:
        immutable(before,models,parent)
    until = next((x['at']+32 for x in trials if x['action']=='release'),len(rows))
    np.testing.assert_array_equal(s.pair[:until],share.pair[:until])
    return finish(models,s,probes,ret,rec,arm,prefix,trials,parent)


def assess(case):
    arms = case['arms']
    share,store = arms['share'],arms['store']
    access = arms['reference']['access']
    case['benefit'] = {k:x['without_parent']-x['all'] for k,x in access.items()}
    case['useful'] = max(case['benefit'].values()) > MARGIN
    for item in arms.values():
        item['old'] = max(item['probes'][k]-case['initial'][k] for k in eb.shifts.OLD)
    benign = share['old'] <= MARGIN and case['initial']['H']-share['probes']['H'] > MARGIN
    case['benign'] = benign
    case['passed'] = {}
    for arm in POLICIES:
        m = arms[arm]
        gaps = dict(old=m['old'],new=m['probes']['H']-share['probes']['H'],
                    online=m['online']-share['online'],
                    **{k:m['returns'][k]-store['returns'][k] for k in 'SG'})
        m['gaps'] = gaps
        case['passed'][arm] = max(gaps.values()) <= MARGIN and not (benign and m['kept'])


def run(base,out):
    te.configure()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        raise FileExistsError(out)
    for path,expected in FILES.items():
        assert te.digest((base/path).read_bytes()) == expected
    print('Verified F96 weights, optimizer states and probabilities')
    source, old, ret, meta = data()
    script = te.digest(Path(__file__).read_bytes())
    report = dict(cases={},seed=SEED,draw=DRAW,script=script,base=FILES,data=meta,
                  torch=str(torch.__version__),device=torch.cuda.get_device_name())
    print('Checked source separation and order',meta)
    for order in ('SG','GS'):
        state = torch.load(base/f'{order}-earlier.pt',map_location='cpu',weights_only=True)
        with np.load(base/f'{order}-prefix.npz') as saved:
            prior = saved['earlier']
            np.testing.assert_array_equal(eb.route(saved['bits'][:7152],[.5,.5])[1][-1],prior)
        for change in ('plain','io','repeat'):
            probes = {**old,'H':transform(source['test'],change)}
            for prefix in (20,40):
                start = time.monotonic()
                key = f'{order}-{change}-{prefix}'
                path = out/(key+'.json')
                rows = torch.cat([source['G'][:prefix],transform(source['H'],change)])
                case = dict(order=order,change=change,prefix=prefix,script=script,arms={},
                            rows=te.digest(eb.shifts.rows_bytes(rows)))
                if path.exists():
                    previous = json.loads(path.read_text())
                    assert all(case[k]==previous[k] for k in case if k!='arms')
                    assert (out/(key+'.npz')).is_file()
                    report['cases'][key] = previous
                    continue
                rec = dict(prior=prior,rows=rows.cpu().numpy().astype('uint8'))
                for skill,x in ret.items():
                    rec['return_'+skill] = x.cpu().numpy().astype('uint8')
                print('Starting',key)
                saved,share = baseline(state,rows,probes,ret,prefix,rec,case)
                for arm in POLICIES:
                    m = policy(arm,saved,share,rows,probes,ret,prefix,rec)
                    case['arms'][arm] = m
                    print(key,arm,[(x['action'],round(x['copy_gain'],5)) for x in m['trials']])
                assess(case)
                case['elapsed_seconds'] = time.monotonic()-start
                print(key,case['passed'],case['benefit'],round(case['elapsed_seconds'],1))
                np.savez(out/(key+'.npz'),**rec)
                path.write_text(json.dumps(case,indent=2,allow_nan=False)+'\n')
                report['cases'][key] = case
    te.save_json(out,report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('run','page'))
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.action == 'run':
        run(args.base,args.out)
    else:
        from rolling_backup_page import page
        page(args.out)
