"""C110. Request examples that separate current explanations of unfamiliar tasks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

import recombine_detectors as prior

HASHES = dict(summary='e731e964f0967cf40b7875032f5a476edc7c4f3e0b006b01d84893fb8af5206d',
              evidence='ef529dea99b308d824abeda3b623bbc27da32ffba7e0b60a8e8d9df71b51f513')
GROUPS = prior.GROUPS
METHODS = ('Search','Scratch')
ARMS = ('Split','Random','Guard','ScratchSplit','ScratchRandom')
STEPS = (0,1,2,4)
FIELDS = ('chosen','reverse','loss','ties','errors','novel','whole','rev_errors','rev_whole','route',
          'active','missed','excess','outside')
ACTIONS = ('row','peak','ones','prediction','report')
BUCKETS = ('all','possible','ties','unique','impossible','conflict','silent')


def read(base):
    result = {}
    for filename,digest in HASHES.items():
        buf = (base/(filename+'.json')).read_bytes()
        assert sha256(buf).hexdigest()==digest
        result[filename] = json.loads(buf)
    return result


def practice(offers,labels):
    assert len(offers)==len(labels)==32
    for x,target in zip(offers,labels,strict=True):
        yield from prior.feedback(x,target)


def initial(feed,width):
    """A batch contains eight tasks, each with its own predictions and counters."""
    loss = np.zeros((8,width),dtype=np.uint8)
    guesses,reports = [],[]
    for votes,feedback in feed:
        guess = votes[loss.argmin(axis=1)]
        report = feedback(guess)
        guesses.append(guess)
        reports.append(report)
        loss += votes!=(guess==report)[:,None]
    assert len(reports)==32
    loss.flags.writeable = False
    return loss,dict(guesses=list(map(prior.atom,np.array(guesses).T)),
                     reports=list(map(prior.atom,np.array(reports).T)),loss=sha256(loss.tobytes()).hexdigest())


def oracle(answers):
    """Expose only one correctness bit for each of up to four committed predictions."""
    assert answers.shape==(32,)
    seen = set()
    def reply(row,guess):
        assert guess in (0,1) and 0<=row<32 and row not in seen and len(seen)<4
        seen.add(row)
        return int(answers[row]==guess)
    return reply


def snapshot(loss,order):
    j = loss.argmin()
    return [int(order[j]),int(order[-1-loss[::-1].argmin()]),int(loss[j]),int((loss==loss[j]).sum())]


def screen(offers,loss,available,order):
    """Both policies tally all 32 rows at full width, including masked rows."""
    best = loss==loss.min()
    ones = (offers*best).sum(axis=1,dtype=np.int32)
    smaller = np.minimum(ones,int(best.sum())-ones)
    merit = np.where(available,smaller,-1)
    first = int(order[np.argmax(available[order])])
    split = int(order[np.argmax(merit[order])])
    return first,split,int(merit[split]),ones


def ask(mode,start,offers,reply,order,rounds):
    """Closed learner. Has no access to identifiers, answers, held scenes or evaluation."""
    assert mode in ('Split','Random') and offers.shape==(32,len(start))
    loss = start.copy()
    available = np.ones(32,dtype=bool)
    actions,states,scores = [],[],[]
    for ranking in rounds:
        first,split,peak,ones = screen(offers,loss,available,ranking)
        row = split if mode=='Split' else first
        assert available[row]
        before = int(loss.min())
        prediction = int(offers[row,loss.argmin()])
        report = reply(row,prediction)
        available[row] = False
        loss += offers[row]!=(prediction==report)
        actions.append([row,peak,int(ones[row]),prediction,report])
        scores.append(ones.tolist())
        states.append(snapshot(loss,order))
        if states[-1][2]>before:
            assert ones[row] in (0,int(states[-2][3]) if len(states)>1 else int((start==before).sum()))
    assert len(actions)==4
    return dict(actions=actions,states=states,scores=scores)


def guard(base,actions,states):
    """Earliest stop along the same Split path. Only prefix decisions are needed."""
    for k,(state,action) in enumerate(zip([base]+states[:-1],actions,strict=True)):
        if state[2]:
            return [k,k,'conflict']
        if state[3]==1:
            return [k,k,'unique']
        if action[1]==0:
            return [k,k+1,'agreement']
    return [4,4,'budget']


def evaluate(snapshot,name,case,columns,truth,strict,values,hidden,g):
    chosen,reverse,loss,ties = snapshot
    wrong = columns[:,chosen]!=truth
    backwards = columns[:,reverse]!=truth
    route = chosen//(8 if name=='Search' else 128)
    intended = int(list(prior.PAIRS[route])==case['target'])
    probes = prior.interventions(name,chosen,case,values,hidden,g) if name=='Search' else [0]*4
    return snapshot+[int(wrong[64:].sum()),int(wrong[strict].sum()),int(wrong.sum()),
                     int(backwards[64:].sum()),int(backwards.sum()),intended,*probes]


def replay_check(q,name,g,base,ready,novel,log):
    original = dict(zip(prior.FIELDS,q['results'][name][2][g],strict=True))
    for k,v in zip(FIELDS,base,strict=True):
        if k not in ('errors','novel','rev_errors'):
            assert original[k]==v
    assert original['possible']==ready and original['live']==log['reports'][g].count('0')
    assert original['errors']==base[6]-base[2] and original['rev_errors']==base[8]-base[2]
    assert original['novel_errors']==novel


def run_model(name,values,hidden,case,record,labels,strict,novel,stamp,rankings):
    t0 = process_time()
    priority = Random(name+'-'+stamp).sample(range(prior.SIZES[name]),prior.SIZES[name])
    expected = record['logs'][name]
    assert prior.digest(priority)==expected['priority']
    order = np.array(priority)
    offered = np.stack([prior.predictions(name,x)[order] for x in values[32:64]])
    first = np.stack([prior.predictions(name,x)[order] for x in values[:32]])
    t1 = process_time()
    shared,log = initial(practice(first,labels[:32]),len(order))
    for key in ('guesses','reports'):
        assert log[key]==[x[:32] for x in expected[key]]
    cpu = dict(prepare=t1-t0,prefix=process_time()-t1)
    branches = {}
    for mode in ('Split','Random'):
        t = process_time()
        branches[mode] = [ask(mode,shared[g],offered,oracle(labels[32:64,g]),order,rankings) for g in range(8)]
        cpu[mode] = process_time()-t
    assert sha256(shared.tobytes()).hexdigest()==log['loss']
    t = process_time()
    columns = np.stack([prior.predictions(name,x) for x in values])
    trials = []
    for g,truth in enumerate(labels.T):
        def score(state):
            return evaluate(state,name,case,columns,truth,strict,values,hidden,g)
        base = score(snapshot(shared[g],order))
        possible = int(np.any(np.all(columns==truth[:,None],axis=0)))
        replay_check(case,name,g,base,possible,int((columns[novel,base[0]]!=truth[novel]).sum()),log)
        live = log['reports'][g].count('0')
        passive = dict(zip(prior.FIELDS,case['results'][name][3][g],strict=True))
        row = dict(base=base,live=live,possible=possible,
                   passive=[passive[k] for k in ('whole','errors','novel_errors','live')])
        for mode in branches:
            item = branches[mode][g]
            item['states'] = [score(state) for state in item['states']]
            row[mode] = item
        if name=='Search':
            row['guard'] = guard(base,row['Split']['actions'],row['Split']['states'])
        trials.append(row)
    cpu['evaluate'] = process_time()-t
    return trials,log,cpu


def run_pair(seed,layout,case,record):
    stamp = '-'.join([seed,*map(str,case['pair'])])
    rankings = [np.array(Random(f'offer-{stamp}-{step}').sample(range(32),32)) for step in range(4)]
    x = np.array([list(map(int,v)) for v in record['raw']],dtype=np.uint8)
    keys = prior.input_keys(x,layout['pairs'])
    hidden = prior.apply(keys,layout['hidden'])
    a,b = case['pair']
    labels = prior.GATES[2*hidden[:,a]+hidden[:,b]]
    q = prior.raw_code(x,case['quartet'])
    strict = ~np.isin(q,q[:64])
    novel = ~np.isin(q,q[:32])
    assert strict.sum()==case['results']['Search'][3][0][prior.FIELDS.index('unseen')]
    models = dict(Search=prior.apply(keys,layout['frozen'])[:,case['wires']],Scratch=keys[:,case['wires']])
    trial = dict(pair=case['pair'],wires=case['wires'],target=case['target'],novel=int(strict.sum()),
                 inputs={m:list(map(prior.atom,v[32:64])) for m,v in models.items()})
    history,cpu = dict(rankings=[q.tolist() for q in rankings]),{}
    for name,values in models.items():
        trial[name],history[name],cpu[name] = run_model(name,values,hidden,case,record,labels,strict,novel,stamp,rankings)
    return trial,history,cpu


def run_layout(job):
    seed,layout,log,original,old = job
    def evaluate():
        return prior.retention(original,layout['frozen'],layout['upper'],old)
    before = evaluate()
    assert before==layout['before']==layout['after']
    cases,logs,times = [],[],[]
    for case,record in zip(layout['cases'],log,strict=True):
        entry,history,cpu = run_pair(seed,layout,case,record)
        cases.append(entry)
        logs.append(history)
        times.append(cpu)
    after = evaluate()
    assert before==after
    return seed,dict(cases=cases,before=before,after=after),logs,times


def buckets(search):
    if search['possible']:
        assert search['base'][2]==0
        return ['all','possible','unique' if search['base'][3]==1 else 'ties']
    return ['all','impossible','conflict' if search['base'][2] else 'silent']


def metrics(case,g,arm,t):
    scratch = arm.startswith('Scratch')
    row = case['Scratch' if scratch else 'Search'][g]
    path = row['Random' if arm.endswith('Random') else 'Split']
    n = screens = t
    if arm=='Guard':
        count,scans,_ = row['guard']
        n,screens = min(t,count),min(t,scans)
    state = ([row['base']]+path['states'])[n]
    h,reverse,loss,ties,errors,novel,whole,rev_errors,rev_whole,route,active,miss,extra,out = state
    question_errors = sum(1-x[4] for x in path['actions'][:n])
    previous = row['base']
    return dict(tasks=1,tests=192,unseen=case['novel'],errors=errors,novel=novel,exact=int(whole==0),
                gains=int(whole==0 and previous[6]>0),losses=int(whole>0 and previous[6]==0),
                ties=int(ties>1),intended=route,conflicts=int(loss>0),minimum=loss,possible=row['possible'],
                reverse=rev_errors,reverse_exact=int(rev_whole==0),prefix=row['live'],bought=n,screens=screens,
                opened=int(screens>0),wrong=question_errors,live=row['live']+question_errors,
                active=active,missed=miss,excess=extra,outside=out,passive=int(row['passive'][0]==0),
                passive_errors=row['passive'][1],passive_novel=row['passive'][2],passive_live=row['passive'][3])


def empty():
    return {bucket:{arm:{str(k):Counter() for k in STEPS} for arm in ARMS} for bucket in BUCKETS}


def totals(layouts):
    scores,paired,stops = {},{},{}
    for group,keys in GROUPS.items():
        counts = empty()
        reasons = {k:Counter() for k in BUCKETS}
        sources = {k:[] for k in BUCKETS}
        for seed in map(str,keys):
            batch = {k:{a:Counter({'exact':0,'errors':0}) for a in ARMS} for k in BUCKETS}
            for case in layouts[seed]['cases']:
                for g,search in enumerate(case['Search']):
                    parts = buckets(search)
                    for b in parts:
                        reasons[b][search['guard'][2]] += 1
                    for a in ARMS:
                        for t in STEPS:
                            row = metrics(case,g,a,t)
                            for b in parts:
                                counts[b][a][str(t)].update(row)
                                if t==4:
                                    batch[b][a].update(row)
            for b in BUCKETS:
                sources[b].append(batch[b])
        scores[group] = counts
        stops[group] = reasons
        paired[group] = {b:{a:prior.compare([{name:{'4':r} for name,r in
                                            [('Search',batch['Split']),(a,batch[a])]}
                                            for batch in sources[b]],a,'4') for a in ARMS[1:]} for b in BUCKETS}
    def won(b,a):
        return all(paired[g][b][a]['win'] for g in GROUPS)
    decision = dict(ties=won('all','Random') and won('ties','Random'),scratch=won('all','ScratchSplit'))
    return dict(scores=scores,stops=stops,paired=paired,decision=decision)


def main():
    if not __debug__:
        raise RuntimeError('Use assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','old','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    assert 1<=args.jobs<=4
    if args.out.exists():
        raise FileExistsError(args.out)
    raw = read(args.base)
    history = prior.pinned(args.old)
    jobs = [(k,l,raw['evidence'][k],history['summary']['layouts'][k],history['evidence'][k]['stream'])
            for k,l in raw['summary']['layouts'].items()]
    layouts,logs,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,(seed,row,log,cpu) in enumerate(pool.map(run_layout,jobs),1):
            layouts[seed],logs[seed],times[seed] = row,log,cpu
            if i%8==0:
                print(i,'of',len(jobs),'layouts complete')
    summary = dict(groups=GROUPS,layouts=layouts,fields=FIELDS,actions=ACTIONS,steps=STEPS,arms=ARMS,buckets=BUCKETS,
                   **totals(layouts))
    page = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@',prior.encode(summary))
    args.out.mkdir(parents=True)
    hashes = []
    for name,data in [('summary.json',prior.encode(summary)),('evidence.json',prior.encode(logs)),
                      ('resources.json',prior.encode(times)),('comparison.html',page)]:
        buf = (data+'\n').encode()
        (args.out/name).write_bytes(buf)
        hashes.append(f'{sha256(buf).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('Decisions',summary['decision'])


if __name__=='__main__':
    main()
