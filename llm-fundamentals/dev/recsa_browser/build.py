"""Build an offline guide from tagged plans, reports and verified measurements."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

HERE = Path(__file__).resolve().parent
DEV = HERE.parent
TOP = DEV.parent
ROOT = TOP.parent
sys.path[:0] = [str(DEV),str(DEV/'tree_memory_browser')]
from reports import render,git
from site_core import checked,require,encode,read
from subword_pairs import prepare


def exp(data,n):
    return data/f'exp_{n:05d}'


def folder(data,n):
    p, = exp(data,n).glob('001_*')
    return p


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def index(data,numbers):
    recap = (ROOT/'RECSA_STUDY.md').read_text()
    lines = re.compile(r'^\* \[F(\d+)\]\(llm-fundamentals/.*?/README.md\) · (.+)$',re.M)
    findings = {int(n):v for n,v in lines.findall(recap)}
    published = {n:git('rev-parse',f'refs/tags/exp/{n:05d}^{{commit}}') for n in numbers}
    for n in numbers:
        tag = f'exp/{n:05d}'
        root = exp(data,n)
        trial = folder(data,n)
        scores = trial/'verified.json'
        digest = checksum(scores)
        checked(trial/'scores.json',digest)
        result = read(scores)
        checked(trial/'setup.json',result['setup'])
        md, = TOP.glob(f'{n:05d}-*/README.md')
        plan, = (TOP/'tasks').glob(f'{n-12:05d}-*.md')
        rev = published[n]
        for path in [md,plan,plan.with_suffix('.json')]:
            at = git('show',f'{rev}:{path.relative_to(ROOT)}')
            require(at==path.read_text().strip(),f'F{n} report or plan differs from tag')
        match = re.search(r'^  \S+ \[(success|negative|inconclusive|blocked|progress)\] (.+)$',
                          (root/'finish.log').read_text(),re.M)
        require(match is not None,f'No decision for F{n}')
        name = md.parent.name[6:]
        theme = ('Reader' if name.startswith('recsa-') or n in (496,498,502) else
                 'Communication' if n in (418,424,428,434,440,449,453,463,466,469,477,484,487,491,497,501,507) else
                 'Changing writers' if n in (417,419,422,425,430,436,437,442,457,471,474,476,479,481,482,483,486,488,490,493) else 'Passage search')
        yield dict(id=f'F{n}',theme=theme,title=md.read_text().splitlines()[0].lstrip('# ').split(' · ')[-1],
                   tag=tag,revision=rev,sha256=digest,status=match[1],finding=match[2],summary=findings[n],
                   report=render(md.read_text(),md.parent,rev,published),
                   plan=render(plan.read_text(),plan.parent,rev,published),
                   url='https://github.com/KintaroAI/research/tree/'+rev+'/'+str(md.parent.relative_to(ROOT)))


def rates(data):
    pairs = []
    for n in (423,429):
        result = read(folder(data,n)/'verified.json')
        for length in sorted(result['timing'][0],key=int):
            if n==423 and int(length)>=32768:
                continue
            passes = [r[length] for r in result['timing']]
            def get(k):
                if n==423:
                    return [v['Dense' if 'Dense' in k else 'Fused']['peak' if 'peak' in k else 'ms']
                            for v in passes]
                return [v[k] for v in passes]
            dense,fused = [float(np.mean(get(k))) for k in ['Dense','Fused']]
            pairs.append(dict(n=int(length),study=n,dense=dense,tree=fused,ratio=dense/fused,
                              memory=[max(get(k))/2**20 for k in ['Densepeak','Fusedpeak']],
                              work=result['counts'][length]))
    return pairs


def steps(data,numbers):
    if 458 not in numbers:
        return {}
    study = folder(data,458)
    score = read(study/'verified.json')
    raw = read(checked(study/'measurements.json',score['raw']))
    result = {}
    for mode in ('Graph','Eager'):
        curve = []
        for name in sorted(raw['hashes'],key=int):
            def median_cost(arm,sweep):
                costs = [x['pairs'][arm]['wall'] for x in raw['timings'][sweep][name][mode]]
                require(len(costs)==8 and np.median(costs)==score[mode]['times'][sweep][name][arm]['wall'],
                        'Bad timing block')
                return np.median(costs)/1000.
            values = [[median_cost(arm,i) for i in range(2)] for arm in ('Dense','Learned')]
            dense,tree = np.mean(values,1)
            size = [raw['hashes'][name][arm]['end']['bytes']/2**20 for arm in ('Dense','Learned')]
            curve.append(dict(n=int(name),study=458,dense=dense,tree=tree,ratio=dense/tree,
                              memory=size,ratios=[a/b for a,b in zip(*values)]))
        result[mode] = curve
    if 473 in numbers:
        study = folder(data,473)
        score = read(study/'verified.json')
        raw = read(checked(study/'measurements.json',score['raw']))
        curve = []
        for name in sorted((k for k in raw['records'] if k!='long'),key=int):
            d = raw['records'][name]
            arms = ['Dense','Learned']
            size = [d[arm]['kv']/2**20 for arm in arms]
            ratios,measured,totals = [],[],[]
            for i,series in enumerate(raw['series']):
                log = series[name]
                rec = score['times'][i][name]
                median = [np.median([v['results'][a]['wall'] for v in log['series']]) for a in arms]
                require(len(log['series'])==8 and all(t==rec[k]['wall'] for k,t in zip(arms,median)),
                        'Sampled latency mismatch')
                gross = [log['draw']+sum(log[k][v] for v in ['allocation','prefill','prepare','initial'])
                         for k in arms]
                require(all(abs(t-rec[k]['gross'])<1.e-6 for k,t in zip(arms,gross)),'Preparation mismatch')
                totals.append((np.array(gross)/1000).tolist())
                measured.append(median)
                ratios.append(median[0]/median[1])
            dense,tree = np.mean(measured,0)/1000
            curve.append(dict(n=int(name),study=473,dense=dense,tree=tree,ratio=dense/tree,
                              memory=size,ratios=ratios,gross=totals))
        result['Sample'] = curve
    return result


def archive(data,n,name='outputs',arm=None):
    f = folder(data,n)
    report = read(f/'verified.json')
    item = report[arm] if arm else report
    return dict(np.load(checked(f/(name+'.npz'),item['raw']),allow_pickle=False)),report


def stories(data,cache,done):
    ref,r = archive(data,431,'predictions')
    rows,ids = prepare(folder(data,257),cache,folder(data,228),folder(data,242))
    pieces = [bytes.fromhex(x) for x in read(folder(data,257)/'pieces.json')]
    def text(ids):
        return b''.join(pieces[i] for i in ids).decode(errors='replace')
    prompts = []
    for i,j in enumerate(ref['chosen']):
        a,m,b = [int(ref[k][i]) for k in ('cue','insert','q')]
        require(0<a<m<=b<1023,'Invalid cue placement')
        x = ids[j,0,0]
        np.testing.assert_array_equal(ref['tgt'][i],ids[j,0,:,b+1])
        names = rows[j]['pair']
        require([text([ids[j,k,0,a]]).strip() for k in range(2)]==names,'Mismatched name')
        prompts.append(dict(first=text(x[max(0,a-64):a]),names=names,mid=text(x[a+1:m]),
                            end=text(x[m:b+1]),position=[a,m,b],id=int(j)+1))
    results = {}
    def save(n,key,case,scores,total,hits=None,expected=None,address=None):
        require(scores.shape==(128,2,2),'Unexpected score shape')
        margins = scores[:,[0,1],[0,1]]-scores[:,[0,1],[1,0]]
        wins = (margins>0).all(1)
        require(int(wins.sum())==total,f'Wrong count {n} {key} {case}')
        item = dict(n=n,wins=total,bit=margins.tolist())
        if hits is not None:
            item['opened'] = hits.sum((2,3)).tolist()
            if expected is not None:
                require(int(hits.any((2,3)).sum())==expected,'Wrong exposure')
        if address is not None:
            item['offset'] = address.tolist()
        results.setdefault(case,{})[key] = item
    labels = ['Base','Lead4096','Gap4096','Lead16384','Gap16384','Lead65536','Gap65536']
    for case in labels:
        for key,arm in [('Dense','Dense'),('Tree','Learned')]:
            p = case+'_'+arm+'_'
            v = r[case][arm]
            save(431,key,case,ref[p+'scores'],v['wins'],ref.get(p+'hit'),v.get('opened'))
    forced,report = archive(data,438)
    for case in labels[:5]:
        for key,arm in [('Right address','Exact'),('Nearby address','Sham')]:
            p = case+'_'+arm+'_'
            hit = (forced[p+'parents']==forced[p+'cue'][:,None,None,None,None]//8).any(-1)
            v = report[case][arm]
            save(438,key,case,forced[p+'scores'],v['wins'],hit,v['exposed'])
    lookup,r = archive(data,441)
    idx,ri = archive(data,444)
    reread,rc = archive(data,445)
    for case in labels[1:5]:
        p = case+'_'
        addr,cue = lookup[p+'positions'],lookup[p+'cue']
        for n,d,info,key,arm in [(441,lookup,r,'Locator','Learned'),(441,lookup,r,'Word counts','Bag'),
                                (444,idx,ri,'Content index','Group'),(444,idx,ri,'Time index','Time')]:
            pre = p+arm+'_'
            hit = (d[pre+'parents']==cue[:,None,None,None,None]//8).any(-1)
            target = addr[d[pre+'index'][:,0]]
            v = info[case][arm]
            save(n,key,case,d[pre+'scores'],v['wins'],hit,v.get('exposed'),target-cue)
        for key,arm in [('Recent','Recent'),('Word only','Single'),('Passage','Copy'),('Right passage','Supplied')]:
            if arm in rc[case]:
                pos = (addr[lookup[p+'Learned_index'][:,0]]-cue if arm in ('Single','Copy') else None)
                save(445,key,case,reread[p+arm+'_scores'],rc[case][arm]['wins'],address=pos)
    for n,specs in [(435,[('Dense · 4K practice','DenseLong'),('Tree · 4K practice','LearnedLong')]),
                    (446,[('Dense · interruptions','DenseResume'),('Tree · interruptions','LearnedResume'),
                          ('Dense · intact','DenseIntact'),('Tree · intact','LearnedIntact')]),
                    (454,[('Dense · mixed 1','DenseFirst'),('Tree · mixed 1','LearnedFirst'),
                          ('Dense · mixed 2','DenseFlip'),('Tree · mixed 2','LearnedFlip')]),
                    (461,[('Tree · address practice','LearnedAddress'),('Tree · shifted practice','LearnedOffset')])]:
        if n in done:
            for key,arm in specs:
                record,info = archive(data,n,arm,arm)
                for case in labels[:5]:
                    save(n,key,case,record[case+'_scores'],info[arm][case],
                         record.get(case+'_hit'),info[arm]['opened'].get(case))
    if 480 in done or 485 in done:
        for n,arms in [(480,[('Local first','LocalFirstLong'),('Tree first','TreeFirstLong'),('All local','LocalLong')]),
                       (485,[('Train one head','LearnedAddress'),('Shift one head','LearnedOffset')])]:
            if n in done:
                for key,arm in arms:
                    record,info = archive(data,n,arm,arm)
                    for case in labels[:5]:
                        save(n,key,case,record[case+'_scores'],info[arm][case],
                             record.get(case+'_hit'),info[arm]['opened'].get(case))
    if 448 in done:
        record,info = archive(data,448)
        for case in labels[1:5]:
            for key,arm in [('Even blend','Equal'),('Suffix blend','Soft')]:
                save(448,key,case,record[case+'_'+arm+'_scores'],info[case]['wins'][arm])
    if 450 in done:
        record,info = archive(data,450)
        for case in labels[1:5]:
            for key,arm in [("Best match","Local"),("Relative blend","Relative")]:
                save(450,key,case,record[case+"_"+arm],info[case]["wins"][arm])
    if 489 in done:
        record,info = archive(data,489)
        for case in labels[1:5]:
            p = case+'_'
            cue = record[p+'cue'][:,None]
            for label,arm in [('Send address','Relay'),('Shifted sender','Displaced'),('Move address','Nearby')]:
                hit = (record[p+arm+'parents']==cue[:,:,None,None,None]//8).any(-1)
                offsets = record[p+arm+'where']-cue
                stats = info['actual'][case][arm]
                require(stats['exact']==(offsets==0).sum(),'Address alignment failed')
                save(489,label,case,record[p+arm+'scores'],stats['wins'],hit,address=offsets)
    if 510 in done:
        a,r = archive(data,510)
        for k in ('cue','chosen','tgt','insert'):
            np.testing.assert_array_equal(a[k],ref[k])
        for key,arm in [('Age4','Age4'),('Exact · far','TrueOld'),('Wrong · far','WrongOld'),
                        ('Exact · shifted','TrueNear'),('Wrong · shifted','WrongNear')]:
            save(510,key,'Gap16384',a[arm+'_scores'],r['results'][arm]['pairs'])
    if 511 in done:
        a,r = archive(data,511)
        for k in ('cue','chosen','tgt','insert'):
            np.testing.assert_array_equal(a['original_'+k],ref[k])
        for age in ('128','256','512','1024'):
            for src in ('True','Wrong'):
                arm = src+age
                name = ('Known' if src=='True' else 'False')+' · '+age
                save(511,name,'Gap16384',a['original_'+arm+'_scores'],r['original']['rows'][arm]['pairs'])
                results['Gap16384'][name].update(hint=True,age=age)
    for n,age in [(512,'256'),(515,'128')]:
        if n not in done:
            continue
        a,r = archive(data,n)
        np.testing.assert_array_equal(a['chosen'],ref['chosen'])
        np.testing.assert_array_equal(a['tgt'],ref['tgt'])
        for c in ('Gap','Lead'):
            case = c+'16384'
            for arm in ('Group','Time','Shuffle','Scan'):
                name = arm+' · '+age
                address = a[c+arm+'_proposal']
                np.testing.assert_array_equal(a[c+arm+'_address'][:,1],a[c+'_q']-int(age))
                offsets = address-a[c+'_cue']
                save(n,name,case,a[c+arm+'_scores'],r[c][arm]['wins'],address=offsets)
                results[case][name].update(age=age,active=(a[c+arm+'_address'][:,2]>=0).tolist())
    return prompts,results



def generation(data,done):
    if 468 not in done:
        return {}
    f = folder(data,468)
    study = read(f/'verified.json')
    parts = [bytes.fromhex(x) for x in read(folder(data,257)/'pieces.json')]
    def decode(ids):
        return b''.join(parts[v] for v in ids).decode(errors='replace')
    stream = np.memmap(folder(data,257)/'report.bin',mode='r',dtype='<u2')
    result = {}
    with np.load(checked(f/'outputs.npz',study['raw'])) as record:
        for n,row in study['table'].items():
            windows = []
            for i,item in enumerate(row['windows']):
                k = row['samples']
                start = item['start']
                history = stream[start:start+int(n)-k+1].astype('i8')
                require(sha256(history.tobytes()).hexdigest()==item['prompt'],'Prefix mismatch')
                wide,compact = [record[f'{n}_{i}_{mode}'] for mode in ('wide','compact')]
                j = int(np.cumprod(wide==compact).sum())
                require(j==item['same'] and len(wide)==len(compact)==k,'Generation mismatch')
                windows.append(dict(context=decode(history[-60:]),same=j,steps=k,
                                    common=decode(wide[:j]),wide=decode(wide[j:]),
                                    compact=decode(compact[j:]),first=[decode(ids[j:j+1]) for ids in (wide,compact)]))
            for m,correct in row['matched'].items():
                require(sum(v['same']>=int(m) for v in windows)==correct,'Wrong shared span')
            result[n] = windows
    return result

def addresses(data,numbers):
    if 481 not in numbers:
        return []
    pairs = read(folder(data,481)/'verified.json')['sizes']
    singles = read(folder(data,479)/'verified.json')['sizes']
    result = []
    for length in sorted(pairs,key=int):
        size = int(length)
        folder_result = pairs[length]
        methods = {}
        for method in ('Full','Rescore32','Rescore128','Pair','Hybrid'):
            info = folder_result['rows'][method]
            source = info['present']
            if method in singles[length]['rows']:
                old = singles[length]['rows'][method]
                require(info['hits']==old['top8'] and info['retained']==old['retained'],'Hit mismatch')
            require(info['hits']==info['retained']+info['added'],'Promotion mismatch')
            require(info['lost']+info['retained']==folder_result['rows']['Full']['hits'],'Drop mismatch')
            storage = dict(Pair='pair',Hybrid='hybrid').get(method,'singleton')
            bank = np.mean([v[storage] for v in folder_result['space']])
            methods[method] = dict(hits=info['hits'],missed=info['lost'],added=info['added'],
                                   kept=info['retained'],first=info['first'],exact=source['exact'],
                                   visits=source['visits'],tags=source['tags'],space=bank,
                                   probes=source.get('probes'))
        result.append(dict(records=size,cap=32*(size-1).bit_length(),methods=methods))
    return result


def permissions(data,numbers):
    if 483 not in numbers:
        return {}
    rows = read(folder(data,483)/'verified.json')['rows']
    result = {}
    for k in ['Soft','Silent','Recalibrated','Selective','Hard','Reversed']:
        a,m = [rows[p+k] for p in ('Present','Missing')]
        require(a['n']==m['n']==3072 and m['high']==m['wrong']['n'],'False permission counts')
        result[k] = dict(gain=a['gain'],mistakes=m['high'],harmed=m['harmed'],
                         worst=m['worst'],positions=m['positions'],missing=m['gain'])
    return result


def scorecard(data,numbers):
    sets = {}
    if 498 in numbers:
        root = folder(data,498)
        r = read(root/'verified.json')
        for key in ['complete','tail']:
            info = r['report'][key]
            rank = info['tests']['head']['comparisons']
            require(rank['kl']['pairs'][0]==10 and rank['changed']['pairs'][0]==10,
                    'Unexpected fidelity ranking')
            sets[key] = dict(table=info['table'],order=rank['kl']['order'],
                             correct=rank['loss']['pairs'][0])
    if 492 in numbers:
        root = folder(data,492)
        r = read(root/'verified.json')
        checked(root/'outputs.npz',r['raw'])
        table = {}
        with np.load(root/'outputs.npz') as a:
            for n in (4096,16384,65536,131072,262144):
                k = str(n)
                stride = max(1,n//65536)
                reset = a['DenseLong4096'][stride-1::stride]
                row = {}
                for arm in ['DenseLong','LearnedLong','LocalFirstLong','TreeFirstLong','LocalLong']:
                    ref = r['results'][arm][k]
                    bits = a[arm+k]
                    require(bits.shape==reset.shape==(ref['blocks'],512),'Unmatched histories')
                    require(bits.mean()==ref['bits'] and
                            (bits-reset).mean(1).mean()==ref['dense4k'][0],'Forecast changed')
                    row[arm] = dict(bits=ref['bits'],delta=ref['dense4k'])
                table[k] = dict(base=float(reset.mean()),count=len(reset),row=row)
        sets['history'] = table
    if 508 in numbers:
        a,r = archive(data,508)
        arms = ('Full','Search8','Search16','Recent16')
        if 513 in numbers:
            donor,info = archive(data,513)
            for k in ('chosen','cue','q','tgt','Search16_scores','Search16_work'):
                np.testing.assert_array_equal(a[k],donor[k])
            for suffix in ('scores','leaves','work'):
                a['Exchange_'+suffix] = donor['Exchange_'+suffix]
            row = info['rows']['Exchange']
            r['rows']['Exchange'] = dict(**row,extra=[row['bits']-r['rows']['Full']['bits']])
            arms += ('Exchange',)
            del donor
        wins, openings = {}, {}
        for arm in arms:
            logp = a[arm+'_scores']
            wins[arm] = (logp[:,0,0]>logp[:,0,1]) & (logp[:,1,1]>logp[:,1,0])
            require(int(wins[arm].sum())==r['rows'][arm]['pairs'],'Strict count mismatch')
            if arm!='Full':
                seen = a[arm+'_leaves']==a['cue'][:,None,None,None,None]
                openings[arm] = seen.any((2,3,4)).all(1)
                require(int(openings[arm].sum())==r['rows'][arm]['both'],'Opening mismatch')
        recent = openings['Recent16']
        distance = a['q']-a['cue']
        slices = {}
        for k,mask in [('all',np.ones_like(recent)),('short',recent),('long',~recent)]:
            rows = {}
            for arm in arms:
                held = int((wins[arm]&wins['Full']&mask).sum())
                if k=='all':
                    require(held==r['rows'][arm]['held'],'Retention mismatch')
                valid = float(a[arm+'_work'][...,0].sum(-1).mean()) if arm!='Full' else 2048.5
                rows[arm] = dict(wins=int((wins[arm]&mask).sum()),same=held,
                                 open=int((openings[arm]&mask).sum()) if arm!='Full' else int(mask.sum()),
                                 valid=valid,extra=r['rows'][arm]['extra'][0])
            slices[k] = dict(count=int(mask.sum()),lo=int(distance[mask].min()),
                             hi=int(distance[mask].max()),rows=rows)
        sets['width'] = slices
    if 509 in numbers:
        sets['donors'] = read(folder(data,509)/'verified.json')['results']
    if 510 in numbers:
        sets['position'] = read(folder(data,510)/'verified.json')['results']
    if {511,515} <= set(numbers):
        a,_ = archive(data,511)
        sets['locator'] = {}
        for n,count,prefix in [(515,128,'original_'),(516,384,'other_')]:
            if n not in numbers or (n==516 and 514 not in numbers):
                continue
            b,r = archive(data,n)
            cue = b['Gap_cue']
            np.testing.assert_array_equal(a[prefix+'chosen'],b['chosen'])
            np.testing.assert_array_equal(a[prefix+'cue'],cue)
            np.testing.assert_array_equal(a[prefix+'tgt'],b['tgt'])
            def pair(z):
                return (z[:,0,0]>z[:,0,1]) & (z[:,1,1]>z[:,1,0])
            if n==515:
                known = pair(a['original_True128_scores'])
            else:
                control,_ = archive(data,514)
                known = pair(control['True128_scores'])
            require(count==len(known),'Missing oracle answers')
            board = {}
            for method in ['Group','Scan']:
                target = b['Gap'+method+'_address']
                win = pair(b['Gap'+method+'_scores'])
                use = target[:,2]>=0
                hit = use & (target[:,0]==cue//8*8)
                np.testing.assert_array_equal(target[:,1],b['Gap_q']-128)
                np.testing.assert_array_equal(known[hit],win[hit])
                require(int(hit.sum())==r['Gap'][method]['hits'],'Address agreement')
                lead = pair(b['Lead'+method+'_scores'])
                base = pair(b['LeadAge4_scores'])
                if n==515 and method=='Group':
                    cases = {'used':hit&win,'unused':hit&~win,'miss':~hit&known&~win}
                    sets['examples'] = {k:np.flatnonzero(v).tolist() for k,v in cases.items()}
                    require(all(sets['examples'].values()),'Absent comparison')
                board[method] = dict(hits=int(hit.sum()),right=int(win[hit].sum()),wins=int(win.sum()),
                                     kept=int((lead&base).sum()),base=int(base.sum()),lead=int(lead.sum()),
                                     work=r['Gap'][method]['work'],both=r['Gap'][method]['both'])
            sets['locator'][str(count)] = dict(rows=board,known=int(known.sum()),n=n)
    return sets


def examples(data,numbers):
    if 516 not in numbers:
        return []
    a,r=archive(data,516)
    pieces=[bytes.fromhex(h) for h in read(folder(data,257)/'pieces.json')]
    def text(tokens):
        return b''.join(pieces[k] for k in tokens).decode(errors='replace').strip()
    rows=[]
    for i,j in enumerate(a['chosen']):
        q,cue=int(a['Gap_q'][i]),int(a['Gap_cue'][i])
        src,dst,slot=map(int,a['GapGroup_address'][i])
        target=a['tgt'][i]
        hit=src<=cue<src+8 and slot>=0
        ids=a['Gap_ids'][i]
        np.testing.assert_array_equal(np.flatnonzero(ids[0]!=ids[1]),[cue])
        names=[text([k]) for k in target]
        assert names==[text([k]) for k in ids[:,cue]]
        first={}
        for arm in ('Age4','GroupOld','Group'):
            first[arm]=[text([k]) or '␣' for k in a['Gap'+arm+'_first'][i]]
        z=a['GapGroup_scores'][i]
        pair=bool(z[0,0]>z[0,1] and z[1,1]>z[1,0])
        both=bool((a['GapGroup_first'][i]==target).all())
        kind='both' if both else 'pair' if pair else 'unused' if hit else 'miss'
        rows.append(dict(id=int(j)+1,first=first,names=names,kind=kind,hit=hit,cue=cue,
                         source=src,distance=q-cue,question=text(ids[0,q-18:q+1]),
                         memory=[[pieces[k].decode(errors='replace') for k in row[src:src+8]] for row in ids],
                         opened=slot>=0))
    group=r['Gap']['Group']
    require(sum(s['kind']=='both' for s in rows)==group['both'],'First choice mismatch')
    require(sum(s['kind'] in ('both','pair') for s in rows)==group['pairs'],'Pair mismatch')
    require(sum(s['hit'] for s in rows)==group['hits'],'Hit mismatch')
    return rows


def build(data,cache,destination,numbers):
    require({423,429,431,435,438,441,444,445}<=set(numbers),'Missing core studies')
    reports = list(index(data,numbers))
    timing = rates(data)
    prompts,results = stories(data,cache,numbers)
    payload = dict(reports=reports,examples=examples(data,numbers),scorecard=scorecard(data,numbers),indexes=addresses(data,numbers),licenses=permissions(data,numbers),
                   timing=timing,steps=steps(data,numbers),prompts=prompts,results=results,samples=generation(data,numbers))
    page = (HERE/'template.html').read_text()
    for k,part in [('CSS','style.css'),('NOTES','notes.html'),('JS','app.js')]:
        page = page.replace('__'+k+'__',(HERE/part).read_text())
    require(page.count('__DATA__')==1,'Expected one data tag')
    overview = ''
    if set(numbers)>=set(range(415,519)):
        study = (ROOT/'RECSA_STUDY.md').read_text()
        body = study[study.index('**Keep three measurements separate.**'):study.index('## Experiments')]
        body = re.sub(r'\[Inspect the first choices\]\([^)]+\)', 'Inspect the first choices below', body)
        published = {int(row['id'][1:]):row['revision'] for row in reports}
        overview = ('<details id="overview"><summary>Findings from all five questions</summary>'+
                    render(body,ROOT,git('rev-parse','HEAD'),published)+'</details>')
    page = page.replace('__OVERVIEW__',overview)
    page = page.replace('__DATA__',encode(payload))
    require(not re.search(r'<(?:img|script)[^>]+src=',page),'Unexpected external media')
    destination.mkdir(exist_ok=True,parents=True)
    def save(name,text):
        path = destination/name
        tmp = path.with_suffix(path.suffix+'.partial')
        tmp.write_text(text)
        tmp.replace(path)
    save('index.html',page)
    import io
    dump = io.StringIO()
    table = csv.writer(dump)
    table.writerow(['experiment','decision','topic','title','finding','tag','commit','score_sha256'])
    for item in reports:
        table.writerow([item[k] for k in ('id','status','theme','title','summary','tag','revision','sha256')])
    save('reports.csv',dump.getvalue())
    dump = io.StringIO()
    table = csv.writer(dump)
    table.writerow(['reader','experiment','case','story','panel_row','name1','name2',
                    'correct_margin1_bits','correct_margin2_bits','both_correct'])
    for case,methods in results.items():
        for key,item in methods.items():
            for i,(p,z) in enumerate(zip(prompts,item['bit'],strict=True),1):
                table.writerow([key,'F'+str(item['n']),case,i,p['id'],*p['names'],*z,int(min(z)>0)])
    save('recall.csv',dump.getvalue())
    files = ['index.html','reports.csv','recall.csv']
    # Keep the two changing-writer exhibits usable after copying only the zip.
    for n,stem,module in [(442,'retention','lifespan_view'),(457,'access','reindex_view')]:
        if n in numbers:
            root = folder(data,n)
            view = __import__(module)
            checked(DEV/(module+'.py'),read(root/'setup.json')['code'][module])
            inner = view.render(read(root/'verified.json'))
            require(inner==(root/(stem+'.html')).read_text(),'Missing or outdated exhibit')
            save(stem+'.html',inner)
            files.append(stem+'.html')
    save('SHA256SUMS',''.join(checksum(destination/k)+'  '+k+'\n' for k in files))
    file = destination/'notebook.zip'
    with ZipFile(file.with_suffix('.partial'),'w',compression=ZIP_DEFLATED,compresslevel=9) as archive_file:
        for k in [*files,'SHA256SUMS']:
            archive_file.write(destination/k,k)
    file.with_suffix('.partial').replace(file)
    print('Checked',len(reports),'tagged reports,',len(timing),'lengths,',len(prompts),'paired edits.')
    print(destination/'index.html')


if __name__=='__main__':
    root = Path.home()/'data/research'
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=root/'llm-fundamentals')
    cli.add_argument('--cache',type=Path,default=Path('/tmp/tinystories-f146'))
    cli.add_argument('--output',type=Path,default=root/'2026-12-30-recsa')
    cli.add_argument('--ids',type=int,nargs='+',default=sorted(map(int,re.findall(r'^\* \[F(\d+)\]',(ROOT/'RECSA_STUDY.md').read_text(),re.M))))
    args = cli.parse_args()
    build(args.data,args.cache,args.output,args.ids)
