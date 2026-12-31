"""Build a portable, offline evidence reader for the December retrieval study."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np

HERE=Path(__file__).resolve().parent
TOP=HERE.parent.parent
ROOT=TOP.parent
sys.path.insert(0,str(HERE.parent/'tree_memory_browser'))
from reports import git,render
from site_core import require,encode,read,checked

GROUPS={
    'Search':[519,527,531,536,545,547,548,551,553,555,561,566,571,578,583],
    'Training':[520,522,523,524,526,528,530,534,539,542,549],
    'Timing':[521,525,535,537,541,543,554,556,558,563,564,567,574,575,579,581,582,584,586,588,589],
    'Compression':[529,533,540,544,552,559,568,577],
    'Cost':[546,550,557,562,565,573,576,580,585,587],
    'Association':[532,538,560,569,570,572]}


def directory(data,n):
    p,=(data/f'exp_{n:05d}').glob('001_*')
    return p


def digest(path):
    with path.open('rb') as f:
        return sha256(f.read()).hexdigest()


def verified(data,n):
    folder=directory(data,n)
    v=read(folder/'verified.json')
    checked(folder/'scores.json',digest(folder/'verified.json'))
    checked(folder/'setup.json',v['setup'])
    return v


def articles(data,numbers):
    doc=(ROOT/'RETRIEVAL_STUDY.md').read_text()
    findings=dict(re.findall(r'^\* \[(F\d+)\]\(llm-fundamentals/.*?/README.md\) · (.+)$',doc,re.M))
    revs={n:git('rev-parse',f'refs/tags/exp/{n:05d}^{{commit}}') for n in numbers}
    for n,rev in revs.items():
        md,=TOP.glob(f'{n:05d}-*/README.md')
        plan,=(TOP/'tasks').glob(f'{n-12:05d}-*.md')
        name=f'F{n}'
        tag=f'exp/{n:05d}'
        for path in [md,plan,plan.with_suffix('.json')]:
            require(git('show',f'{rev}:{path.relative_to(ROOT)}')==path.read_text().strip(),
                    f'{name} differs from {tag} at {path}')
        trial=directory(data,n)
        measured=verified(data,n)
        meta=read(trial/'setup.json')
        require(digest(plan)==read(plan.with_suffix('.json'))['plan_sha256'],f'{name} plan mismatch')
        if 'spec_sha256' in meta:
            require(meta['spec_sha256']==digest(plan.with_suffix('.json')),f'{name} spec mismatch')
        status=re.search(r'^  \S+ \[(success|negative|inconclusive|progress)\] (.+)$',
                         (trial.parent/'finish.log').read_text(),re.M)
        require(status and measured and name in findings,'Missing outcome for '+name)
        title=md.read_text().splitlines()[0].removeprefix('# ').split(' · ')[-1]
        group,=(k for k,v in GROUPS.items() if n in v)
        yield dict(id=name,title=title,group=group,status=status[1],finding=findings[name],
                   revision=rev,tag=tag,sha256=digest(trial/'verified.json'),
                   raw=str(trial.relative_to(data)/'verified.json'),
                   report=render(md.read_text(),md.parent,rev,revs),
                   plan=render(plan.read_text(),plan.parent,rev,revs))


def raw(data,n,name):
    f=directory(data,n)
    return dict(np.load(checked(f/(name+'.npz'),verified(data,n)['files'][name])))


def examples(data):
    """Reconstruct the exact prompts and prices of real calls, with explicit selection."""
    view='Interrupted'
    a=raw(data,564,view)
    g=raw(data,574,view)
    four=raw(data,575,view)
    src=directory(data,558)
    corpus=directory(data,257)
    info=read(checked(src/'source.json',read(directory(data,564)/'setup.json')['source']))
    f=np.load(checked(src/'panel.npz',info['panel']))
    tokens=f[view][128:]
    points=f['source'][128:]
    pieces=list(map(bytes.fromhex,read(checked(corpus/'pieces.json',
        read(corpus/'setup.json')['artifacts']['pieces.json']))))
    decode=lambda ids:b''.join(pieces[int(i)] for i in ids).decode('utf-8','replace')
    n=len(tokens)
    ci=np.arange(n)[:,None]
    end=a['end']
    start=16385-end
    back=end-a['left']
    ix=end[:,None]-128+np.arange(128)
    np.testing.assert_array_equal(a['target'][ci,ix],tokens[:,-128:])
    np.testing.assert_array_equal(four['meanFour'],four['Four'][ci,ix].mean(1))
    np.testing.assert_array_equal(four['meanNever'],g['GuardCopy'][ci,ix].mean(1))
    gain=(g['GuardCopy']-four['Four'])[ci,ix].mean(1)
    ref=verified(data,575)['cases']['Four']['ci']['gain'][0]
    require(abs(gain.mean()-ref)<1.e-12,'F575 aggregate price mismatch')
    addr=np.clip(a['address']//8*8-60,0,15616)
    hit=(addr<points[:,1,None])&(addr+128>points[:,0,None])
    time=np.arange(0,512,32)[None,:]
    window=(time>=back[:,None])&(time<end[:,None])
    baseline=a['History_calls'].reshape(n,16)
    early=np.where(window&baseline&hit,time-back[:,None],1024).min(1)
    require((early<1024).sum()==verified(data,564)['contact']['History']['stories'],
            'Mismatch in original first contacts')
    allow=four['FourCalls']
    np.testing.assert_array_equal(allow&baseline,allow)
    first=np.where(window&allow&hit,time-back[:,None],1024).min(1)
    used=(window&allow).any(1)
    evidence=(a['Local512']-a['Local']).reshape(n,16,32).sum(2)
    leads=np.c_[np.zeros(n),evidence[:,:-1]].cumsum(1)
    np.testing.assert_array_equal(baseline&(leads>=4),allow)
    count=((first<1024)&(gain>0)).sum()
    examples=[]
    for label,mask in [
        ('Early contact, gain',(first<64)&(gain>0)),
        ('Late contact, gain',(first>=96)&(first<1024)&(gain>0)),
        ('Contact, loss',(first<1024)&(gain<0)),
        ('Only the original found it',(first==1024)&(early!=1024)),
        ('Looked elsewhere',(first==1024)&(early==1024)&used),
        ('No calls after return',~used)]:
        ids=np.flatnonzero(mask)
        if not len(ids):
            continue
        order=ids[np.argsort(gain[ids],kind='stable')]
        i=int(order[len(order)//2])
        row=tokens[i]
        lo,hi=map(int,points[i])
        j0=(back[i]//32)*32
        blocks=[]
        for j in range(j0//32,(end[i]-1)//32+1):
            left=int(addr[i,j])
            k=int(start[i]+32*j)
            begin=max(32*j,int(end[i])-128)
            stop=min(32*j+32,int(end[i]))
            overlap=max(stop-begin,0)
            t=slice(begin,stop)
            saved=[float((g['GuardCopy'][i,t]-v[i,t]).sum()) if overlap else 0.
                   for v in (g['Guard'],four['Four'])]
            if left<hi and left+128>lo:
                a1=max(lo,left)
                b1=min(hi,left+128)
                text=[decode(row[left:a1]),decode(row[a1:b1]),decode(row[b1:left+128])]
            else:
                text=[decode(row[left:left+128]),'','']
            require(bool(text[1])==bool(hit[i,j]),'Wrong marked source overlap')
            blocks.append(dict(offset=int(32*j-back[i]),lead=float(leads[i,j]),
                               calls=[bool(baseline[i,j]),bool(allow[i,j])],
                               left=left,context=decode(row[k-32:k]),text=text,
                               outcome=decode(a['target'][i,32*j:32*j+32]),
                               saved=saved,scored=overlap))
        require(abs(sum(b['saved'][1] for b in blocks)-gain[i]*128)<1.e-9,'Window accounting')
        examples.append(dict(label=label,index=i,lo=lo,hi=hi,prefix=decode(row[lo:hi]),blocks=blocks,
                             length=int(a['left'][i]),gap=int(start[i]+back[i]-hi),pool=len(ids)))
    def stats(t):
        return [int((t<1024).sum()),int((t<=64).sum()),int(np.median(t[t<1024]))]
    return dict(items=examples,contacts=[stats(early),stats(first)],helpful=int(count),n=n)


def compare(data,numbers):
    times=verified(data,565)['results']
    orig=verified(data,555)['metrics']['rows']
    large=verified(data,571)['metrics']['pooled']['table']
    def row(k,v,t=None):
        return dict(name=k,shortlist=v['covered'],two=v['two'],one=v['first'],
                    present=v['present']['saved'],absent=v['missing']['saved'],mean=v['balanced'],
                    harmed=v['missing']['harmed'],ms=t)
    small=[row(k,orig[k],times[k]['stages']['total'][1]*1000)
           for k in ('Even','RareKeys','Mix','Wide')]
    late=verified(data,583)["times"] if 583 in numbers else {}
    def milliseconds(k):
        return 1000*late[k]["periods"]["total"][1] if k in late else None
    big=[row(k,large[k],milliseconds(k)) for k in ('Even','RareKeys','Mix','Sample','Half','Fill','Wide')]
    for x in small+big:
        require(x['shortlist']>=x['two']>=x['one'],'Out-of-order hits')
        require(abs((x['present']+x['absent'])/2-x['mean'])<1.e-9,'Balanced price')
    return dict(rows=[small,big],bigrecent=milliseconds("Recent"),recent=times['Recent']['stages']['total'][1]*1000)


def schedules(data,numbers):
    keys=['Original','Positive','Two','Four','Tail','Pace','Never']
    s=verified(data,575)
    out=[]
    early=verified(data,579) if 579 in numbers else None
    for k in keys:
        row=s['cases'][k]['ci']
        def counts(tag):
            return s['table'][tag][k]['calls']
        record=dict(name=k,interrupted=counts('Interrupted'),unedited=counts('Stories'),
                    plays=counts('Plays'),net=row['specific'],intact=-row['intact'][0],
                    gain=row['gain'],decision=s['cases'][k]['decision'])
        if early:
            item=early['cases'][k]
            h=early['table']['Interrupted'][k]
            record.update(immediate=item['ci']['specific'],by32=h['by32'],touch=h['contact'])
        out.append(record)
    return out


def effects(data):
    counts=verified(data,570)['scores']
    result={}
    for k,d in counts.items():
        groups=['Speaker','Whole','OtherLetters','NoLetters'] if k=='Plays' else ['Whole','OtherLetters','NoLetters']
        n=d['All']['n']
        total=d['All']['total']['Previous']
        require(sum(d[x]['n'] for x in groups)==n,'Token count')
        require(abs(sum(d[x]['total']['Previous'] for x in groups)-total)<1.e-7,'Value breakdown')
        result[k]=dict(total=total,n=n,rows=[dict(name=g,n=d[g]['n'],saved=d[g]['total']['Previous'])
                                               for g in groups])
    return result



def triggers(data,n):
    result=verified(data,n)
    rows=[]
    for k in ['Original','Four','Peak','Total','Suffix20','Detect']:
        a=result['cases'][k]
        case=a['ci']
        t=result['table']['Interrupted'][k]
        reference=case['reference'][0]
        require(abs(case['margin'][0]-(case['specific'][0]-.8*reference))<1.e-10,
                'Incorrect retention margin')
        rows.append(dict(name=k,net=case['specific'][0],margin=case['margin'],
                         first=t['by32'][0],touch=t['contact'],n=t['total']//16,
                         calls=result['table']['Intact'][k]['calls'],
                         interrupted=t['calls'],harm=-case['intact'][0],
                         decision=a.get('deployment',a['decision'])))
    return dict(id='F'+str(n),rows=rows)


def paired_example(data):
    """Row 4 has a complete, short story introduction before the missing segment."""
    a=directory(data,588)
    b=directory(data,589)
    stream=checked(b/'stream.bin',read(b/'setup.json')['stream'])
    checked(a/'stream.bin',digest(stream))
    text=np.fromfile(stream,dtype='<u2')
    corpus=directory(data,257)
    pieces=list(map(bytes.fromhex,read(checked(corpus/'pieces.json',
        read(corpus/'setup.json')['artifacts']['pieces.json']))))
    def decode(x):
        return b''.join(pieces[int(i)] for i in x).decode().strip()
    with np.load(b/'Interrupted.npz') as r:
        c,j,w,d=(int(r[k][3]) for k in ['center','phase','width','distance'])
        q=c+j
        cut=q-w
        require(int(text[cut-d])==2311 and d==14,'Wrong example boundary')
        np.testing.assert_array_equal(text[q:q+128],r['target'][3,j:j+128])
        return dict(same=decode(text[cut-d:cut]),other=decode(text[cut-d-18:cut-d]),
                    source=decode(text[cut:q]),actual=decode(text[q:q+12]),width=w)


def contexts(data):
    """Hold source addresses, words and clock fixed for the first 768 paired jobs."""
    items=[]
    ref=None
    for n in (588,589):
        f=directory(data,n)
        v=verified(data,n)
        p=checked(f/'Interrupted.npz',v['files']['Interrupted'])
        with np.load(p) as r:
            ix=np.arange(768)[:,None],r['phase'][:768,None]+np.arange(128)
            matched=[r[k][:768] for k in ('center','phase','width')]+[r['target'][ix]]
            if ref is None:
                ref=matched
            for a,b in zip(ref,matched,strict=True):
                np.testing.assert_array_equal(a,b)
            log={k:r[k][ix].mean(1) for k in ('Original','Never','Detect')}
            calls=int(r['DetectCalls'][:768].sum())
        with np.load(checked(f/'Removed.npz',v['files']['Removed'])) as r:
            np.testing.assert_array_equal(ref[-1],r['target'][ix])
            diff=(log['Never']-log['Detect'])-(r['Never'][ix]-r['Detect'][ix]).mean(1)
            if n==589:
                require(abs(diff.mean()-v['cases']['Detect']['ci']['specific'][0])<1.e-10,
                        'Mismatched source difference')
        items.append(dict(calls=calls,never=float(log['Never'].mean()),
                          cost=float(log['Detect'].mean()),gain=float(diff.mean())))
    return items


def build(data,output,numbers):
    output.mkdir(parents=True,exist_ok=True)
    articles_list=list(articles(data,numbers))
    doc=dict(reports=articles_list,examples=examples(data),banks=compare(data,numbers),
             immediate=579 in numbers,rules=schedules(data,numbers),effects=effects(data))
    doc['triggers']=[triggers(data,n) for n in (582,584,586,588,589) if n in numbers]
    if 589 in numbers:
        doc['paired']=contexts(data)
        doc["sample"]=paired_example(data)
    if 585 in numbers:
        v=verified(data,585)
        trace=read(checked(directory(data,585)/'timings.json',v['timing']))
        doc['latency']={}
        for tag,t in v['table'].items():
            doc['latency'][tag]=dict(
                build=sum(trace['timing'][tag]['build']),
                common=t['common_total'],
                rows=[dict(name=k,calls=t[k]['capacity'][0],time=t[k]['total'][1],
                           ratio=t[k]['ratio'][1]) for k in ['Original','Peak','Detect','Never']])
    if 587 in numbers:
        trials=verified(data,587)['cases']
        doc['bucket']=[]
        for period in ['16','2','1']:
            trial=trials[period]
            rows=[]
            for k in ['Detect','Blind','Single','Bucket']:
                r=trial[k]
                x=r['ci']
                require(r['prefix'] or k=='Detect','Budget failure')
                rows.append(dict(name=k,calls=r['calls'],possible=r['available'],
                                 onreturn=r['returns'],valid=r['prefix'],
                                 fraction=x['specific'][0]/x['reference'][0],margin=x['margin']))
            doc['bucket'].append(rows)
    if 581 in numbers:
        r=verified(data,581)
        doc['exceptions']=[dict(name=k,calls=r['table']['Intact'][k]['calls'],
                                  net=r['cases'][k]['ci']['specific'][0])
                           for k in ['Original','Four','Match','Suffix','Either','Lower','HalfBit']]
    html=(HERE/'template.html').read_text()
    for key,value in [('STYLE',(HERE/'style.css').read_text()),('SCRIPT',(HERE/'app.js').read_text()),
                      ('DATA',encode(doc))]:
        require(html.count('@'+key+'@')==1,'Missing template field')
        html=html.replace('@'+key+'@',value)
    (output/'index.html').write_text(html,encoding='utf8')
    with (output/'experiments.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=['id','title','group','status','finding','tag','revision','raw','sha256'],
                              extrasaction='ignore')
        writer.writeheader()
        writer.writerows(articles_list)
    names=['index.html','experiments.csv']
    (output/'SHA256SUMS').write_text(''.join(digest(output/x)+'  '+x+'\n' for x in names))
    with ZipFile(output/'retrieval.zip','w',compression=ZIP_DEFLATED) as z:
        for name in names+['SHA256SUMS']:
            z.write(output/name,name)
    print('Checked and built',len(articles_list),'reports and',len(doc['examples']['items']),
          'illustrative windows under',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    base=Path.home()/'data/research'
    p.add_argument('--data',type=Path,default=base/'llm-fundamentals')
    p.add_argument('--output',type=Path,default=base/'2026-12-31-retrieval')
    p.add_argument('--ids',type=int,nargs='+',help='Subset of published reports to embed')
    a=p.parse_args()
    numbers=a.ids or sorted(map(int,re.findall(r'^\* \[F(\d+)\]',
                                                 (ROOT/'RETRIEVAL_STUDY.md').read_text(),re.M)))
    build(a.data,a.output,numbers)
