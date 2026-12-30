"""Build an offline guide to the frozen Fold128 and immutable-tree experiments.

Standard library only (Python 3.10+). This reads verified JSON and the pinned
stopped setups F235 and F252. It never loads a model or checkpoint. Serve the result from disk or under the data root.
Relative evidence links work on both. Missing experiments remain visibly pending.

    python3 -B fold_guide.py --data ~/data/research -o ~/data/research/2026-12-29-fold/index.html
    python3 -B fold_guide.py --batch /tmp/ftree-1229 -o /tmp/ftree-1229/guide/index.html
    python3 -B fold_guide.py --run 233=rerun/001_depth --pin 233=SHA256 --require 233 -o view.html

An explicit --run overrides the input path. Additional experiments may specify
--run N=path --title N="New test" to appear in the evidence list. Their verified
files must use this campaign's setup and score digest conventions.
"""
from argparse import ArgumentParser
from hashlib import sha256
from html import escape
import json
import math
import os
from pathlib import Path
from statistics import median
from urllib.parse import quote

DATA = Path.home()/'data/research'
STARTS = ('1461','1462')
RUNS = {
    227: ('place','Move both mentions later'),
    228: ('scatter','Scatter fresh stories across 32 pages'),
    229: ('forest','Replay branch choices on saved attention'),
    230: ('canopy','Replace age bands with a fixed tree'),
    231: ('tune','Continue Dense and Fold128 training'),
    232: ('stream','Measure single-byte streaming'),
    233: ('depth','Restore exact layers one at a time'),
    234: ('window','Spend the same budget on a wider window'),
    235: ('deep','Hide the full name from every direct read'),
    236: ('paths','Search the last layer’s archived keys'),
    237: ('archive','Retain merged children on the host'),
    238: ('tune','Train the Recent reader on the same bytes'),
    239: ('fidelity','Compare distributions with a full last-layer read'),
    240: ('prefill','Search at every position in FP32'),
    241: ('adapt','Open paths after training Recent'),
    242: ('transfer','Hide every earlier name byte in a mean'),
    243: ('gate','Let each head decide when to search'),
    244: ('precision','Time 2K–32K prompts against BF16 FlashAttention'),
    245: ('combined','Search every position after continued training'),
    246: ('coarse','Average wider groups before searching'),
    247: ('online','Open paths one byte at a time with matched kernels'),
    248: ('deploy','Run the trained 8K reader against BF16 FlashAttention'),
    249: ('length','Check Dense before extending prompts to 16K and 32K'),
    250: ('order','Spend the same split budget earlier or later'),
    251: ('hit','Check which selected paths recover the earlier spelling'),
    252: ('position','Change position codes on Dense pilot prompts'),
    253: ('descend','Rank only descendants of the first 32 groups'),
    254: ('learn','Continue training on native 16K prompts'),
    255: ('values','Separate archived keys from archived values'),
    256: ('detail','Reconstruct sibling values from a compact difference'),
}
PINS = {
    227:'dfea49d5816aefb3aac95004a2c3e4d4c922db07995649704af10bef760d211b',
    228:'fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489',
    229:'9211bb61db7ba598011cc9374abd53db830351ec724d3006b5ccddc1cb139e67',
    230:'b39ab33e11def190b178b7fd32e654ec1157f955126cb549259f7fa403a45573',
    231:'4a622785b78c3162c655d9dce97f1f72e27efd1a5aa1217bdedfe8dc8d0d5bbc',
    232:'113c1f5172b192a3e3bcbcba37fbd7db5efe8c8fb70415f52c7890e01dc4ff15',
    233:'489e48bf41e74891550ec300cd16c8a79bb5b082501a53b72bd97592a28b88d1',
    234:'1868e6708816231a718e78af333bcfc5e0d2b9c8fa410f754a87a91e2f03c81f',
    236:'8f26450e88df712f67b6f2a47709a2ec0362b8aaa3cc1cfb025cfa1dc26bd4ae',
    237:'a789245d08f5ddc5b51a607ebfbc803166e933e46054d9d2c642982899f24cdc',
    238:'06eddb176d193882261271a7b7cc5735bea9a743089ad2e57f468d42e4bf60f7',
    239:'b715c59bec8628a13e099ccc13c111268a4c9a7607311f38e05d4f1739ae1efc',
    240:'028560ac657645c87aff3fb4cdc17ff45de203e7ec7f3c451bcccb76c4238bcc',
    241:'7b04959282054987a834d24286cd4e11cb730c6545716ef5e207d7059eca15a4',
    242:'65ec3558b893e54ac8cb988458c8493b9434fce3c6a8a36059e89833db4de132',
    243:'cf6830c22bcf86930e2f65e5c227e861941a38acfd626c748fb024109cd5f815',
    244:'0c5197171c4d0b84218be027a1c8afc4e33e4d5153f90ec3bdfbc04e7a336957',
    245:'675bf4843f0f22b8586191feacb276273740faaf4cf04ad85dcf27f6bb846e70',
    246:'4a1323e1a53098612ca768cc354c81fd5ee65d071ca35a295022dfddaed5d3d1',
    247:'086e8d435b0e841e5c026116c401b35541da739063b0066f7bca66ad0ba66865',
    248:'88900172f64fb6482fd3cdf55c2835a0d012d994c2c4e048059211f161e433f5',
    249:'f7d978d5bb8087597440f416a630b934b6887aba282df73f7e44c94f3c337acd',
    250:'6f75b11a38cd8ae35dc22aa737a83d7531067894e3fc1abec5e0325c64407368',
    251:'1b5ebc41ad4ba7fa307baf2f8ad5bc43ab5226864b010b079de784f11ebdfdef',
    253:'d3a9135cf636912549287e87313f670da9ec7d0dbfc50fc745e62130b55e55f6',
    254:'1c74fb55d8c45595a79a88b41a23cace6e2b7a672a6639a80fd4092838fe9509',
    255:'3a881187d7bf381b0708d3e0ef2539f5f0b4d41032275f8513933d4ec06a4d51',
    256:'cd274597a5d969db17e41be7f916bdd40240ef151a7edb378d2608f0b03d0ee3',
}
STOPPED = '3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
POSITION_STOP = 'cbac29f8bf3ed82b5205e2a468213470553b5a1dd53ffe447c852c8901d34475'
POSITION_PILOTS = 'd298a0fce3c117d3ca86a31b2950e90702f1c66ee98031402feebe7e488de17e'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def verified(folder,pin=None):
    """Read one complete result. Never promote an unverified scores file."""
    file = folder/'verified.json'
    if not file.is_file():
        return None
    raw = file.read_bytes()
    sha = sha256(raw).hexdigest()
    data = json.loads(raw)
    require(pin is None or sha==pin,f'{file} differs from its pinned digest')
    require(data['setup']==digest(folder/'setup.json'),f'{file} setup hash mismatch')
    require(digest(folder/'scores.json')==data.get('saved',sha),f'{file} scores hash mismatch')
    return data,sha


def ranges(count):
    """Active Recent groups after count retirements. Older children are archived separately."""
    if not isinstance(count,int) or count<0:
        raise ValueError(count)
    live = []
    archive = []
    for i in range(count):
        live.append((i,1))
        if (i+1).bit_count()==1:
            continue
        for k,((a,w),(b,v)) in enumerate(zip(live,live[1:])):
            if w==v and a%(w*2)==0:
                archive.extend([(a,w),(b,v)])
                live[k:k+2] = [(a,w*2)]
                break
        require(len(live)==(i+1).bit_length(),'incorrect active count')
    return dict(live=live,archive=archive)


def score(row,gap=None):
    """Recount strict paired preferences before displaying any ratio."""
    cell = row[gap] if gap else row
    items = row['scores']
    if gap:
        require(len(items)==256,'expected two sets of 128 pairs')
        items = items[:128] if gap=='medium' else items[128:]
    n = len(items)
    require(n and cell['n']==n,'candidate denominator mismatch')
    require(all(math.isfinite(x) for matrix in items for pair in matrix for x in pair),'invalid cost')
    wins = sum(a>b and d>c for ((a,b),(c,d)) in items)
    require(wins==cell['both'],'candidate decision mismatch')
    return [wins,n]


def pair_rows(data):
    return {s:{a:{g:score(item,g) for g in ('medium','far')}
               for a,item in data['results'][s].items()} for s in STARTS}


def decisions(row,n):
    """One bit per story in source order, with the same strict two-spelling rule as score."""
    wins,count=score(row)
    require(count==n,'wrong story set size')
    return dict(wins=wins,mask=''.join('1' if a>b and d>c else '0' for ((a,b),(c,d)) in row['scores']))


def pooled_cases(setup):
    """Preserve report order. Exclude the trailing pilots in the coverage audit."""
    rows,widths=setup['rows'],setup['widths']
    require(len(rows)==256 and len(widths)==len(rows)+len(setup['pilot']),'wrong pooled story set')
    result=[]
    for i,row in enumerate(rows):
        names=row['pair']
        require(len(names)==2 and all(n.isascii() and n.isalpha() for n in names),'invalid candidate')
        n=len(names[0])
        require(len(names[1])==n and row['report_row']==i and
                800<=row['gap']==row['target']-row['first']-n<=1279,'bad pooled story placement')
        require(len(widths[i])==n and all(len(v)==n and all(w in (2,4,8) for w in v) for v in widths[i]),
                'earlier name outside expected pooled widths')
        result.append(dict(names=names,gap=row['gap'],width=widths[i][0][0]))
    return result


def prefill(row,number):
    readers=('Dense','Recent','Key4')
    n=256 if number in (245,248) else 128
    records={a:dict(**decisions(row['records'][a],n),loss=row['records'][a]['text']['bpb']) for a in readers}
    result=dict(readers=records,timing={})
    if number==244:
        result['paths']=[row['paths'][key] for key in ('matched','total')]
        result['flips']=row['records']['Key4']['fp32']['preference_flips']
        clock=row['timing']
        require(set(clock)=={'2048','4096','8192','16384','32768'},'missing length in timing sweep')
    else:
        clock={'8192':row['timing']}
    for length,trial in clock.items():
        result['timing'][length]={}
        for a in readers:
            t=trial['summary'][a]
            memory=row['memory'][a]['pool'] if number==248 else t['pool' if number==244 else 'peak']
            require(t['seconds']>0 and 0<t['low']<=t['speedup']<=t['high'] and memory>0,
                    'invalid prompt measurement')
            result['timing'][length][a]=dict(speed=t['speedup'],ms=t['seconds']*1000,mib=memory/2**20)
            if number==248:
                result['timing'][length][a]['range']=[t['low'],t['high']]
        require(result['timing'][length]['Dense']['speed']==1,'bad Dense normalization')
    return result


def native_lengths(results):
    """Keep a failed Dense prerequisite distinct from a measured tree failure."""
    out={s:{} for s in STARTS}
    for k in ('8192','16384','32768'):
        row=results[k]
        eligible=all(r['Dense']['both']>=64 and r['Dense']['median']>0 for r in row['readers'].values())
        require(eligible==row['eligible'],'inconsistent native Dense decision')
        for s in STARTS:
            readers=row['readers'][s]
            require(set(readers)==({'Dense','Recent','Key4'} if eligible else {'Dense'}),'wrong length controls')
            for arm,r in readers.items():
                wins,n=score(r)
                require(n==128 and len(r['windows'])==32 and math.isclose(sum(r['windows'])/32,r['bpb']),
                        'wrong length coverage')
                out[s].setdefault(k,{})[arm]=dict(wins=wins,loss=r['bpb'])
    return out


def split_order(reads):
    work=set()
    out={}
    for arm in ('Broad','Even','Late','Reverse'):
        r=reads[arm]
        wins,n=score(r)
        c=r['cost']
        h=c['heads']
        require(n==256 and 0<h==4*c['queries'] and c['splits']==128*h,'wrong split budget')
        work.add((h,c['dots'],c['padded'],c['rank_inputs']))
        out[arm]=dict(wins=wins,initial=c['initial']/h,whole=c['complete'])
    require(len(work)==1,'unmatched split work')
    h,dots,padded,rank=work.pop()
    contrast=reads['Broad']['vs']['Late']
    require(out['Broad']['wins']-out['Late']['wins']==contrast['won']-contrast['lost'],
            'unmatched Broad versus Late outcomes')
    out.update(dots=dots/h,padded=padded/h,rank=rank/h,won=contrast['won'],lost=contrast['lost'])
    return out


def gate(row):
    """Recompute head shares from counts, including passages with unequal sample sizes."""
    out={}
    for a in ('Base','Peak5','Peak','Peak25','Rotate','Key4'):
        r=row['summary'][a]
        name=row['names'][a]
        wins,count=score(dict(r,scores=name['scores']))
        text=[p[a] for p in row['passages']]
        require(count==128 and name['queries']==1696 and sum(p['queries'] for p in text)==16382,
                'unexpected gate coverage')
        out[a]=dict(wins=wins,js=r['js'])
        for k,items in (('ordinary',text),('name',[name])):
            opened=sum(p['opens'] for p in items)
            eligible=sum(p['eligible'] for p in items)
            require(0<=opened<=eligible and eligible>0 and math.isclose(opened/eligible,r[k+'_share']),
                    'inconsistent eligible head share')
            out[a][k]=[opened,eligible]
    return out


def coarse(row):
    out={}
    for a in ('Base','Key4','Shift4','Key32','Shift32'):
        r=row[a]
        cost=r['cost']
        n=cost['heads']
        require(0<n==4*cost['queries'] and 0<cost['dots']<=cost['padded'],'invalid compression work')
        out[a]=dict(**decisions(r,256),dots=cost['dots']/n,padded=cost['padded']/n,whole=cost['ever'])
        if a!='Base':
            require(0<=cost['contact']<=cost['first_heads']==4*4*256,'invalid first-query contact count')
            out[a]['contact']=cost['contact']/cost['first_heads']
    for k in ('4','32'):
        for metric in ('dots','padded'):
            require(out['Key'+k][metric]==out['Shift'+k][metric],'unmatched shift cost')
    return out


TRACE_ARMS=('Base','Key4','Hit','Miss','Before','BeforeOnly')


def hit_results(row):
    """Recompute rescues on the same story identities under all interventions."""
    arms={a:decisions(row['records'][a],256) for a in TRACE_ARMS}
    rescued=[i for i,(old,new) in enumerate(zip(arms['Base']['mask'],arms['Key4']['mask']))
             if old=='0' and new=='1']
    m=row['mechanism']
    require(rescued==m['indices'] and len(rescued)==m['n']>0,'inconsistent rescued stories')
    kept={a:sum(r['mask'][i]=='1' for i in rescued) for a,r in arms.items()}
    joint=sum(arms['Hit']['mask'][i]=='1' and arms['Miss']['mask'][i]=='0' for i in rescued)
    require(kept['Hit']==m['sufficient']['n'] and len(rescued)-kept['Miss']==m['necessary']['n']
            and joint==m['unique'],'inconsistent intervention outcomes')
    paths={a:r['cost']['kept'] for a,r in row['records'].items()}
    require(paths['Hit']+paths['Miss']==paths['Key4']>0,'trace selections do not partition the search')
    return dict(arms=arms,kept=kept,both=joint,n=len(rescued),hitShare=paths['Hit']/paths['Key4'])


def trace_path(item,first,n,query):
    """Check the exact partition shown when a user clicks a selected parent."""
    a,b,leaf,depth=(item[k] for k in ('start','end','leaf','depth'))
    require(all(type(v)==int for v in (a,b,leaf,depth)) and 0<depth<=13 and b-a==1<<depth
            and a%(b-a)==0 and 0<=a<=leaf<b<=query+1,'invalid parent or leaf')
    hit=a<first+n and first<b
    before=a<first and first-n<b
    require(hit==item['hit'] and before==item['before'],'misclassified trace interval')
    parts=[]
    lo,hi=a,b
    while hi-lo>1:
        mid=(lo+hi)//2
        if leaf<mid:
            parts.append([mid,hi])
            hi=mid
        else:
            parts.append([lo,mid])
            lo=mid
    require(sorted(parts+[[lo,hi]])==item['parts'],'wrong sibling partition')
    return [a,b,leaf,hit,before]


def trace_example(item,records):
    i,names=item['index'],item['pair']
    require(type(i)==int and 0<=i<256 and len(names)==2 and
            all(n.isascii() and n.isalpha() for n in names),'invalid trace example')
    first,q,n=item['first'],item['query'],len(names[0])
    require(len(names[1])==n and n<=first and q+1==item['target'] and q+n<8192 and
            800<=item['gap']==q+1-first-n<=1279,'invalid trace offsets')
    choices=[]
    for name,view in zip(names,item['presentations'],strict=True):
        heads=view['heads']
        require(name==view['spelling'] and len(heads)==4 and all(len(h)==4 for h in heads),
                'wrong trace presentation')
        for head in heads:
            spans=sorted((p['start'],p['end']) for p in head)
            require(all(b<=c for (a,b),(c,d) in zip(spans,spans[1:])),'overlapping trace paths')
        choices.append([trace_path(p,first,n,q) for h in heads for p in h])
    scores={a:records[a]['scores'][i] for a in TRACE_ARMS}
    require(item['scores']==scores,'trace outcomes do not match the full study')
    return dict(index=i,names=names,first=first,query=q,choices=choices,scores=scores)


def read_traces(file,study):
    raw=file.read_bytes()
    require(sha256(raw).hexdigest()==study['traces'],'unverified path traces')
    bundle=json.loads(raw)
    require(bundle['units']=='log2 probability' and bundle['score_axes']==['first spelling','answer candidate'],
            'unexpected trace score convention')
    examples={}
    for s in STARTS:
        rows=bundle['starts'][s]
        indices=[x['index'] for x in rows]
        require(len(rows)==16 and indices==sorted(set(indices)) and sum(x['gap']<1024 for x in rows)==8,
                'wrong trace sets')
        examples[s]=[trace_example(x,study['results'][s]['records']) for x in rows]
    def prompts(s):
        return [(e['index'],e['names'],e['first'],e['query']) for e in examples[s]]
    require(prompts(STARTS[0])==prompts(STARTS[1]),'trace starts use different stories')
    return examples


def loss(row,n):
    costs=row['windows']
    require(len(costs)==n and math.isclose(sum(costs)/n,row['bpb']),'incorrect text denominator')
    return row['bpb']


def position_pilots(setup,pilots):
    """Recheck the selection gate from the raw pilot matrices. No report was admitted."""
    require(setup['decision']=='blocked' and setup['choice'] is None and pilots['choice'] is None,
            'F252 did not stop at Dense selection')
    repairs=('Uniform','Selective','Wrap')
    out={s:{} for s in STARTS}
    for s in STARTS:
        for size in ('8192','16384','32768'):
            arms=('Native',) if size=='8192' else ('Native','Offset',*repairs)
            out[s][size]={}
            for a in arms:
                r=pilots['trials'][s][size][a]
                wins,n=score(r)
                margin=median((x-y+v-u)/2 for ((x,y),(u,v)) in r['scores'])
                require(n==8 and math.isclose(margin,r['median'],abs_tol=1e-10),'invalid position pilot')
                bpb=loss(r,8)
                out[s][size][a]=dict(wins=wins,loss=bpb,qualified=wins>=2 and margin>0 and bpb<=1)
    require(all(out[s]['8192']['Native']['qualified'] for s in STARTS),'unqualified 8K pilots')
    for a in repairs:
        require(not all(out[s][k][a]['qualified'] for s in STARTS for k in ('16384','32768')),
                'F252 has a qualified position repair')
    return out


def descendant_queues(reads):
    out={}
    for a in ('Broad','Family','Wave'):
        row=reads[a]
        item=out[a]=decisions(row,256)
        cost=row['cost']
        h=cost['heads']
        require(0<h==reads['Broad']['cost']['heads'] and 0<cost['split']<=128*h and cost['rank']>0,
                'invalid descendant budget')
        item.update(rank=cost['rank']/h,splits=cost['split']/h,dots=cost['dots']/h,
                    padded=cost['padded']/h,extra=row['delta'])
        item['changed']=sum(x!=y for x,y in zip(item['mask'],out['Broad']['mask']))
        require(item['changed']==row['vs']['won']+row['vs']['lost'],'changed story count mismatch')
    require(out['Broad']['splits']==out['Family']['splits']==128 and
            all(out['Broad'][x]==out['Family'][x] for x in ('dots','padded')),'unmatched Family budget')
    return out


def continuation(d):
    require(not d['eligible'],'expected stopped 16K tree comparison')
    out={}
    for s in STARTS:
        require(set(d['readers'][s])=={'Dense'},'unexpected 16K reader')
        dense=d['readers'][s]['Dense']
        wins,n=score(dense)
        require(n==128,'wrong continuation prompt count')
        short={a:dict(loss=loss(r,32),delta=r['delta']) for a,r in d['short'][s].items()}
        out[s]=dict(wins=wins,loss=loss(dense,32),short=short,delta=d['vs_native'][s]['bpb'])
    return out


def value_arms(row,arms):
    """Distinguish retaining the same rescued stories from the net change in win count."""
    records=row['records']
    out={a:decisions(records[a],256) for a in arms}
    ids=[i for i,(b,k) in enumerate(zip(out['Base']['mask'],out['Key4']['mask'])) if b=='0' and k=='1']
    require(len(ids)==row['rescued']>0,'value probe rescue denominator mismatch')
    for a,r in out.items():
        record=records[a]
        retained=sum(r['mask'][i]=='1' for i in ids)
        bits=-sum(x+y for ((x,_),(_,y)) in record['scores'])/(2*256)
        require(retained==record['retained'] and math.isclose(bits,record['correct_bits']),
                'incorrect retained spellings or cost')
        r.update(kept=retained,bits=bits)
    return dict(arms=out,n=len(ids),passed=row['passed'])


def archived_values(row):
    result=value_arms(row,('Base','Key4','KeysOnly','ValuesOnly','Swap'))
    arms=result['arms']
    require(arms['ValuesOnly']['mask']==arms['Base']['mask'],'failed parent score identity')
    return result


def value_details(row):
    result=value_arms(row,('Base','Key4','KeysOnly','Detail32','Detail8'))
    arms=result['arms']
    reference=arms['Key4']
    require(arms['Detail32']['mask']==reference['mask'],'FP32 details changed decisions')
    sizes=row['storage']
    require(sizes['children']==2*sizes['details']==8*sizes['codes']==128*sizes['scales']
            ==2*(8192-128)*4*64*4,'inconsistent packed value archive sizes')
    sizes_by_arm=dict(KeysOnly=0,Key4=sizes['children'],Detail32=sizes['details'],
                      Detail8=sizes['codes']+sizes['scales'])
    for arm,size in sizes_by_arm.items():
        r=arms[arm]
        pairs=list(zip(r['mask'],reference['mask']))
        won=pairs.count(('1','0'))
        lost=pairs.count(('0','1'))
        delta=r['bits']-reference['bits']
        saved=row['records'][arm]['vs']['Key4']
        require((won,lost)==(saved['won'],saved['lost']) and math.isclose(delta,saved['cost'],abs_tol=1e-10),
                'incorrect archived value contrast')
        r.update(won=won,lost=lost,delta=delta,mib=size/2**20)
    q=arms['Detail8']
    check=q['won']+q['lost']<=5 and q['delta']<=.05 and 100*sizes_by_arm['Detail8']<=15*sizes['children']
    require(check==row['passed'],'detail decision does not match the three criteria')
    return result


def extract(number,d):
    """Keep only plot values and denominators. No stories or checkpoint contents in the page."""
    if number in (227,228,230,234):
        cases = pair_rows(d)
        for s,row in cases.items():
            for arm,entry in row.items():
                original = d['results'][s][arm]
                if 'text' in original:
                    entry['loss'] = original['text']['bpb']
                if number==230:
                    entry['speed'] = d['timings'][s]['summary'][arm]['speedup']
        if number==234:
            cases['covered'] = len(d['groups']['far']['single_first'])
        return cases
    if number==229:
        result = {}
        for s in STARTS:
            case = d['cases']['report-'+s]
            result[s] = {a:case['arms'][a]['errors']['late'] for a in ('Roots','Mass3','Recent3')}
            result[s]['n'] = case['counts']['late']
        return result
    if number==231:
        return {s:{step:{a:dict(loss=r['text']['bpb'],**{p:{g:score(r[p],g) for g in ('medium','far')}
                             for p in ('shift','scatter')}) for a,r in arms.items()}
                   for step,arms in d['results'][s].items()} for s in STARTS}
    if number==232:
        clock = d['clock']['summary']
        return dict(ratio=clock['gain'],**{a:dict(us=clock[a]['us'],
                         mib=d['records'][a]['counts']['kv']/2**20,
                         delta=d['records'][a]['max']) for a in ('Dense','Recent')})
    if number==233:
        parts = pair_rows(d)
        for s,arms in parts.items():
            for arm,r in arms.items():
                row = d['results'][s][arm]
                detail = d['analysis'][s]['arms'][arm]
                r.update(loss=row['text']['bpb'],slots=row['slots'],rescue=detail['net'],
                         older=detail['groups']['older'],ci=detail['far']['ci'])
        return parts
    if number in (235,236):
        result = {s:{a:dict(far=score(r),bits=r['correct_bits']) for a,r in d['results'][s].items()}
                  for s in STARTS}
        if number==236:
            for s,items in result.items():
                for arm,measurements in items.items():
                    row=d['results'][s][arm]
                    pooled=row['base_pooled']
                    measurements.update(pooled=[pooled['both'],pooled['count']],ci=row['vs']['Base']['ci'])
                    if 'cost' in row:
                        cost=row['cost']
                        measurements.update(dots=cost['dots']/cost['heads'],padded=cost['padded']/cost['heads'],
                                            heads=cost['heads'],queries=cost['queries'])
        return result
    if number==237:
        clock = d['clock']['summary']
        return dict(host=d['checks']['metrics']['host']/2**20,ratio=clock['ratio'],
                    **{k:clock[k]['median'] for k in ('leaf','path','gather','read')})
    if number==238:
        return {s:{a:score(r['scatter'],'far') for a,r in d['results'][s]['5000'].items()} for s in STARTS}
    if number==239:
        result={}
        for s in STARTS:
            row=d['results'][s]
            result[s]={}
            for a in ('Base','Key4','Shift4'):
                values=row['values'][a]['js']
                js=row['summary'][a]['js']
                require(len(values)==192 and math.isclose(sum(values)/192,js),'invalid fidelity reference')
                result[s][a]=js
        return result
    if number in (240,244,245):
        return {s:prefill(d['results'][s],number) for s in STARTS}
    if number==241:
        return {s:{a:score(r['scatter'],'far') for a,r in d['results'][s]['5000'].items()} for s in STARTS}
    if number==242:
        return {s:{a:decisions(r,256) for a,r in d['results'][s].items()} for s in STARTS}
    if number==243:
        return {s:gate(d['results'][s]) for s in STARTS}
    if number==246:
        result={s:{f:coarse(d['results'][s][f]) for f in ('1','2','4','8','16')} for s in STARTS}
        result['passed']=d['summary']['passed']
        result['rescue']=d['summary']['rescue']
        return result
    if number==247:
        result={}
        for s,row in d['results'].items():
            result[s]={}
            for a,q in row['quality'].items():
                t=row['timing'][a]
                c=q['counts']
                result[s][a]=dict(speed=t['relative']['Dense'],us=t['us'],live=c['kv']/2**20,
                                  archive=c['archive']/2**20,changed=q['changed'],exceptions=q['exceptions'])
        return result
    if number==248:
        return {s:prefill(d['results'][s],number) for s in STARTS}
    if number==249:
        return native_lengths(d['results'])
    if number==250:
        return {s:{f:split_order(d['results'][s]['reads'][f]) for f in ('4','8','16')} for s in STARTS}
    if number==251:
        return {s:hit_results(d['results'][s]) for s in STARTS}
    if number==253:
        return {s:{f:descendant_queues(d['results'][s]['reads'][f]) for f in ('8','16')} for s in STARTS}
    if number==254:
        return continuation(d)
    if number==255:
        return {s:archived_values(d['results'][s]) for s in STARTS}
    if number==256:
        return {s:value_details(d['results'][s]) for s in STARTS}
    return {}


def example(data,stories):
    """Find one illustrative jointly rescued case. Never count this selection as extra evidence."""
    for i,row in enumerate(stories[128:],128):
        sample = {}
        for s in STARTS:
            sample[s] = {a:r['scores'][i] for a,r in data['results'][s].items()}
        def win(s,a):
            ((x,y),(w,z)) = sample[s][a]
            return x>y and z>w
        if all(win(s,'DDDD') and win(s,'FFFD') and not win(s,'FFFF') for s in STARTS):
            require(all(n.isascii() and n.isalpha() for n in row['pair']),'invalid candidate')
            return dict(names=row['pair'],gap=row['gap'],story=i-127,raw=sample)
    return None


def collect(data=DATA,batch=None,runs=None,pins=None,titles=None,required=()):
    runs,titles = runs or {},titles or {}
    known = dict(PINS)
    known.update(pins or {})
    source,plots = [],{}
    docs = {}
    root = data if data.name=='llm-fundamentals' or any(data.glob('exp_00*')) else data/'llm-fundamentals'
    for n in sorted(set(RUNS)|set(runs)):
        key,title = RUNS.get(n,('',f'Study {n}'))
        path = root/f'exp_{n:05}'/('001_'+key)
        if batch:
            staged = batch/str(n)/('001_'+key)
            if (staged/'verified.json').is_file() or (n in (235,252) and (staged/'setup.json').is_file()):
                path = staged
        path = runs.get(n,path)
        record = dict(id=n,title=titles.get(n,title))
        available = verified(path,known.get(n))
        if available:
            require(n!=252,'F252 stopped before scoring the report')
            d,sha = available
            docs[n] = path
            plots[n] = extract(n,d)
            if n==251:
                record['trace']=path/'traces.json'
                plots[n]['examples']=read_traces(record['trace'],d)
            if n==255 and 251 in docs:
                for s in STARTS:
                    for k,r in d['results'][s]['records'].items():
                        plots[n][s]['arms'][k]['examples']=[r['scores'][e['index']] for e in plots[251]['examples'][s]]
            record.update(sha=sha,file=path/'verified.json',
                          verdict=d.get('decision',d.get('summary',{}).get('decision','verified')))
        elif n==235 and (path/'setup.json').is_file():
            # This is a pinned stopped setup. Do not admit arbitrary setup-only data.
            file = path/'setup.json'
            require(digest(file)==STOPPED,'F235 stopped setup differs from the pinned record')
            setup = json.loads(file.read_bytes())
            plots[n] = {s:dict(Dense=dict(far=score(setup['dense'][s]))) for s in STARTS}
            require(any(plots[n][s]['Dense']['far'][0]<48 for s in STARTS),'F235 gate was expected to fail')
            plots['stopped'] = True
            record.update(sha=STOPPED,file=file,verdict='blocked at setup')
        elif n==252 and (path/'setup.json').is_file():
            file=path/'setup.json'
            raw=file.read_bytes()
            require(sha256(raw).hexdigest()==POSITION_STOP,'unexpected F252 setup')
            setup=json.loads(raw)
            pilots=path/'pilots.json'
            raw=pilots.read_bytes()
            require(sha256(raw).hexdigest()==setup['pilots']==POSITION_PILOTS,'unexpected F252 pilots')
            if 249 in docs:
                require(setup['f249']==digest(docs[249]/'verified.json'),'different F252 position fixture')
            plots[n]=position_pilots(setup,json.loads(raw))
            record.update(sha=POSITION_STOP,file=file,pilots=pilots,verdict='blocked at selection')
        source.append(record)
    missing = set(required)-set(docs)
    require(not missing,f'Unverified experiments {sorted(missing)}')
    for left,right in ((227,230),(228,234)):
        if left in docs and right in docs:
            for seed in STARTS:
                for a in ('Dense','Fold128'):
                    for gap in ('medium','far'):
                        require(plots[left][seed][a][gap]==plots[right][seed][a][gap],
                                f'F{left} and F{right} disagree on {a} control counts')
    if 233 in docs and 228 in docs:
        setup = json.loads((docs[233]/'setup.json').read_bytes())
        require(setup['f228']==digest(docs[228]/'verified.json'),'F233 uses a different F228 fixture')
        stories = json.loads((docs[228]/'setup.json').read_bytes())['rows']
        plots['example'] = example(json.loads((docs[233]/'verified.json').read_bytes()),stories)
    if 238 in docs and 241 in docs:
        for s in STARTS:
            require(plots[238][s]['Recent']==plots[241][s]['Base'],'F241 Recent mismatch')
    if 240 in docs and 244 in docs:
        setup=json.loads((docs[244]/'setup.json').read_bytes())
        require(setup['f240']==digest(docs[240]/'verified.json'),'F244 references a different FP32 reader')
    for child,refs in ((248,{'f245':245,'f244':244}),(249,{'f245':245}),
                       (250,{'cases':242,'source':246}),(251,{'f242':242}),
                       (253,{'f250':250,'cases':242}),(254,{'f249':249}),
                       (255,{'f251':251,'f242':242}),(256,{'f255':255})):
        if child in docs:
            setup=json.loads((docs[child]/'setup.json').read_bytes())
            for field,n in refs.items():
                if n in docs:
                    require(setup[field]==digest(docs[n]/'verified.json'),f'F{child} references a different F{n}')
    for s in STARTS:
        if 253 in docs and 250 in docs:
            for f in ('8','16'):
                baseline=plots[250][s][f]
                broad=plots[253][s][f]['Broad']
                require(broad['wins']==baseline['Broad']['wins'] and broad['rank']==baseline['rank'],
                        'different Broad reference in F253')
        if 254 in docs and 249 in docs:
            post=plots[254][s]
            require(math.isclose(post['loss']-post['delta'],plots[249][s]['16384']['Dense']['loss']),
                    'wrong 16K baseline')
            for a,r in post['short'].items():
                require(math.isclose(r['loss']-r['delta'],plots[249][s]['8192'][a]['loss']),'wrong 8K baseline')
        if 255 in docs and 251 in docs:
            for arm in ('Base','Key4'):
                require(plots[255][s]['arms'][arm]['mask']==plots[251][s]['arms'][arm]['mask'],
                        'different F255 rescue endpoints')
        if 256 in docs and 255 in docs:
            for arm in ('Base','Key4','KeysOnly'):
                require(plots[256][s]['arms'][arm]['mask']==plots[255][s]['arms'][arm]['mask'],
                        'different F256 control decisions')
    if 242 in docs:
        ref=digest(docs[242]/'verified.json')
        setup=json.loads((docs[242]/'setup.json').read_bytes())
        plots['pooled']=pooled_cases(setup)
        if 251 in docs:
            expected=sorted(i for band in (True,False)
                            for i in [j for j,x in enumerate(setup['rows']) if (x['gap']<1024)==band][:8])
            for s in STARTS:
                for a in ('Base','Key4'):
                    require(plots[251][s]['arms'][a]==plots[242][s][a],'trace endpoints differ from F242')
                for i,example_row in zip(expected,plots[251]['examples'][s],strict=True):
                    row=setup['rows'][i]
                    require((i,row['first'],row['target']-1,row['pair'])==
                            tuple(example_row[k] for k in ('index','first','query','names')),
                            'trace examples differ from F242 prompts')
        if 245 in docs:
            require(ref in json.loads((docs[245]/'setup.json').read_bytes())['references'],
                    'F245 uses a different set of stories')
        if 246 in docs:
            require(ref==json.loads((docs[246]/'setup.json').read_bytes())['source'],
                    'F246 uses a different set of stories')
            for s in STARTS:
                for a in ('Base','Key4','Shift4','Key32'):
                    require(plots[242][s][a]['mask']==plots[246][s]['1'][a]['mask'],
                            'F246 original-resolution choices differ from F242')
    plots['cover'] = [ranges(i) for i in range(17)]
    return plots,source


def index(source,base):
    out = []
    for record in source:
        title = escape(record['title'])
        if 'trace' in record:
            trace=quote(os.path.relpath(record['trace'].absolute(),start=base.absolute()))
            title+=f' · <a href="{trace}">Path traces ↗</a>'
        if 'pilots' in record:
            pilots=quote(os.path.relpath(record['pilots'].absolute(),start=base.absolute()))
            title+=f' · <a href="{pilots}">Raw pilots ↗</a>'
        status = '<span class="pending">Awaiting verification</span>'
        if 'sha' in record:
            url = quote(os.path.relpath(record['file'].absolute(),start=base.absolute()))
            sha = record['sha']
            verdict = escape(str(record['verdict']))
            status = (f'<a href="{url}" title="SHA-256 {sha}">{verdict} ↗</a>'
                      f'<code title="{sha}">{sha[:12]}</code>')
        out.append(f'<li id="f{record["id"]}"><b>F{record["id"]}</b><span>{title}</span><div>{status}</div></li>')
    return ''.join(out)


STYLE = r"""
:root{
 --paper:#f7f6ef;--surface:#fffefa;--line:#d5ddd5;--ink:#122f35;--aux:#516864;
 --sea:#067060;--mist:#c8eddd;--pale:#e3f3eb;--tangerine:#a84825;--sand:#f7deca;
 --slab:#102f35;--moon:#bfdfd8;--accent:#cdf49b;--gold:#ffd49c;
 --sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
 --mono:ui-monospace,"SFMono-Regular",Consolas,"Liberation Mono",monospace;
 --serif:Georgia,"Times New Roman",serif;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:88px}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans);font-variant-numeric:tabular-nums}
a{color:var(--sea);text-underline-offset:4px}
a:hover{text-decoration-thickness:2px}
a:focus-visible,button:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #ab6117;outline-offset:3px}
button,input{font:inherit;color:inherit;cursor:pointer}
button{background:transparent;border:1px solid var(--line);padding:9px 14px;border-radius:8px;
 font-size:.86rem;line-height:1.25;font-weight:650;min-height:40px}
button:not(:disabled):hover{border-color:var(--sea)}
button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
button:disabled{opacity:.5;cursor:default}
input[type=range]{accent-color:var(--sea);width:100%;min-height:34px;margin:0}
p,h1,h2,h3,h4,ul,figure{margin:0}
p+p{margin-top:.7em}
p{max-width:72ch}
small,.small{font-size:.84rem;line-height:1.5;color:var(--aux)}
strong{font-weight:700}
em{font-family:var(--serif);font-weight:400}
h1,h2{font-family:var(--serif);font-weight:400;line-height:1.04;letter-spacing:-.042em;text-wrap:balance}
h1{font-size:clamp(3rem,5.7vw,5.1rem)}
h2{font-size:clamp(2rem,3.95vw,3.3rem)}
h3{font-size:1.16rem;line-height:1.32;letter-spacing:-.025em}
code,.code,.eyebrow,.index b{font-family:var(--mono);font-size:.8rem}
.eyebrow{text-transform:uppercase;font-size:.74rem;letter-spacing:.085em;font-weight:650;color:var(--sea)}
.wrap{width:min(1130px,92vw);margin:auto}
.top{position:sticky;top:0;z-index:8;background:var(--paper);border-bottom:1px solid var(--line)}
.top .wrap,.actions,.between,.brand,nav,.legend,.line,.choice{display:flex;align-items:center;gap:10px}
.top .wrap,.between{justify-content:space-between}
.top .wrap{min-height:68px}
.brand{font-size:1rem;font-weight:720;color:var(--ink);letter-spacing:-.04em;text-decoration:none}
.brand svg{width:29px;height:31px}
nav{gap:19px}
nav a{font-size:.84rem;color:var(--ink);text-decoration:none}
nav a:hover{text-decoration:underline}
.choice,.actions,.between{flex-wrap:wrap}
.choice{gap:5px}
.smallchoice{padding:3px;border:1px solid var(--line);border-radius:10px;gap:2px}
.smallchoice button{min-height:32px;border-color:transparent;padding:5px 10px;border-radius:6px}
.smallchoice button:not([aria-pressed=true]):hover{background:var(--pale)}
.hero{display:grid;grid-template-columns:1.05fr 1fr;align-items:center;gap:6%;padding:58px 0 54px}
.hero h1{margin:15px 0 20px}
.hero .intro{font-size:1.1rem;line-height:1.55;max-width:42ch;color:var(--aux)}
.hero .intro b{color:var(--ink)}
.hero .jump{margin-top:22px;font-size:.91rem;font-weight:bold}
.takeaway{margin-bottom:32px;padding:20px 24px;background:var(--pale);border:1px solid #c7d9d1;
 border-radius:15px;display:grid;grid-template-columns:1fr auto;align-items:center;gap:12px 22px}
.takeaway p{max-width:84ch;font-size:.93rem}
.takeaway .eyebrow{margin-bottom:7px}
.takeaway .links{display:grid;gap:8px;font-size:.9rem;font-weight:bold}
.sample{background:var(--slab);color:var(--surface);padding:28px 30px;border-radius:20px;
 box-shadow:0 8px 0 #c9dece;position:relative;overflow:hidden}
.sample .eyebrow{color:var(--accent)}
.sample .small{color:var(--moon);font-size:.81rem}
.sample button{border:1px solid #6e9796;font-size:1rem;min-width:73px}
.sample button[aria-pressed=true]{color:var(--ink);background:var(--accent);border-color:var(--accent)}
.sample button:focus-visible{outline-color:var(--gold)}
.gap{display:flex;align-items:center;text-align:center;color:var(--moon);font:12px var(--mono);gap:10px;margin:20px 0}
.gap:before,.gap:after{content:"";flex:1;height:16px;background:repeating-linear-gradient(90deg,#507877 0 2px,transparent 2px 6px)}
.response{display:grid;grid-template-columns:1.08fr 1fr;gap:12px;align-items:center;padding:15px 0;border-top:1px solid #375c60}
.response>div+div{text-align:right}
.response strong{display:block;font:1.98rem/1.05 var(--serif)}
.good{color:var(--accent)}
.bad{color:var(--gold)}
.examplefoot{border-top:1px solid #375c60;padding-top:12px}
section,.chapter{padding:58px 0;border-top:1px solid var(--line)}
.section-head{display:grid;grid-template-columns:1fr .8fr;gap:6%;align-items:end;margin-bottom:26px}
.section-head p{color:var(--aux);font-size:1rem}
.section-head .eyebrow{margin-bottom:11px;display:block}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:17px;padding:26px}
.panel+.panel,.space{margin-top:18px}.cols .panel+.panel{margin-top:0}
.split,.cols{display:grid;gap:18px;grid-template-columns:repeat(2,minmax(0,1fr))}
.split{grid-template-columns:1.45fr 1fr}
.line{flex-wrap:wrap}
.stack{display:grid;gap:16px;align-content:start;min-width:0}
.hint,.tip{background:var(--pale);color:var(--ink);font-size:.92rem;border-radius:11px;padding:15px 18px}
.tip{background:var(--sand)}
.hint strong,.tip strong{display:block;margin-bottom:3px}
.empty{border:1px dashed var(--line);padding:24px;color:var(--aux);border-radius:13px}
[hidden]{display:none!important}
.layers{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:14px 0}
.layer{background:var(--pale);padding:14px 6px;text-align:center;border-radius:10px;color:var(--sea)}
.layer.full{background:var(--slab);color:var(--surface)}
.layer small{color:inherit;display:block;font:11px var(--mono);letter-spacing:.04em;margin-bottom:6px}
.layer b{font-size:.94rem}
.layers svg{width:90%;max-width:75px;display:block;margin:2px auto 7px}
.big{font:2.85rem/1 var(--serif);letter-spacing:-.04em}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px;margin:18px 0;padding:17px 0;
 border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.stat strong{display:block;font:1.92rem/1.2 var(--serif);letter-spacing:-.04em}
.stat small{display:block;font-size:.78rem}
.bar{display:grid;grid-template-columns:105px 1fr 62px;align-items:center;font-size:.86rem;gap:10px;min-height:33px}
.bar>b{text-align:right}
.rail{background:#e7ece6;border-radius:4px;height:13px;position:relative}
.rail>i{height:100%;display:block;background:var(--sea);border-radius:4px}
.rail.reference>i{background:#668686}
.rail.highlight>i{background:var(--tangerine)}
.rail.focus>i{background:var(--ink)}
.limit{position:absolute;top:-4px;height:21px;width:0;border-left:2px solid #1d3435}
.bar .sel{color:var(--sea);font-weight:700}
.note{margin-top:16px;font-size:.87rem;color:var(--aux)}
"""
STYLE += r"""
.legend{gap:10px 18px;flex-wrap:wrap;color:var(--aux);font-size:.8rem}
.legend i{display:inline-block;width:12px;height:12px;background:var(--sea);border-radius:3px;margin-right:6px;vertical-align:-1px}
.legend i.archive{background:var(--sand);border:1px solid #bf774c}
.legend i.exact{background:#9bcbc1}
.legend i.faded{background:white;border:1px dashed #758580}
.legend i.orange{background:var(--tangerine)}
.strip{display:flex;gap:3px;align-items:stretch;height:33px;margin-top:4px}
.strip>span{min-width:0;background:#e8eee8;color:#4b635d;border-radius:5px;
 font:12px var(--mono);display:flex;align-items:center;justify-content:center}
.strip .live{background:var(--sea);color:white}
.strip .arch{background:var(--sand);color:#7b3213;border:1px solid #d69060}
.strip .gone{background:transparent;border:1px dashed #889a98;color:#687c78}
.strip .exact{background:#b9e4db;color:var(--ink)}
.strip .blank{background:transparent}
.strip .curr{background:linear-gradient(90deg,var(--ink) var(--filled),#ecf0ea var(--filled));border:1px solid var(--ink)}
.strip .latest{box-shadow:inset 0 0 0 2px var(--slab),inset 0 0 0 4px #cdefa4}
.path-strip .strip{margin-top:5px;height:29px}
.path-strip .strip>span{flex:1;border:1px solid #d4dfd5;font:13px var(--mono);letter-spacing:.12em}
.path-strip .strip>.chose{background:var(--ink);color:white}
.path-strip .strip>.read{background:var(--sand);color:var(--tangerine)}
.path-strip>span{display:block;margin-top:12px}
.forest{display:grid;grid-template-columns:64px 1fr;align-items:center;margin:12px 0}
.forest>b{font:12px var(--mono);color:var(--aux);padding-top:4px}
.forest .strip{height:35px}
.forest .strip:last-child{height:20px}
.strip.numbers span{background:none;color:var(--aux);font-size:11px}
.archive-info{background:#ecefe5;border-radius:13px;padding:20px}
.archive-info .stats{margin:12px 0}
.chart{margin-top:10px;width:100%;display:block}
.chart text{font:12px var(--mono);fill:var(--aux)}
.chart text.dark{fill:var(--ink);font-weight:700}
.chart .grid{stroke:var(--line)}
.chart .value{font:600 12px var(--sans)}
.facts{border-collapse:collapse;width:100%;font-size:.88rem;text-align:right}
.facts th,.facts td{padding:9px 4px;border-bottom:1px solid var(--line)}
.facts th{font-size:.81rem;color:var(--aux)}
.facts tr>:first-child{text-align:left}
.facts tr.active{background:var(--pale)}
.matrix{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;width:min(100%,312px);margin:17px auto}
.matrix i{aspect-ratio:1;display:block;border-radius:3px;cursor:pointer}
.matrix i.selected,.matrix i:hover{outline:2px solid var(--ink);outline-offset:1px}
.matrix .gain,.legend i.gain{background:var(--sea)}
.matrix .kept,.legend i.kept{background:#99c8be}
.matrix .lost,.legend i.lost{background:var(--tangerine)}
.matrix .miss,.legend i.miss{background:var(--surface);border:1px solid #c2cdc6}
.matrix-labels{justify-content:center}
.chapter .panel p{max-width:76ch}
.chapter .choice{margin-block:13px}
.chapter .facts{margin-top:8px}
.chapter .smallchoice{width:fit-content}
.chapter .hint{margin-top:14px}
.chapter .section-head a{font-weight:600}
.chapter .legend a{font-weight:600}
.chapter .bar{grid-template-columns:85px 1fr 62px}
.chapter .chart{max-height:254px}
.bytes{display:flex;overflow:hidden;margin:6px 0 10px;background:#e6ece7;border-radius:5px;height:22px}
.bytes i{display:block;height:100%;background:var(--sea)}
.bytes i.keys,.legend i.keys{background:#668686}
.bytes i.live,.legend i.live{background:var(--ink)}
.rounds{display:flex;align-items:end;gap:3px;height:35px}
.rounds span{background:var(--pale);width:22px;color:var(--sea);font:600 11px/18px var(--mono);
 text-align:center;border-radius:4px 4px 0 0}
.active .rounds span{background:var(--sea);color:white}
#tracepick{font:inherit;font-size:.92rem;background:var(--surface);color:var(--ink);cursor:pointer;
 border:1px solid var(--aux);border-radius:7px;padding:9px;width:100%;margin:4px 0 6px}
#tracepick:focus-visible{outline:3px solid #ab6117;outline-offset:3px}
.picks{display:grid;grid-template-columns:42px repeat(4,minmax(0,1fr));gap:6px;margin-block:12px}
.picks>small{align-self:center;text-align:center;font-size:.75rem}
.picks button{font:600 .9rem var(--mono);padding:6px 1px;border-radius:6px;position:relative}
.picks button.onname{background:var(--mist);color:#08473d}
.picks button.before{background:var(--sand);color:#802b0e}
.picks button[aria-pressed=true]{box-shadow:inset 0 0 0 2px var(--ink);outline-offset:2px}
.picks button:not(.onname):not(.before)[aria-pressed=true]{color:white;background:var(--ink)}
.picks button span{display:block;font:11px var(--sans);margin-top:2px}
.traceRow{width:100%;display:flex;gap:0;align-items:center;margin:6px 0}
.traceRow span{height:28px;text-align:center;border-radius:6px;background:#bbd0cc;box-shadow:inset 0 0 0 1px #ecefe5;
 color:var(--slab);overflow:hidden;font:12px/28px var(--mono);white-space:nowrap;min-width:0}
.traceRow .down,.legend i.down{background:var(--slab);color:white}
.traceRow .leaf,.legend i.leaf{background:var(--tangerine);color:white}
.legend i.keeps{background:#bbd0cc}
.legend i.onname{background:var(--mist);border:1px solid var(--sea)}
.legend i.excluded{background:var(--surface);border:1px solid var(--line)}
#inspect .facts tr:nth-child(3){background:var(--pale)}
#inspect .facts th{overflow-wrap:anywhere}
#pathdisplay{padding:5px 0}
.chapter .stat strong{font-size:clamp(1.18rem,3vw,1.8rem)}
.index li:target{background:var(--pale)}
.index{padding:0;list-style:none}
.index li{padding:14px 0;border-bottom:1px solid var(--line);display:grid;
 grid-template-columns:61px 1fr auto;gap:10px;align-items:center}
.index b{color:var(--aux)}
.index a,.pending{font-size:.86rem}
.index li div{display:flex;gap:16px;align-items:center}
.index code{color:var(--aux);font-size:.72rem}
.pending{color:var(--aux)}
details{margin-top:15px}
summary{cursor:pointer;color:var(--sea);font-weight:670;font-size:.9rem}
details p{color:var(--aux);font-size:.91rem;margin:9px 0}
footer{padding:22px 0 40px;border-top:1px solid var(--line);font-size:.82rem;color:var(--aux)}
@media(max-width:930px){nav{gap:10px}nav a{font-size:.78rem}.hero{gap:4%}.sample{padding:23px}
 .split{grid-template-columns:1.2fr 1fr}.panel{padding:19px}.stat strong{font-size:1.7rem}}
@media(max-width:820px){
 nav{display:none}.hero,.section-head,.split,.cols,.takeaway{grid-template-columns:1fr;gap:20px}
 .takeaway{padding:16px;gap:12px}.takeaway .links{display:flex;flex-wrap:wrap;gap:6px 16px}
 .hero{padding:38px 0 42px}.hero h1{max-width:16ch;font-size:clamp(2.9rem,9vw,4.3rem)}
 .hero .intro{max-width:62ch;font-size:1rem}.hero .jump{display:none}
 .section-head{gap:14px;margin-bottom:20px}section,.chapter{padding:39px 0}
 .panel{padding:22px}.top .wrap{min-height:58px}.index code{display:none}}
@media(max-width:520px){
 .wrap{width:92vw}.top .smallchoice button{min-height:34px}
 .brand{font-size:.92rem;gap:6px}.brand svg{width:23px}.intro{font-size:.97rem}
 .top .actions{gap:4px}.top .small{font-size:.78rem}
 .hero{padding:28px 0 37px}.hero h1{margin:9px 0 15px}
 .panel,.sample{padding:16px}.sample{border-radius:16px}.response{padding:12px 0}
 .sample .small{font-size:.76rem}.eyebrow{font-size:.69rem}.gap{margin:15px 0}
 button{padding:9px 10px;font-size:.81rem}.bar{grid-template-columns:78px 1fr 56px;gap:7px;font-size:.8rem}
 .stat strong{font-size:1.48rem}.stat small{font-size:.73rem}.stats{gap:9px}
 .forest{grid-template-columns:42px 1fr}.forest>b{font-size:10px}
 .strip{gap:2px}.strip span,.strip.numbers span{font-size:10px}
 .archive-info{padding:14px}.legend{font-size:.76rem;gap:8px}.hint,.tip{padding:13px;font-size:.87rem}
 .index li{grid-template-columns:40px 1fr;gap:3px 8px;font-size:.92rem}
 .index div{grid-column:2}.index code{display:inline;font-size:.68rem}.layer b{font-size:.77rem}
 .layer small{font-size:.63rem}.layer{padding:10px 1px}.layers{gap:4px}
 .facts{font-size:.79rem}.facts th{font-size:.73rem}.facts th,.facts td{padding:8px 2px}
 .chart text{font-size:14px}.chart .value{font-size:13px}
 .rounds{gap:2px}.rounds span{width:15px;font-size:10px}
 .picks{grid-template-columns:30px repeat(4,minmax(0,1fr));gap:3px}
 .picks button{font-size:.78rem}.picks button span,.picks>small{font-size:.65rem}
 #tracepick{font-size:.82rem}
}
@media(max-width:370px){.top .small{display:none}.hero h1{font-size:2.46rem}
 .stats{gap:6px}.stat strong{font-size:1.22rem}.stat small{font-size:.69rem}
 .forest{grid-template-columns:32px 1fr}.forest>b{font-size:9px}
 .sample button{min-width:55px}.panel{padding:12px}.headercode{display:none}
 .legend{font-size:.69rem}.bar{grid-template-columns:70px 1fr 52px;font-size:.76rem}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{.top{position:static}.hero,.panel,figure{break-inside:avoid}
 .strip, .sample,.layer,.rail{print-color-adjust:exact}nav{display:none}}
"""

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Where did the name go? · Long memory</title>
<style>__STYLE__</style></head>
<body id="top">
<header class="top"><div class="wrap">
<a class="brand" href="#top">
<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M3 25H29M3 21V16H10V21M16 21V16H29V21M6.5 14V8H22.5V14M14.5 8V3"
 stroke="#067060" stroke-width="2.5" fill="none"/><circle fill="#aa4425" cx="14.5" cy="3" r="3"/></svg>
Long memory</a>
<nav aria-label="Sections"><a href="#layers">Layers</a><a href="#pages">Pages</a>
<a href="#tests">Recall</a><a href="#training">Training</a><a href="#search">Search</a><a href="#evidence">Evidence</a></nav>
<div class="actions"><span class="small">Seed</span><div class="choice smallchoice" role="group" aria-label="Model seed">
<button data-set="seed" data-v="1461">1461</button><button data-set="seed" data-v="1462">1462</button></div></div>
</div></header>
<main class="wrap">
<div class="hero">
<div>
<div class="eyebrow">TinyStories · 8,192-byte training context</div>
<h1>Where did the name go?</h1>
<p class="intro" id="lede">We asked a four-layer Transformer to carry one name across a long story while compressing its past.</p>
<p class="jump"><a href="#layers">Change the last layer ↓</a></p>
</div>
<div class="sample" id="sample">
<div class="between"><span class="eyebrow">Change the first name</span>
<div class="choice" id="spellings" role="group" aria-label="First spelling"></div></div>
<div class="gap" id="gap"></div>
<div id="responses" aria-live="polite"></div>
<p class="small examplefoot" id="examplefoot"></p></div>
</div>
<aside class="takeaway" id="practical" hidden>
<div><div class="eyebrow"><a href="#f248">F248</a> · 8K prompts · trained BF16 reader</div>
<p id="practicalnote" aria-live="polite"></p></div>
<div class="links"><a href="#pooled">Compare 256 stories ↓</a><a href="#inspect">Inspect a real path ↓</a><a href="#online">One byte at a time ↓</a></div>
</aside>

<section id="layers">
<div class="section-head"><div><span class="eyebrow">01 / Intervention · F233</span>
<h2>Give one layer the full story.</h2></div>
<p>Choose where to restore full attention. Every setting starts with the same weights for the selected seed.
A story earns one point only if the reader prefers the matching name for <b>both</b> earlier spellings.</p></div>
<div id="layerlab">
<div class="panel">
<div class="between"><h3>Full attention in</h3>
<div class="choice" role="group" aria-label="Which layers use full attention?">
<button data-set="arm" data-v="FFFF">None</button><button data-set="arm" data-v="DFFF">1</button>
<button data-set="arm" data-v="FDFF">2</button><button data-set="arm" data-v="FFDF">3</button>
<button data-set="arm" data-v="FFFD">4</button><button data-set="arm" data-v="DDDF">1–3</button>
<button data-set="arm" data-v="DDDD">All</button>
</div></div>
<div class="split space">
<div>
<div class="layers" id="model"></div>
<div class="stats" id="layerstats" aria-live="polite"></div>
<p class="small">One token here is one byte. Fold128 averages older keys and values into 128 groups per age band. Dense reads each past position separately. Even one Dense layer makes a full pass quadratic.</p></div>
<div class="stack">
<h3>Far names <span class="small">· 640+ intervening bytes</span></h3>
<div id="layerbars"></div>
<div class="hint" id="finding"></div>
</div></div>
<details><summary>What counts as a recovery?</summary>
<p>First give the reader one earlier spelling and compare both complete second names by summing the log probabilities of their bytes. Repeat with the other spelling. The cost in bits is lower for a more likely answer. This is a forced choice between two names.</p>
<p>Net recovery is the increase in far wins over all-Fold128 divided by the gap from all-Fold128 to Dense.
A reader can recover old wins and gain new ones. We also checked 128 medium stories with gaps of 256–511 bytes. Ordinary loss averages 32 passages of 8,192 bytes. A lower loss means better next-byte prediction.</p>
<p id="layerextra"></p></details>
</div></div>
<div class="panel space" id="pathlab">
<div class="between"><h3>What if the last layer opens just a few paths?</h3>
<span class="eyebrow">F236 · Same 128 far stories</span></div>
<div class="split space"><div>
<p class="small">Switch to Recent, a tree that keeps its children available. In layer four, each head ranks summary keys and follows a limited number of paths toward the original entries. Choose the search budget per head.</p>
<div class="choice space" role="group" aria-label="Number of opened paths">
<button data-set="budget" data-v="Base">None</button><button data-set="budget" data-v="Key4">4</button>
<button data-set="budget" data-v="Key16">16</button><button data-set="budget" data-v="Key32">32</button>
<button data-set="budget" data-v="Full">Full read</button></div>
<div id="pathstats" class="stats" aria-live="polite"></div>
<div id="patheffect" class="hint"></div>
</div>
<div class="archive-info">
<div class="between"><h3>One example path</h3><small>Illustration</small></div>
<div class="path-strip">
<span class="small">The query favors the right child first.</span>
<div class="strip"><span class="chose">ABCDEFGH</span></div>
<div class="strip"><span>ABCD</span><span class="chose">EFGH</span></div>
<div class="strip"><span style="flex:2">ABCD</span><span style="flex:1" class="chose">EF</span><span style="flex:1">GH</span></div>
<div class="strip"><span style="flex:4">ABCD</span><span style="flex:1" class="read">E</span><span style="flex:1" class="read">F</span><span style="flex:2">GH</span></div>
</div>
<p class="note">Each split replaces the parent with both children. The bottom row counts each byte once. E and F are now individual entries. ABCD and GH remain averages.</p>
</div></div>
<details><summary>How much work does search add?</summary>
<p id="pathcost"></p><p>In F236 the first three layers process the entire prompt with Recent. The last layer evaluates only the queries needed to score the names. No timing result follows from these counts. The registered comparison used 32 paths. Four and 16 are additional checks.</p></details>
<p class="note"><a href="#inspect">Follow a real path ↓</a> · <a href="#search">Test four paths at every position ↓</a> · Larger story test, speed by length and the cost of wider averages.</p>
</div>
</section>

<section id="pages">
<div class="section-head"><div><span class="eyebrow">02 / Streaming · F230, F232, F237, F247</span><h2>What happens when one more byte arrives?</h2></div>
<p><b>Recent</b> builds a tree from fixed pages. It keeps the newest bytes exact and combines older pages on a schedule. Existing summaries stay unchanged. Fold128 uses a different grouping that moves with the window.</p></div>
<div class="panel">
<div class="between">
<h3>Retired pages <span id="nlabel" class="code"></span></h3>
<div class="choice" role="group" aria-label="Retired pages">
<button data-set="retired" data-v="7">7</button><button data-set="retired" data-v="8">8</button>
<button data-set="retired" data-v="9">9</button><button data-set="retired" data-v="11">11</button></div></div>
<input type="range" id="retired" min="0" max="16" step="1" value="8" aria-label="Number of retired pages">
<div class="split">
<div class="stack">
<div class="between"><span class="small">Earlier → later</span><div class="choice smallchoice" role="group" aria-label="Archive mode">
<button data-set="archive" data-v="on">Keep children</button><button data-set="archive" data-v="off">Discard</button>
</div></div>
<div id="forest" class="forest" aria-label="Stored groups by size"></div>
<div class="legend"><span><i></i>Active</span><span id="storagekey"></span><span class="small">One leaf = 128 bytes</span></div>
<div id="mergenote" class="hint" aria-live="polite"></div>
</div>
<div class="archive-info">
<div class="between"><h3>Exact window</h3>
<div class="choice smallchoice" role="group" aria-label="Which layer’s window?">
<button data-set="layer" data-v="1">1–3</button><button data-set="layer" data-v="4">4</button>
</div></div>
<div id="exactbar" class="space"></div>
<label class="small" for="byte">Current page <b id="bytelabel"></b></label>
<input id="byte" type="range" min="1" max="128" value="37" aria-label="Current byte on page">
<p id="exactnote" class="small"></p>
<div class="stats" id="pagestats"></div>
<p class="small">This layer only. Each byte produces a key and a value in every attention head. An active page and an archived page each hold 128 positions, or 0.25 MiB in FP32.</p>
</div></div>
<details><summary>How can 256 entries fit into 128?</summary>
<p>Join two neighboring pages. Average adjacent pairs of keys, and do the same for values. A parent still stores 128 entries in order. If one entry represents <em>c</em> bytes, add <em>log(c)</em> to its attention score to preserve multiplicity. Similar values at different positions keep different addresses.</p>
<p>With <em>n</em> retired pages, Recent uses the number of binary digits in <em>n</em> active groups, or zero for no history. There is at most one sibling merge per retired page in each layer. This gives logarithmic live history and O(n log n) attention over a stream at fixed width. Preserving children separately costs linear storage. Reading every old entry for every query would bring back quadratic work.</p></details>
</div>
<div class="cols space"><div class="panel" id="stream"></div><div class="panel" id="backing"></div></div>
<div class="panel space" id="online">
<div class="between"><h3>Open paths as bytes arrive</h3><a href="#f247" class="eyebrow">F247 · Matched kernels</a></div>
<div class="cols space">
<div><p class="small">Each reader uses the same fast page reduction. Key4 keeps an archive on the GPU only in layer four. The table counts persistent keys and values across all layers, including that archive.</p>
<div id="onlineclock"></div></div>
<div><div class="hint" id="onlinenote"></div>
<p class="note">One 8,192-byte passage supplied a byte at a time. Initial weights, FP32, batch one on an RTX 3090. Timing includes cache updates and dispatch. Sampling and off-device retrieval were excluded.</p></div>
</div></div>
</section>

<section id="tests">
<div class="section-head"><div><span class="eyebrow">03 / Recall · F227–230, F234–236</span><h2>How far away is the evidence?</h2></div>
<p>Each comparison uses the same stories for all readers. The tests vary placement and sometimes the stories themselves. A difference between tests cannot isolate position alone.</p></div>
<div class="panel">
<div class="between">
<div class="choice" id="probes" role="group" aria-label="Question">
<button data-set="probe" data-v="shift">Shifted</button><button data-set="probe" data-v="scatter">Scattered</button>
<button data-set="probe" data-v="deep">Beyond the window</button><button data-set="probe" data-v="paths">Reopen keys</button></div>
<div class="choice smallchoice" id="recallgaps" role="group" aria-label="Recall distance">
<button data-set="gap" data-v="medium">Medium</button><button data-set="gap" data-v="far">Far</button></div></div>
<div class="split space"><div>
<h3 id="recalltitle"></h3><div id="recallbars" class="space" aria-live="polite"></div>
<p class="note" id="recallnote"></p></div>
<div class="archive-info stack" id="context"></div></div>
<details><summary>What does each policy see?</summary>
<p><b>Dense</b> reads all past keys. <b>Fold64</b> and <b>Fold128</b> average adjacent entries within each age band. <b>Front64</b> shifts more slots toward the newest band. <b>Roots</b> keeps the binary forest roots. <b>Recent</b> and <b>Old</b> split nodes from opposite ends until they meet the budget.</p>
<p><b>Window</b> spends Recent’s entire budget on the latest exact keys. <b>Leaves</b> masks the pooled parts of Recent before attention. <b>Base</b> is Recent before a search. <b>Key</b> ranks candidate keys. <b>Near</b> prefers the newest, <b>Shift</b> moves the selected paths and <b>Given</b> uses the known name address. <b>Full</b> restores the final layer’s whole history. Given is a diagnostic with privileged information.</p></details>
</div>
<div class="cols space"><div id="replay" class="panel"></div><div id="prompt" class="panel"></div></div>
</section>

<section id="training">
<div class="section-head"><div><span class="eyebrow">04 / Continued training · F231</span><h2>Does reading more stories fix recall?</h2></div>
<p>Start Dense and Fold128 from the same weights. Train both on the same TinyStories bytes. Compare ordinary next-byte prediction and controlled name choices at four checkpoints.</p></div>
<div id="trainlab" class="panel">
<div class="between">
<div class="legend"><span><i></i>Dense</span><span><i class="orange"></i>Fold128</span></div>
<div class="actions">
<div class="choice smallchoice" role="group" aria-label="Training test">
<button data-set="trainset" data-v="shift">Shifted</button><button data-set="trainset" data-v="scatter">Scattered</button></div>
<div class="choice smallchoice" role="group" aria-label="Training distance">
<button data-set="traingap" data-v="medium">Medium</button><button data-set="traingap" data-v="far">Far</button></div>
</div></div>
<div class="cols space">
<div><h3>Ordinary loss</h3><span class="small">Bits per byte · lower is better · 32 passages</span><div id="lossplot"></div></div>
<div><h3>Paired name wins</h3><span class="small" id="traincaption"></span><div id="nameplot"></div></div>
</div>
<div class="between"><span class="small">Training updates</span><div class="choice" role="group" aria-label="Training checkpoint" id="steps">
<button data-set="step" data-v="0">0</button><button data-set="step" data-v="500">500</button>
<button data-set="step" data-v="2000">2,000</button><button data-set="step" data-v="5000">5,000</button>
</div></div>
<div id="checkpoint" class="hint space" aria-live="polite"></div>
<details><summary>All checkpoint measurements for this test</summary><div id="trainnumbers"></div></details>
</div></section>

<article id="search" class="chapter" aria-labelledby="searchtitle">
<div class="section-head"><div><span class="eyebrow">05 / Query-driven search · F238–256</span>
<h2 id="searchtitle">Can we zoom in at every byte?</h2></div>
<div><p>With <b>Key4</b>, each head in the last layer ranks pooled keys by their dot product with its query. It opens the top four, follows the stronger child down each path and keeps every sibling. The query gets no clue about where a name was printed.</p>
<div class="legend space"><a href="#pooled">Stories</a><a href="#inspect">Paths</a><a href="#values">Values</a><a href="#detail">Storage</a><a href="#throughput">Speed</a><a href="#long">Length</a><a href="#selective">Gating</a><a href="#resolution">Compression</a><a href="#order">Split budget</a><a href="#family">Ranking</a></div></div></div>

<div class="panel" id="pooled">
<div class="between"><h3>256 new stories with every earlier letter pooled</h3>
<span class="eyebrow"><a href="#f242">F242</a> · <a href="#f245">F245</a> · <a href="#f248">F248</a></span></div>
<div class="split space">
<div>
<p class="small">These stories have 800–1,279 bytes between mentions. Each earlier name byte starts inside a group of 2–8 keys at every spelling query in layer four. Other positions and earlier layers can still carry clues. A win requires both versions of the story to favor the matching name.</p>
<div class="choice" role="group" aria-label="Reader weights and evaluation">
<button data-set="reader" data-v="initial">Initial · FP32</button>
<button data-set="reader" data-v="trained">Trained · FP32</button>
<button data-set="reader" data-v="bf">Trained · BF16</button></div>
<div id="storybars"></div>
<div class="hint" id="storynote" aria-live="polite"></div>
<div id="trainedcost"></div>
<details><summary>What changed during training?</summary>
<p>Dense continued for 5,000 updates with full attention. Recent continued on the same bytes with its fixed tree. At test time Key4 shares Recent’s weights. Only its last-layer read changes. The two trained runs differ in device, kernels and precision. Compare readers within each setting.</p>
<p id="adaptation"></p></details>
</div>
<div class="archive-info">
<h3>Which stories changed?</h3><div class="small">Key4 versus Recent · one square per story in source order</div>
<div id="storygrid"></div>
<div id="storycontrol" class="space" hidden>
<label class="small" for="storyindex">Select a square or move the slider to inspect a story.</label>
<input type="range" id="storyindex" min="1" max="256" step="1" value="1">
<div id="gridnote" class="small" aria-live="polite"></div>
</div>
</div></div>
</div>

<div class="panel" id="inspect">
<div class="between"><h3>Follow a real path to a single key</h3><span class="eyebrow"><a href="#f251">F251</a> · initial weights · FP32</span></div>
<div class="cols space">
<div>
<label for="tracepick" class="small">Story · first eight from each gap band, chosen before scoring</label>
<select id="tracepick"></select>
<div class="line"><small>Earlier spelling</small>
<div class="choice smallchoice" role="group" aria-label="Earlier spelling in the trace">
<button data-set="version" data-v="0" id="version0"></button>
<button data-set="version" data-v="1" id="version1"></button>
</div></div>
<p class="small" id="tracewhere"></p>
<div class="picks" id="picks" role="group" aria-label="Select a head and rank"></div>
<p class="small">Click any starting byte. Each head ranked groups by the dot product of its query and their mean keys. The colors label locations after selection.</p>
<div class="legend space"><span><i class="onname"></i>Touches name</span><span><i class="archive"></i>Just before</span><span><i class="excluded"></i>Elsewhere</span></div>
</div>
<div class="archive-info">
<div id="traceinfo" aria-live="polite"></div>
<div id="routemap"></div>
<div id="pathdisplay"></div>
<div class="legend"><span><i class="down"></i>Chosen</span><span><i class="keeps"></i>Kept sibling</span><span><i class="leaf"></i>Final key</span></div>
<p class="note" id="routeend"></p>
<p class="note">Each row covers the selected interval. The numbers count bytes per entry. The final row replaces the original parent. Letters mark known name positions for inspection. The reader uses hidden vectors.</p>
</div></div>
<div class="cols space">
<div>
<h3>Which spelling wins?</h3>
<div id="tracescores"></div>
<p class="note">Bits per complete spelling for the selected version. Bold marks the lower cost before rounding. Scores use all answer queries. The grid above shows the first query only.</p>
</div>
<div>
<h3>Do the paths that touch the name matter?</h3>
<div class="hint" id="rescued" aria-live="polite"></div>
<p class="note">Keep only paths whose starting group overlaps the name (Hit), only the rest (Miss), or only paths touching an equally long preceding span while missing the name (Before only). Restore each dropped parent. These controls use the known address for diagnosis.</p>
</div></div>
<details><summary>Which parts of this are causal?</summary>
<p>Story #3 opens by default because both models recovered it. In story #21 neither model opened a group on the name at the first query. Both still recovered the pair later. The 16 examples were set aside for inspection in advance.</p>
<p>The first query precedes the answer. The four starts in each head are identical across the two answer candidates given the same prefix. Changing the earlier spelling can reroute the query. The viewer initially selects the first group touching the name in head order, or the first group if none touches it.</p>
<p>Filtering paths changes only the last read. A group that touches the name may also expose neighboring bytes. Other layers can carry clues. Individual paths cannot be credited with a full spelling decision from this trace alone. All controls pay for the full search.</p></details>
</div>

<div class="panel" id="values">
<div class="between"><h3>Does a key need its own value?</h3><a class="eyebrow" href="#f255">F255 · Same four paths</a></div>
<div class="cols space">
<div>
<p class="small">A query scores each key to decide how much weight its value gets. Keep every search choice fixed and change what the model reads on every opened path. Try the same 256 stories, including the example above.</p>
<div class="choice" role="group" aria-label="Use archived scores and values">
<button data-set="value" data-v="Key4">Both</button><button data-set="value" data-v="KeysOnly">Keys only</button>
<button data-set="value" data-v="ValuesOnly">Values only</button><button data-set="value" data-v="Swap">Swap siblings</button></div>
<div id="valueeffect" class="hint" aria-live="polite"></div>
<p class="note" id="valueexample"></p>
</div>
<div>
<div id="valuetable"></div>
<p class="note" id="valuenote"></p>
<p class="note">Kept counts the same stories Key4 rescued from Recent. Bits measure mean cost per matching name. This test used initial weights and scored answer queries only. Memory and speed were unmeasured.</p>
</div></div>
</div>

<div class="panel" id="detail">
<div class="between"><h3>Can one difference recover two values?</h3><a class="eyebrow" href="#f256">F256 · Value storage</a></div>
<div class="cols space">
<div>
<p class="small">The parent already holds the average. Store half the difference between left and right. Adding this detail to the average recovers the left value. Subtracting it recovers the right. Repeat at each split. Keys stay exact.</p>
<div class="choice" role="group" aria-label="Archived value format">
<button data-set="detail" data-v="Key4">Both values</button>
<button data-set="detail" data-v="Detail32">FP32 detail</button>
<button data-set="detail" data-v="Detail8">8-bit detail</button>
<button data-set="detail" data-v="KeysOnly">No detail</button></div>
<div id="detailtable"></div>
<p class="note">Measured value storage per packed 8K prompt, including scales. Flips count changed story decisions versus Key4. Bits measure mean cost per matching spelling. Same 256 stories and four paths per head.</p>
</div>
<div>
<div class="hint" id="detailnote" aria-live="polite"></div>
<div id="detailcache" class="space"></div>
<details><summary>What did 8-bit storage have to preserve?</summary>
<p>Each block of 64 signed 8-bit numbers shares one FP32 scale. During descent the model reuses each reconstructed value. Errors can accumulate. The full-precision detail served as a check on this reconstruction.</p>
<p>The 8-bit version had to change at most five paired decisions, cost at most 0.05 extra bits per matching spelling and use at most 15% of the child value storage on each seed.</p>
</details>
</div></div></div>

<div class="panel" id="throughput">
<div class="between"><h3>How much faster is a full prompt?</h3>
<span class="eyebrow"><a href="#f240">F240</a> · <a href="#f244">F244</a> · RTX 3090</span></div>
<div class="cols space">
<div>
<div class="legend"><span><i></i>Recent</span><span><i class="orange"></i>Key4</span><span>1× = BF16 FlashAttention</span></div>
<div id="speedplot"></div>
<div class="choice" role="group" aria-label="Bytes per prompt">
<button data-set="length" data-v="2048">2K</button><button data-set="length" data-v="4096">4K</button>
<button data-set="length" data-v="8192">8K</button><button data-set="length" data-v="16384">16K</button>
<button data-set="length" data-v="32768">32K</button></div>
<p class="small">Bytes per prompt · each step doubles the length. F244 checked quality only at 8K. See the separate <a href="#long">length check</a> before interpreting the 16K and 32K timings.</p>
</div>
<div>
<div id="timing" aria-live="polite"></div>
<p class="note">Same 262,144 bytes reshaped into prompts, two at a time. CUDA graphs include the full model, archive construction, search and all logits. Milliseconds are medians. Speed is the median ratio to Dense across six run orders. Memory is the graph pool. This measures processing a prompt in parallel.</p>
</div></div>
<div class="cols space">
<div>
<h3>8K quality · 128 scattered far stories</h3>
<div id="quality"></div>
<p class="note">Initial weights. Wins count far pairs. Loss measures bits per byte on 32 ordinary passages. Lower is better. The 256-story test above uses separate stories.</p>
<details><summary>What does the precision check verify?</summary><p id="precision"></p></details>
</div>
<div class="archive-info">
<h3>Why the search costs O(n log n)</h3>
<p class="note">For n bytes, the visible past contains a fixed local window and O(log n) pages of 128 entries each. Each head scans those entries and follows four paths of at most logarithmic depth. That is O(log n) attention work per query at fixed model width and path count.</p>
<p class="note">Across n queries the work is O(n log n). The complete tree keeps O(n) entries. Parallel ranking in F244 also stores O(n log n) temporary scores. Opening every leaf for every query would restore quadratic work.</p>
</div></div></div>

<div class="panel" id="long">
<div class="between"><h3>What happens beyond the training length?</h3><a class="eyebrow" href="#f249">F249 · Native positions</a></div>
<div class="cols space">
<div><p class="small">Move 128 of the same paired stories later in the prompt by adding ordinary text. Preserve the gaps. Require Dense to win at least 64 with positive median spelling influence on both seeds before evaluating the tree.</p>
<div id="longtable"></div></div>
<div><div class="tip" id="longnote"></div><p class="note">Trained BF16 models on an RTX 4090. Bits per byte cover the same 262,144 ordinary targets at every length. Extending the prefix changes both position and context, sometimes adding mentions of the same names.</p></div>
</div></div>

<div class="cols space">
<div class="panel" id="positions">
<div class="between"><h3>Can position alone break recall?</h3><a class="eyebrow" href="#f252">F252 · Dense pilots</a></div>
<p class="note">Give the same 8K prompt the position codes from the last 8K of a longer prompt. Offset changes only those codes. Then test three repairs on complete longer prompts.</p>
<div class="choice" role="group" aria-label="Position code capacity">
<button data-set="capacity" data-v="16384">16K</button><button data-set="capacity" data-v="32768">32K</button></div>
<div id="positiontable"></div>
<div class="tip space" id="positionnote" aria-live="polite"></div>
<details><summary>Why did the comparison stop?</summary>
<p>Uniform stretches every wavelength. Selective stretches longer ones more. Wrap repeats the original codes. A rule needed at least two paired wins, positive spelling influence and at most 1.0 bit per byte at both lengths and on both seeds.</p>
<p>Each result uses eight pilot names and the same final 8,192 targets on eight pilot passages. None of these repaired prompts went to the report test.</p></details>
</div>
<div class="panel" id="learn">
<div class="between"><h3>Does training at 16K help?</h3><a class="eyebrow" href="#f254">F254 · 1,000 updates</a></div>
<p class="note">Keep the original position codes. Continue Dense and Recent on 16K prompts. Key4 shares Recent’s trained weights. Return to F249’s 128 pairs and ordinary text.</p>
<div id="learnnote" class="tip space"></div>
<h3 class="space">Cost on the original 8K passages</h3>
<div id="learntable"></div>
<p class="note">Bits per byte, lower is better. The allowed increase was 0.01 per reader. This retention check covers ordinary text only.</p>
<details><summary>What did the 16K test require?</summary>
<p>Dense needed 64 of 128 paired wins, positive spelling influence and ordinary loss within 0.05 bits per byte of its previous 8K loss. Only the final 8K of each longer passage contributes to the ordinary score. Training losses were still falling at the last update.</p></details>
</div></div>

<div class="cols space">
<div class="panel" id="selective">
<div class="between"><h3>Which heads need to search?</h3><a class="eyebrow" href="#f243">F243</a></div>
<p class="note">Peak opens four paths only if the strongest pooled key scores high enough relative to the whole visible read. Change the nominal budget set on separate validation text. The shares count head queries with pooled keys available.</p>
<div class="choice" role="group" aria-label="Nominal gate budget">
<button data-set="gate" data-v="Peak5">5%</button><button data-set="gate" data-v="Peak">10%</button>
<button data-set="gate" data-v="Peak25">25%</button></div>
<div id="gatebars" aria-live="polite"></div>
<p class="note">The 128 scattered far stories supply 1,696 name queries. Ordinary text supplies 16,382 sampled queries. Rotate moves the 10% gate’s choices two heads over at the same position. Path lengths can differ.</p>
<details><summary>Fidelity and knowing the answer</summary>
<p>Jensen–Shannon divergence measures the difference from reading all keys in the last layer over the same first three layers. A full read can itself prefer the wrong answer. Gate shares alone cannot establish a speedup.</p>
<p id="fidelity"></p></details>
</div>
<div class="panel" id="resolution">
<div class="between"><h3>How coarse can summaries get?</h3><a class="eyebrow" href="#f246">F246</a></div>
<p class="note">Return to the 256 stories and initial weights. Average adjacent entries inside older pages before searching. The local window stays exact and all children remain available. Choose how much wider to make each starting group.</p>
<div class="choice" role="group" aria-label="Starting group width multiplier">
<button data-set="factor" data-v="1">1×</button><button data-set="factor" data-v="2">2×</button>
<button data-set="factor" data-v="4">4×</button><button data-set="factor" data-v="8">8×</button>
<button data-set="factor" data-v="16">16×</button></div>
<div id="coarse" aria-live="polite"></div>
<p class="note">Base reads the initial groups. Dots count key comparisons per head and answer query. Padded work includes unused slots. Shift moves each starting address by half a node before following the same rule. These counts exclude selection and indexing.</p>
<details><summary>What counts as a rescue?</summary><p id="fineprint"></p>
<p>The four-path test required both 2× and 4× to pass on both seeds. Each had to keep at least 80% of both original Key4 and Dense counts, retain positive spelling influence and gain five percentage points over both controls with positive paired lower bounds. A separate 32-path rescue needs the same floors and gains over Key4 and Shift32.</p></details>
</div></div>
<div class="panel space" id="order">
<div class="between"><h3>When should the reader spend its splits?</h3><a class="eyebrow" href="#f250">F250 · 128 splits in eight rounds</a></div>
<div class="cols space"><div>
<p class="small">After each round, both children can compete again along with every unopened group. Each head splits the highest-scoring groups, except in Reverse, which chooses the lowest. The columns show the number of splits in each round.</p>
<div class="choice" role="group" aria-label="Starting width for repeated ranking">
<button data-set="order" data-v="4">4×</button><button data-set="order" data-v="8">8× · primary</button>
<button data-set="order" data-v="16">16×</button></div>
<div id="ordertable"></div></div>
<div><div class="hint" id="ordernote" aria-live="polite"></div><p class="note" id="orderwork"></p>
<p class="note">Initial weights, only the answer queries. Eight fixed rounds still scan O(log n) entries per query, but eight splits in sequence can only descend eight levels. Runtime and ordinary text quality remain separate questions.</p>
</div></div></div>
<div class="panel" id="family">
<div class="between"><h3>How much of the tree needs ranking again?</h3><a class="eyebrow" href="#f253">F253 · Same early split schedule</a></div>
<div class="cols space">
<div>
<p class="small"><b>Broad</b> ranks the whole cover again. <b>Family</b> keeps all eligible descendants of the first 32 choices. <b>Wave</b> keeps only the newest children for the next round. Unselected groups still contribute to the final answer.</p>
<div class="choice" role="group" aria-label="Initial width in the ranking test">
<button data-set="family" data-v="8">8×</button><button data-set="family" data-v="16">16×</button></div>
<div id="familytable"></div>
</div>
<div><div class="hint" id="familynote" aria-live="polite"></div>
<p class="note" id="familycost"></p>
<p class="note">Ranked counts padded scores submitted to selection per head and answer query. The initial search still scores the remote summaries. The savings include skipping masked exact entries. They apply to selection inputs alone. Prompt throughput remains unmeasured here.</p>
</div></div></div>
</article>

<section id="evidence">
<div class="section-head"><div><span class="eyebrow">Sources</span><h2>Inspect the evidence.</h2></div>
<p id="snapshot"></p></div>
<ul class="index" id="index">__INDEX__</ul>
<p class="note">Labels describe each study’s registered decision. The visible codes are SHA-256 prefixes. The plots and controls work offline. Opening a source link requires the accompanying data folder.</p>
</section></main>
<footer class="wrap between"><span>Open research probes · TinyStories · 29 December 2026</span><a href="#top">Back to the start ↑</a></footer>
<noscript>Turn on JavaScript to explore the local plots. Study files remain linked above.</noscript>
<script id="data" type="application/json">__PLOTS__</script>
<script>__SCRIPT__</script></body></html>"""

SCRIPT = r"""
'use strict';
const byId = id => document.getElementById(id);
const data = JSON.parse(byId('data').textContent);
const state = {seed:'1461',arm:'FFFD',budget:'Key4',spell:'1',retired:'8',byte:'37',layer:'4',archive:'on',
               probe:'scatter',gap:'far',trainset:'scatter',traingap:'far',step:'5000',
               reader:data[248]?'bf':'trained',length:'8192',gate:'Peak',factor:'4',order:'8',
               version:'1',node:'0',trace:'2',capacity:'16384',family:'8',value:'KeysOnly',detail:'Detail8'};
const fmt = (n,p=1) => Number(n).toFixed(p);
const pct = (n,p=1) => fmt(100*n,p)+'%';
const thousand = n => Number(n).toLocaleString('en-US');
const pending = id => '<div class="empty">'+id+' is awaiting verification. Rebuild this page after the study is verified.</div>';
function put(id,value){byId(id).innerHTML=value}
function stat(value,label){return '<div class="stat"><strong>'+value+'</strong><small>'+label+'</small></div>'}
function bar(label,value,n,cls='',marker=null){
  const tick=marker===null?'':'<i class="limit" style="left:'+pct(marker,3)+'"></i>';
  return '<div class="bar"><span>'+label+'</span><div class="rail '+cls+'"><i style="width:'+
    pct(value/n,4)+'"></i>'+tick+'</div><b>'+value+'/'+n+'</b></div>';
}
function drawSample(){
  const e = data.example;
  if(!e){put('sample','A paired example will appear once the F228 and F233 files are available together.');return}
  if(!byId('spellings').children.length)
    put('spellings',e.names.map((v,i)=>'<button data-set="spell" data-v="'+i+'">'+v+'</button>').join(''));
  const j=+state.spell;
  const raw=e.raw[state.seed];
  put('gap',thousand(e.gap)+' intervening bytes');
  const compare = [['FFFF','Fold128 throughout'],['FFFD','Full attention in layer 4']];
  put('responses',compare.map(([a,label])=>{
    const pair=raw[a][j],k=pair[0]>pair[1]?0:1;
    const good=k===j, costs=pair.map(v=>fmt(-v,2));
    return '<div class="response"><div><b>'+label+'</b><div class="small">'+e.names[0]+' '+costs[0]+
      ' · '+e.names[1]+' '+costs[1]+'</div></div><div class="'+(good?'good':'bad')+'"><strong>'+e.names[k]+
      '</strong><span class="small">'+(good?'Matches':'Mismatch')+'</span></div></div>';
  }).join(''));
  put('examplefoot','Lower cost in bits wins. F228 far story '+e.story+' was selected to show a recovery in both seeds. The chart below counts all 128.');
}
function icon(full){
  let lines='';
  for(let i=0;i<5;i++)for(let j=0;j<=i;j++){
    const x=4+j*13+Math.max(0,4-i)*6.5;
    lines+='<rect x="'+x+'" y="'+(i*6+1)+'" width="'+(full||i-j<2?11:5)+'" height="4" rx="1.5" fill="currentColor" opacity="'+(full||i-j<2 ? .9 : .45)+'"/>';
  }
  return '<svg viewBox="0 0 70 32" aria-hidden="true">'+lines+'</svg>';
}
function layerLab(){
  if(!data[233]){put('layerlab',pending('F233'));return}
  const s=state.seed, arm=state.arm, rows=data[233][s], item=rows[arm], f=rows.FFFF, full=rows.DDDD;
  put('lede','Across 128 distant names, Fold128 lost <b>'+(full.far[0]-f.far[0])+
      ' paired wins</b> versus full attention. Restoring just the last layer recovered <b>'+pct(rows.FFFD.rescue,0)+
      ' of that gap</b> on seed '+s+'.');
  put('model',arm.split('').map((kind,i)=>'<div class="layer '+(kind==='D'?'full':'')+'"><small>LAYER '+(i+1)+'</small>'+
    icon(kind==='D')+'<b>'+(kind==='D'?'Dense':'Fold128')+'</b></div>').join(''));
  put('layerstats',stat(item.far.join('/'),'Far wins')+stat(fmt(item.loss,5),'Bits per byte')+
    stat(fmt(item.slots/1e6,2)+'M','Scores per head'));
  const names={FFFF:'All Fold128',DFFF:'Layer 1',FDFF:'Layer 2',FFDF:'Layer 3',FFFD:'Layer 4',DDDF:'Layers 1–3',DDDD:'All Dense'};
  put('layerbars',Object.keys(names).map(key=>bar((key===arm?'<b>'+names[key]+'</b>':names[key]),...rows[key].far,
    key===arm?'highlight':key==='DDDD'?'focus':'reference')).join(''));
  const delta=item.far[0]-f.far[0];
  const comparison=arm==='FFFF' ? 'Reference for recovery' :
    (delta<0?'Lost '+(-delta)+' more':'Recovered '+delta)+' paired wins on net';
  put('finding','<strong>'+comparison+'</strong>Medium names '+item.medium.join('/')+
    '. Of the '+item.older.n+' names ending before the nearest individual entries, this setting solved '+item.older.wins+'.');
  put('layerextra','Net gain for this setting versus all Fold128, with a 95% interval from 5,000 paired story draws within page groups, is '+
    fmt(100*delta/item.far[1],2)+' percentage points ['+item.ci.map(v=>fmt(v*100,2)).join(', ')+
    ']. Attention scores count legal entries over four layers per head, excluding padding and group computation.');
}
function paths(){
  if(!data[236]){put('pathlab',pending('F236'));return}
  const p=data[236][state.seed],selected=p[state.budget],baseline=p.Base;
  put('pathstats',stat(selected.far.join('/'),'All far names')+
     stat(selected.pooled.join('/'),'Pooled subset')+stat(fmt(selected.bits,2),'Bits per name'));
  const work=selected.dots/baseline.dots;
  const gain=selected.far[0]-baseline.far[0];
  const title=state.budget==='Base'?'No extra reads':(gain+' more wins than Recent alone');
  put('patheffect','<strong>'+title+'</strong>Recent won '+baseline.far.join('/')+
     ' without search. The pooled subset contains the '+baseline.pooled[1]+
     ' stories where at least one query lacked individual access to the entire earlier name.');
  put('pathcost','This choice scores '+fmt(selected.dots,1)+' keys per query and head on average ('+
     fmt(work,3)+'× the base). Counting padding gives '+fmt(selected.padded,1)+
     '. These averages include '+thousand(selected.queries)+' scored queries across four heads. The 95% paired interval for the change in wins is ['+
     selected.ci.map(v=>fmt(100*v,1)).join(', ')+'] percentage points versus the base.');
}
function stripCell(width,css,text,title){
  return '<span class="'+css+'" style="flex:'+width+' 1 0" title="'+title+'">'+text+'</span>';
}
function forest(){
  const n=+state.retired, exact=+state.layer, byte=+state.byte, archive=state.archive==='on';
  const {live,archive:consumed}=data.cover[n];
  const prior=n?data.cover[n-1]:null;
  const merged=prior && consumed.length>prior.archive.length;
  put('nlabel',String(n));
  const counts=live.map(v=>v[1]).join(' + ')||'0';
  let html='';
  for(let w=16;w>=1;w/=2){
    const nodes=[...live.map(([x,k])=>[x,k,true]),...consumed.map(([x,k])=>[x,k,false])].filter(v=>v[1]===w).sort((a,b)=>a[0]-b[0]);
    if(!nodes.length)continue;
    let end=0, row='';
    for(const [start,width,on] of nodes){
      if(start>end)row+=stripCell(start-end,'blank','','');
      const action=on?'Active':archive?'Archived':'Discarded';
      const label=width===1?String(start+1):(start+1)+'–'+(start+width);
      const created=on&&prior&&!prior.live.some(([x,k])=>x===start&&k===width);
      row+=stripCell(width,(on?'live':archive?'arch':'gone')+(created?' latest':''),
         on||archive?(width===1?'•':label):'×',action+' · page '+label);
      end=start+width;
    }
    if(end<n)row+=stripCell(n-end,'blank','','');
    html+='<b>'+w+'×</b><div class="strip">'+row+'</div>';
  }
  const labels=Array.from({length:n},(_,i)=>stripCell(1,'',i+1,'Retired page '+(i+1)));
  put('forest',n?html+'<b>Page</b><div class="strip numbers">'+labels.join('')+'</div>':'<span class="small">Empty</span>');
  put('storagekey','<i class="'+(archive?'archive':'faded')+'"></i>'+(archive?'Archived children':'Unavailable'));
  let update='All visible pages still fit in the exact window.';
  if(n>0&&!merged)update='Append page '+n+'. A power of two allows another active group. No merge is due.';
  if(merged){
    const [at,w]=consumed[consumed.length-2];
    update='Merge pages '+(at+1)+'–'+(at+2*w)+' into one parent. Append page '+n+' in the freed slot.';
  }
  put('mergenote','<strong>Active widths · '+counts+'</strong>'+update+
    (n>1?' Outlines mark new groups.':''));
  put('bytelabel',byte+' / 128');
  put('exactbar','<div class="strip">'+Array.from({length:exact},()=>stripCell(1,'exact','128','Previous full page')).join('')+
    '<span class="curr" style="flex:1;--filled:'+pct(byte/128,3)+'" title="Current page, '+byte+' bytes visible"></span></div>');
  put('exactnote',exact+' full previous '+(exact===1?'page':'pages')+' plus '+byte+' current bytes. '+
    thousand(exact*128+byte)+' exact positions and '+thousand(128*live.length)+' older entries are visible at this query.');
  put('pagestats',stat(live.length,'Older groups')+stat(fmt((live.length+exact+1)/4,2),'MiB active')+
      stat(fmt(archive?consumed.length/4:0,2),'MiB archived'));
}
"""
SCRIPT += r"""
function costs(){
  const stream=data[232], keep=data[237];
  if(stream){
    put('stream','<div class="eyebrow">F232 · Single-byte decoding</div><h3 class="space">Four layers at 8,192 bytes</h3>'+
       '<div class="stats">'+stat(fmt(stream.Dense.mib,0),'MiB Dense')+stat(fmt(stream.Recent.mib,2),'MiB Recent')+
       stat(fmt(stream.ratio,2)+'×','Throughput')+'</div><p>Recent took '+fmt(stream.Recent.us,0)+' μs per byte versus '+
       thousand(Math.round(stream.Dense.us))+' μs for Dense. This version discarded merged children.</p>'+
       '<p class="small">One passage, seed 1461, batch one, RTX 3090. Median of six synchronized runs per reader. The Dense kernel here was much slower than the matched <a href="#online">F247 baseline</a>.</p>');
  }else put('stream',pending('F232'));
  if(keep){
    put('backing','<div class="eyebrow">F237 · Retaining children</div><h3 class="space">The price of keeping every page</h3>'+
       '<div class="stats">'+stat(fmt(keep.host,2),'MiB on host')+stat(fmt(keep.ratio,3)+'×','Write time ratio')+
       stat(fmt(keep.read,0)+' μs','Full read')+'</div>'+
       '<p>The archive adds host storage to the active GPU cache. Streaming with copies took '+fmt(keep.ratio,3)+
       ' times the elapsed time without them. Fetching one leaf took '+fmt(keep.leaf,1)+' μs and opening a path took '+fmt(keep.path,1)+' μs.</p>'+
       '<p class="small">Medians on the F232 passage. Full read includes gathering the last layer and attending once. Reopening restores this reader’s past states. The earlier layers still used Recent.</p>');
  }else put('backing','<div class="eyebrow">F237 · Storage calculation</div><h3 class="space">The price of keeping every child</h3>'+
    '<p class="space">Across four layers, 64 pages each give 256 original pages. After 221 merges, 35 remain active. Keeping both consumed children per merge adds 442 pages, or 110.50 MiB, to host storage.</p>'+
    '<p class="small">This is a calculation for the proposed archive. Retrieval measurements are awaiting verification.</p>');
}
function testPanel(){
  const p=state.probe,s=state.seed;
  const multi=p==='shift'||p==='scatter';
  const g=multi?state.gap:'far';
  byId('recallgaps').hidden=!multi;
  const ids={shift:[227,230],scatter:[228,234],deep:[235],paths:[236]}[p];
  const found=ids.filter(n=>data[n]);
  const pool=Object.assign({},...found.map(n=>data[n][s]));
  const names={shift:'Shifted names',scatter:'Scattered names',deep:'Deep names',paths:'Final layer search'};
  put('recalltitle',names[p]+' · '+(g==='medium'?'256–511':p==='deep'?'1,281+':'640+')+' bytes between mentions');
  if(!pool.Dense){
    put('recallbars',pending(ids.map(i=>'F'+i).join(' and ')));
    put('recallnote','');
    put('context',p==='paths'?'A query can follow child summaries into the archived history. The test checks if the search finds the right earlier bytes.':'No measured comparison is available.');
    return;
  }
  const [ref,n]=pool.Dense[g];
  const order={shift:['Dense','Fold64','Front64','Fold128','Roots','Old','Recent'],
    scatter:['Dense','Fold128','Front64','Leaves','Window','Recent'],
    paths:['Dense','Base','Near','Shift','Key4','Key16','Key32','Given','Full'],deep:['Dense','Fold128','Window','Recent']}[p];
  const blocked=p==='deep'&&data.stopped;
  const tick=(blocked ? .5 : (p==='paths'?null:.8*ref/n));
  put('recallbars',order.filter(k=>pool[k]).map(k=>bar(k,...pool[k][g],
      k==='Dense'?'focus':['Recent','Key32'].includes(k)?'highlight':'',tick)).join(''));
  put('recallnote',found.map(v=>'F'+v).join(' + ')+' · Seed '+s+' · One win requires two matching preferences.'+
    (blocked?' The mark is the 48-pair admission floor.':tick?' Mark = 80% of Dense’s win count, or at least '+Math.ceil(4*ref/5)+' pairs.':' Given receives the earlier address.'));
  let message;
  if(p==='shift'){
    message='<h3>Both mentions move together.</h3><p>Prepend 6,144 ordinary bytes without changing the gap. A later position also changes the surrounding text.</p>';
    if(data[230])message+='<p class="small">In the far test, 115 of 128 names have individual entries in Recent’s last layer at the first answer query. This can let a reader succeed without using pooled history.</p>';
  }else if(p==='scatter'){
    message='<h3>Same gap rules, fresh stories.</h3><p>Place the first mention on one of 32 earlier pages, four cases per page. The position is hidden from the reader.</p>';
    if(data[234]){
      const nSeen=data[234].covered;
      message+='<p class="small">For '+nSeen+' of 128 far pairs, Recent still has individual entries for the whole name at the first answer query. Window spends the same budget on the latest exact keys. Their ordinary losses are '+
        fmt(pool.Recent.loss,3)+' and '+fmt(pool.Window.loss,3)+' bits per byte respectively.</p>';
    }
  }else if(p==='deep'){
    if(blocked){
      message='<h3>Stopped at the Dense check.</h3><p>Dense won '+data[235]['1461'].Dense.far.join('/')+' and '+data[235]['1462'].Dense.far.join('/')+
        ' on the two seeds. Both had to reach 48. The first missed by one, so we stopped before testing the compressed readers on these 96 stories.</p>';
    }else message='<h3>Every source byte is hidden.</h3>';
    message+='<p class="small">All source bytes are outside ten preceding pages at every answer query. The bounded policies have no direct individual entry for those bytes. Earlier layers could still pass information onward.</p>';
  }else {
    message='<h3>Can the query find the page?</h3><p>Recent processes the first three layers. In the final layer, open 4, 16 or 32 paths per head, following larger key scores.</p>'+
      '<p class="small">Compare Key32 to shifted paths, a known address and the complete final-layer read. Dense uses full attention in all four layers. Full would cost quadratic work at every position.</p>';
  }
  put('context',message);
}
function baselines(){
  const replay=data[229]?.[state.seed], prompt=data[230]?.[state.seed];
  if(replay){
    put('replay','<div class="eyebrow">F229 · Saved attention</div><h3 class="space">Which branch to open first?</h3>'+
        '<div class="stats">'+stat(fmt(replay.Roots,3),'Closed')+stat(fmt(replay.Mass3,3),'Largest mass')+stat(fmt(replay.Recent3,3),'Newest')+
        '</div><p>Opening three nodes with the largest estimated attention mass reduced relative error by '+pct(1-replay.Mass3/replay.Roots)+
        ' versus keeping the roots closed. Opening the newest eligible nodes did slightly better.</p>'+
        '<p class="small">Lower is better. Relative output error over '+replay.n+' late queries for seed '+state.seed+'. The replay holds the recorded keys, values and queries fixed.</p>');
  }else put('replay',pending('F229'));
  if(prompt){
    put('prompt','<div class="eyebrow">F230 · Whole prompts</div><h3 class="space">What changed on ordinary text?</h3>'+
      '<div class="stats">'+['Dense','Fold128','Recent'].map(k=>stat(fmt(prompt[k].loss,4),k)).join('')+'</div>'+
      '<p>Recent processed these prompts at '+fmt(prompt.Recent.speed,2)+'× Dense throughput. Fold128 reached '+fmt(prompt.Fold128.speed,2)+'×.</p>'+
      '<p class="small">Bits per byte on 32 passages. Lower is better. FP32 full-prompt inference on an RTX 4090. The streaming measurement above uses a different device and workload.</p>');
  }else put('prompt',pending('F230'));
}
"""

SCRIPT += r"""
const steps=[0,500,2000,5000], variants=['Dense','Fold128'];
function chart(source,metric){
  const ordinary=metric==='loss';
  const name=ordinary?'Ordinary bits per byte':'Paired story wins';
  const get=(a,k)=>ordinary?source[k][a].loss:source[k][a][state.trainset][state.traingap][0];
  const vals=variants.flatMap(a=>steps.map(k=>get(a,k)));
  const low=ordinary?Math.floor(Math.min(...vals)*100)/100:0;
  const high=ordinary?Math.ceil(Math.max(...vals)*100)/100:128;
  const x=k=>54+391*k/5000, y=v=>210-184*(v-low)/(high-low);
  const tick=v=>ordinary?fmt(v,3):fmt(v,0);
  let svg='<svg class="chart" viewBox="0 0 474 252" role="img" aria-label="'+name+' across four checkpoints">'+
    '<rect x="'+(x(+state.step)-10)+'" y="17" width="20" height="202" rx="6" fill="#e6f2e8"/>';
  for(let j=0;j<=4;j++){
    const v=low+j*(high-low)/4;
    svg+='<line x1="54" x2="445" y1="'+y(v)+'" y2="'+y(v)+'" class="grid"/>'+
         '<text x="45" y="'+(y(v)+4)+'" text-anchor="end">'+tick(v)+'</text>';
  }
  for(const k of steps)svg+='<text class="'+(k===+state.step?'dark':'')+'" x="'+x(k)+'" y="237" text-anchor="middle">'+thousand(k)+'</text>';
  for(const a of variants){
    const col=a==='Dense'?'#067060':'#a84825';
    const points=steps.map(k=>[x(k),y(get(a,k))]);
    svg+='<polyline fill="none" stroke="'+col+'" stroke-width="3" points="'+points.map(v=>v.join(',')).join(' ')+'"/>';
    for(const k of steps){
      const r=k===+state.step?6:4;
      const title='<title>'+a+' · '+thousand(k)+' updates · '+fmt(get(a,k),ordinary?5:0)+'</title>';
      const attrs=' fill="'+col+'" stroke="white" stroke-width="1.3"';
      if(a==='Dense')svg+='<circle cx="'+x(k)+'" cy="'+y(get(a,k))+'" r="'+r+'"'+attrs+'>'+title+'</circle>';
      else svg+='<rect x="'+(x(k)-r)+'" y="'+(y(get(a,k))-r)+'" width="'+(2*r)+'" height="'+(2*r)+'"'+attrs+'>'+title+'</rect>';
    }
  }
  return svg+'</svg>';
}
function training(){
  if(!data[231]){put('trainlab',pending('F231'));return}
  const rows=data[231][state.seed];
  const details=(k,a)=>rows[k][a][state.trainset][state.traingap];
  put('lossplot',chart(rows,'loss'));
  put('nameplot',chart(rows,'wins'));
  put('traincaption',(state.trainset==='shift'?'Shifted':'Scattered')+' · '+state.traingap+' · higher is better · 128 stories');
  const report=variants.map(a=>a+' won '+details(state.step,a).join('/')+' at '+fmt(rows[state.step][a].loss,5)+' bits per byte.').join(' ');
  const both=['1461','1462'].every(s=>{
    const last=data[231][s]['5000'];
    return last.Fold128.loss<last.Dense.loss && 5*last.Fold128.scatter.far[0]<4*last.Dense.scatter.far[0];
  });
  const conclusion=both?' At 5,000 updates, Fold128 had lower ordinary loss than Dense on both seeds and still missed the scattered far-name target.':'';
  put('checkpoint','<strong>Seed '+state.seed+' · '+thousand(state.step)+' updates</strong>'+report+conclusion);
  const rowHtml=steps.map(k=>'<tr class="'+(k==state.step?'active':'')+'"><td>'+thousand(k)+'</td>'+
      variants.map(a=>'<td>'+fmt(rows[k][a].loss,5)+'</td><td>'+details(k,a).join('/')+'</td>').join('')+'</tr>');
  put('trainnumbers','<table class="facts"><thead><tr><th>Updates</th><th>Dense<br>loss</th><th>Dense<br>wins</th>'+
      '<th>Fold128<br>loss</th><th>Fold128<br>wins</th></tr></thead><tbody>'+rowHtml.join('')+'</tbody></table>');
}
"""

SCRIPT += r"""
const readers=['Dense','Recent','Key4'];
function table(label,headers,rows,highlight='Key4'){
  return '<table class="facts" aria-label="'+label+'"><thead><tr>'+
    headers.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map(([a,...xs])=>'<tr class="'+(a===highlight?'active':'')+'"><th scope="row">'+a+'</th>'+
      xs.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
const readerId=()=>({initial:242,trained:245,bf:248})[state.reader];
function inspectStory(){
  const trained=state.reader!=='initial', id=readerId(), s=state.seed;
  byId('storycontrol').hidden=!data.pooled||!data[id];
  if(byId('storycontrol').hidden)return;
  const i=+byId('storyindex').value-1, story=data.pooled[i];
  const grid=byId('storygrid').querySelectorAll('.matrix i');
  grid.forEach((node,j)=>node.classList.toggle('selected',j===i));
  const rows=trained?data[id][s].readers:data[id][s];
  const outcome=(row)=>row.mask[i]==='1'?'win':'miss';
  put('gridnote','<b>Story '+(i+1)+' · '+story.names.join(' or ')+'</b> · '+thousand(story.gap)+
    ' intervening bytes. The first earlier letter starts in a group of '+story.width+' keys.<br>Recent · '+
    outcome(trained?rows.Recent:rows.Base)+' &nbsp; Key4 · '+outcome(rows.Key4)+' &nbsp; Dense · '+outcome(rows.Dense));
}
byId('storyindex').addEventListener('input',inspectStory);
byId('storygrid').addEventListener('click',e=>{
  const cell=e.target.closest('[data-story]');
  if(!cell)return;
  byId('storyindex').value=cell.dataset.story;
  inspectStory();
});
function transfer(){
  const s=state.seed, trained=state.reader!=='initial', id=readerId();
  if(data[238]&&data[241]){
    const old=data[238][s], newRead=data[241][s];
    put('adaptation','On the earlier 128 scattered far pairs, <a href="#f238">F238</a> Recent finished at '+
      old.Recent.join('/')+'. Opening the whole last layer gave '+old.FullLast[0]+
      '. In <a href="#f241">F241</a> four paths at the answer queries gave '+newRead.Key4[0]+
      ' versus '+newRead.Shift4[0]+' with displaced starts.');
  }else put('adaptation','F238 and F241 are needed for the earlier comparison.');
  if(!data[id]){
    put('storybars',pending('F'+id));
    for(const k of ['storynote','trainedcost','storygrid','gridnote'])put(k,'');
    inspectStory();
    return;
  }
  const run=data[id][s], rows=trained?run.readers:{...run,Recent:run.Base};
  const arms=trained?readers:['Dense','Recent','Shift4','Key4','Key32'];
  put('storybars',arms.map(a=>bar(a,rows[a].wins,256,a==='Key4'?'highlight':a==='Dense'?'focus':'reference')).join(''));
  const counts={gain:0,kept:0,lost:0,miss:0};
  const labels={gain:'Gained',kept:'Both won',lost:'Lost',miss:'Both missed'};
  const cells=Array.from(rows.Key4.mask,(b,i)=>{
    const prev=rows.Recent.mask[i];
    const kind=prev==='1'?(b==='1'?'kept':'lost'):(b==='1'?'gain':'miss');
    counts[kind]++;
    return '<i class="'+kind+'" data-story="'+(i+1)+'" title="Story '+(i+1)+' · '+labels[kind]+'"></i>';
  });
  put('storygrid','<div class="matrix" aria-hidden="true">'+cells.join('')+'</div><div class="legend matrix-labels">'+
    Object.keys(labels).map(k=>'<span><i class="'+k+'"></i>'+labels[k]+' '+counts[k]+'</span>').join('')+'</div>');
  inspectStory();
  if(trained){
    const clock=run.timing[8192],bf=id===248;
    put('storynote','<strong>Every position · '+(bf?'F248 · BF16 on RTX 3090':'F245 · FP32 on RTX 4090')+'</strong>Key4 used '+fmt(rows.Key4.loss,5)+
      ' bits per byte versus '+fmt(rows.Dense.loss,5)+' for Dense on 32 separate passages. Recent alone used '+
      fmt(rows.Recent.loss,5)+'.');
    put('trainedcost',table('Continued readers on 32 prompts of 8K bytes',['Reader','ms','Speed',bf?'Pool MiB':'Peak MiB'],
      readers.map(a=>[a,fmt(clock[a].ms),fmt(clock[a].speed,3)+'×',fmt(clock[a].mib,0)]))+
      (bf?'<p class="note">All 32 prompts in pairs. Key4 ranged from '+clock.Key4.range.map(v=>fmt(v,3)+'×').join(' to ')+
        ' Dense across 18 trials. Memory counts only the graph pool.</p>':''));
  }else{
    put('storynote','<strong>Last layer at answer queries · F242 · FP32</strong>Shift4 moves the four starts by half a node at the same cost. It won '+
      rows.Shift4.wins+' pairs. The full last layer over Recent states won '+rows.Full.wins+'. Dense reads every layer in full.');
    put('trainedcost','');
  }
}
function curve(clock){
  const lengths=[2048,4096,8192,16384,32768];
  const x=n=>43+82*Math.log2(n/2048), y=v=>206-53*v;
  let svg='<svg class="chart" viewBox="0 0 404 241" role="img" aria-label="Throughput relative to BF16 FlashAttention by prompt length">'+
          '<rect x="'+(x(+state.length)-11)+'" y="14" width="22" height="192" rx="5" fill="#e6f2e8"/>';
  for(const v of [0,1,2,3]){
    svg+='<line x1="43" x2="371" y1="'+y(v)+'" y2="'+y(v)+'" '+
        (v===1?'stroke="#445f5e" stroke-dasharray="5 4"':'class="grid"')+'/>'+
        '<text x="32" y="'+(y(v)+4)+'" text-anchor="end">'+v+'×</text>';
  }
  for(const n of lengths)
    svg+='<text class="'+(n===+state.length?'dark':'')+'" x="'+x(n)+'" y="228" text-anchor="middle">'+n/1024+'K</text>';
  for(const a of ['Recent','Key4']){
    const col=a==='Recent'?'#067060':'#a84825';
    const points=lengths.map(n=>[x(n),y(clock[n][a].speed)]);
    svg+='<polyline fill="none" stroke="'+col+'" stroke-width="3" points="'+points.map(v=>v.join(',')).join(' ')+'"/>';
    for(const n of lengths){
      const r=n===+state.length?6:4, cy=y(clock[n][a].speed);
      const title='<title>'+a+' · '+n/1024+'K bytes · '+fmt(clock[n][a].speed,3)+'×</title>';
      const attrs=' fill="'+col+'" stroke="white" stroke-width="1.3"';
      svg+=a==='Recent'?'<circle cx="'+x(n)+'" cy="'+cy+'" r="'+r+'"'+attrs+'>'+title+'</circle>':
          '<rect x="'+(x(n)-r)+'" y="'+(cy-r)+'" width="'+2*r+'" height="'+2*r+'"'+attrs+'>'+title+'</rect>';
    }
  }
  return svg+'</svg>';
}
function throughput(){
  const s=state.seed;
  if(data[244]){
    const r=data[244][s], clock=r.timing[state.length], speed=clock.Key4.speed;
    put('speedplot',curve(r.timing));
    put('timing','<h3>'+thousand(state.length)+' bytes per prompt · BF16</h3>'+
      table('BF16 speed at selected length',['Reader','ms','Speed','Pool MiB'],
        readers.map(a=>[a,fmt(clock[a].ms),fmt(clock[a].speed,3)+'×',fmt(clock[a].mib,0)]))+
      '<div class="hint"><strong>Key4 ran at '+fmt(speed,3)+'× Dense throughput.</strong>Searching costs '+
      pct(clock.Key4.ms/clock.Recent.ms-1)+' extra time over Recent at this length.</div>');
    put('precision','BF16 stores keys, values and means. Ranking, comparisons and corrections use FP32. '+
      r.paths.map(thousand).join(' of ')+' checked parent and leaf pairs matched an independent calculation on the same BF16 states. '+
      'Changing precision flipped '+r.flips+' individual Key4 spelling preferences versus FP32. The paths can still change.');
  }else{
    put('speedplot',pending('F244'));put('timing','');put('precision','BF16 checks require F244.');
  }
  if(!data[240]||!data[244]){put('quality',pending(!data[240]?'F240':'F244'));return}
  const fp=data[240][s],bf=data[244][s];
  put('quality',table('All-position quality on initial weights',['Reader','FP32<br>wins','FP32<br>loss','BF16<br>wins','BF16<br>loss'],
    readers.map(a=>[a,fp.readers[a].wins,fmt(fp.readers[a].loss,5),bf.readers[a].wins,fmt(bf.readers[a].loss,5)]))+
    '<p class="note">Key4 cost '+fmt(bf.readers.Key4.loss-bf.readers.Dense.loss,5)+
    ' extra bits per byte versus BF16 Dense. F240 measured '+fmt(fp.timing[8192].Key4.speed,2)+
    '× FP32 Dense throughput. Moving to F244 changed kernels and graph capture as well as precision.</p>');
}
function gates(){
  const s=state.seed;
  if(data[239]){
    const f=data[239][s];
    put('fidelity','On 192 prefixes from the blocked long-gap probe, <a href="#f239">F239</a> measured divergence of '+
      fmt(f.Base,5)+' bits with Recent, '+fmt(f.Key4,5)+' with Key4 and '+fmt(f.Shift4,5)+
      ' with displaced starts. This checks the full next-byte distribution. It leaves recall at those gaps unresolved.');
  }else put('fidelity','F239 is needed for the long-gap distribution check.');
  if(!data[243]){put('gatebars',pending('F243'));return}
  const arms=data[243][s],chosen=arms[state.gate];
  const share=([opened,eligible])=>pct(opened/eligible,2);
  const gain=r=>(r.wins-arms.Base.wins)/(arms.Key4.wins-arms.Base.wins);
  const fidelity=r=>(arms.Base.js-r.js)/(arms.Base.js-arms.Key4.js);
  put('gatebars',table('Shares of eligible heads opening four paths',['Reader','Text','Names','Wins /128'],
    ['Base',state.gate,'Rotate','Key4'].map(a=>[a==='Base'?'Recent':a,share(arms[a].ordinary),share(arms[a].name),arms[a].wins]),state.gate)+
    '<div class="hint"><strong>'+pct(gain(chosen),0)+' of the net gain in name wins</strong>The gate kept '+
      pct(fidelity(chosen),0)+' of the improvement in ordinary distribution fidelity. Both shares compare with always opening four paths, relative to Recent.</div>'+
    '<p class="note">The primary 10% gate kept '+pct(fidelity(arms.Peak),0)+
    ' of the fidelity improvement against a 50% target. The test computed both options before choosing.</p>');
}
function resolution(){
  if(!data[246]||!data[242]){
    put('coarse',pending(!data[246]?'F246':'F242'));put('fineprint','');return;
  }
  const factor=state.factor, rows=data[246][state.seed][factor], original=data[242][state.seed];
  const floor=Math.ceil(.8*Math.max(original.Key4.wins,original.Dense.wins));
  const result=data[246].passed[factor]?'Four paths cleared the criteria.':
    data[246].rescue.includes(factor)?'Four paths fell short. Searching 32 paths recovered enough wins.':'Both budgets fell short.';
  put('coarse',table('Work per answer query and head',['Reader','Wins /256','Dots','Padded'],
    ['Base','Key4','Shift4','Key32','Shift32'].map(a=>[a,rows[a].wins,fmt(rows[a].dots),fmt(rows[a].padded)]))+
    '<div class="hint"><strong>'+result+'</strong>'+128/Number(factor)+' initial entries per older node. '+
      'Seed '+state.seed+' needs at least '+floor+' wins. The decision uses both seeds and the controls.</div>'+
    '<p class="note">At the first query, '+pct(rows.Key4.contact)+' of heads opened a group touching the name, versus '+
    pct(rows.Shift4.contact)+' after displacement. Wider groups make contact easier by chance.</p>');
  put('fineprint','At '+factor+'×, a single head exposed all earlier letters as separate keys together at some point in '+
    rows.Key4.whole+' stories for Key4 and '+rows.Key32.whole+' for Key32. Parts of a name or other heads can still provide clues.');
}
function practical(){
  const s=state.seed;
  if(data[248]){
    const {readers:r,timing}=data[248][s], t=timing[8192];
    byId('practical').hidden=false;
    put('practicalnote','<b>For 8K TinyStories prompts, use Key4 when details matter.</b> Opening four paths per head in the last layer raised the fixed tree’s distant name wins from '+
      r.Recent.wins+' to <b>'+r.Key4.wins+' of 256</b> on seed '+s+'. Dense won '+r.Dense.wins+
      '. Key4 ran at <b>'+fmt(t.Key4.speed,2)+'×</b> BF16 FlashAttention throughput on the RTX 3090, using '+
      fmt(r.Dense.loss-r.Key4.loss,5)+' fewer bits per byte. The fixed tree ran faster. Key4 reserved '+
      fmt(t.Key4.mib-t.Dense.mib,0)+' MiB more graph memory than Dense.');
  }
  if(data[247]){
    const r=data[247][s], k=r.Key4;
    put('onlineclock',table('FP32 streaming at batch one',['Reader','µs / byte','Speed','K/V MiB'],
      readers.map(a=>[a,fmt(r[a].us,2),fmt(r[a].speed,3)+'×',fmt(r[a].live+r[a].archive,2)])));
    put('onlinenote','<strong>Key4 reached '+fmt(k.speed,2)+'× Dense throughput, below the 1.25× target.</strong>'+
      'The last layer reserved '+fmt(k.archive,0)+' MiB for old children. The online and parallel readers agreed on '+
      thousand(8192-k.changed)+' of 8,192 top byte choices. Positions above 0.001 logit error totaled '+k.exceptions+'.');
  }else put('onlineclock',pending('F247'));
}
function longer(){
  if(!data[249]){put('longtable',pending('F249'));return}
  const r=data[249][state.seed];
  put('longtable',table('Native position check with extended prefixes',['Bytes','Dense wins','Dense bits/byte','Key4 wins'],
    [8192,16384,32768].map(n=>[n/1024+'K',r[n].Dense.wins+'/128',fmt(r[n].Dense.loss,4),
        r[n].Key4?r[n].Key4.wins+'/128':'Skipped']),'8K'));
  put('longnote','<strong>Native Dense failed the 16K and 32K checks.</strong>'+
    'The 8K comparison qualified. At the two longer lengths F249 stopped before scoring either tree reader. The timing curve above cannot establish usable recall there.');
}
function splitSchedule(){
  if(!data[250]){put('ordertable',pending('F250'));return}
  const s=state.seed,f=state.order,r=data[250][s][f];
  const broad=[32,32,16,16,8,8,8,8];
  const schedules={Broad:broad,Even:Array(8).fill(16),Late:broad.slice().reverse(),Reverse:broad};
  const rounds=values=>'<div class="rounds">'+values.map(v=>'<span style="height:'+(12+v*.7)+'px">'+v+'</span>').join('')+'</div>';
  put('ordertable',table('Matched split schedules at '+f+'× pooling',['Schedule','Rounds 1–8','Wins /256'],
    Object.entries(schedules).map(([a,values])=>[a,rounds(values),r[a].wins]),'Broad'));
  const ref=data[246]?.[s][f].Key32;
  put('ordernote','<strong>Broad gained '+r.won+' pairs and lost '+r.lost+' against Late.</strong>'+
    'A single Broad head exposed the whole name at some point in '+r.Broad.whole+' stories.'+
    (ref?' At '+f+'×, F246’s Key32 exposed it in '+ref.whole+' stories and won '+ref.wins+'. That search had a different split budget.':''));
  put('orderwork','Each schedule scored '+fmt(r.dots)+' keys per head and answer query including 256 child scores. Padding raised this to '+
    fmt(r.padded)+'. Repeated ranking also examined '+thousand(Math.round(r.rank))+' array entries on average.');
}
"""

SCRIPT += r"""
function byteRange(a,b){
  return b===a+1?String(a):a+'–'+(b-1);
}
function pathMap(item,choices,k){
  const head=Math.floor(k/4), x=offset=>78+306*offset/item.query;
  const pin=x(choices[k][0]), name=x(item.first);
  const points=choices.slice(4*head,4*head+4).map(([a])=>
    '<circle cx="'+x(a)+'" cy="46" r="4.5" fill="#067060"><title>Start at '+a+'</title></circle>').join('');
  return '<svg class="chart" viewBox="0 0 402 77" role="img" aria-label="Earlier name and four starting addresses in the causal prefix">'+
    '<path d="M78 16H384 M78 46H384" stroke="#91afa6" stroke-width="2"/>'+
    '<text x="2" y="20">Name</text><text x="2" y="50">Head '+(head+1)+'</text>'+
    '<text x="78" y="70">0</text><text x="384" y="70" text-anchor="end">Query '+item.query+'</text>'+
    '<path d="M'+name+' 10V54" stroke="#102f35" stroke-dasharray="3 3" stroke-width="1.5"/>'+
    '<rect x="'+(name-5)+'" y="11" width="10" height="10" fill="#102f35"/>'+points+
    '<circle cx="'+pin+'" cy="46" r="7.5" stroke="#102f35" stroke-width="2" fill="none"/></svg>';
}
function pathDiagram(start,end,leaf,first,name){
  let intervals=[[start,end]], html='';
  for(;;){
    const current=intervals.find(([a,b])=>a<=leaf&&leaf<b);
    html+='<div class="traceRow">'+intervals.map(part=>{
      const [a,b]=part, size=b-a;
      const cls=part===current?(size===1?'leaf':'down'):'';
      const letter=size===1&&a>=first&&a<first+name.length?' · '+name[a-first]:'';
      const label='Byte'+(size===1?' ':'s ')+byteRange(a,b)+letter+' · '+(cls?'selected':'sibling');
      return '<span title="'+label+'" class="'+cls+'" style="flex:'+size+' 1 0">'+size+(end-start<=4?letter:'')+'</span>';
    }).join('')+'</div>';
    const [a,b]=current;
    if(b===a+1)break;
    const m=(a+b)/2;
    intervals.splice(intervals.indexOf(current),1,[a,m],[m,b]);
  }
  return html;
}
let traceSelection='';
function traceViewer(){
  if(!data[251]){put('inspect',pending('F251'));return}
  const s=state.seed, v=+state.version, run=data[251][s], examples=data[251].examples[s], item=examples[+state.trace];
  const names=item.names, headChoices=item.choices[v], width=names[v].length;
  if(!byId('tracepick').children.length){
    put('tracepick',examples.map((e,i)=>'<option value="'+i+'">#'+(e.index+1)+' · '+e.names.join(' / ')+
      ' · '+thousand(e.query+1-e.first-e.names[0].length)+' bytes</option>').join(''));
    byId('tracepick').addEventListener('change',e=>{state.trace=e.target.value;render()});
    let picks='<span></span>'+[1,2,3,4].map(k=>'<small>Rank '+k+'</small>').join('');
    for(let h=0;h<4;h++){
      picks+='<small>H'+(h+1)+'</small>';
      for(let i=0;i<4;i++)picks+='<button data-set="node" data-v="'+(4*h+i)+'" id="pick'+(4*h+i)+'"></button>';
    }
    put('picks',picks);
  }
  byId('tracepick').value=state.trace;
  const selection=[state.trace,s,v].join('-');
  if(traceSelection!==selection){
    traceSelection=selection;
    state.node=String(Math.max(0,headChoices.findIndex(p=>p[3])));
  }
  names.forEach((name,i)=>byId('version'+i).textContent=name);
  put('tracewhere','<b>'+names[v]+'</b> occupies bytes '+byteRange(item.first,item.first+width)+
      '. The first answer query is at byte '+item.query+'. Positions start at zero.');
  headChoices.forEach(([a,b,l,hit,before],i)=>{
    const cell=byId('pick'+i);
    cell.className=hit?'onname':before?'before':'';
    cell.setAttribute('aria-label','Head '+(1+Math.floor(i/4))+', rank '+(i%4+1)+', bytes '+byteRange(a,b)+
      ', '+(hit?'touches name':before?'just before':'elsewhere'));
    put(cell.id,a+'<span>'+ (b-a)+' bytes</span>');
  });
  const k=+state.node, [a,b,leaf,hit,before]=headChoices[k];
  const count=Math.max(0,Math.min(b,item.first+width)-Math.max(a,item.first));
  put('traceinfo','<div class="eyebrow">Head '+(Math.floor(k/4)+1)+' · rank '+(k%4+1)+'</div>'+
    '<h3 class="space">Bytes '+byteRange(a,b)+' → key '+leaf+'</h3>'+
    '<p class="note">The starting group '+(hit?'touches '+count+' of '+width+' letters':'misses the earlier spelling')+
    (before?' and overlaps the preceding span':'')+'.</p>');
  put('routemap',pathMap(item,headChoices,k)+
    '<p class="small">Four starts across the prefix. The ring marks your selection. Nearby points may overlap.</p>');
  put('pathdisplay',pathDiagram(a,b,leaf,item.first,names[v]));
  const letter=leaf-item.first;
  const stop=letter>=0&&letter<width?'letter '+(letter+1)+' of '+names[v]+' ('+names[v][letter]+')':'outside '+names[v];
  const sibling=(leaf^1)-item.first;
  put('routeend','After '+Math.log2(b-a)+' split'+(b-a===2?'':'s')+', the chosen key is at byte '+leaf+', '+stop+'.'+
    (sibling>=0&&sibling<width?' The last sibling also exposes letter '+(sibling+1)+' ('+names[v][sibling]+').':''));
  const labels={Base:'None',Key4:'All four',Hit:'Hit',Miss:'Miss',BeforeOnly:'Before only'};
  put('tracescores',table('Bits for the selected version and wins across 256 stories',['Open',...names,'Wins /256'],
    Object.keys(labels).map(a=>[labels[a],...item.scores[a][v].map((x,i,bits)=>
      x>bits[1-i]?'<b>'+fmt(-x,2)+'</b>':fmt(-x,2)),run.arms[a].wins]),'All four'));
  put('rescued','<strong>Only '+pct(run.hitShare)+' of all selected paths touched the name.</strong>Key4 rescued '+
    run.n+' pairs that Recent missed. Hit alone kept '+run.kept.Hit+' of those wins, Miss kept '+run.kept.Miss+
    ' and Before only kept '+run.kept.BeforeOnly+'. In '+run.both+' cases Hit alone succeeded and Miss alone failed.');
}

"""
SCRIPT += r"""
function positionCodes(){
  if(!data[252]){put('positions',pending('F252'));return}
  const n=+state.capacity, r=data[252][state.seed], initial=r[8192].Native, selected=r[n];
  const rows=[['Original','8K',initial.wins,fmt(initial.loss,4)]];
  for(const a of ['Offset','Native','Uniform','Selective','Wrap']){
    const x=selected[a];
    rows.push([a,a==='Offset'?'8K':n/1024+'K',x.wins,fmt(x.loss,4)]);
  }
  put('positiontable',table('Dense pilot scores for '+n/1024+'K capacity',
    ['Codes','Input','Wins /8','Bits/byte'],rows,'Offset'));
  put('positionnote','<strong>The same bytes gave '+selected.Offset.wins+' wins instead of '+initial.wins+'.</strong>'+
    'Offset used positions '+thousand(n-8192)+'–'+thousand(n-1)+'. The three repairs failed selection, so no tree was tested.');
}
function extension(){
  if(!data[254]||!data[249]){put('learn',pending(!data[254]?'F254':'F249'));return}
  const post=data[254][state.seed], pre=data[249][state.seed], old=pre[16384].Dense;
  put('learnnote','<strong>At 16K, Dense improved from '+old.wins+' to '+post.wins+' wins out of 128.</strong>'+
    'Loss fell from '+fmt(old.loss,3)+' to '+fmt(post.loss,3)+' bits per byte. Dense missed both targets. '+
    'The 16K comparison stopped there. All three readers then missed the 8K retention target.');
  put('learntable',table('Original 8K text after longer training',['Reader','Before','After','Change'],
    readers.map(a=>[a,fmt(pre[8192][a].loss,4),fmt(post.short[a].loss,4),'+'+fmt(post.short[a].delta,4)])));
}
function family(){
  if(!data[253]){put('family',pending('F253'));return}
  const r=data[253][state.seed][state.family], b=r.Broad,f=r.Family,w=r.Wave;
  put('familytable',table('Ranking work at '+state.family+'× width',['Queue','Wins /256','Flips','Ranked','Splits'],
    ['Broad','Family','Wave'].map(a=>[a,r[a].wins,r[a].changed,fmt(r[a].rank,1),fmt(r[a].splits,1)]),'Family'));
  put('familynote','<strong>Family used '+pct(1-f.rank/b.rank)+' fewer ranking inputs.</strong>'+
    'All 256 paired decisions matched Broad. Both scored '+fmt(f.dots)+' keys per head and query. Flips count decisions that changed from Broad.');
  put('familycost','Wave left '+fmt(128-w.splits)+' splits unused on average. It cost '+fmt(w.extra,4)+
    ' extra bits per matching name, above the 0.01 allowance. It changes both sibling access and work spent.');
}
function valueRead(){
  if(!data[255]){put('values',pending('F255'));return}
  const study=data[255][state.seed], r=study.arms, selected=state.value;
  const labels={Base:'Recent',Key4:'Both',KeysOnly:'Keys only',ValuesOnly:'Values only',Swap:'Swap'};
  const detail={
    Key4:'Each exposed entry supplies its own attention score and its own value.',
    KeysOnly:'Keep each child’s score, but use the original parent’s mean value. A strong key can increase the weight of the whole group.',
    ValuesOnly:'Give every exposed entry its parent’s score. Weighting the child values by their widths reconstructs the parent mean, reproducing Recent.',
    Swap:'Exchange only the two values at the final fork on each selected path. Each key keeps its own score.'
  };
  put('valuetable',table('Name wins, retained rescues and matching cost',['Read','Wins /256','Kept /'+study.n,'Bits'],
    Object.keys(labels).map(a=>[labels[a],r[a].wins,r[a].kept,fmt(r[a].bits,3)]),labels[selected]));
  const fraction=(r.KeysOnly.wins-r.Base.wins)/(r.Key4.wins-r.Base.wins);
  const savings=(r.Base.bits-r.KeysOnly.bits)/(r.Base.bits-r.Key4.bits);
  put('valuenote','<b>Preserve the information in the archived values.</b> Keys alone retained '+pct(fraction)+
    ' of the net gain in wins, '+pct(r.KeysOnly.kept/study.n)+' of the same rescues and '+pct(savings)+
    ' of the reduction in spelling cost. All three missed the 80% target.');
  put('valueeffect','<strong>'+labels[selected]+' · '+r[selected].wins+' paired wins</strong>'+detail[selected]);
  if(data[251]){
    const e=data[251].examples[state.seed][+state.trace];
    const costs=r[selected].examples[+state.trace][+state.version];
    const words=e.names.map((name,i)=>name+' '+fmt(-costs[i],2)+' bits');
    put('valueexample','<a href="#inspect">Story #'+(e.index+1)+' above</a> · First name '+e.names[+state.version]+
      '<br>'+words.join(' · ')+'. Scores include all answer queries.');
  }
}
function detailRead(){
  if(!data[256]){put('detail',pending('F256'));return}
  const study=data[256][state.seed], r=study.arms, k=state.detail, item=r[k];
  const labels={Key4:'Both values',Detail32:'FP32 detail',Detail8:'8-bit detail',KeysOnly:'No detail'};
  const ratio=item.mib/r.Key4.mib;
  put('detailtable',table('Packed value storage and decisions against Key4',['Stored','MiB','Wins /256','Flips','Bits'],
    Object.keys(labels).map(a=>[labels[a],fmt(r[a].mib,3),r[a].wins,r[a].won+r[a].lost,fmt(r[a].bits,4)]),labels[k]));
  const change=Math.abs(item.delta)<0.0000005?'changed by less than 0.000001 bits':
    (item.delta>0?'rose':'fell')+' by '+fmt(Math.abs(item.delta),6)+' bits';
  const choices=item.won+item.lost?'This gained '+item.won+' and lost '+item.lost+' pairs versus Key4.':
    'All 256 paired decisions agreed with Key4.';
  const comparison=k==='Key4'?'Key4 stores both original FP32 values at each fork.':
    choices+' Mean cost per matching spelling '+change+'.';
  put('detailnote','<strong>'+labels[k]+' · '+pct(ratio,2)+' of the raw value bytes</strong>'+
    comparison+' The 8-bit format '+(study.passed?'met':'missed')+' the joint target on seed '+state.seed+'.');
  if(!data[247])return;
  const base=data[247][state.seed].Key4, v=base.archive/2, full=base.live+base.archive;
  const barParts=(share)=>'<div class="bytes" aria-hidden="true">'+
    [['live',base.live],['keys',v],['',v*share]].map(([cls,mib])=>
      '<i class="'+cls+'" style="width:'+pct(mib/full,5)+'"></i>').join('')+'</div>';
  put('detailcache','<h3>What would this save in the streaming cache?</h3>'+
    '<div class="legend space"><span><i class="live"></i>Live K/V</span><span><i class="keys"></i>Old keys</span>'+
    '<span><i></i>Old values</span></div><p class="note">Original · '+fmt(full,3)+' MiB</p>'+barParts(1)+
    '<div class="small">'+labels[k]+' · '+fmt(base.live+v+v*ratio,3)+' MiB · '+pct(v*(1-ratio)/full)+' saved</div>'+barParts(ratio)+
    '<p class="small">Estimate using <a href="#online">F247’s cache</a>. It reserved 64 page pairs. The table uses 63 packed pairs. '+
    'Keep '+fmt(base.live,2)+' MiB live and '+fmt(v,0)+' MiB of FP32 keys. The bars exclude weights and temporary memory. F256 did not measure streaming speed.</p>');
}
function render(){
  drawSample();layerLab();paths();forest();costs();testPanel();baselines();training();
  practical();transfer();throughput();longer();gates();resolution();splitSchedule();traceViewer();
  positionCodes();extension();family();valueRead();detailRead();
  for(const b of document.querySelectorAll('button[data-set]')){
    b.setAttribute('aria-pressed',String(state[b.dataset.set]===b.dataset.v));
  }
  const total=document.querySelectorAll('#index li').length;
  const available=document.querySelectorAll('#index li div a').length;
  const blocked=Number(Boolean(data.stopped))+Number(Boolean(data[252]));
  put('snapshot',(available-blocked)+' verified studies'+(blocked?', '+blocked+' stopped setup'+(blocked===1?'':'s'):'')+
    ' and '+(total-available)+' pending. All results use open development examples. Changing a seed selects a separate model initialization.');
}
document.addEventListener('click',e=>{
  const b=e.target.closest('button[data-set]');
  if(!b)return;
  state[b.dataset.set]=b.dataset.v;
  if(b.dataset.set==='retired')byId('retired').value=b.dataset.v;
  render();
});
for(const name of ['retired','byte'])byId(name).addEventListener('input',e=>{
  state[name]=e.target.value;forest();
  if(name==='retired')for(const b of document.querySelectorAll('button[data-set=retired]'))
      b.setAttribute('aria-pressed',String(state.retired===b.dataset.v));
});
render();
"""


def html(plots,source,base):
    # Keep HTML-safe JSON even if metadata includes a literal script end tag.
    encoded = json.dumps(plots,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return (PAGE.replace('__STYLE__',STYLE).replace('__SCRIPT__',SCRIPT)
            .replace('__PLOTS__',encoded).replace('__INDEX__',index(source,base)))


def assignments(fields):
    result = {}
    for item in fields:
        key,val=item.split('=',1)
        n = int(key.removeprefix('F'))
        require(n not in result and val,f'Bad or duplicate override {key}')
        result[n]=val
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--batch',type=Path)
    parser.add_argument('--run',action='append',default=[],metavar='NUMBER=PATH')
    parser.add_argument('--pin',action='append',default=[],metavar='NUMBER=SHA256')
    parser.add_argument('--title',action='append',default=[],metavar='NUMBER=LABEL')
    parser.add_argument('--require',action='append',default=[],type=int,metavar='NUMBER')
    parser.add_argument('-o','--out',type=Path)
    args = parser.parse_args()
    runs={n:Path(v) for n,v in assignments(args.run).items()}
    plots,source=collect(args.data,args.batch,runs,assignments(args.pin),assignments(args.title),args.require)
    page=html(plots,source,args.out.parent if args.out else Path.cwd())
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(page,encoding='utf-8')
    else:
        print(page)


if __name__=='__main__':
    main()
