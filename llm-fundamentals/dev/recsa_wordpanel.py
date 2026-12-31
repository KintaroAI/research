"""F534. Select real second occurrences, matched absences and first mentions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import re
import numpy as np
from tokenizers import Tokenizer
from story_corpus import BASE,canonical
from subword_recheck import corpus_matches
from audit257 import load,digest
from recsa_wordbank import (path,vocabulary,training,ROLES,TYPES,mask,TRAIN,OFFSET,FILL,
                            MASK,HERE,EQ)

SHARDS = (39,40,41)
SEED = 5341
SL = dict(Pilot=slice(0,96),Transfer=slice(96,480),Familiar=slice(480,672),Singleton=slice(672,768))
PILOT,TRANSFER,FAMILIAR,SINGLETON = SL.values()
SOURCE_MODULES = ('recsa_wordbank','recsa_wordpanel','recsa_mentions','action_panel',
                  'subword_categories','story_corpus','subword_recheck','audit257')


def pattern(lex):
    return re.compile(r'\b(?:'+'|'.join(lex['words'].ravel())+r')\b',re.I|re.ASCII)


def valid(text,m,word,kind):
    i,j = m.span()
    if i<2 or text[i-1:j]!=' '+word or (j<len(text) and text[j] in "'’-"):
        return False
    prev = re.search(r'\b([a-zA-Z]+)\Z',text[max(0,i-64):i-1])
    if not prev or prev[1].lower() not in ROLES[kind]:
        return False
    return not (word=='kind' and re.match(r'\s+of\b',text[j:],re.I))


def occurrences(t,regex,ids,lex):
    found = defaultdict(list)
    for m in regex.finditer(t):
        found[m[0].lower()].append(m)
    for word,rows in found.items():
        w = ids[word]
        if len(rows)==1 and not lex['held'][w]:
            continue
        if all(valid(t,m,word,lex['types'][w]) for m in rows[:2]):
            yield w,rows[:2]


def align(t,matches,token,enc,punctuation):
    offsets,ids = enc.offsets,enc.ids
    places = []
    for m in matches:
        i = enc.char_to_token(m.start())
        if i is None or ids[i]!=token or offsets[i]!=(m.start()-1,m.end()):
            return
        places.append(i)
    y = places[-1]
    if not 32<=y<=900:
        return
    x = np.asarray(ids[:y],dtype='<u2')
    if len(places)==1:
        return x,-1,[]
    a = places[0]
    if not 65<=y-a<=225:
        return
    splits = np.flatnonzero(punctuation[x[a+24:y-32]])+a+25
    if not len(splits):
        return
    return x,a,splits.tolist()


def read_shard(job):
    j,sha,f257,lex = job
    source = BASE/f'data{j}.json'
    assert digest(source)==sha
    stories = load(source)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    punctuation = endings(f257)
    words = dict(zip(lex['words'].ravel(),lex['ids'].ravel().tolist()))
    regex = pattern(lex)
    rows = []
    count = defaultdict(int)
    for i in np.random.default_rng(SEED+j).permutation(len(stories)):
        t = stories[i]['story'].strip()
        enc = None
        for token,matches in occurrences(t,regex,words,lex):
            key = (token,len(matches))
            if count[key]>=64:
                continue
            if enc is None:
                enc = tok.encode(t,add_special_tokens=False)
            item = align(t,matches,token,enc,punctuation)
            if item is None:
                continue
            x,a,splits = item
            if a>=0 and not lex['complete'][x[a+1]]:
                continue
            meta = dict(index=int(i),doc=canonical(t).hex(),shard=j,y=len(x),first=a,
                        token=token,word=matches[0][0],role=int(lex['types'][token]))
            rows.append((meta,x,splits))
            count[key] += 1
    print(j,'eligible pool',len(rows),flush=True)
    return rows


def endings(f257):
    return np.array([bytes.fromhex(v).rstrip().endswith((b'.',b'!',b'?'))
                     for v in load(f257/'pieces.json')])


def allocate(pools,lex,counts,rng):
    panels = {k:[] for k in SL}
    targets = []
    used = set()
    for role in range(3):
        for held in (True,False):
            chosen = []
            allowed = (lex['types']==role)&(lex['held']==held)
            if not held:
                allowed &= counts>0
            for w in rng.permutation(np.flatnonzero(allowed)):
                need = (10,2) if held else (4,0)
                selection = []
                new = set()
                for singleton,n in enumerate(need):
                    if n==0:
                        continue
                    candidates = pools[int(w),bool(singleton)]
                    got = 0
                    for j in rng.permutation(len(candidates)):
                        row = candidates[j]
                        if row[0]['doc'] in used or row[0]['doc'] in new:
                            continue
                        new.add(row[0]['doc'])
                        selection.append(row)
                        got += 1
                        if got==n:
                            break
                if len(selection)!=sum(need):
                    continue
                used.update(new)
                if held:
                    panels['Pilot'].extend(selection[:2])
                    panels['Transfer'].extend(selection[2:10])
                    panels['Singleton'].extend(selection[10:])
                else:
                    panels['Familiar'].extend(selection)
                chosen.append(int(w))
                if len(chosen)==16:
                    break
            assert len(chosen)==16,(role,held,chosen)
            targets.append(chosen)
    return panels,targets


def select(cases,text,lex,train,freq):
    rng = np.random.default_rng(SEED)
    q = np.stack([x[-32:] for _,x,_ in cases])
    rawhit = corpus_matches(text,{'q':q},freq)['q']
    shown = mask(q,lex)
    seen = set(map(bytes,train['query']))
    pools = defaultdict(list)
    for i in rng.permutation(len(cases)):
        meta,x,splits = cases[i]
        key = bytes(shown[i])
        if rawhit[i] or key in seen:
            continue
        seen.add(key)
        pools[meta['token'],meta['first']<0].append(cases[i])
    support = [[len(pools[w,False]),len(pools[w,True])] for w in lex['ids'].ravel()]
    panels,targets = allocate(pools,lex,train['counts'],rng)
    print('selected',[(k,len(v)) for k,v in panels.items()],flush=True)
    return panels,dict(targets=targets,support=support,rejected_raw=int(rawhit.sum()),cases=len(cases))


def compose(meta,x,lead,cut,i,text):
    start = FILL+i*16384
    y = meta['y']
    prefix = 1023+lead-y
    if cut<0:
        prefix = 16383-y
        cut = len(x)
    assert prefix>=25
    split = prefix+cut
    remaining = 16383-prefix-y
    row = np.r_[text[start:start+prefix-1],2311,x[:cut],text[start+split:start+split+remaining],x[cut:],0]
    a = prefix+meta['first'] if meta['first']>=0 else -1
    assert len(row)==16384 and np.array_equal(row[-33:-1],x[-32:])
    return row.astype('<u2'),a,split


def materialize(panels,text):
    rng = np.random.default_rng(SEED+1)
    rows,ids,cue,absent = [],[],[],[]
    for group,records in panels.items():
        n = len(records)
        leads = []
        if group=='Pilot':
            leads = rng.permutation(np.tile([0,4096,8192,12288],n//4))
        elif group=='Singleton':
            leads = np.full(n,15360)
        else:
            for _ in range(n//4):
                leads.extend(rng.permutation([0,4096,8192,12288]))
        for (r,x,points),lead in zip(records,leads,strict=True):
            i = len(rows)
            cut = int(rng.choice(points)) if points else -1
            row,a,split = compose(r,x,int(lead),cut,i,text)
            if group=='Transfer':
                other = row.copy()
                begin = FILL+i*16384
                other[:split] = text[begin:begin+split]
                absent.append(other)
            ids.append(row)
            cue.append(a)
            rows.append(dict(r,cut=cut,lead=int(lead),split=split,group=group))
    result = dict(ids=np.stack(ids),cue=np.array(cue),absent=np.stack(absent),
                  target=np.array([r['token'] for r in rows]),role=np.array([r['role'] for r in rows]))
    return rows,result


def spec(root):
    cfg = root/'exp_00235/001_deep/setup.json'
    assert digest(cfg)=='3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
    old = load(cfg)['selection']
    hashes = {**old['shards'],**old['excluded']}
    src = {k:digest(HERE/(k+'.py')) for k in SOURCE_MODULES}
    return dict(code=src,shards={f'data{n}.json':hashes[f'data{n}.json'] for n in SHARDS})


def prepare(out,root):
    from subword_common import write,stream
    out.mkdir(parents=True,exist_ok=True)
    cfg = spec(root)
    if (out/'source.json').exists():
        info = load(out/'source.json')
        assert all(info[k]==v for k,v in cfg.items())
        return
    f257 = path(root,257)
    text = stream(f257,'train')
    assert FILL+16384*768<len(text)
    prior = load(f257/'verified.json')['splits']['train']
    assert digest(f257/'train.bin')==prior['sha']
    lex = vocabulary(root,text)
    jobs = [(n,cfg['shards'][f'data{n}.json'],f257,lex) for n in SHARDS]
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('fork')) as workers:
        replies = [workers.submit(read_shard,job) for job in jobs]
        bank = training(text,lex)
        groups = [res.result() for res in replies]
    panels,info = select(sum(groups,[]),text,lex,bank,np.array(prior['frequencies']))
    rows,panel = materialize(panels,text)
    write(out/'rows.json',rows)
    for name,values in [('lex',lex),('train',bank),('panel',panel)]:
        np.savez(out/(name+'.npz'),**values)
    cfg.update(selection=info,files={k:digest(out/k) for k in
               ('lex.npz','train.npz','panel.npz','rows.json')})
    write(out/'source.json',cfg)
