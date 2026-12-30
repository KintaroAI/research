"""F275. Data-only synopsis matching, reproducible previews and lexical controls."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np

from audit257 import digest,load
from story_corpus import BASE,canonical
import subword_holdout as previous
import synopsis_data as data
import synopsis_gallery as gallery

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00263-subword-synopsis.json'
HOLDOUT = '784863def2605595acfcc7643540f2cead8935b3f37f6eeb5cbc21ca520493d1'


def inputs(f257,f235,f242,f268,cache):
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    base = previous.inputs(f257,f235,f242,cache)
    old,setup = load(f268/'verified.json'),load(f268/'setup.json')
    assert all(setup[k]==v for k,v in base.items())
    assert digest(f268/'verified.json')==HOLDOUT and old==load(f268/'scores.json')
    assert old['setup']==digest(f268/'setup.json') and old['decision']=='success'
    docs = {r['doc'] for g in old['pilot']+old['report'] for r in g}
    assert len(docs)==528 and not docs.intersection(base['prior'])
    for key in ('train','validation','report'):
        name = key+'.bin'
        assert digest(cache/name)==load(cache/'manifest.json')[key]['sha']
        assert digest(f257/name)==load(f257/'verified.json')['splits'][key]['sha']
    for name,want in {**base['shards'],**base['excluded']}.items():
        assert digest(BASE/name)==want
    base['prior'] = sorted(docs|set(base['prior']))
    base['code'].update({m:digest(HERE/(m+'.py')) for m in (
        'subword_synopsis','synopsis_data','synopsis_gallery','test_subword_synopsis','audit275')})
    base.update(spec_sha256=digest(SPEC),f268=HOLDOUT)
    return base


def controls():
    t = np.array([[3,0,2,1]])
    labels = dict(truth=t,rival=t[:,[1,0,3,2]],exact=np.ones_like(t,dtype=bool))
    known = np.eye(4)[t]
    for scores,a,b in ((known,1,1),(known*0,.25,.5),(np.eye(4)[labels['rival']],0,0)):
        rec = gallery.evaluate(scores,labels)
        assert rec['four']['estimate']==a and rec['two']['estimate']==b
    assert gallery.paired(rec,rec)['two']['ci95']==[0.,0.]
    assert data.one_hero('One day Lily walked','Lily')
    assert not data.one_hero('She walked','Lily')
    assert not data.one_hero('Tom and Lily walked','Lily')
    assert not data.boundary('a','b') and data.boundary('a',' ')
    a,b = SimpleNamespace(roots=({'tree','green'},{'tree','green','cat'})),SimpleNamespace(
        roots=({'tree','green','dog'},{'tree','green'}))
    assert data.tied(a,b)
    a.roots[1].add('dog')
    assert not data.tied(a,b)
    x = np.arange(48,dtype='<u2')
    y = x[12:28].copy()
    bad = y.copy()
    bad[6] += 1
    assert data.training_hits(x,np.stack((y,bad)).view('V32'),chunk=13)=={bytes(y)}
    assert canonical('Lily   saw')==canonical('lily saw')
    assert gallery.words('Lily saw.')==gallery.words('LILY saw!')
    counts = dict(streams=3,sources=29,panels=3,labels=3,eligibility=3,stems=2,overlap=2,repeat=2)
    return [dict(group=k,metric='errors',count=n,value=0) for k,n in counts.items()]


def display(fields,labels,pieces):
    def line(x):
        return b''.join(pieces[t] for t in x).decode().replace('\n','\\n').replace('\r','\\r')
    all_rows,sample = [],[]
    answers = ['split\tepisode\tanswers_Q1_to_Q4\trivals_Q1_to_Q4\texact_word_ties']
    for name in gallery.SPLITS:
        left,right = fields[name+'_queries'],fields[name+'_passages']
        for i,(q,p) in enumerate(zip(left,right,strict=True)):
            text = [f'{name} {i+1}']
            text += [f'Q{j+1}  {line(row)}' for j,row in enumerate(q)]
            text += [f'{j}   {line(row)}' for j,row in zip('ABCD',p,strict=True)]
            block = '\n'.join(text)+'\n\n'
            all_rows.append(block)
            if i<12 and not name.endswith('_pilot'):
                sample.append(block)
            def codes(k):
                return ''.join('ABCD-'[j] for j in labels[name+'_'+k][i])
            bits = ''.join(str(int(x)) for x in labels[name+'_exact'][i])
            answers.append(f"{name}\t{i+1}\t{codes('truth')}\t{codes('rival')}\t{bits}")
    return {'review.txt':''.join(all_rows),'sample.txt':''.join(sample),
            'answers.tsv':'\n'.join(answers)+'\n'}


def store(out,fields,labels,pieces,verify):
    files = {}
    for key,bank in [('inputs.npz',fields),('labels.npz',labels)]:
        path = out/key
        if verify:
            with np.load(path) as saved:
                assert set(saved)==set(bank)
                for k,v in bank.items():
                    np.testing.assert_array_equal(saved[k],v)
        else:
            with path.open('xb') as f:
                np.savez(f,**bank)
        files[key] = digest(path)
    for key,text in display(fields,labels,pieces).items():
        path = out/key
        if verify:
            assert path.read_text()==text
        else:
            with path.open('x') as f:
                f.write(text)
        files[key] = digest(path)
    return files


def main(mode,out,f257,f235,f242,f268,cache):
    assert mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    setup = inputs(f257,f235,f242,f268,cache)
    setup['observations'] = controls()
    if mode=='preflight':
        return previous.write(out/'setup.json',setup)
    assert setup==load(out/'setup.json')
    pieces = [bytes.fromhex(h) for h in load(f257/'pieces.json')]
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    rows,stats = data.filter_rows(data.candidates(f257,setup),train,pieces)
    groups,stats['hard_available'] = data.select(rows)
    fields,labels,records = data.pack(groups)
    counts = {k:len(g) for k,g in groups.items()}
    print('support',stats,counts)
    files = store(out,fields,labels,pieces,mode=='verify')
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    lexical = {}
    for name,n in counts.items():
        if n:
            keys = gallery.load_labels(out,name)
            result = lexical[name] = gallery.lexical(*gallery.load_fields(out,name),keys,pieces,freq)
            if name.startswith('hard'):
                assert result['stem_count']['two']['estimate']==result['stem_count']['four']['estimate']==.5
                if keys['exact'].any():
                    assert result['content_count']['exact_two']['estimate']==.5
            print(name,{k:[round(v['estimate'],4) for v in rows.values()]
                        for k,rows in result.items()})
    ok = (counts['random']==512 and counts['hard']>=64 and
          counts['random_pilot']==counts['hard_pilot']==4)
    result = dict(setup=digest(out/'setup.json'),decision='success' if ok else 'negative',
                  records=records,counts=counts,support=stats,raw=files,lexical=lexical)
    if mode=='run':
        previous.write(out/'scores.json',result)
    else:
        assert load(out/'scores.json')==result
        previous.write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
