"""Open archive identities and the previously observed counts for F311."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00299-subword-recheck.json'
SCRIPTS = ('recheck_archive','subword_recheck','test_subword_recheck','audit311')
PINS = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    259:'8ce558de50a0f46385a43b8570c4c4245c1efe4c14cb993088cdc9622ad7397b',
    263:'f1ca4a361f5b85e141e7624dada4a8668d67b93a3cfbdc4b2598c742bad6498b',
    264:'62021ff58ed2825433d63a42538c095642bfa37b2d07536a9484927bcba01ce4',
    279:'1cc27743a60b0a74430352036c116bcc4f3c63831902406071c4b1b41065f3b7',
    281:'e0409a96922a7f3901469ff22606c53c86776405744d5d602703b42876cd9316',
    289:'88541e149381dea8a18a8aaa5b144da4652b710f3be039d94d5b6fa31df74d68',
    290:'b97d635f732ce2caf03262485d2f4a57807f4f6dd9c00ad5c7ae7ccc515e93c0',
    294:'556d12a9221fd74e13f6129a8711f9fda24b6cd3681385dda8486b97b5384ff5',
    303:'0db0cc6b8865ff9b6b80847253b381becc3131e0e9194065b9df4005a9c51da6',
    306:'36652364fd26aec0470c75fd4fa7d181b4f2b06ab810e9f859bb963306c0350b',
}
ARMS = {259:('Mean','Vector'),264:('G1','G2','G4')}
SEARCH = ('Both','Current','Next','Synopsis')
CODES = tuple(a+str(w) for a in ('Next','Synopsis') for w in (3,12,48))
ANIMALS = ('cat','dog','rabbit','horse','kitten','puppy','bunny','pony')
BANDS = ('below1000','1000to9999','10000plus')
KNOWN = dict(in_train=[7637,0,0,0], sampled=[2626,3750],
             absent_whole=[8477,4,260,4484], absent_G4_tokens=63286,
             G1_exact=[1049,1084], splice=[[128819,130842],[23855,24097],[93287,126588]],
             middle=[3896,3141,2621,618,98], common_net=509, middle_long=[56,869],
             old_perfect=[1023,92,241], Both=[[42,28,44,53],[16,25,26,29],[35,29,43,51]],
             Synopsis=[14,98,41,0], coverage=[12,21,303], credit=[12,0,75.75], changed=0)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1<<20):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def manifest(n,s,cfg):
    if n==257:
        items = {'pieces.json':cfg['artifacts']['pieces.json']}
        items.update({k+'.bin':s['splits'][k]['sha'] for k in ('train','report')})
        return items
    if n in (259,263,264):
        keys = ARMS.get(n,('Mean','Vector'))
        links = {'':'raw','-updates':'log'} if n!=263 else {'':'raw'}
        return {k+suffix+'.npz':s['updates'][k][field] for k in keys for suffix,field in links.items()}
    if n==281:
        return {'pairs.npz':s['raw']}
    if n==294:
        return {'trace.npz':s['raw']['trace.npz']}
    names = {279:('Trained','Copied'),289:('Both-report','Current-report'),290:('panel',*CODES),
             303:tuple(k+s for k in SEARCH for s in ('','-read','-replay')),306:CODES}
    return {k+'.npz':s['raw'][k] for k in names[n]}


def bind(paths):
    assert SPEC.with_suffix('.md').is_file()
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg = dict(numpy=np.__version__,spec_sha256=digest(SPEC),post_hoc=True,files={},
               code={k:digest(HERE/(k+'.py')) for k in SCRIPTS})
    for n,p in paths.items():
        ref = load(p/'verified.json')
        assert digest(p/'verified.json')==PINS[n] and ref==load(p/'scores.json')
        assert ref['setup']==digest(p/'setup.json')
        source = load(p/'setup.json')
        for j,h in PINS.items():
            if 'f'+str(j) in source:
                assert source['f'+str(j)]==h
        key = 'f'+str(n)
        cfg[key] = PINS[n]
        cfg['files'][key] = manifest(n,ref,source)
        for filename,h in cfg['files'][key].items():
            assert digest(p/filename)==h, (n,filename)
    assert paths.keys()==PINS.keys()
    return cfg


def open_corpus(paths):
    tr = load(paths[257]/'verified.json')['splits']['train']
    stream = np.memmap(paths[257]/'train.bin',dtype='<u2',mode='r')
    counts = np.array(tr['frequencies'],dtype='i8')
    assert len(stream)==tr['tokens']==counts.sum() and counts.shape==(10000,)
    return stream,counts


def verdict(values):
    assert values.keys()==KNOWN.keys()
    checks={k:bool(np.allclose(values[k],v,rtol=0,atol=1e-9)) for k,v in KNOWN.items()}
    return dict(post_hoc=True,observed=values,checks=checks,
                decision='success' if all(checks.values()) else 'negative')
