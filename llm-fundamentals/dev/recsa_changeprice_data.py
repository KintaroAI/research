"""F582. Bind the clocks, reserve a chronological gap and expose fitting prices only."""
import subprocess
import numpy as np

from recsa_alarm_data import OLD
from recsa_echo_index import CODE
from subword_common import HERE,digest,load

SPEC = HERE.parent/'tasks/00570-recsa-changeprice.json'
PINS = {
    564:('phase','a71fd516ff462b46e3bff0f415675cc158d9ae27d311c0014fae8fbce62c3fef'),
    567:('tape','b75969d688743c9b73763ca5ac4ad557a2644ff8450aff64cebe6ab385e4d457'),
    575:('defer','1da951e9d52a594d81e10f7e61f6efa0b494d2a126fc0cf6b5007ae4e722ee32'),
    579:('permute','ecb2c03094a880e46afbb5baf9a26c4284c4c16cead7d9866c34fbe4fcb7afd5'),
    581:('alarm','e4a8f08dc5a15d6b4b2e6fad9f81dd6e5aa0a3107d2544a9b2c732d2892bdfeb')}
FILES = ('recsa_changeprice recsa_changeprice_data recsa_changeprice_model recsa_changeprice_score '
         'test_recsa_changeprice audit582 audit582_model recsa_selective_gate').split()
PRICES = ('Local','Local512','Local96','Local32','V512','V96','History_calls')
CONTROLS = (*OLD,'Suffix','Lower','HalfBit')
eq = np.testing.assert_array_equal


def bind(root):
    paths,archives = {},{}
    for n,(slug,expected) in PINS.items():
        p = paths[n] = root/f'exp_{n:05d}/001_{slug}'
        doc = load(p/'verified.json')
        assert digest(p/'verified.json')==expected and doc==load(p/'scores.json')
        assert doc['setup']==digest(p/'setup.json')
        for tag,h in doc['files'].items():
            assert digest(p/(tag+'.npz'))==h
        archives[str(n)] = expected
    cfg = load(paths[581]/'setup.json')
    code = cfg['code'].copy()
    for k,v in code.items():
        assert digest(HERE/(k+'.py'))==v
    code.update({k:digest(HERE/(k+'.py')) for k in FILES})
    assert cfg['f579']==archives['579'] and cfg['cpp']==digest(CODE)
    old = load(paths[579]/'setup.json')
    assert old['f567']==archives['567'] and old['f575']==archives['575']
    assert old['stream']==digest(root/'exp_00257/001_corpus/report.bin')
    assert load(paths[575]/'setup.json')['f564']==archives['564']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    # F567 uses reporting positions [32768,1081344). Its 32-window gap
    # excludes even the histories of the following calibration examples.
    endfit = 32768+992*512
    startcal = 32768+1024*512-15873
    endcal = 32768+2048*512
    pilot = 1146880-32*512-15873-128
    assert endfit<startcal<endcal<pilot
    text = np.fromfile(root/'exp_00257/001_corpus/report.bin',dtype='<u2')
    with np.load(paths[567]/'Stories.npz') as f:
        eq(f['target'].ravel(),text[32768:endcal])
    with np.load(paths[579]/'Intact.npz') as f:
        eq(f['target'].ravel(),text[1146880:1146880+1536*512])
    return paths,dict(spec_sha256=digest(SPEC),archives=archives,code=code,cpp=cfg['cpp'],
                      compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
                      numpy=np.__version__,report=old['stream'],
                      gaps=[startcal-endfit,pilot-endcal])


def early(paths):
    rows = {}
    for tag in ('Interrupted','Intact','Stories'):
        p = paths[567 if tag=='Stories' else 564]
        with np.load(p/(tag+'.npz')) as f:
            r = {k:f[k] for k in PRICES}
            assert r['Local512'].size==2048*512
            if tag!='Stories':
                r.update(end=f['end'],left=f['left'])
                assert (r['left']>=160).all() and (r['left']<=224).all()
                assert r['end'].min()==384 and r['end'].max()==511
        with np.load(paths[575]/(tag+'.npz')) as f:
            r['original'],r['four'] = f['OriginalCalls'],f['FourCalls']
        rows[tag] = r
    eq(rows['Interrupted']['end'],rows['Intact']['end'])
    eq(rows['Interrupted']['left'],rows['Intact']['left'])
    return rows


def panel(paths,tag,n=1536):
    with np.load(paths[579]/(tag+'.npz')) as f:
        r = {k:f[k][:4*n] for k in (*PRICES,'Tree')}
        r.update({k:f[k][:n] for k in ('FullVotes','Anchor','phase','address',*OLD,
                                        *(x+'Calls' for x in OLD))})
    with np.load(paths[581]/(tag+'.npz')) as f:
        ctrl = {k:f[k][:n] for k in ('Suffix',*(x+'Calls' for x in CONTROLS),
                                      *('mean'+x for x in CONTROLS))}
    return r,ctrl
