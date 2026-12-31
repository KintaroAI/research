"""F585. Keep F579 and F582 evidence isolated from timed policy inputs."""
import numpy as np
from recsa_echo_index import CODE
from subword_common import HERE,load,digest,fingerprint

SPEC = HERE.parent/'tasks/00573-recsa-changeclock.json'
PINS = {'exp_00579/001_permute':'ecb2c03094a880e46afbb5baf9a26c4284c4c16cead7d9866c34fbe4fcb7afd5',
        'exp_00582/001_changeprice':'fefc5ae64e049acb4e3448b008706d9f056802dda506269d86338bb87d2803e9'}
NEW = ('recsa_changeclock','recsa_changeclock_path','recsa_changeclock_data',
       'test_recsa_changeclock','recsa_stream_bench','audit585')
eq = np.testing.assert_array_equal
BASE = ('Local32','Local96','Local512','Local','V96','V512','FullVotes','NearVotes','Anchor')


def bind(root,cfg):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    paths = []
    for key,h in PINS.items():
        folder = root/key
        rec = load(folder/'verified.json')
        assert digest(folder/'verified.json')==digest(folder/'scores.json')==h
        assert digest(folder/'setup.json')==rec['setup']
        source = load(folder/'setup.json')
        assert digest(CODE)==source['cpp']
        for name,sha in source['code'].items():
            assert digest(HERE/(name+'.py'))==sha
            cfg['code'][name]=sha
        for name,sha in rec['files'].items():
            if name!='Removed':
                assert digest(folder/(name+'.npz'))==sha
        if not paths:
            for k in ('stream','locator','reader','source','device','torch'):
                assert source[k]==cfg[k]
        paths.append(folder)
    cfg.update(spec_sha256=digest(SPEC),archives=PINS,cpp=digest(CODE))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in NEW})
    return paths


def sample():
    return np.random.default_rng(5851).choice(1536,64,replace=False)


def anchors(paths,tag,ix):
    with np.load(paths[0]/(tag+'.npz')) as a,np.load(paths[1]/(tag+'.npz')) as b:
        early = (*BASE,'Tree','address','work','key_hash','Original','Never')
        late = ('Detect','Peak','OriginalCalls','NeverCalls','DetectCalls','PeakCalls')
        return {k:y.reshape(1536,-1)[ix] for k,y in
                [(k,a[k]) for k in early]+[(k,b[k]) for k in late]}


def check_common(ref,r):
    worst = 0.
    for k in BASE:
        actual = r[k].reshape(ref[k].shape)
        worst = max(worst,close(actual,ref[k]))
    return worst


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=2.e-11,equal_nan=False)
    return float(abs(x-y).max(initial=0))


def check(arm,z,ref):
    use = ref[arm+'Calls']
    eq(z['calls'],use)
    eq(z['address'],ref['address'][use])
    eq(z['work'],ref['work'][use])
    n = int(use.sum())
    eq(z['capacity'],[n,(n+127)//128*128,(n+31)//32*32])
    assert (n==0)==(arm=='Never')
    err = close(z['tree'],ref['Tree'].reshape(len(use),16,32)[use])
    err = max(err,close(z['cost'],ref[arm]))
    return err


def trace(z):
    return {k:fingerprint(v) for k,v in z.items()}


def classify(ratios):
    return 'success' if ratios['Intact']<=.95 and ratios['Interrupted']<=1.02 else 'negative'


def summarize(log):
    out = {}
    for tag,t in log['timing'].items():
        g = t['rounds']
        assert len(g)==8
        common = np.array([x['common'] for x in g])
        out[tag] = dict(common=np.median(common,0).tolist(),common_total=float(np.median(common.sum(1))))
        total = {}
        for k in ('Original','Peak','Detect','Never'):
            v = np.array([x[k]['seconds'] for x in g])
            total[k] = common.sum(1)+v.sum(1)
            ratio = total[k]/total['Original']
            def stats(x):
                return np.percentile(x,[0,50,100]).tolist()
            out[tag][k] = dict(stages=np.median(v,0).tolist(),extra=stats(v.sum(1)),
                              total=stats(total[k]),ratio=stats(ratio),capacity=g[0][k]['capacity'])
    choices = {k:classify({t:z[k]['ratio'][1] for t,z in out.items()}) for k in ('Detect','Peak')}
    return dict(table=out,decision=choices['Detect'],peak=choices['Peak'])
