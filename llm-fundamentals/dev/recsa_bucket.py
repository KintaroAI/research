"""F587. Carry only credit across jobs. Frozen local requests and protected posteriors."""
from pathlib import Path
import sys
import subprocess
import numpy as np

from recsa_bucket_policy import PERIODS,eq,workload,returns,crop,intervals,prefix,decision
from recsa_changeprice_model import deploy,RULES
from recsa_changeprice_score import forecast
from recsa_echo_index import compile_cpp,CODE
from recsa_mining import save
from subword_common import HERE,digest,load,observations,write
from test_recsa_bucket import budget,criteria

SPEC = HERE.parent/'tasks/00575-recsa-bucket.json'
FILES = ('recsa_bucket recsa_bucket_policy test_recsa_bucket audit587 recsa_changeprice_model '
         'recsa_changeprice_score recsa_echo_index recsa_nested_mix recsa_mining '
         'recsa_selective_gate recsa_defer_data recsa_lookback_policy subword_common '
         'recsa_alarm_data recsa_changeprice_data audit257 audit569 audit574').split()
PAIR = ('Interrupted','Removed')
TAGS = (*PAIR,'Intact')
FIELDS = ('phase end Local Local96 Local32 Local512 History_calls V96 V512 Tree FullVotes '
          'Anchor Original OriginalCalls Detect DetectCalls Never NeverCalls').split()


def inputs(root):
    archive = root/'exp_00584/001_transfergate'
    setup = load(archive/'setup.json')
    report = load(archive/'verified.json')
    assert report==load(archive/'scores.json') and report['setup']==digest(archive/'setup.json')
    fit = root/'exp_00582/001_changeprice'
    assert setup['f582']==digest(fit/'verified.json')
    assert setup['fit']==digest(fit/'fit.npz')
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert digest(CODE)==setup['cpp']
    signals = dict(np.load(fit/'fit.npz'))
    thresholds = load(fit/'verified.json')['budget']['threshold']
    eq(signals.pop('cuts'),[thresholds[k] for k in RULES])
    code = {k:digest(HERE/(k+'.py')) for k in FILES}
    for k in code.keys()&setup['code'].keys():
        assert code[k]==setup['code'][k]
    cfg = dict(spec_sha256=digest(SPEC),code=code,cpp=digest(CODE),
               compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
               f584=digest(archive/'verified.json'),f582=setup['f582'],fit=setup['fit'])
    assert cfg['compiler']==setup['compiler']
    bank = {}
    for tag in TAGS:
        path = archive/(tag+'.npz')
        assert digest(path)==report['files'][tag]
        with np.load(path) as raw:
            bank[tag] = {k:raw[k] for k in FIELDS}
    return cfg,report,bank,signals,thresholds


def ref(r):
    return crop(r['Never']-r['Original'],r['phase']).mean(1)


def qualify(lib,report,bank,signals,thresholds):
    rng = np.random.default_rng(5841)
    phase = np.concatenate([rng.permutation(384) for _ in range(6)])
    for tag,r in bank.items():
        eq(r['phase'],phase)
        eq(r['end'],512)
        # Recover every permission before occluding any requested read.
        lead = (r['V96']-r['V512']).sum(1,keepdims=True)
        hist = (r['Local96']-r['Local512']).reshape(-1,4,32).sum(2)
        original = np.c_[lead,hist[:,:-1]].cumsum(1)<4
        eq(original,r['History_calls'])
        eq(original.reshape(-1,16),r['OriginalCalls'])
        gates,_ = deploy(r,signals,thresholds)
        eq(gates['Detect'],r['DetectCalls'])
        assert not (r['DetectCalls']&~r['OriginalCalls']).any()
        for key in ('Original','Detect','Never'):
            actual = forecast(lib,r,key,r[key+'Calls'])
            eq(actual,r[key])
        # Denied prices cannot leak into a downstream mixture.
        altered = r['Tree'].copy().reshape(-1,32)
        altered[~r['DetectCalls'].ravel()] = np.nan
        prices = forecast(lib,r|dict(Tree=altered.reshape(r['Tree'].shape)),'Check',r['DetectCalls'])
        eq(prices,r['Detect'])
        print('F587 recovered local gates and three archived forecasts',tag,flush=True)
    x,y = [bank[name] for name in PAIR]
    for key in ('OriginalCalls','DetectCalls','Local512','Local96','Local32','V96','V512'):
        eq(x[key],y[key])
    net = ref(x)-ref(y)
    assert net.mean()>=.005
    np.testing.assert_allclose(net.mean(),report['cases']['Original']['ci']['specific'][0],
                               rtol=0.,atol=1.e-12)
    return float(net.mean())


def evaluate(lib,n,bank,report):
    a,b,c = [bank[k] for k in TAGS]
    allow,arms = workload(n,a,c)
    # Rebuild the counterfactual gates, including all neighboring intact jobs.
    permissions,control = workload(n,b,c)
    eq(allow,permissions)
    reference = ref(a)-ref(b)
    record,table = {},{}
    for name,mask in arms.items():
        eq(mask,control[name])
        use = returns(mask)
        limited = prefix(mask,allow)
        record[name+'Calls'] = mask
        changes = []
        for tag in PAIR:
            r = bank[tag]
            z = forecast(lib,r,name,use)
            if name=='Detect':
                eq(z,r['Detect'])
            assert np.max((z-r['Anchor']).cumsum(1))<=-np.log2(.95)+1.e-8
            active = crop(z,r['phase'])
            record[name+tag] = active
            changes.append((crop(r['Never'],r['phase'])-active).mean(1))
        ci = intervals(*changes,reference)
        if name=='Detect':
            prior = report['cases']['Detect']['ci']
            for k,v in ci.items():
                np.testing.assert_allclose(v,prior[k],rtol=0.,atol=1.e-10)
        table[name] = dict(calls=int(mask.sum()),available=int(allow.sum()),
                          returns=int(use.sum()),prefix=limited,ci=ci,decision=decision(ci,limited))
        print(n,name,table[name]['decision'],table[name]['calls'],ci['specific'],flush=True)
    return record,table


def main(mode,out,root):
    assert __debug__ and mode in ('preflight','run','verify')
    cfg,report,bank,model,limits = inputs(root)
    lib = compile_cpp()
    path = out/'setup.json'
    verify = mode=='verify'
    if mode!='run':
        cfg['original_net'] = qualify(lib,report,bank,model,limits)
        cfg['observations'] = observations(SPEC,dict(archives=(0,3),clocks=(0,2304),frozen=(0,3),
                            replay=(0,3),budget=(0,budget()),criteria=(0,criteria())))
        if mode=='preflight':
            out.mkdir(parents=True,exist_ok=True)
            write(path,cfg)
            print('F587 qualification',cfg['observations'],flush=True)
            return
    previous = load(path)
    assert all(previous[k]==v for k,v in cfg.items()) and all(v['value']==0 for v in previous['observations'])
    doc = dict(setup=digest(path),cases={},files={})
    for n in PERIODS:
        data,stats = evaluate(lib,n,bank,report)
        doc['cases'][str(n)] = stats
        doc['files'][str(n)] = save(out/('p'+str(n)+'.npz'),data,verify)
    if verify:
        assert doc==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),doc)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
