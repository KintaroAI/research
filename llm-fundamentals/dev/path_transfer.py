"""F242. Paired accuracy of four paths on new names hidden in the Recent cover."""
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

import audit242
from crossed_graph import digest,write
import path_fidelity as fidelity

search,deep,tree,shift = fidelity.search,fidelity.deep,fidelity.tree,fidelity.shift
frozen,scatter,corpus = deep.frozen,deep.scatter,deep.corpus
SPEC = frozen.HERE.parent/'tasks/00230-path-transfer.json'
F239 = 'b715c59bec8628a13e099ccc13c111268a4c9a7607311f38e05d4f1739ae1efc'
PAGES = (32,33,34,35,36,37,38,46,50,52,53,54,58,60,61,62)
ARMS = ('Base','Key4','Shift4','Key32','Full')
T = 8192


def bind(cache,archive,prior,base,source,control):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta,report = deep.inputs(cache,archive,prior,base)
    assert digest(source/'setup.json')==fidelity.F235
    assert digest(control/'verified.json')==F239
    raw = frozen.load(control/'verified.json')
    assert raw['setup']==digest(control/'setup.json')
    old = frozen.load(control/'setup.json')
    assert old['source']==fidelity.F235 and old['weights']==meta['weights']
    assert old['code']==frozen.sources(*old['code'])
    assert shift.admitted(frozen.load(fidelity.SPEC),old['observations'])
    meta['code'].update(old['code'])
    meta['code'].update(frozen.sources('path_transfer','audit242','path_fidelity','audit239'))
    meta.update(spec_sha256=digest(SPEC),gpu='NVIDIA GeForce RTX 4090',f235=fidelity.F235,f239=F239)
    return meta,report


def size(eligible):
    if eligible<136:
        raise ValueError('Insufficient unseen stories')
    return 256 if eligible>=264 else 128


def select(archive,prior,base,source):
    """Use F235's reserved corpus and pin every opened shard before inspecting examples."""
    old = frozen.load(source/'setup.json')
    docs = []
    for folder in (prior,base,source):
        info = frozen.load(folder/'setup.json')
        docs.extend(info['rows']+info['pilot'])
    seen = {bytes.fromhex(r['doc']) for r in docs}
    templates = {r['template'] for r in docs}
    locked = old['selection']['excluded']
    assert sorted(locked)==[f'data{i:02d}.json' for i in (*range(25),49)]
    assert all(h==locked[k] for k,h in frozen.load(archive/'setup.json')['corpus']['shards'].items())
    for key,h in sorted(locked.items()):
        raw = (corpus.BASE/key).read_bytes()
        assert sha256(raw).hexdigest()==h
        seen.update(corpus.canonical(item['story']) for item in json.loads(raw))
    reserved = len(seen)
    print('Excluded',reserved,'canonical documents',flush=True)
    chosen,texts,opened = [],[],{}
    assert deep.names.probe.T==deep.names.audit.WIDTH==2048
    for shard in range(25,49):
        key = f'data{shard}.json'
        raw = (corpus.BASE/key).read_bytes()
        opened[key] = sha256(raw).hexdigest()
        assert opened[key]==old['selection']['shards'][key]
        for i,item in enumerate(json.loads(raw)):
            text = item['story'].strip()
            if len(text.encode())<806:
                continue
            doc = corpus.canonical(text)
            if doc in seen:
                continue
            seen.add(doc)
            r = max(deep.names.probe.proposals(text),key=lambda x:x['gap'],default=None)
            if r is None or not 800<=r['gap']<=1279 or r['template'] in templates:
                continue
            assert deep.names.audit.candidate(text)=={**r,'pair':list(r['pair'])}
            templates.add(r['template'])
            chosen.append(dict(r,shard=key,index=i,doc=doc.hex()))
            texts.append(text)
            if len(chosen)==264:
                break
        print(key,len(chosen),'eligible so far',flush=True)
        if len(chosen)==264:
            break
    n = size(len(chosen))
    return chosen[:n+8],texts[:n+8],dict(eligible=len(chosen),n=n,reserved=reserved,opened=opened)


def place(chosen,report):
    n = len(chosen)-8
    assert n in (128,256)
    rng = np.random.default_rng(242)
    pages = np.r_[rng.permutation(np.repeat(PAGES,n//16)),PAGES[::2]]
    rows = []
    for i,(r,page) in enumerate(zip(chosen,pages,strict=True)):
        offset = int(rng.integers(0,min(124,r['gap']-769)+1))
        target = int(page)*128+offset+1
        start = target-r['target']
        assert start>=2
        index = i if i<n else 288+i-n
        lo = index*T
        prefix = report[lo:lo+start-2].lower()
        counts = [len(re.findall(rb'\b'+name.lower().encode()+rb'\b',prefix)) for name in r['pair']]
        rows.append(dict(r,page=int(page),offset=offset,first=start+r['first'],target=target,
                         report_row=index,start=start,prefix_counts=counts))
    return rows


def prepare(out,meta,report,archive,prior,base,source):
    chosen,texts,selection = select(archive,prior,base,source)
    rows = place(chosen,report)
    # F235 packs exactly these four candidate contexts. Replace only its placement assertions.
    with patch.object(deep.audit235,'prompts',audit242.prompts):
        tokens = deep.pack(rows,texts,report)
    for key,part in [('stream',tokens[:-8]),('pilot_stream',tokens[-8:])]:
        part.tofile(out/(key+'.bin'))
        meta[key] = sha256(part).hexdigest()
    widths = [audit242.coverage(r,search.path.ranges) for r in rows]
    write(out/'cases.json',dict(**meta,selection=selection,rows=rows[:-8],pilot=rows[-8:],widths=widths))
    print('Prepared',len(rows)-8,'stories and eight pilots',meta['stream'],flush=True)


def dispatch(model,x,bank,hints,checks=None):
    """Only attention scores and archive addresses are visible to the reader."""
    splits = None
    for arm in ARMS:
        y,a,l = fidelity.shifted4(bank) if arm=='Shift4' else bank.read(arm)
        if arm=='Key4':
            splits = (l>=0).sum(1)
        if arm=='Shift4':
            other = (l>=0).sum(1)
            if checks is not None:
                checks['cost'].extend((splits!=other).tolist())
            assert torch.equal(splits,other)
        yield arm,search.path.logits(model,x,y),y,a,l


@contextmanager
def policies():
    """Reuse F236's per-byte read and coverage recount with F239's four-path control."""
    original = search.metrics
    def metrics(bank,a,l,hints,arm):
        return original(bank,a,l,hints,'Key4' if arm=='Shift4' else arm)
    with patch.multiple(search,ARMS=ARMS,per_query=dispatch,metrics=metrics):
        yield


def stats(raw,rows):
    return scatter.group(rows,np.asarray(raw))


def pilots(m,rows,ids,checks):
    with patch.object(search,'per_query',partial(dispatch,checks=checks)):
        raw,cost = search.evaluate(m,rows,ids,check=checks)
    verify,_ = search.evaluate(m,rows,ids,verify=True)
    for arm in ARMS:
        checks['audit'].extend(abs(raw[arm]-verify[arm]).ravel())
    for k in ('splits','padded','dots','live'):
        assert cost['Key4'][k]==cost['Shift4'][k]
    future,visible = search.check_future(m,rows[0],ids[0,0,0])
    checks['future'].extend(future)
    checks['visible'].append(visible)
    for arm in ('Base','Full'):
        if arm=='Full':
            layer = m.layers[-1]
            layer.forward = MethodType(tree.fold.crossed.Layer.forward,layer)
        ref = scatter.score(m,rows,ids,True)
        checks[arm.lower()].extend(abs(raw[arm]-ref).ravel())


def preflight(out,archive,info,cases,pilot):
    rows,ids = cases
    facts = defaultdict(list)
    for r,expected in zip(rows+pilot[0],info['widths'],strict=True):
        actual = audit242.coverage(r,search.path.ranges)
        facts['hidden'].append(int(actual!=expected))
    # Each packed variant already passed a source-level check in prepare.
    for records,x in (cases,pilot):
        for r,tokens in zip(records,x.numpy(),strict=True):
            for j,name in enumerate(r['pair']):
                for k,ans in enumerate(r['pair']):
                    a,b = r['first'],r['target']
                    buf = tokens[j,k].tobytes()
                    facts['inputs'].append(int(buf[a:a+len(name)]!=name.encode() or
                                               buf[b:b+len(ans)]!=ans.encode() or any(buf[b+len(ans):])))
    # Test each row independently so the admission count refers to stories.
    for r in rows:
        good,wrong,fixed = deep.names.probe.controls([r])
        facts['oracle'].append(int((good['both'],wrong['reversed'],fixed['both'])!=(1,1,0)))
    dense = {}
    for s in deep.SEEDS:
        m = frozen.frozen(archive,int(s))
        values = scatter.score(m,rows,ids)
        rec = dense[s] = dict(stats(values,rows),scores=values.tolist())
        facts['dense'].append(rec['both']/len(rows))
        facts['median'].append(rec['median'])
        print(s,'Dense',rec['both'],rec['median'],flush=True)
        pilots(tree.install(m,'Recent'),*pilot,facts)
        del m
    facts['direct'] = facts.pop('row')
    assert not any(facts.pop('layout'))
    obs = shift.observations(frozen.load(SPEC),facts)
    write(out/'dense.json',dense)
    write(out/'setup.json',dict(**info,dense=digest(out/'dense.json'),observations=obs))
    print('Admission',obs,flush=True)


def analyze(rows,raw,costs):
    n = len(rows)
    draws = np.random.default_rng(242).integers(0,n,(5000,n))
    short = np.asarray([r['gap']<1024 for r in rows])
    records = {}
    for arm,score in raw.items():
        rec = records[arm] = dict(stats(score,rows),scores=score.tolist())
        rec['vs'] = {b:shift.paired(score,raw[b],draws) for b in ('Dense','Base','Shift4','Full')}
        for k,keep in (('short',short),('long',~short)):
            rec[k] = stats(score[keep],[r for r,y in zip(rows,keep) if y])
        if arm!='Dense':
            rec['cost'] = costs[arm]
    for field in ('splits','padded','dots','live'):
        assert costs['Key4'][field]==costs['Shift4'][field]
    key = records['Key4']
    passed = (key['median']>0 and 5*key['both']>=4*records['Dense']['both']
              and all(key['vs'][a]['gain']>=.05 and key['vs'][a]['ci'][0]>0
                      for a in ('Base','Shift4')))
    return records,bool(passed)


@torch.inference_mode()
def main(mode,out,cache,archive,prior,base,source,control):
    if not __debug__:
        raise RuntimeError('Verification must be enabled')
    out.mkdir(parents=True,exist_ok=True)
    meta,report = bind(cache,archive,prior,base,source,control)
    if mode=='prepare':
        return prepare(out,meta,report,archive,prior,base,source)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==meta['gpu']
    assert torch.get_float32_matmul_precision()=='highest'
    info = frozen.load(out/'cases.json')
    assert all(info[k]==v for k,v in meta.items())
    info.update(cases=digest(out/'cases.json'))
    cases,pilot = deep._read(out,info),deep._read(out,info,True)
    if mode=='preflight':
        return preflight(out,archive,info,cases,pilot)
    setup = frozen.load(out/'setup.json')
    assert all(setup[k]==v for k,v in info.items()) and setup['dense']==digest(out/'dense.json')
    admitted = shift.admitted(frozen.load(SPEC),setup['observations'])
    assert mode in ('run','verify','check_control') and admitted==(mode!='check_control')
    dense = frozen.load(out/'dense.json')
    verify = mode!='run'
    saved = frozen.load(out/'scores.json') if mode=='verify' else None
    results,passed = {},{}
    for s in deep.SEEDS:
        m = frozen.frozen(archive,int(s))
        exact = np.array(dense[s]['scores'])
        if verify:
            np.testing.assert_allclose(exact,scatter.score(m,*cases,independent=True),atol=1e-6,rtol=0)
        if mode=='check_control':
            audit242.recount(exact,dense[s])
            continue
        raw,cost = search.evaluate(tree.install(m,'Recent'),*cases,verify=verify)
        raw['Dense'] = exact
        if verify:
            for arm,scores in raw.items():
                recorded = saved['results'][s][arm]['scores']
                np.testing.assert_allclose(scores,recorded,atol=1e-6,rtol=0)
                raw[arm] = np.array(recorded)
        results[s],passed[s] = analyze(cases[0],raw,cost)
        print(s,{k:r['both'] for k,r in results[s].items()},passed[s],flush=True)
        del m
    if mode=='check_control':
        write(out/'dense_audit.json',dict(setup=digest(out/'setup.json'),decision='blocked'))
        print('Dense reproduced on failed setup')
        return
    data = dict(setup=digest(out/'setup.json'),results=results,passed=passed,
                decision='success' if all(passed.values()) else 'negative')
    if verify:
        assert data==saved
        write(out/'audit.json',audit242.check(out))
    write(out/('verified.json' if verify else 'scores.json'),data)
    print(mode,data['decision'],flush=True)


if __name__=='__main__':
    with policies():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
