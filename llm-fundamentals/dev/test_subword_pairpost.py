"""F481. Hand cases, direct incidence, work bounds and independent aggregation."""
from copy import deepcopy
from itertools import combinations
from collections import defaultdict

import numpy as np

import audit481
import pairpost_index as ix
import pairpost_score as probe
import posting_budget as base

eq = np.testing.assert_array_equal


def incidence():
    tags = np.full((16,8),base.PAD,'u2')
    tags[:12,:2] = [2,1]
    tags[[12,13],:2] = [1,3]
    tags[14,:2] = [4,2]
    tags[15,0] = 1
    tags[12,2] = 2
    letters = np.arange(10000)>0
    weight = np.ones(10000)
    weight[3] = 5
    pairs = ix.build(tags)
    one = base.sparse(tags)
    ref = defaultdict(list)
    for j,row in enumerate(tags):
        for pair in combinations(sorted(int(x) for x in row if x!=base.PAD),2):
            ref[pair].append(j)
    eq(pairs['col'],[2,3,3,4])
    eq(pairs['ptr'],[0,13,15,16,17])
    for i,(a,b) in enumerate(sorted(ref)):
        assert pairs['rows'][a]<=i<pairs['rows'][a+1]
        eq(pairs['slots'][pairs['ptr'][i]:pairs['ptr'][i+1]],ref[a,b])
    space = ix.footprint(tags,pairs,one)
    assert space==audit481.unpack(pairs,tags,one)
    assert space['pair']==40008+24+4*17+16*16
    z = ix.Search(tags,weight,letters,pairs,one)
    plain = np.zeros(32,'u2')
    plain[:5] = [1,1,2,3,5]
    packet = z.probe(plain)
    assert packet[2]==[4,6,3,6,7,6]
    top,seen,cost = z.query(packet,'Pair',1)
    eq(seen,[12])
    eq(top,[12,0,1,2,3,4,5,6])
    assert cost[-2]==6+7+6+1+8
    assert cost[-1]==(6+6+1)*4+2*(7+8)
    only = np.zeros(32,'u2')
    only[:2] = [1,2]
    _,sample,_ = z.query(z.probe(only),'Pair',3)
    eq(sample,[2,6,10])
    single = np.full(32,1,'u2')
    eq(z.query(z.probe(single),'Pair',32)[0],np.arange(8))
    assert len(z.query(z.probe(single),'Hybrid',32)[1])==15
    # Same observed prefix and unrelated future produce identical choices.
    view = np.r_[plain,single]
    view[32:] = 7
    assert z.probe(view[:32])==packet
    for text in (plain,only,single,np.zeros(32,'u2'),np.full(32,9,'u2')):
        terms = sorted(set(map(int,text))-{0})
        audit = audit481.candidates(terms,weight,pairs)
        vec = np.zeros(65536)
        vec[terms] = weight[terms]
        for arm,factor in ix.METHODS.items():
            top,seen,work = z.query(z.probe(text),arm,factor*4)
            expected,touched,bill = audit481.check(arm,audit,terms,vec,tags,one,12)
            eq(expected,top)
            assert touched==(12 in seen)
            eq(work,bill)
            assert work[8]<=factor*4 and work[10]<=factor*32
    blank = ix.build(np.full_like(tags,base.PAD))
    assert len(blank['slots'])==len(blank['col'])==0


def aggregation():
    spaces = [dict(pair=400,singleton=100)]*2
    banks = []
    for b in (0,1):
        target = np.where(np.arange(1536)//768==b,9,-1)
        rows = dict(truth=target,shared=np.where(target>=0,2,-1))
        for name in probe.ARM:
            top = np.tile(np.arange(8),(1536,1))
            ok = (target>=0)&(np.arange(1536)%2==0)
            if name=='Rescore32':
                ok &= np.arange(1536)%4==0
            top[ok,-1] = 9
            rows[name+'Top'] = top
            if name in ix.METHODS:
                work = np.zeros((1536,len(ix.FIELDS)),int)
                work[:,-2] = 400
                rows[name+'Touched'] = ok
            else:
                work = np.zeros((1536,8),int)
                work[:,0] = 1000
                work[:,4] = ok
            rows[name+'Work'] = work
        banks.append(rows)
    report = probe.assess(banks,spaces)
    audit481.counts(banks,report)
    assert report['decision']==dict(perfect='success',practical='success',cost='success',
                                    storage=True,traffic=True)
    for label in ('memory','traffic','retention','bank','interval'):
        arms,ci,space = deepcopy((report['rows'],report['ci'],spaces))
        if label=='memory':
            space[0]['pair'] += 1
        if label=='traffic':
            arms['Pair']['absent']['probes'] = 500
        if label=='retention':
            arms['Pair'].update(retained=729,lost=39)
        if label=='bank':
            arms['Pair']['banks'][0] = 192
        if label=='interval':
            ci['individual'][1] = .9
        decision = probe.guards(arms,ci,space)
        assert decision==audit481.decision(arms,ci,space)
        if label in ('memory','traffic'):
            assert decision['cost']=='negative'
        else:
            assert decision['practical']==('inconclusive' if label=='interval' else 'negative')


def fixtures():
    incidence()
    aggregation()


if __name__=='__main__':
    fixtures()
    print('Passed pair incidence, controls, costs, paired tests and guards')
