"""F305 CPU fixtures for scoring, reversible actions, provenance and replay. No fitted models."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit305 as audit
import handoff_panel as cases
import roundtrip_score as score

eq = np.testing.assert_array_equal


def controls():
    """Fast planted trajectories and decision boundaries, also used during admission."""
    # Identity, immediate wrong fixed point, period two, period two after two
    # transient steps, unresolved, and another distinct wrong fixed point.
    series = np.array([[0,0,0,0,0,0],[1,2,2,2,2,2],[3,4,3,4,3,4],
                       [5,6,7,8,7,8],[9,10,11,12,13,14],[15,16,16,16,16,16]],dtype='<u2').T
    x = np.zeros((6,6,64),dtype='<u2')
    x[:,:,0] = series
    packets = x[:-1].copy().view('u1')
    assert score.deterministic([(x,packets)])==dict(inputs=16,packets=16)
    records = score.recurrence(x)
    eq(records,[[0,1],[1,1],[0,2],[2,2],[-1,0],[1,1]])
    assert score.cycle_counts(records,5,5)==dict(
        correct_fixed=1,wrong_fixed=2,wrong_among_misses=.4,cycle=2,unresolved=1,
        periods=[0,3,2,0,0,0],transients=[2,2,1,0,0])
    assert score.cycle_counts(records,3,5)['unresolved']==2
    assert score.cycle_counts(records[:1],5,0)['wrong_among_misses'] is None
    assert score.occupancy(x[-1])==dict(distinct=6,max_share=1/6)
    # A many-to-one transition is different from six separate fixed points.
    collapse = np.zeros_like(x)
    collapse[0] = x[0]
    p = np.zeros((5,6,96),dtype='u1')
    assert score.deterministic([(collapse,p)])==dict(inputs=6,packets=1)
    spread = score.distribution(collapse[0],collapse[1],p[0])
    assert spread['merged_sources']==6 and spread['texts']==spread['roots']==dict(distinct=1,max_share=1.)
    assert spread['entropy']==0 and spread['replacements']==[[0,5]]
    assert score.cycle_counts(score.recurrence(collapse),2,5)['wrong_fixed']==5
    # All five transition types, including restoration after a later loss.
    seq = np.array([[[1,2,3,4,5,2]],[[1,2,8,9,7,2]],[[1,8,3,9,6,2]],[[1,2,3,9,6,2]]],dtype='<u2')
    assert score.change(seq[1],seq[2],seq[0])==dict(kept=2,lost=1,repaired=1,wrong_same=1,wrong_switched=1)
    first = score.first_error(seq)
    eq(first,[[0,2,1,1,1,0]])
    assert score.positions(seq[0],seq[2],first,2)==dict(intact=2,restored=1,wrong=3,erased=2,elsewhere=1)
    assert score.positions(seq[0],seq[3],first,3)==dict(intact=2,restored=2,wrong=2,erased=2,elsewhere=0)
    assert (first>1).sum()==1 and not ((seq[1]==seq[0])&(seq[3]!=seq[0])).any()
    # Endpoint, donor, upper bound, point damage and concentration each have a distinct effect.
    def gate(loss=.01,upper=.01,hit=.95,donor=.65,dominant=.05):
        return score.decision(dict(delta=loss,ci95=[0.,upper]),hit,donor,dominant)
    assert gate()['decision']=='success'
    assert gate(upper=.0101)['decision']=='inconclusive'
    assert gate(loss=.0101,upper=.0101)['decision']=='negative'
    for changes in (dict(hit=.949,donor=.1),dict(donor=.6501),dict(dominant=.0501)):
        record = gate(**changes)
        assert record['decision']=='negative' and record['drift']=='success'
    assert score.retained(np.zeros(20,bool),np.zeros(20,bool))==dict(
        initial=0,count=0,rate=None,descriptive_only=True)
    assert not score.retained(np.ones(20,bool),np.ones(20,bool))['descriptive_only']
    assert score.rate(0,0) is None


@lru_cache(maxsize=1)
def mock_panel():
    """Use the handoff grammar with invented word IDs and a simple whitespace tokenizer."""
    words = [b'.',b',',b'\xff']+[(' '+w).encode() for w in (*score.NAMES,*cases.NOUNS)]
    def split(s):
        return re.findall(rb' ?[a-zA-Z]+|[,.]',s.encode())
    for left in (0,1):
        for right in (0,1):
            for k in range(4):
                texts = cases.texts('Tim','Tom','cup','mug',left,right,k)
                for s in texts.values():
                    words.extend(split(s))
    mapping = {w:i for i,w in enumerate(dict.fromkeys(words))}
    pieces = list(mapping)
    pieces.extend([b' ['+str(i).encode()+b']' for i in range(len(pieces),10000)])
    def encode(batch):
        return [SimpleNamespace(ids=[mapping[w] for w in split(s)]) for s in batch]
    fake = SimpleNamespace(from_file=lambda _:SimpleNamespace(encode_batch_fast=encode))
    with patch.object(cases,'Tokenizer',fake),patch.object(cases,'load',return_value=[v.hex() for v in pieces]):
        panel,pieces = cases.generate(Path('.'))
    selected = score.events(panel,cases.Parser(pieces))
    return panel,pieces,selected


def hashed_packets(x):
    # A deterministic opaque test key. No model or archive is needed.
    data = b''.join(sha256(bytes(row)).digest()*3 for row in x[:-1].reshape(-1,64))
    return np.frombuffer(data,dtype='u1').reshape(-1,x.shape[1],96)


def fixtures():
    _,pieces,panel = mock_panel()
    rng = np.random.default_rng(305)
    source = rng.integers(0,10000,(2048,64),dtype='u2')
    source[:,0] = 1000+np.arange(len(source))
    source[:,1:3] = 0
    x = np.repeat(source[None],17,axis=0)
    # One fifth of the rows follows each trajectory.
    x[1:,1::5,1] = 1
    x[1::2,2::5,1] = 1
    x[1:,3::5,1] = 1
    x[2::3,3::5,2] = 1
    x[3::3,3::5,1] = 2
    x[1:,4::5,1] = np.arange(1,17)[:,None]
    x[1:,4::5,2] = np.arange(16)[:,None]
    # One merged pair, a delayed noun loss, a periodic reversal, a malformed
    # verb, and a valid replacement object on actual grammar positions.
    y = np.repeat(panel['event_ids'][None],17,axis=0)
    loc = 16*panel['event_slots']
    y[1:,0] = y[0,1]
    y[1:,2,0] = 9999
    y[2:,2,loc[2]+8] = 0
    y[1::2,4:6] = y[0,[5,4]]
    y[1:,6,loc[6]+5] = 0
    y[1:,8,loc[8]+8] = pieces.index(b' rabbit')
    raw = dict(x=x,event=y,wire=hashed_packets(x),event_wire=hashed_packets(y),
               donor=np.roll(x[-1],1024,axis=0))
    groups = score.masks(source,rng.integers(1,30000,len(pieces)),np.arange(3,27))
    return raw,dict(**panel,ids=source),groups,pieces


class TestRoundtrip(unittest.TestCase):
    def test_admission(self):
        controls()

    def test_piece_groups(self):
        self.assertEqual(list(score.NAMES),audit.PEOPLE)
        x = np.array([[5,5,4,2,1,4],[6,3,1,4,7,0]])
        f = np.array([0,1,99,100,999,1000,9999,10000])
        masks = score.masks(x,f,[0,5])
        for k,v in audit.masks(x,f,[0,5]).items():
            eq(masks[k],v)
        eq(masks['near_names'],[[0,0,1,0,0,0],[0,0,0,0,1,0]])
        eq(masks['near_rare'],[[0,1,0,0,0,0],[1,0,0,0,1,0]])
        eq(masks['near_common'],[[0]*6,[0,0,0,1,0,1]])
        self.assertEqual(score.coverage(x,masks)['names'],dict(count=3,rows=2,types=2))
        hit = x==5
        measured = score.group_rates(x,hit,~hit,masks['names'])
        self.assertEqual(measured,dict(correct=2,accuracy=2/3,macro=.5,lost=1,damage=1/3,macro_damage=.5))
        empty = score.group_rates(x,hit,~hit,np.zeros_like(x,dtype=bool))
        self.assertEqual(empty,dict(correct=0,accuracy=None,macro=None,lost=0,damage=None,macro_damage=None))

    def test_direct(self):
        x = np.arange(10048,dtype='u2').reshape(-1,64)%10000
        packed = score.pack14(x)
        self.assertEqual(packed.shape,(157,112))
        eq(x,score.unpack14(packed))
        eq(x,np.unpackbits(packed,axis=1).reshape(-1,64,14) @ (2**np.arange(13,-1,-1)))
        with self.assertRaises(AssertionError):
            score.unpack14(np.full_like(packed,255))
        with self.assertRaises(AssertionError):
            score.pack14(x+10000)

    def test_source_selection(self):
        full,pieces,selected = mock_panel()
        parser = cases.Parser(pieces)
        audit.handoff.questions(full,pieces)
        slots = selected['event_slots']
        rows = selected['event_rows']
        seq = selected['event_ids']
        eq(seq,full['p'][rows])
        args,ok = parser.fields('p',seq.reshape(len(seq),4,16)[np.arange(len(seq)),slots])
        self.assertTrue(ok.all())
        for i,(h,n,g,b,r) in enumerate(np.ndindex(12,8,2,2,2)):
            loc = (h+n+2*g+b)%4
            self.assertEqual(slots[i],loc)
            self.assertEqual(seq[i,16*loc+4],parser.actor[2*n+(r^g)])
            eq(args[i],[parser.actor[2*n+r],parser.actor[2*n+(1-r)],parser.noun[4*h+2*b+1]])
        other = seq.copy()
        other[np.arange(768),slots*16+8] = parser.actor[3]
        broken = seq.copy()
        broken[np.arange(768),slots*16+5] = parser.noun[1]
        y = np.stack([seq,seq[np.arange(768)^1],other,broken])
        flags = score.event_fields(y,slots,parser)
        eq(flags,audit.event_flags(y,slots,pieces))
        self.assertTrue(flags[0,:,0].all() and flags[1,:,2].all())
        self.assertTrue(flags[2:,:,1].all() and flags[2,:,3].all() and not flags[3,:,3].any())

    def test_full_recount(self):
        raw,panel,groups,pieces = fixtures()
        report,series,values = score.evaluate(raw,panel,groups,pieces)
        stored = json.loads(json.dumps(report,allow_nan=False,sort_keys=True))
        checks = audit.verify_arm({**raw,**series},panel,groups,pieces,stored)
        for k in checks:
            eq(values[k],checks[k])
        self.assertEqual(report['examples']['wrong_fixed']['row'],1)
        self.assertEqual(report['examples']['cycle']['row'],2)
        self.assertEqual(report['examples']['lost_event']['row'],2)
        self.assertEqual(report['examples']['first_pass_miss']['row'],0)
        self.assertEqual(report['passes']['1']['event']['arguments'],763)
        end = report['passes']['16']
        self.assertEqual(end['event']['merged'],1)
        self.assertEqual(end['event']['survival']['count'],762)
        self.assertEqual(end['event']['arguments'],764)
        self.assertEqual(end['event']['roles_only'],766)
        self.assertEqual(end['event']['pair_survival']['count'],379)
        self.assertEqual(end['cycles']['unresolved'],409)
        self.assertEqual(end['cycles']['correct_fixed'],410)
        self.assertEqual(end['cycles']['wrong_fixed'],410)
        self.assertEqual(end['cycles']['cycle'],819)
        self.assertGreater(end['damage'],end['lost']/panel['ids'].size)
        stored['moves'][1]['lost'] += 1
        with self.assertRaises(AssertionError):
            audit.verify_arm({**raw,**series},panel,groups,pieces,stored)

    def test_determinism(self):
        # Test both directions independently and across separate panels.
        x = np.arange(8,dtype='u2').reshape(2,2,2)
        p = np.array([[[0],[1]]],dtype='u1')
        self.assertEqual(score.deterministic([(x,p),(x.copy(),p.copy())]),dict(inputs=2,packets=2))
        with self.assertRaisesRegex(AssertionError,'repeated input'):
            score.deterministic([(x,p),(x,p+1)])
        with self.assertRaisesRegex(AssertionError,'Identical packet'):
            score.deterministic([(x,p),(x+8,p)])
        with self.assertRaisesRegex(AssertionError,'split'):
            score.recurrence(np.array([[[1]],[[1]],[[2]]]))

    def test_paired(self):
        values = np.arange(2048)%65/64
        a = dict(accuracy=values,damage=1-values)
        b = dict(accuracy=values[::-1],damage=1-values[::-1])
        paired = score.comparisons(dict(Mean=a,Hybrid=b,Edges=b))
        self.assertEqual(set(paired),{'Hybrid-Mean','Edges-Mean','Edges-Hybrid'})
        self.assertEqual(paired['Hybrid-Mean']['accuracy'],audit.interval(values[::-1]-values))
        self.assertEqual(paired['Edges-Hybrid']['damage'],dict(delta=0.,ci95=[0.,0.]))

    def test_driver(self):
        import subword_roundtrip as run
        _,pieces,events = mock_panel()
        run.calibration(events,pieces,device='cpu')
        class Toy:
            width = 128
            def write(self,source):
                self.active = source
                return source.view('u1').copy()
            def open(self,packet):
                assert not self.active.any()
                return packet.view('<u2')+1
        obj = Toy()
        ids = np.arange(32*64,dtype='<u2').reshape(-1,64)
        x,w = run.iterate(obj,ids,16)
        self.assertEqual(ids[0,0],0)
        eq(x,ids+np.arange(17)[:,None,None])
        eq(x[:-1],w.view('<u2'))
        eq(run.rotate(obj,w[-1],x[-1]),np.roll(x[-1],16,axis=0))
        with self.assertRaises(AssertionError):
            run.rotate(obj,w[-1],x[-2])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            h = run.store(p,'toy',dict(x=x,w=w),False)
            self.assertEqual(run.store(p,'toy',dict(x=x,w=w),True),h)
            with self.assertRaises(AssertionError):
                run.store(p,'toy',dict(x=x,w=w+1),True)
            with self.assertRaises(FileExistsError):
                run.store(p,'toy',dict(x=x,w=w),False)
        tree = run.tree_state({'tree.foo.bar':1,'key.table':2},'Preserve')
        self.assertEqual(tree,{'foo.bar':1})


if __name__=='__main__':
    unittest.main()
