"""F302 CPU checks on invented arrays only. No model, ridge fit or archive needed."""
import unittest
from unittest.mock import patch

import numpy as np

import audit302 as audit
import handoff_panel as cases
import roletransfer_score as score

eq = np.testing.assert_array_equal


def assignment_controls():
    # A different shuffle on either side. The first gallery remains canonical.
    oq = np.array([[0,1,2,3],[2,0,3,1],[1,3,0,2]])
    op = np.array([[0,1,2,3],[3,2,1,0],[2,1,3,0]])
    right = (oq[:,:,None]==op[:,None,:]).astype(float)[None]
    row_bias = 12*oq[None,:,:,None]
    col_bias = -17*op[None,:,None,:]
    def check(sim,target):
        gaps = score.ridge.margins(sim,oq,op)
        credit = score.ridge.credit(gaps)
        pairs = score.assignments(gaps)
        np.testing.assert_allclose(pairs,target,atol=1e-14)
        audit.check_scores(sim,oq,op,gaps,credit,score.ridge.credit(pairs))
        return gaps,credit
    _,perfect = check(right,1.)
    _,invert = check(-right,-1.)
    _,empty = check(0*right,0.)
    assert np.all(perfect==2) and not np.any(invert) and np.all(empty==1)
    # Adding the same background to every passage can alter only the reverse direction.
    plain,_ = check(right,1.)
    biased,credit = check(right+row_bias,1.)
    eq(credit[:,:,0],perfect[:,:,0])
    assert (credit[:,:,1]==0).any()
    check(right+row_bias+col_bias,1.)
    check(-right+row_bias+col_bias,-1.)
    check(row_bias+col_bias,0.)
    score.credits(dict(Stored=biased,Isolated=plain))
    # Two small losses and two larger wins tie on credit but win on signed margins.
    mix = np.array([[[[3.,0.,-1.,0.],[3.,0.,-1.,0.]]]])
    eq(score.assignments(mix),np.array([[[1.,0.]]]))
    eq(score.ridge.credit(score.assignments(mix)),np.array([[[2,1]]]))
    assert score.ridge.credit(mix)[0,0,:,::2].mean()==1.


def gate_controls():
    data = dict(arguments=dict(estimate=.10,ci95=[.01,.4]),
                expanded=dict(estimate=.05,ci95=[.001,.3]))
    good = dict(estimate=.80,forward=.9,backward=.7,same=.9,opposite=.7,withheld=.6,damaged_max=.75)
    def check(target,steps=30000,delta=data,**edits):
        view = {**good,**edits}
        result = score.decision(steps,delta,view)
        assert result==audit.judgment(steps,delta,view)
        assert result['decision']==target
    check('success')
    check('inconclusive',steps=10000)
    for name in data:
        low = {**data[name],'ci95':[0.,.3]}
        check('inconclusive',delta={**data,name:low})
        check('negative',delta={**data,name:dict(estimate=.049,ci95=[.001,.10])})
    for name in ('forward','backward','same','opposite','withheld'):
        check('negative',**{name:.5})
    check('negative',damaged_max=.751)


def controls():
    assignment_controls()
    gate_controls()


def artificial():
    """Balanced synthetic rows. Five content slots have labels. Every other token is a dummy."""
    words = cases.ACTORS+cases.NOUNS+'gave to got from handed received'.split()
    pieces = [b'.']+[(' '+w).encode() for w in words]
    parser = cases.Parser(pieces)
    a = {}
    for s,n in [('q',768),('p',3072),('e',1536)]:
        rows = np.zeros((n,16),dtype='<u2')
        j = 1 if s=='q' else 4
        i = np.arange(n)
        rows[:,j] = parser.actor[i%16]
        rows[:,j+6] = parser.actor[i%16^1]
        verbs = ('gave','got') if s=='q' else ('handed','received')
        rows[:,j+1] = np.array([parser.id[x] for x in verbs])[i%2]
        rows[:,j+4] = parser.noun[i%len(parser.noun)]
        rows[:,j+5] = np.where(i%2,parser.id['from'],parser.id['to'])
        if s=='p':
            locations = a['positions'] = i%4
            stories = np.zeros((n,4,16),dtype='<u2')
            stories[i,locations] = rows
            rows = stories.reshape(n,64)
        a[s] = rows
    for s in 'qp':
        n = len(a[s])
        a['o'+s] = np.tile([3,0,2,1] if s=='q' else [1,3,2,0],(1536,1))
        a[s+'i'] = np.arange(6144).reshape(1536,4)%n
    return a,pieces,parser


def galleries():
    """Only invented actor-token slots and blank backgrounds, with permuted labels."""
    rng = np.random.default_rng(22)
    cells = np.array(list(np.ndindex(12,8,2,2,4)))
    a = dict(cells=cells,oq=rng.random((1536,4)).argsort(1),op=rng.random((1536,4)).argsort(1))
    for s,n in [('q',768),('e',1536),('p',3072)]:
        order = a['oq' if s=='q' else 'op']
        a[s+'i'] = np.arange(len(order))[:,None]*4%n+order
        if s=='e':
            a['ei'] = (np.arange(1536)//4*4%768)[:,None]+order+768*(cells[:,4:5]!=0)
        i = 1 if s=='q' else 4
        fragment = np.zeros((n,16),dtype='u2')
        first = np.arange(n)//2%2
        fragment[:,i] = first+1
        fragment[:,i+6] = 2-first
        fragment[:,i+4] = 3+np.arange(n)%2
        if s=='p':
            a['positions'] = np.arange(n)//4%4
            parts = np.zeros((n,4,16),dtype='u2')
            parts[np.arange(n),a['positions']] = fragment
            fragment = parts.reshape(n,64)
        a[s] = fragment
    return a


class TestTransfer(unittest.TestCase):
    def test_controls(self):
        controls()

    def test_unreadable_noun(self):
        a,pieces,parser = artificial()
        wire = {'read_'+s:a[s].copy() for s in 'qpe'}
        for s in 'qpe':
            i = 1 if s=='q' else 4
            rows = wire['read_'+s]
            def slot(row,index):
                return (row,(a['positions'][row]*16 if s=='p' else 0)+i+index)
            rows[slot(0,4)] = 0     # lost noun, roles intact
            rows[slot(1,4)] = parser.noun[-1]   # different valid noun
            rows[slot(2,5)] = 0     # malformed grammar
            rows[slot(3,0)],rows[slot(3,6)] = rows[slot(3,6)],rows[slot(3,0)]
            rows[slot(4,0)] = 0     # unknown person
        flags,fields = score.evaluate_fields(a,wire,parser)
        audit.fields(a,wire,flags,pieces,fields)
        for s in 'qpe':
            eq(flags[s][:5,0],[False]*5)
            eq(flags[s][:5,1],[True,False,True,False,True])
            eq(flags[s][:5,2],[True,True,False,False,False])
            eq(flags[s][:5,4],[True,True,False,True,True])
            self.assertEqual(fields[s]['correct'],len(a[s])-5)
        flags['p'][0,0] = True
        with self.assertRaises(AssertionError):
            audit.fields(a,wire,flags,pieces,fields)

    def test_retrieval_and_paired_counts(self):
        a,_,_ = artificial()
        flags = {s:np.ones((len(a[s]),8),bool) for s in 'qpe'}
        flags['p'][::3,0] = False
        flags['p'][2::3,2] = False
        flags['q'][::7,0] = False
        rng = np.random.default_rng(302)
        gaps = {k:rng.integers(-3,5,(9,1536,2,4)).astype(float) for k in score.METHODS}
        gaps['Stored'] = gaps['Isolated']
        votes = score.credits(gaps)
        draws = audit.dual.draws()
        summary,base = score.summarize(a,flags,votes)
        audit.decisions(draws,votes,summary)
        old = audit.outcomes(a,draws,flags,votes,summary)
        self.assertEqual(summary['arguments']['estimate'],2/3)
        self.assertLess(summary['joint']['estimate'],summary['ordinary']['scores']['Expanded']['estimate'])
        # Recover 1,024 lost arguments and damage 100 previously intact triples.
        flags = {s:x.copy() for s,x in flags.items()}
        flags['p'][::3,0] = True
        flags['p'][1:301:3,0] = False
        gaps['Expanded'][0] = 3.
        votes = score.credits(gaps)
        summary,new = score.summarize(a,flags,votes)
        audit.decisions(draws,votes,summary)
        alt = audit.outcomes(a,draws,flags,votes,summary)
        paired = score.compare(a,base,new)
        audit.compare(a,draws,old,alt,paired)
        self.assertEqual(paired['arguments']['fixed'],1024)
        self.assertEqual(paired['arguments']['damaged'],100)
        self.assertAlmostEqual(paired['arguments']['estimate'],924/3072)
        self.assertEqual(paired['roles_only']['estimate'],0.)
        self.assertEqual(summary['ordinary']['scores']['Expanded']['estimate'],1.)

    def test_unbalanced_lookup(self):
        a,_,_ = artificial()
        a['pi'][0,0] = 1
        with self.assertRaises(AssertionError):
            score.canonical(a,'p')

    def test_only_actor_slots_change(self):
        a = galleries()
        score.reversal_check(a)
        for field in 'qpe':
            a[field][0,-1] = 99
            with self.assertRaises(AssertionError):
                score.reversal_check(a)
            a[field][0,-1] = 0

    def test_projection_routing_with_fake_scores(self):
        # Replace every fitted operation with a scalar. No ridge or model is run.
        a = galleries()
        def fake_project(scale,data,ix):
            return scale*data[ix,0]
        def fake_scores(q,p,*unused):
            out = np.zeros((18,len(q),4,4))
            out[9] = q[:,:,None]*p[:,None,:]
            return out,None
        def fake_dual(data,info,damage,h,uses):
            return [fake_project(data,rows,index) for rows,index in uses]
        bank = dict(q=1.,p=-1.,e=1.)
        legacy = dict(q=1.,p=-1.,e=-1.)
        def weights(source):
            return {f'{h}_{k}':v for h in range(8) for k,v in source.items()}
        packets = {}
        for s in 'qpe':
            direction = 1.-2*(np.arange(len(a[s]))//2%2)
            packets[s] = (direction if s!='p' else -direction)[:,None]
            packets['read_'+s] = np.zeros(1)
        for k in ('Stored','Expanded','Retyped'):
            bias = np.full((3072,4),2.)
            bias[np.arange(3072),a['positions']] = -packets['p'][:,0]
            if k=='Retyped':
                bias *= -1
            packets[k] = np.broadcast_to(bias.reshape(-1,1),(4*3072,512))
        fit = dict(qmeta=None,pmeta=None,emeta=None,shuffles=np.zeros((8,3,112,8)))
        with (patch.object(score.unfold,'vectors',lambda x:x),patch.object(audit,'vectors',lambda x:x),
              patch.object(score.ridge,'project',fake_project),patch.object(score.ridge,'compatibility',fake_scores),
              patch.object(audit.dual,'fitted_projection',fake_dual),
              patch.object(audit.dual,'compatibility',fake_scores)):
            gaps,votes = score.predict(a,packets,weights(bank),weights(legacy))
            audit.replay(a,fit,bank,packets,legacy,gaps,votes)
        for k in ('Direct','Isolated','Located'):
            self.assertTrue((votes[k][0]==2).all())
        self.assertTrue((votes['Expanded'][0,:,0]==2).all())
        self.assertEqual(votes['Expanded'][0,:,1].mean(),1.)
        self.assertTrue((votes['Expanded_pair'][0]==2).all())
        for k in ('Transfer','Retyped','LegacyExpanded','LegacyIsolated'):
            self.assertFalse(votes[k+'_pair'][0].any())
        for k in score.METHODS:
            self.assertTrue((votes[k][1:]==1).all())

    def test_ties_and_damage(self):
        blank = np.zeros((9,4,2,4))
        votes = score.credits(dict(Stored=blank,Isolated=blank,Expanded=blank+1.e-9))
        self.assertTrue((votes['Expanded_pair']==1).all())
        delta = blank.copy()
        delta[...,1,:] = 1.
        with self.assertRaises(AssertionError):
            score.credits(dict(Stored=delta,Isolated=blank))

    def test_capture_geometry(self):
        """A fake packet codec distinguishes standalone child writes from internal batches."""
        import subword_roletransfer as run
        count = 32
        rows = {s:np.arange(count*(64 if s=='p' else 16),dtype='<u2').reshape(count,-1) for s in 'qpe'}
        original = {s:v.copy() for s,v in rows.items()}
        calls = []
        sent = []
        def send(model,x,bits):
            calls.append(x.shape)
            sent.append(x)
            payload = np.zeros((len(x),1024),dtype='u1')
            payload[:,:2*x.shape[1]] = np.ascontiguousarray(x).view('u1')
            return payload,np.zeros((len(x)*(x.shape[1]//16),1024),'u1')
        def receive(model,wire,bits,d):
            n = 64 if d==3 else 16
            ids = wire[:,:2*n].copy().view('<u2')
            out = np.zeros((len(wire)*(n//16),1024),'u1')
            out[:,:32] = ids.reshape(-1,16).view('u1')
            return out,ids
        with patch.object(run.reader,'send',send),patch.object(run.reader,'receive',receive):
            packets = run.capture(None,rows)
            self.assertEqual(calls,[(32,16),(32,64),(128,16),(128,16),(32,16)])
            eq(packets['Stored'],packets['Expanded'])
            eq(packets['Retyped'],packets['Expanded'])
            for s in 'qpe':
                eq(packets['read_'+s],original[s])
                eq(rows[s],original[s])
            for j in (0,1,2,4):
                self.assertFalse(sent[j].any())
            run.donor(None,rows)


class Multiplicity(unittest.TestCase):
    def test_isolated_initial_event(self):
        cells = np.zeros((1536,5),int)
        cells[:,4] = np.arange(1536)%4
        a = dict(cells=cells,op=np.tile(np.arange(4),(1536,1)),e=np.arange(1536))
        # Each event occurs twice initially and six times with the leading space.
        a['ei'] = np.arange(768).repeat(2).reshape(-1,4)
        a['ei'] = np.repeat(a['ei'],4,axis=0) + 768*(cells[:,4:5]!=0)
        eq(score.canonical(a,'e'),a['ei'])
        a['ei'][0,0] = 768
        with self.assertRaises(AssertionError):
            score.canonical(a,'e')


if __name__=='__main__':
    unittest.main()
