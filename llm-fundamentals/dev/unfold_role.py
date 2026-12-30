"""F300. Reuse F297's held-pair event readout without a passage-level locator."""
import numpy as np
import handoff_search as old
import roleprobe_panel as panel
import roleprobe_score as probe
from bridge_probe import vectors

NAMES = ('Expanded','Stored','Retyped','Located','Isolated','Direct','Transfer')


def child_scores(q,theta,packet,index):
    """No offset or answer metadata here. Every child is scored identically."""
    out = []
    for block in packet.transpose(1,0,2):
        p = probe.project(theta,block,index)
        out.append(probe.compatibility(q,p)[0][9:18])
    return np.stack(out)


def choose(c,which=None):
    assert c.shape[0]==4
    if which is None:
        return c.sum(0)
    return c[which,:,np.arange(len(which))].swapaxes(0,1)


def predict(a,keys,fit,bank,ref,hashes,wire,control=False):
    out = {k:np.full((9,1536,2,4),np.nan) for k in NAMES[:4]}
    children = {k:vectors(wire[k]).reshape(-1,4,512) for k in NAMES[:3]}
    query = vectors(keys['q'])
    event = vectors(keys['e'])
    for h in range(8):
        where = np.flatnonzero(a['cells'][:,1]==h)
        pairs = panel.train_pairs(h)
        coef = {}
        for j,k in ((0,'q'),(2,'e')):
            rows = panel.fold_rows(k,h)
            theta = probe.learn(vectors(bank[k])[rows],fit['shuffles'][:,j][:,pairs])
            assert probe.fingerprint(theta)==hashes[f'{h}_{k}']
            coef[k] = theta
        q = probe.project(coef['q'],query,a['qi'][where])
        qa,pa = a['oq'][where],a['op'][where]
        e = probe.project(coef['e'],event,a['ei'][where])
        oracle = probe.margins(probe.compatibility(q,e)[0][9:18],qa,pa)
        np.testing.assert_array_equal(probe.credit(oracle),ref[1,9:18][:,where])
        for k,rows in children.items():
            c = child_scores(q,coef['e'],rows,a['pi'][where])
            gap = probe.margins(choose(c),qa,pa)
            out[k][:,where] = gap
            if k=='Expanded':
                located = choose(c,a['cells'][where,4])
                out['Located'][:,where] = probe.margins(located,qa,pa)
            if control:
                np.testing.assert_array_equal(probe.credit(gap),
                    probe.credit(probe.margins(choose(c[::-1]),qa,pa)))
                at = choose(c,np.zeros(len(where),dtype='i8'))
                np.testing.assert_array_equal(at,c[0])
                np.testing.assert_array_equal(choose(np.repeat(c[:1],4,axis=0)),4*c[0])
    for x in out.values():
        assert np.isfinite(x).all()
    votes = {k:probe.credit(v) for k,v in out.items()}
    for k,i in zip(NAMES[4:],[1,0,2],strict=True):
        votes[k] = ref[i,9:18]
    np.testing.assert_array_equal(votes['Stored'][0,:,0],votes['Isolated'][0,:,0])
    return out,votes


def summarize(votes):
    summaries,paired,held = {},{},{}
    for k,v in votes.items():
        x = v.astype(float)*.5
        a = summaries[k] = probe.details(x[0])
        a['damaged_max'] = float(x[1:].mean((1,2,3)).max())
        if k!='Expanded':
            delta = (votes['Expanded'][0]*.5-x[0]).mean((1,2))
            paired[k] = old.interval(delta)
            # Preserve each actor and noun cell when taking only locations 2 and 4.
            held[k] = old.interval(delta.reshape(-1,4)[:,1::2].ravel())
    z = summaries['Expanded']
    checks = dict(total=z['estimate']>=.80,position=min(z['position'])>=.75,
                  order=min(z['same'],z['opposite'])>=.75,direction=min(z['forward'],z['backward'])>=.75,
                  shuffle=z['estimate']-z['damaged_max']>=.05,
                  direct=paired['Direct']['ci95'][0]>0,transfer=paired['Transfer']['ci95'][0]>0)
    return dict(scores=summaries,paired=paired,held=held,checks=checks,
                secondary=min(z['forward'],z['backward'])>.5 and held['Direct']['ci95'][0]>0,
                decision='success' if all(checks.values()) else 'negative')


def fidelity(a,wire):
    rows,pos = np.arange(len(a['p'])),a['positions']
    u,v = [vectors(wire[k]).reshape(-1,4,512) for k in ('Stored','Expanded')]
    cos = (u*v).sum(-1)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1))
    correct = (a['p']==wire['decoded']).reshape(len(rows),4,16)[rows,pos]
    return dict(cosine=float(cos.mean()),event_cosine=float(cos[rows,pos].mean()),
                token=float(correct.mean()),exact=float(correct.all(1).mean()))
