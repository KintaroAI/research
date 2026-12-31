"""F530. Decisions on one visible prefix, with post-prediction comparisons across edits."""
import numpy as np

N = 384
CASES = ('Lead','Gap','Agree','Conflict')
POLICY = ('Local','Always','Learned','Guard','Exchanged')
DRAWS = np.random.default_rng(5303).integers(N,size=(5000,N))


def permission(remote,local,ends):
    best = np.array([max(local[i:j],default=-2.) for i,j in zip(ends[:-1],ends[1:],strict=True)])
    return remote.astype('f8')-best.astype('f8')>1.e-5


def actions(call,allow):
    ix = np.flatnonzero(call)
    control = call.copy()
    control[ix] = allow[np.random.default_rng(5302).permutation(ix)]
    assert control.sum()==(call&allow).sum()
    return np.stack([np.zeros_like(call),np.ones_like(call),call,call&allow,control])


def count(v):
    return int(np.count_nonzero(v))


def detail(scores,first,tgt):
    x = scores[:,0,0]-scores[:,0,1]
    y = scores[:,1,1]-scores[:,1,0]
    ok = first==tgt
    return dict(wins=(x>0)&(y>0),reverse=(x<0)&(y<0),
                both=ok.all(1),foil=(first==tgt[:,::-1]).all(1),first=ok)


def read(a,c,call):
    def choose(key):
        left,right = (a[c+arm+'_'+key] for arm in ('Age4','Group'))
        return np.where(call.reshape((-1,)+(1,)*(left.ndim-1)),right,left)
    return detail(choose('scores'),choose('first'),a['tgt'])


def changes(current,previous,mask):
    return dict(kept=count(current&previous&mask),lost=count(~current&previous&mask),
                gained=count(current&~previous&mask))


def compare(v,ref,mask):
    row = {k:changes(v[k],ref[k],mask) for k in ('wins','both')}
    row.update(reversed=count(v['reverse']&ref['wins']&mask),
               both_to_foil=count(v['foil']&ref['both']&mask),
               first_to_wrong=count(~v['first']&ref['first']&mask[:,None]))
    return row


def interval(x):
    return [int(x.sum()),*np.percentile(x[DRAWS].sum(1),[2.5,97.5]).tolist()]


def decision(delta,retention):
    if delta[0]<10 or any(total<=0 or same*10<total*9 for same,total in retention):
        return 'negative'
    return 'success' if delta[1]>0 else 'inconclusive'


def summary(a):
    table,events = {},{}
    all_rows = np.ones(N,dtype=bool)
    for c in CASES:
        actions = a[c+'_calls']
        values = {name:read(a,c,call) for name,call in zip(POLICY,actions,strict=True)}
        events[c] = values
        retrieval = a[c+'_proposal']
        local = values['Local']
        work,near = a[c+'Group_work'],np.diff(a[c+'_ends'])
        r = table[c] = dict(eligible=int(a[c+'_borders'][-1]),near=int(near.sum()),
                            scores=int(work.sum()),fallback=count(a[c+'Group_address'][:,2]<0))
        if c in ('Agree','Conflict'):
            equal = retrieval==a['copy']
            copy = retrieval//8==a['copy']//8
            r.update(exact=count(equal),group=count(copy))
        for name,call in zip(POLICY,actions,strict=True):
            v = values[name]
            raw = {k:count(val) for k,val in v.items()}
            trigger = actions[2] if name in POLICY[2:] else call
            row = r[name] = dict(**raw,calls=count(call),scores=int(work[trigger].sum()),
                 local_scores=int(near[trigger].sum()) if name in POLICY[3:] else 0,
                 rescores=count(trigger) if name in POLICY[3:] else 0,
                 local=compare(v,local,all_rows))
            if c in ('Agree','Conflict'):
                row.update(exact_calls=count(call&equal),group_calls=count(call&copy),
                           original=compare(v,events['Lead'][name],all_rows),
                           original_local=compare(v,events['Lead']['Local'],all_rows),
                           served=compare(v,local,copy&call))
            if c=='Conflict':
                ref = events['Agree'][name]
                row.update(agree=compare(v,ref,all_rows),on_target=compare(v,ref,copy),
                           off_target=compare(v,ref,~copy),served_agree=compare(v,ref,call&copy))
    bad = events['Conflict']
    gains = {}
    for k in ('wins','both'):
        a0 = bad['Local'][k]
        y = bad['Guard'][k].astype(int)-bad['Learned'][k]
        gains[k] = dict(kept=interval(a0*y),all=interval(y))
    retention = []
    for c in ('Conflict','Lead','Gap'):
        ref = 'Learned' if c=='Gap' else 'Local'
        for k in ('wins','both'):
            old = events[c][ref][k]
            retention.append([count(old&events[c]['Guard'][k]),count(old)])
    return dict(panels=table,gain=gains,retention=retention,
                decision=decision(gains['wins']['kept'],retention))
