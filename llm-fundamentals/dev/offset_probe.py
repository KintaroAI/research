"""F370. Fixed development spending floors and paired prediction comparisons."""
import numpy as np

import longrecall_probe as shared
import prekey_index as index
import storybank_probe as prior

eq = np.testing.assert_array_equal
SMALL, MEDIUM, LARGE = 2048,12288,16384


def help_at(a,b,numerator,denominator):
    """Integer comparison keeps an exact tie at the prescribed floor."""
    assert 0<=a<=SMALL and 0<b<=SMALL
    return denominator*a>=numerator*b


def stop_early(hard,random,rare):
    return not help_at(max(hard,random),rare,1,2)


def screen(hard,rare):
    return all(help_at(hard[k],rare[k],9,10) for k in ('full','tree'))


def spend(hard):
    return hard>387


def gates():
    assert stop_early(2,4,10) and not stop_early(5,2,10)
    assert not stop_early(2,5,10)
    ref = dict(full=100,tree=110)
    assert screen(dict(full=90,tree=99),ref)
    assert not screen(dict(full=89,tree=99),ref)
    assert not screen(dict(full=90,tree=98),ref)
    assert spend(388) and not spend(387)
    return shared.checks()+8


def addresses(sorted_rows,questions):
    assert np.array_equal(np.sort(sorted_rows),np.arange(len(sorted_rows)))
    assert np.array_equal(np.sort(questions),np.arange(len(questions)))
    return np.argsort(sorted_rows)[questions]


def hits(rank,labels):
    assert rank.shape==(len(labels),4) and np.diff(np.sort(rank,axis=1),axis=1).min()>0
    ok = rank==labels[:,None]
    return dict(first=int(ok[:,0].sum()),found=int(ok.any(1).sum()))


def dev_rank(packet,keys,size):
    order = packet['bank_'+str(size)]
    q = packet['query_'+str(size)]
    x,y = keys['p'][order],keys['q'][q]
    if size==MEDIUM:
        tree = index.build(x)
        path,leaf,final = index.search(tree,x,y)
        assert path.shape==(SMALL,286) and leaf.shape==(SMALL,48)
        return dict(final=final,layout=tree[0],summary=tree[1],path=path,leaf=leaf)
    return dict(final=index.scan(x,y))


def evaluate(packet,rank,size):
    return hits(rank,addresses(packet['bank_'+str(size)],packet['query_'+str(size)]))


def reporting(plan,final):
    labels,yes,no = shared.visibility(plan)
    choose = final.reshape(-1,4)
    assert (choose[no]!=labels[no,None]).all()
    return hits(choose[yes],labels[yes])


def compare(plan,choices,reads,refs):
    labels,yes,no = shared.visibility(plan)
    order = plan['query'].ravel()
    methods,values = {},{}
    for name,row in choices.items():
        x = prior.outcomes(labels,row['final'].reshape(-1,4),row,reads[name]['first'],
                           reads[name]['priced'],refs['suffix'][order])
        eq(x['Guard'],reads[name]['guard'].mean(1))
        values[name] = x
        methods[name] = {k:shared.describe({a:b[ix] for a,b in x.items()})
                         for k,ix in [('present',yes),('absent',no)]}
    suffix = refs['suffix'].mean(1)
    hard,rare,random = [values[k] for k in ('Hard','Rare','Random')]
    diffs = dict(coverage=hard['found'][yes].astype('f8')-rare['found'][yes],
                 saved=suffix-hard['Guard'][yes],help=rare['Guard'][yes]-hard['Guard'][yes],
                 harm=hard['Guard'][no]-suffix,random=random['Guard'][yes]-hard['Guard'][yes],
                 random_coverage=hard['found'][yes].astype('f8')-random['found'][yes])
    observed = {k:shared.interval(v) for k,v in diffs.items()}
    status = shared.decision(dict(**observed,over_grouped=observed['help']))
    return dict(effects=observed,methods=methods,decision=status,
                refs={k:float(v.mean()) for k,v in refs.items()})
