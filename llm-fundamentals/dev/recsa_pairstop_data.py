"""F578. Reconstruct the unmodified bank, append original Sample and check final choices."""
import numpy as np
import torch

from audit545 import logits
from audit553 import state
from audit571 import validated
from posting_budget import tag
from recsa_doublebank_data import join
from recsa_doublebank_search import Index
from recsa_pairclue_search import words,rank,ready,alternate
from recsa_utility_data import archive
from subword_common import HERE,digest,load

PIN = '700b9710f9b309eca0e250c2afa3368aeed09e31f46204c73740224aecebce7c'
SPEC = HERE.parent/'tasks/00566-recsa-pairstop.json'
MODULES = ('recsa_pairstop','recsa_pairstop_index','recsa_pairstop_data','recsa_pairstop_stats',
           'test_recsa_pairstop','audit578','audit578_search')
eq = np.testing.assert_array_equal


def bind(root):
    torch.set_num_threads(1)
    release = root/'exp_00571/001_pairclue'
    assert digest(release/'verified.json')==digest(release/'scores.json')==PIN
    paths,scores,old = validated(root,release)
    assert scores['decision']==scores['metrics']['singles']=='success'
    cfg = load(release/'setup.json')
    table = np.load(root/'exp_00471/001_tags/records.npz')
    df,letters = table['df'],table['letters']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    p = paths[548]
    found = p/'FoundCombine-3072.pt'
    assert digest(found)==cfg['checkpoint']
    assert digest(p/'fit.npz')==load(p/'verified.json')['fit']
    f = np.load(p/'fit.npz')
    predictor = state(found),f['Found_mean'],f['Found_sd']
    code = {k+'.py':digest(HERE/(k+'.py')) for k in MODULES}
    code['recsa_pairstop.cpp'] = digest(HERE/'recsa_pairstop.cpp')
    setup = dict(spec_sha256=digest(SPEC),archives=dict(**cfg['archives'],**{'571':PIN}),code=code)
    paths[571]=release
    return setup,paths,join(paths),predictor,df,letters,scores


def bank(paths,panel,b,df,letters,idx):
    records,q = panel['bank'][b],panel['query'][idx]
    query = np.array([words(row,letters,df) for row in q],dtype='u2')
    assert query.shape==(len(q),16)
    z = archive(paths[571],f'search{b}','tags','Half_work','Half_probes','Half_visits','Half',
                'Half_ids','Half_features','Half_values','Half_choice')
    z = {k:a[idx] for k,a in z.items()}
    eq(query,z['tags'])
    tree = archive(paths[561],f'search{b}','Tree')['Tree'][idx]
    return records,q,np.sort(query,axis=1),tag(records,df,letters),z,tree


def target(z):
    n = z['Half_probes'][:,6]
    slots = z['Half_visits'][:,:64]
    return np.where(np.arange(64)<n[:,None],slots,-1)


def checked(values,z):
    expected = target(z)
    for name,(slots,work) in values.items():
        eq(slots,expected)
        eq(work[:,6],z['Half_probes'][:,6])
        assert (work[:,1]>=work[:,2]).all()
        assert (work[:,1]<=120).all()
        if name=='Original':
            eq(work[:,1:7],z['Half_probes'][:,1:7])
        if name in ('Compact','Both'):
            twin = values['Original' if name=='Compact' else 'Stop'][1]
            eq(work[:,[0,1,2,6,7]],twin[:,[0,1,2,6,7]])


def finish(records,q,tree,slots,z,b,letters,predictor):
    """All four already supplied the same ordered visits. Replay downstream once."""
    from rare_index import events
    lex = Index(records,letters,b)
    ready(lex)
    top = []
    for i,question in enumerate(q):
        terms = events(question,letters)
        clues = sorted((lex.df[t],t) for t in terms if t in lex.df)[:8]
        cap = sum(min(n,16) for n,_ in clues)
        assert cap==z['Half_work'][i,2]
        take = slots[i,slots[i]>=0].tolist()
        assert len(take)<=cap//2
        for _,t in clues:
            if len(take)==cap:
                break
            take.extend(lex.store['Sample'][t][:cap-len(take)])
        eq(z['Half_visits'][i],take+[-1]*(128-len(take)))
        best,cost = rank(lex,terms,take,{})
        eq(z['Half_work'][i],[len(terms),len(clues),len(take),*cost])
        top.append(best)
    eq(top,z['Half'])
    finalists = alternate(tree,np.asarray(top,'i4'))
    eq(finalists,z['Half_ids'])
    network,mean,sd = predictor
    value = logits((z['Half_features']-mean)/sd,network)
    np.testing.assert_allclose(value,z['Half_values'],atol=2.e-11,rtol=0)
    selected = np.take_along_axis(finalists,np.argsort(-value,axis=1,kind='stable')[:,:2],1)
    eq(selected,z['Half_choice'])
    return dict(finalists=finalists,selected=selected)
