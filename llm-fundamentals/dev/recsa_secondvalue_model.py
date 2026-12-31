"""F576. Estimate the marginal gain of a second reading on a fixed training panel."""
import numpy as np

LEARNED = ('Rank','Visible','Address')
RULES = ('Visible','Rank','Address','Score','Weak','Half')
MODES = ('First','Both','Random',*RULES)


def ranking(scores,cosine):
    assert scores.shape==(len(cosine),16) and cosine.shape[1]==2
    best = np.sort(scores,axis=1)[:,::-1]
    p = np.exp(best-best[:,:1])
    p /= p.sum(1,keepdims=True)
    x,y = best[:,:2].T
    return np.column_stack((x,y,x-y,p[:,:2],cosine))


def features(scores,cosine,price,ref,take):
    """Only retrieval metadata and visible price rows. No other LM output."""
    assert price.shape==(len(price),96) and ref.shape==(len(price),64)
    gain = ref-price[:,32:]
    result = np.column_stack((ranking(scores,cosine),price.mean(1),price.max(1),gain.mean(1),
             gain.max(1),gain.min(1),gain[:,:32].mean(1),gain[:,32:].mean(1),take))
    assert result.shape==(len(price),15) and np.isfinite(result).all()
    return result


def normalize(x,params,tag,fit):
    if fit:
        params[tag+'mean'] = x.mean(0)
        params[tag+'sd'] = x.std(0)
    sd = params[tag+'sd']
    return np.divide(x-params[tag+'mean'],sd,out=np.zeros_like(x),where=sd>1.e-12)


def design(x,params,fit):
    a = np.clip(normalize(x,params,'raw_',fit),-5,5)
    i,j = np.triu_indices(a.shape[1])
    return normalize(np.column_stack((a,a[:,i]*a[:,j])),params,'expanded_',fit)


def ridge(x,y):
    params = {}
    a = design(x,params,True)
    centered = a-a.mean(0)
    b = y-y.mean()
    coeff = np.linalg.solve(centered.T@centered+len(a)*.1*np.eye(a.shape[1]),centered.T@b)
    params['coeff'] = coeff
    params['intercept'] = np.array(y.mean()-a.mean(0)@coeff)
    assert np.linalg.norm(centered.T@(centered@coeff-b)/len(a)+.1*coeff,np.inf)<1.e-10
    return params


def fit(x,gain,hit):
    return dict(Rank=ridge(x[:,:7],gain),Visible=ridge(x,gain),Address=ridge(x,hit.astype('f8')))


def evaluate(name,x,params):
    if name in LEARNED:
        p = params[name]
        a = design(x[:,:7] if name=='Rank' else x,p,False)
        return a@p['coeff']+p['intercept']
    if name=='Score':
        return x[:,1]
    if name=='Weak':
        return -x[:,9]
    assert name=='Half'
    return -x[:,2]


def quota(score):
    assert score.shape==(64,) and np.isfinite(score).all()
    select = np.zeros(64,bool)
    select[np.argsort(-score,kind='stable')[:32]] = True
    return select


def random_half():
    rng = np.random.default_rng(5731)
    z = np.zeros((96,64),bool)
    for row in z:
        row[rng.permutation(64)[:32]] = True
    return z.ravel()
