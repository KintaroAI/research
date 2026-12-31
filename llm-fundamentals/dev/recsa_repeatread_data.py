"""F549. Order both banks identically and keep the second trial private."""
import numpy as np
import torch

from freshnames_panel import documents
from recsa_pointer_model import fresh
from recsa_stream_read import cosine
import recsa_sharedprice_data as old
from recsa_calibration_data import restore,arrays
from recsa_utility_data import archive
from subword_common import HERE,digest,fingerprint,load,vector

SPEC = HERE.parent/'tasks/00537-recsa-repeatread.json'
PINS = {542:('calibration','e9603405bfc38f5d9d282d1b17436343851df57539c684e353684cce7ff33284'),
        546:('sharedprice','5f4e916e758865423e7a89f5188687bad127096650d0616accbfb9db2707fb3c')}
MODULES = ('recsa_repeatread','recsa_repeatread_data','recsa_repeatread_stats',
           'test_recsa_repeatread','audit549')
eq = np.testing.assert_array_equal
SELECTORS = ('RareKeys','Even')


def bind(root):
    cfg,paths,_ = old.bind(root)
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    for n,(tag,pin) in PINS.items():
        p = paths[n] = root/f'exp_{n:05d}'/('001_'+tag)
        assert digest(p/'verified.json') == pin
        report = load(p/'verified.json')
        assert report == load(p/'scores.json') and digest(p/'setup.json') == report['setup']
        cfg['archives'][str(n)] = pin
        for k,h in load(p/'setup.json')['code'].items():
            assert digest(HERE/(k+'.py')) == h
            cfg['code'][k] = h
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    training = load(paths[544]/'verified.json')
    assert digest(paths[544]/'fit.npz') == training['fit']
    count = training['training']['Count']
    step = str(count['best'])
    state = paths[544]/('Count-'+step+'.pt')
    assert digest(state) == count['weights'][step]
    cfg['count'] = dict(best=int(step),sha=digest(state))
    return cfg,paths,state


def data(root,paths):
    p = paths[542]
    packet,order = restore(p,load(p/'setup.json'))
    new_docs = set(documents(load(p/'rows.json')))
    assert len(new_docs) == 50944 and len(order) == 3072
    for k in (370,376,386,478):
        assert new_docs.isdisjoint(documents(load(paths[k]/'rows.json')))
    f = root/'exp_00257/001_corpus'
    assert digest(f/'verified.json') == '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'
    assert digest(f/'train.bin') == load(f/'verified.json')['splits']['train']['sha']
    train = np.memmap(f/'train.bin',mode='r',dtype='<u2')
    with np.load(paths[544]/'fit.npz') as fitted:
        at = fitted['offsets']
    assert len(np.unique(at)) == len(at) == 36864
    assert np.all(at >= 0) and np.all(at < len(train)-352)
    examples = train[at[:,None]+np.arange(352)]
    questions = np.r_[packet['active'],packet['pilot']]
    for new,prior in [(np.r_[questions[:,:128],packet['fill']],examples[:,:128]),
                      (questions[:,224:320],examples[:,224:320]),(questions[:,320:],examples[:,320:])]:
        assert set(map(bytes,new)).isdisjoint(map(bytes,prior))
    return packet,order


def sample(packet,order,path,name):
    windows = packet['active'][order]
    joined = []
    for b,bank in enumerate(packet['bank']):
        x = np.r_[packet['active'][:,:128],packet['fill']][bank]
        routes = archive(path,f'b{b}-routes')
        ids = routes[name]
        prior = archive(path,f'b{b}-'+name)
        eq(prior['ids'],ids)
        cos = cosine(routes['key'][ids],routes['v'])
        eq(cos,prior['cosine'])
        wrong = np.roll(ids,len(ids)//2,axis=0)
        rotated = cosine(routes['key'][wrong],routes['v'])
        old = archive(path,f'b{b}-'+name+'-read')
        hit = bank[ids]==order[:,None]
        joined.append(dict(query=windows[:,224:320],target=windows[:,320:],records=x[ids],cosine=cos,
                      wrong=x[wrong],rotated=rotated,present=np.isin(order,bank),recent=old['read'][:,0],
                      source=np.where(hit.any(1),1+hit.argmax(1),0),two=old['cost'],prior=old['w'],
                      observed=old['observed'],reference=old['reference']))
    a = {k:np.concatenate((joined[0][k],joined[1][k])) for k in joined[0]}
    assert np.all(joined[0]['present'] != joined[1]['present'])
    assert not a['source'][~a['present']].any()
    assert a['source'].max() == 2
    n = len(order)
    first = np.arange(n)+n*joined[1]['present']
    ix = a['pairs'] = np.stack((first,(first+n)%(2*n)))
    assert a['present'][ix[0]].all() and not a['present'][ix[1]].any()
    for k in ('query','target','recent'):
        eq(a[k][ix[0]],a[k][ix[1]])
    return a


def shifted(path):
    source = archive(path,'sources')
    wrong = []
    for b in range(2):
        x = np.r_[source['active'][:,:128],source['fill']][source['bank'][b]]
        keys = archive(path,f'b{b}-keys','key','v')
        ids = np.roll(archive(path,f'b{b}-RareKeys','final')['final'],1536,axis=0)
        wrong.append((x[ids],cosine(keys['key'][ids],keys['v'])))
    return tuple(np.concatenate(rows) for rows in zip(*wrong))


def frozen(models,count):
    return old.frozen(models)+[fingerprint(vector(count).cpu().numpy())]


def setup(root):
    cfg,paths,state = bind(root)
    packet,order = data(root,paths)
    info,_,models,prev = old.setup(root)
    torch.cuda.set_per_process_memory_fraction(.26)
    count = fresh('Count')
    count.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
    count.eval().requires_grad_(False)
    cfg.update({k:info[k] for k in ('device','torch','numpy')})
    cfg['frozen'] = frozen(models,count)
    examples = {name:sample(packet,order,paths[542],name) for name in SELECTORS}
    return cfg,paths,models,count,examples,prev,packet['pilot']
