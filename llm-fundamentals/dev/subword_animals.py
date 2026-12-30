"""F267. Frozen eight-subword features and retrieval across disjoint vocabulary."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_bits import Discrete
from subword_codec import BATCH, Codec, restore
from subword_common import HERE, bind, digest, load, observations, write
from subword_events_run import padded, read, send
import subword_gallery as gallery
from subword_model import Reader, FIRST, WORDS
from subword_slots import panel

SPEC = HERE.parent/'tasks/00255-subword-animals.json'
MODULES = ['subword_animals','subword_gallery','test_subword_animals','audit267',
           'subword_slots','subword_codec','subword_bits','subword_events','subword_events_run']
WRITERS = ('Vector','Mean','Prior','Spread')
ALL = (*WRITERS,'Dense')


def checkpoints(f258, f259, f261, f262):
    return dict(Vector=f259/'Vector.pt', Mean=f259/'Mean.pt', Prior=f261/'Vector.pt',
                Spread=f262/'Spread.pt', Dense=f258/'terminal.pt')


def check_sources(f257, f258, f259, f261, f262):
    """Bind every reference to its own verified result and common F257 source."""
    paths = checkpoints(f258,f259,f261,f262)
    result = dict(weights={k:digest(path) for k,path in paths.items()})
    corpus = digest(f257/'verified.json')
    for key, folder in [('f258',f258), ('f259',f259), ('f261',f261), ('f262',f262)]:
        prior = load(folder/'verified.json')
        setup = load(folder/'setup.json')
        assert prior == load(folder/'scores.json') and setup['f257'] == corpus
        link = prior['training'] if key == 'f258' else prior
        assert link['setup'] == digest(folder/'setup.json')
        for name, sha in setup['code'].items():
            assert digest(HERE/(name+'.py')) == sha, name
        if key in ('f261','f262'):
            assert setup['f259'] == result['f259']
        if key == 'f261':
            assert setup['f258'] == result['f258']
        result[key] = digest(folder/'verified.json')
    for name,path in paths.items():
        prior = load(path.parent/'verified.json')
        if name == 'Dense':
            reference = prior['training']
        else:
            reference = prior['updates'][path.stem]
            assert reference['raw'] == digest(path.with_suffix('.npz'))
        assert reference['weights'] == result['weights'][name]
    return result


def frozen(name, path):
    """Load one terminal state. Prior has the F259 Vector architecture."""
    assert name in ALL
    if name == 'Dense':
        model = Reader()
    elif name == 'Spread':
        model = Discrete('Spread')
    else:
        model = Codec('Vector' if name == 'Prior' else name)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval().requires_grad_(False).cuda()


def _ids(ids):
    assert ids.ndim == 2 and ids.shape[1] == 8 and len(ids)
    assert np.issubdtype(ids.dtype,np.integer) and ids.min() >= 0 and ids.max() < WORDS
    return np.ascontiguousarray(ids,dtype='i8')


@torch.no_grad()
def lexical_states(model, ids):
    """Per-ID static vectors and two contextual means from a frozen eight-ID writer."""
    reader = model.base if hasattr(model,'base') else model
    x = torch.as_tensor(padded(_ids(ids)),device='cuda')
    words, contextual = [], []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in x.split(BATCH):
            text = reader.table(batch)
            words.append(text)
            if reader is not model:
                requests = reader.table.weight[WORDS:FIRST].expand(len(batch),-1,-1)
                text = torch.cat((text,requests),dim=1)
            h = reader.hidden(text)[:,:8].float()
            contextual.append(h.reshape(len(batch),2,4,-1).mean(dim=2))
    return tuple(torch.cat(v)[:len(ids)].float().cpu().numpy() for v in (words,contextual))


@torch.no_grad()
def extract(model, ids, validation, prior=None):
    """One feature packet for arbitrary [n,8] ordinary text IDs, no evaluation labels.

    Use raw['inputs'][row,offset] for isolated words. Only read() supplies the
    transmitted vectors and decoder choices. A replay always reads the saved bytes.
    """
    ids, validation = _ids(ids), _ids(validation)
    vi, vc = lexical_states(model,validation)
    x, c = lexical_states(model,ids)
    raw = dict(inputs=x, input_center=vi.mean(axis=(0,1),dtype='f8'), context=c,
               context_center=vc.mean(axis=0,dtype='f8'))
    if hasattr(model,'base'):
        wire, vw = send(model,ids), send(model,validation)
        if prior is not None:
            assert np.array_equal(wire,prior['wire']) and np.array_equal(vw,prior['val_wire'])
            wire, vw = prior['wire'], prior['val_wire']
        values, decoded = read(model,wire)
        reference = model.values(restore(vw,'cuda')).float().cpu().numpy()
        raw.update(wire=wire, val_wire=vw, val_vectors=reference,
                   center=reference.mean(axis=0,dtype='f8'), vectors=values, decoded=decoded)
        if wire.shape[1] == 3:
            raw['codes'] = restore(wire,'cpu').numpy()
    assert all(np.isfinite(value).all() for value in raw.values())
    if prior is not None:
        assert set(raw) == set(prior)
        for key,value in raw.items():
            assert np.array_equal(value,prior[key]), key
    return raw


def preflight(out, setup, p, tasks, paths):
    setup['controls'] = gallery.qualify(p,tasks)
    for name, path in paths.items():
        model = frozen(name,path)
        ids = p.ids[:BATCH].copy()
        if name == 'Dense':
            inputs, context = lexical_states(model,ids)
            assert np.isfinite(inputs).all() and np.isfinite(context).all()
            ids[:,4:] = (ids[:,4:]+1)%WORDS
            _, other = lexical_states(model,ids)
            assert np.array_equal(context[:,0],other[:,0]) and not np.array_equal(context,other)
            continue
        with np.load(path.with_suffix('.npz')) as data:
            old = send(model,_ids(data['ids'][:BATCH]))
            assert np.array_equal(old,data['wire'][:BATCH])
            values, pred = read(model,old)
            assert np.array_equal(values,data['vectors'][:BATCH])
            assert np.array_equal(pred,data['pred'][0,:BATCH])
        wire = send(model,ids)
        outputs = read(model,wire)
        ids.fill(0)
        send(model,ids)
        for shift in (0,13):
            replay = read(model,np.roll(wire,shift,axis=0))
            for a,b in zip(outputs,replay,strict=True):
                assert np.isfinite(a).all() and np.array_equal(np.roll(a,shift,axis=0),b)
    counts = dict(tokens=len(p.ids),split=2,weights=5,oracle=2,ties=1,derange=1,decode=2,
                  wire=4,isolation=4)
    setup['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
    write(out/'setup.json',setup)
    print(setup['observations'])


def compare(arms, lexical):
    primary = arms['Vector']['message']
    differences = {}
    for key in ('input','word','context'):
        differences['Dense_'+key] = gallery.paired(primary,arms['Dense'][key])
    for name in WRITERS[1:]:
        differences[name] = gallery.paired(primary,arms[name]['message'])
    for key, baseline in lexical.items():
        differences[key] = gallery.paired(primary,baseline)
    return differences


def main(mode, out, f257, f258, f259, f261, f262, cache):
    setup = bind(f257,SPEC,MODULES)
    assert '3090' in setup['device']
    setup.update(check_sources(f257,f258,f259,f261,f262))
    paths = checkpoints(f258,f259,f261,f262)
    p = gallery.build(f257,cache)
    setup['panel'] = p.audit
    tasks = gallery.searches()
    out.mkdir(parents=True,exist_ok=True)
    if mode == 'preflight':
        return preflight(out,setup,p,tasks,paths)
    saved = load(out/'setup.json')
    assert saved.pop('observations') and saved.pop('controls') == gallery.qualify(p,tasks)
    assert saved == setup and mode in ('run','verify')
    validation = panel(f257,'validation')
    lexical = gallery.lexical(p,load(f257/'verified.json')['splits']['train']['frequencies'],tasks)
    files, arms = {}, {}
    if mode == 'run':
        with (out/'panel.npz').open('xb') as f:
            np.savez(f,ids=p.ids,texts=np.array(p.texts))
    else:
        with np.load(out/'panel.npz') as f:
            assert np.array_equal(f['ids'],p.ids) and np.array_equal(f['texts'],p.texts)
    files['panel'] = digest(out/'panel.npz')
    for name in ALL:
        path = out/(name+'.npz')
        prior = None
        if mode == 'verify':
            with np.load(path) as data:
                prior = dict(data)
        raw = extract(frozen(name,paths[name]),p.ids,validation,prior)
        if mode == 'run':
            with path.open('xb') as f:
                np.savez(f,**raw)
        files[name] = digest(path)
        result = arms[name] = gallery.report(p,raw,tasks)
        show = result['context' if name == 'Dense' else 'message']
        print(name,show['animal']['primary'],flush=True)
        del raw,prior
    labels = dict(animal=gallery.ANIMAL,action=gallery.ACTION,theme=gallery.TOPICS,
                  frames=('A1','A2','B1','B2','B3','B4'))
    result = dict(setup=digest(out/'setup.json'),raw=files,arms=arms,lexical=lexical,
                  labels={key:list(value) for key,value in labels.items()},
                  paired=compare(arms,lexical), decision=gallery.decision(arms))
    if mode == 'run':
        write(out/'scores.json',result)
    else:
        assert result == load(out/'scores.json')
        write(out/'verified.json',result)
    print(result['decision'])


if __name__ == '__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
