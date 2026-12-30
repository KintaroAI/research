"""F269. Frozen message retrieval on held-out natural fragments and controlled edits."""
from pathlib import Path
import sys

import numpy as np

import natural_gallery as gallery
import subword_animals as readers
from subword_common import HERE, bind, digest, load, observations, write
from subword_events_run import read, send
from subword_gallery import cosine, markers
from subword_slots import panel


SPEC = HERE.parent/'tasks/00257-subword-natural.json'
MODULES = [*readers.MODULES, 'story_corpus','subword_holdout','natural_gallery',
           'subword_natural','test_subword_natural','audit269']


def lexical(data, frequencies):
    """Surface baselines. Compute only entries used by the matched and pooled galleries."""
    p, pos = data.panel, data.positions
    needed = np.zeros((len(p.ids),len(p.ids)),dtype=bool)
    needed[:512,:512] = True
    for view in gallery.VIEWS:
        left,right = gallery.VIEWS[view]
        needed[left[:,:,:,None,None],right[:,::-1,None,:,:]] = True
    i,j = np.nonzero(needed)
    sim = np.zeros(needed.shape, dtype='f8')
    controls = {}
    docs = [s.lower() for s in p.texts]
    for key,bank in [('surface',[set(s.split()) for s in docs]),
                     ('trigrams',[{s[k:k+3] for k in range(len(s)-2)} for s in docs])]:
        sim[i,j] = np.fromiter((len(bank[a]&bank[b])/len(bank[a]|bank[b])
                                for a,b in zip(i,j,strict=True)),dtype='f8')
        controls[key] = gallery.evaluate(sim,data.eligible)
    sim[i,j] = (p.ids[i] == p.ids[j]).mean(axis=-1)
    controls['aligned'] = gallery.evaluate(sim,data.eligible)
    values = np.log1p(np.asarray(frequencies,dtype='f8'))[p.ids[np.arange(len(pos)),pos]]
    sim[i,j] = -np.abs(values[i]-values[j])
    controls['word_frequency'] = gallery.evaluate(sim,data.eligible)
    return controls


def pilot(out, setup, paths, data):
    setup['controls'] = gallery.qualify()
    assert markers('puppy and pony')[0] == markers('caterpillar')[0] == -1
    assert markers('a KITTEN')[0] == 0
    for name in readers.WRITERS:
        model = readers.frozen(name,paths[name])
        ids = data.pilot.copy()
        wire = send(model,ids)
        values, pred = read(model,wire)
        ids.fill(0)
        send(model,ids)
        for offset in (0,3):
            moved = read(model,np.roll(wire,offset,axis=0))
            for correct,replay in zip((values,pred),moved,strict=True):
                assert np.isfinite(correct).all()
                assert np.array_equal(replay,np.roll(correct,offset,axis=0))
    counts = dict(weights=5,panel=528,subset=40,edits=2560,oracle=2,ties=1,damage=2,
                  pool=832,wire=4,swap=4)
    setup['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
    write(out/'setup.json',setup)
    print(setup['observations'])


def direct(data, raw, tags):
    output = {}
    for key, ix in gallery.PANELS.items():
        positions = gallery.INTACT[ix].ravel()
        decoded = tags[positions]
        target = positions%4
        packet = np.ascontiguousarray(raw['wire'][positions])
        _,group,counts = np.unique(packet.view(f'V{packet.shape[1]}').ravel(),
                                   return_counts=True,return_inverse=True)
        labels = np.bincount(np.unique(group*4+target)//4)
        changed = gallery.FIXED[ix]
        output[key] = dict(coverage=float((decoded >= 0).mean()),
                           family=float((target == decoded).mean()),
                           classes=[float((decoded[target==k] == k).mean()) for k in range(4)],
                           fixed_family=float((tags[changed] == np.arange(4)).mean()),
                           exact=float((raw['decoded'][positions] == data.panel.ids[positions]).all(1).mean()),
                           packets=len(counts), max_rows=int(counts.max()),
                           colliding_packets=int((labels>1).sum()),
                           collision_rows=int(counts[labels>1].sum()))
    return output


def examples(p, raw, sim):
    """First occurrence of each direction and offset on original report lines 3 and 4."""
    output = []
    for ep,side,k in [(0,0,0),(0,1,1),(1,0,2),(1,1,3)]:
        i = gallery.INTACT[ep,side,k]
        bank = gallery.INTACT[ep,1-side]
        scores = sim[i,bank]
        output.append(dict(line=ep+3,side='AB'[side],query=p.texts[i],correct=k,
                           decoded_query=p.text(raw['decoded'][i]),similarity=scores.tolist(),
                           nearest=np.flatnonzero(scores >= scores.max()-gallery.TOL).tolist(),
                           candidates=[p.texts[j] for j in bank],
                           decodes=[p.text(raw['decoded'][j]) for j in bank]))
    return output


def evaluate(data, raw):
    controls = {}
    features = raw['inputs']
    position = features[np.arange(len(features)),data.positions]
    for name,z in [('word',position-raw['input_center']),
                   ('input',features.mean(axis=1,dtype='f8')-raw['input_center']),
                   ('context',raw['context']-raw['context_center'])]:
        controls[name] = gallery.evaluate(cosine(z),data.eligible)
    result = dict(controls=controls)
    if 'wire' in raw:
        tags = data.panel.parse(raw['decoded'])[:,0]
        similarity = cosine(raw['vectors']-raw['center'])
        message = gallery.evaluate(similarity,data.eligible,tags)
        gains = {k:gallery.paired(message,v) for k,v in controls.items()}
        result.update(message=message, direct=direct(data,raw,tags),paired=gains,
                      added_over_controls=all(gains[k]['full']['ci95'][0]>0 for k in ('word','context')),
                      examples=examples(data.panel,raw,similarity))
    return result


def primary(arms):
    score = arms['Vector']['message']['full']['intact']
    geom = (score['estimate'] >= .40 and score['ci95'][0] > .25 and
            min(score['forward'],score['backward']) > .25)
    decoded = score['joint']['gain']['ci95'][0] > 0
    return dict(geometry=geom, positive_joint_gain=decoded)


def main(mode, out, f257, f258, f259, f261, f262, f268):
    assert mode in ('preflight','run','verify')
    setup = bind(f257,SPEC,MODULES)
    assert '3090' in setup['device']
    setup.update(readers.check_sources(f257,f258,f259,f261,f262))
    paths = readers.checkpoints(f258,f259,f261,f262)
    data = gallery.build(f257,f268)
    setup.update(panel=data.panel.audit,f268=digest(f268/'verified.json'))
    out.mkdir(parents=True,exist_ok=True)
    if mode == 'preflight':
        return pilot(out,setup,paths,data)
    known = load(out/'setup.json')
    assert known.pop('observations') and known.pop('controls') == gallery.qualify()
    assert setup == known
    if mode == 'run':
        with (out/'panel.npz').open('xb') as f:
            np.savez(f,**data.archive())
    else:
        with np.load(out/'panel.npz') as f:
            for k,a in data.archive().items():
                assert np.array_equal(a,f[k])
    val = panel(f257,'validation')
    files = dict(panel=digest(out/'panel.npz'))
    arms = {}
    for name in readers.ALL:
        path = out/(name+'.npz')
        prior = None
        if mode == 'verify':
            with np.load(path) as f:
                prior = dict(f)
        raw = readers.extract(readers.frozen(name,paths[name]),data.panel.ids,val,prior)
        if mode == 'run':
            with path.open('xb') as f:
                np.savez(f,**raw)
        files[name] = digest(path)
        reading = arms[name] = evaluate(data,raw)
        if 'message' in reading:
            print(name,[reading['message'][k]['intact']['estimate'] for k in gallery.PANELS])
        del raw,prior
    surface = lexical(data,load(f257/'verified.json')['splits']['train']['frequencies'])
    base = arms['Vector']['message']
    paired = {k:gallery.paired(base,arms[k]['message']) for k in readers.WRITERS[1:]}
    for k,v in arms['Dense']['controls'].items():
        paired['Dense_'+k] = gallery.paired(base,v)
    for k,v in surface.items():
        paired[k] = gallery.paired(base,v)
    checks = primary(arms)
    result = dict(arms=arms,lexical=surface,paired=paired,checks=checks,
                  decision='success' if all(checks.values()) else 'negative',
                  raw=files,setup=digest(out/'setup.json'))
    if mode == 'run':
        write(out/'scores.json',result)
    else:
        assert result == load(out/'scores.json')
        write(out/'verified.json',result)
    print(result['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
