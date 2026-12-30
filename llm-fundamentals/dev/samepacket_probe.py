"""F303. Ask whether a correct address delivers the intended details."""
import json

import numpy as np

import neighbor_probe as base
from keyrate_codec import values
from neighbor_panel import BANK,TAGS

MODELS = ('Mean','Next','Synopsis','Current','Both')
MODES = ('original','query','candidates','both')
ROW = np.arange(336)
TRUE = ROW ^ 4
CANDIDATES = (TRUE//4*4)[:,None]+np.arange(4)
# Rotate only inside the same four-candidate gallery. All three donors keep
# the text length, marker position, marker side, orientation and other cues.
DONORS = np.stack([(ROW//4)*4+(ROW+j)%4 for j in (1,2,3)])


def interval(x):
    assert x.shape==(336,) and np.isfinite(x).all()
    return base.interval(x.reshape(42,8))


def root_name(name):
    return name if name=='Mean' else name+'Root'


def representations(wire,center,panel):
    """Use the exact F290 format for its independent CPU auditor and address checks."""
    x = values(wire) if wire.dtype==np.uint8 else wire.astype('f8')
    assert x.shape[1:]==center.shape and np.isfinite(center).all()
    assert len(x) in (336,336*len(TAGS))
    sim,scores = base.scores((x-center).reshape(-1,336,len(center)))
    _,top = base.pool(sim,panel['pool'],42)
    return dict(wire=wire,center=center,sim=sim,nearest=top,**scores)


def summarize(data,panel,decoded):
    # Unlike F290, pass the terminal reader of this very writer.
    cases = {k:v for k,v in data.items() if k not in ('wire','center','nearest','sim')}
    report,_ = base.measure(data['sim'],cases,panel,decoded)
    w = data['wire']
    report['spread'] = base.spread(w,values(w) if w.dtype==np.uint8 else w)
    return report


def readable(panel,decoded,swapped):
    """Direct reconstruction and donor checks, before conditioning on any address."""
    truth,pos = panel['ids'][0],panel['pos']
    assert decoded.shape==(336,16) and swapped.shape==(3,336,16)
    assert decoded.dtype==swapped.dtype==np.uint16 and decoded.max()<10000
    np.testing.assert_array_equal(swapped,decoded[DONORS])
    ok = decoded==truth
    marker = ok[ROW,pos]
    other = ok.sum(1)-marker
    donor = swapped==truth
    return dict(token=interval(ok.mean(1)),exact=interval(ok.all(1)),marker=interval(marker),
                other15=interval(other==15),other_token=interval(other/15),
                donor_token=interval(donor.mean((0,2))),donor_exact=interval(donor.all(2).mean(0)),
                donor_marker=interval(donor[:,ROW,pos].mean(0)))


def credited(weights,panel,decoded,swapped,reference):
    """Read every candidate once. Take expectations over ties, without dropping failures."""
    truth,pos = panel['ids'][0],panel['pos']
    exact = (decoded==truth).all(1)
    word = decoded[ROW,pos]
    expected = truth[ROW,pos]
    marker = word==expected
    w = weights[ROW,ROW%4]
    selected = lambda flag:(weights*flag[CANDIDATES]).sum(1)
    sel = selected(exact)
    sel_mark = selected(marker)
    correct = w*exact[TRUE]
    m = w*marker[TRUE]
    both = correct*exact
    pair = sel*exact
    # An apparently right word at the wrong address must never improve accuracy.
    false = ((word[CANDIDATES]==expected[TRUE,None])&(CANDIDATES!=TRUE[:,None]))
    false = (weights*false).sum(1)
    wrong = w*(swapped==truth).all(2).mean(0)[TRUE]
    wrong_mark = w*(swapped[:,ROW,pos]==expected).mean(0)[TRUE]
    available = exact[TRUE]
    uniform = available*.25
    separately = w*(reference==truth).all(1)[TRUE]
    fields = dict(address=w,joint=correct,marker=m,both_joint=both,both_marker=m*marker,
                  uniform_joint=uniform,uniform_marker=marker[TRUE]*.25,uniform_both=uniform*exact,
                  swapped_joint=wrong,swapped_marker=wrong_mark,false_marker=false,
                  over_uniform=correct-uniform,over_swapped=correct-wrong,
                  selected=sel,selected_marker=sel_mark,selected_both=pair,
                  exact_bias=sel-exact[CANDIDATES].mean(1),marker_bias=sel_mark-marker[CANDIDATES].mean(1),
                  separate=separately,over_separate=correct-separately)
    rec = {k:interval(x) for k,x in fields.items()}
    rec['precision_both'] = float(both.sum()/pair.sum()) if pair.sum() else None
    return rec


def replay(data,post,panel,decoded,swapped,reference):
    """Change the ranking inputs. Score the original openings throughout."""
    wire,center = data['wire'][:336],data['center']
    v = values(post)
    original,opened = (base.normalize(x-center) for x in (values(wire),v))
    np.testing.assert_array_equal(post[(decoded==panel['ids'][0]).all(1)],
                                  wire[(decoded==panel['ids'][0]).all(1)])
    sim = [data['intact'].reshape(336,4)]
    for x,y in ((opened,original),(original,opened),(opened,opened)):
        sim.append((x@y.T)[ROW[:,None],CANDIDATES])
    votes = base.vote(np.stack(sim))
    stats = dict(spread=base.spread(post,v))
    for mode,w in zip(MODES,votes,strict=True):
        rec = stats[mode] = credited(w,panel,decoded,swapped,reference)
        if mode!='original':
            rec['changed'] = interval(1.-np.minimum(w,votes[0]).sum(1))
            rec['delta'] = {k:base.delta(rec[k],stats['original'][k])
                            for k in ('address','joint','marker','both_joint','exact_bias','marker_bias')}
    return dict(wire=post,sim=np.stack(sim),votes=votes),stats


def examples(key,panel,pieces,decoded,view,replayed):
    """A four-way comparison, both ends opened, plus the nearest pooled story."""
    def field(i):
        ids = panel['ids'][0,i]
        text = b''.join(pieces[j] for j in decoded[i]).decode(errors='replace')
        return dict(row=int(i),text=str(panel['text'][i]),family=BANK[i%8],read=text,
                    exact=bool(np.array_equal(ids,decoded[i])),marker=bool(ids[panel['pos'][i]]==decoded[i,panel['pos'][i]]))
    for i in ROW:
        def top(k):
            scores = replayed['sim'][k,i]
            w = replayed['votes'][k,i]
            j = int(scores.argmax())
            return dict(**field(CANDIDATES[i,j]),cosine=float(scores[j]),credit=float(w[i%4]),ties=int((w>0).sum()))
        yield json.dumps(dict(key=key,query=field(i),choice=top(0),both=top(3),
                              pooled=field(view['nearest'][i,0])),allow_nan=False,ensure_ascii=True)+'\n'


def decision(views,returns,prior):
    """Original Both is fixed as primary. No replacement by the best post hoc policy."""
    full = views['Both']['full']
    address = full['intact']
    read = returns['Both']['original']
    paired = {}
    for name in ('Mean','Current','Next','Synopsis','BothRoot'):
        ref = returns[name]['original']
        paired[name] = {k:base.delta(read[k],ref[k]) for k in ('address','joint','marker','both_joint')}
    for name in ('Trigram','Shift','Frequency'):
        paired[name] = dict(address=base.delta(address,prior['views'][name]['full']['intact']))
    paired['BothWord'] = dict(address=base.delta(address,views['BothWord']['full']['intact']))
    gates = dict(rate=address['estimate']>=.4,lower=address['ci95'][0]>.25,
                 directions=min(address['directions'])>.25,orientations=min(address['orientations'])>.25,
                 pool=full['pool']['p5']['estimate']>.25,neutral=full['over_neutral']['ci95'][0]>0,
                 spread=all(not views[k]['spread']['collapsed'] for k in ('BothRoot','Both')))
    gates.update({k:paired[k]['address']['ci95'][0]>0 for k in ('Mean','Shift','Trigram')})
    detail = dict(rate=read['joint']['estimate']>=.30,uniform=read['over_uniform']['ci95'][0]>0,
                  swapped=read['over_swapped']['ci95'][0]>0)
    search,opened = all(gates.values()),all(detail.values())
    return dict(search=search,readable=opened,checks=dict(address=gates,readable=detail),
                decision='success' if search and opened else 'negative',paired=paired)
