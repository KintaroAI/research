"""F440. Separate the writer and listener streams and qualify natural continuation."""
import numpy as np

from listener_score import design
from subword_common import load, stream

PHASES = {'writer':(0,210000000,32768,4402), 'listener':(212000000,None,16384,4403)}


def held_types(corpus):
    freq = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    choices = np.flatnonzero((freq>=3000)&(freq<=30000))
    return np.random.default_rng(4401).permutation(choices)[:476]


def schedule(corpus,held,protected):
    """Keep contiguous training examples in a single line. Block all shared eight-ID prefixes."""
    v = [bytes.fromhex(piece) for piece in load(corpus/'pieces.json')]
    newline = np.array([b'\n' in word for word in v])
    text = stream(corpus,'train')
    protected = np.unique(np.ascontiguousarray(protected[:,:8]).view('V16').ravel())
    result = {}
    for name,(lo,hi,steps,seed) in PHASES.items():
        rows = np.lib.stride_tricks.sliding_window_view(text[lo:hi],24)[::8]
        skip = newline.copy()
        if name=='listener':
            skip[held] = True
        prefix = rows[:,:8].view("V16")[:,0]
        valid = np.empty(len(rows),bool)
        for start in range(0,len(rows),262144):
            sl = slice(start,start+262144)
            valid[sl] = ~skip[rows[sl]].any(1)
        eligible = np.flatnonzero(valid)
        rng = np.random.default_rng(seed)
        # The first eligible entries of one permutation define the single schedule.
        rng.shuffle(eligible)
        trial = eligible[:steps*256+262144]
        loc = np.searchsorted(protected,prefix[trial])
        keep = protected[np.minimum(loc,len(protected)-1)]!=prefix[trial]
        use = trial[keep][:steps*256]
        assert len(use)==steps*256 and valid[use].all()
        result[name] = (lo+use*8).astype('<i4')
    return result


def panels(corpus,arc,third):
    with np.load(third/'records.npz') as z:
        other = z['text'][:,48:88].copy()
        np.testing.assert_array_equal(other,stream(corpus,'report')[z['starts'][:,None]+np.arange(48,88)])
    return dict(pilot=arc['pilot'],base=arc['report'],other=other,
                held=held_types(corpus))


def groups(panel):
    found = {}
    for key,expected in [('base',(8192,4441,1053,1596)),('other',(4096,1937,496,754))]:
        z = panel[key]
        markers = found[key] = design(z[:,:16],z[:,16:24])
        markers['held'] = np.isin(z[:,:15],panel['held'])
        assert (len(z),markers['eligible'].sum(),markers['strict'].sum(),
                markers['held'].any(1).sum())==expected
        assert markers['neither'].sum()>10000
    return found


def inputs(panel):
    return np.vstack([panel[k][:,:16] for k in ('pilot','base','other')])
