"""F479. Fixed-size write-time tags and genuinely bounded posting lookup."""
import numpy as np

PAD = 65535
V = 10000
LENGTHS = (1024,8192,65536,524288)
METHODS = ('Even','Shortest','Rescore','Long')
FACTORS = (8,32,128)


def tag(raw,df,letters):
    """Choose at most eight distinct letter-bearing IDs by frequency then ID."""
    out = np.empty((len(raw),8),dtype='<u2')
    for start in range(0,len(raw),8192):
        part = slice(start,start+8192)
        values = np.sort(raw[part],axis=1)
        keep = letters[values]
        keep[:,1:] &= values[:,:-1]!=values[:,1:]
        ranks = np.where(keep,df[values],2**31)
        pos = np.argsort(ranks,axis=1,kind='stable')[:,:8]
        out[part] = np.take_along_axis(np.where(keep,values,PAD),pos,axis=1)
    return out


def sparse(tags):
    flat = tags.ravel()
    index = np.argsort(flat,kind='stable')
    selected = index[:int((flat!=PAD).sum())]
    counts = np.bincount(flat[selected],minlength=V)
    ptr = np.r_[0,np.cumsum(counts)].astype('<u4')
    return ptr,(selected//8).astype('<u4')


def plan(length,limit,mode):
    if limit is None:
        return length.copy()
    assert limit>=0
    if not len(length):
        return length.copy()
    allocation = np.zeros_like(length)
    ranked = np.argsort(-length if mode=='Long' else length,kind='stable')
    if mode=='Even':
        allocation[:] = limit//len(length)
        allocation[ranked[:limit%len(length)]] += 1
        return np.minimum(allocation,length)
    assert mode in ('Shortest','Rescore','Long')
    allocation[ranked] = np.diff(np.r_[0,np.minimum(limit,np.cumsum(length[ranked]))])
    return allocation


def midpoints(items,number):
    if number==len(items):
        return items
    if number==0:
        return items[:0]
    return items[((2*np.arange(number)+1)*len(items))//(2*number)]


def winners(ids,score):
    """Linear selection over reached records, breaking ties by earliest slot."""
    if len(ids)<8:
        used = set(ids)
        extra = np.array([j for j in range(8) if j not in used][:8-len(ids)],dtype='<u4')
        ids = np.r_[ids,extra]
        score = np.r_[score,np.zeros(len(extra))]
    kth = np.partition(score,len(score)-8)[-8]
    above = np.flatnonzero(score>kth)
    ties = np.flatnonzero(score==kth)
    need = 8-len(above)
    if len(ties)>need:
        ties = ties[np.argpartition(ids[ties],need-1)[:need]]
    group = np.r_[above,ties]
    order = np.lexsort((ids[group],-score[group]))
    return ids[group[order]],int((score==kth).sum())


class Index:
    """Scratch is allocated once. Clear exactly the cells used during a search."""
    def __init__(self,tags,weights,letters):
        self.tags = tags
        self.weights = weights
        self.letters = letters
        self.ptr,self.slots = sparse(tags)
        self.total = np.zeros(len(tags))
        self.lookup = np.zeros(PAD+1)
        assert (self.weights[self.letters]>0).all()

    def query(self,text,method,cap):
        keys = np.unique(text[self.letters[text]])
        bounds = self.ptr[keys].astype('i8')
        length = self.ptr[keys+1].astype('i8')-bounds
        size = plan(length,cap,method)
        pieces = []
        for k,at,n,take in zip(keys,bounds,length,size,strict=True):
            if take:
                hit = midpoints(self.slots[at:at+n],take)
                old = self.total[hit]
                pieces.append(hit[old==0.])
                self.total[hit] = old+self.weights[k]
        ids = np.concatenate(pieces) if pieces else self.slots[:0]
        scores = self.total[ids]
        self.total[ids] = 0.
        probes = 0
        if method in ('Rescore','Long'):
            self.lookup[keys] = self.weights[keys]
            ordered = np.sort(self.tags[ids],axis=1)
            scores = np.cumsum(self.lookup[ordered],axis=1)[:,-1]
            self.lookup[keys] = 0.
            probes = len(ids)*8
        top,ties = winners(ids,scores)
        return top,ids,[int(size.sum()),len(ids),probes,ties]
