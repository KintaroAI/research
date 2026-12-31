"""F561. Join two existing trees and change admission only for capped posting lists."""
from heapq import heappush,heapreplace
import math

import numpy as np
from beam_index import dot
from prekey_index import unit
from rare_index import events
from recsa_blendlist_index import alternate
from recsa_doublebank_data import N,Q

NAMES = ('Even','RareKeys','Tree','Lex','Mix','Shift','Wide','Exact','Reverse','Sample')
POLICIES = ('Lex','Reverse','Sample')
eq = np.testing.assert_array_equal


def tree(keys,old,new):
    """The old archive omitted its root. Compute that node from immutable keys."""
    left = np.vstack((unit(unit(keys[:N]).sum(0,keepdims=True)).astype('f2'),old))
    assert left.shape==new.shape==(32767,128)
    root = unit(unit(keys).sum(0,keepdims=True)).astype('f2')
    layers = [root]
    for power in range(15):
        s = slice((1<<power)-1,(2<<power)-1)
        layers.extend((left[s],new[s]))
    return np.vstack(layers)


def beam(order,nodes,v,keys,width):
    q = unit(v)
    ranks = np.zeros((len(q),1),'<i4')
    charge = 0
    for _ in range(15):
        children = (2*ranks[:,:,None]+np.arange(1,3,dtype='i4')).reshape(len(q),-1)
        z = dot(q,nodes,children)
        top = np.argsort(-z,axis=1,kind='stable')[:,:width]
        ranks = np.take_along_axis(children,top,axis=1)
        charge += children.shape[1]
    seen = order[ranks-32767].reshape(len(q),-1)
    assert (charge,seen.shape[1])=={29:(642,87),64:(1278,192)}[width]
    ids = []
    for i in range(0,len(q),32):
        s = slice(i,i+32)
        x = seen[s]
        price = (q[s,None]*keys[x]).sum(-1)
        ids.append(np.take_along_axis(x,np.lexsort((x,-price),axis=1)[:,:16],axis=1))
    return np.vstack(ids),seen


class Index:
    """Share frequency counts for evaluation. Each policy needs one set of lists."""

    def __init__(self,text,letters,b):
        self.text = text
        self.letters = letters
        rng = np.random.default_rng([5611,b])
        self.priority = rng.bit_generator.random_raw(len(text))
        assert len(np.unique(self.priority))==len(text)
        self.df = {}
        first,last,sample = {},{},{}
        updates = 0
        for i,row in enumerate(text):
            priority = -int(self.priority[i])
            for t in events(row,letters):
                count = self.df.get(t,0)
                self.df[t] = count+1
                if count==0:
                    first[t],last[t],sample[t] = [],[],[]
                if count<16:
                    first[t].append(i)
                    heappush(sample[t],(priority,i))
                else:
                    last[t].pop(0)
                    if priority>sample[t][0][0]:
                        heapreplace(sample[t],(priority,i))
                        updates += 1
                last[t].append(i)
        for k,heap in sample.items():
            sample[k] = sorted(i for _,i in heap)
        self.store = dict(Lex=first,Reverse=last,Sample=sample)
        total = sum(self.df.values())
        links = sum(map(len,first.values()))
        self.profile = dict(keys=len(first),events=total,links=links,reverse=total-links,
                            sample=updates,priority_bytes=self.priority.nbytes,
                            packed=12*len(first)+4*(links+1))
        self.weights = {k:math.log2((len(text)+1)/(n+1)) for k,n in self.df.items()}

    def lookup(self,q):
        """Share raw event reconstruction across arms in this offline comparison only."""
        request = events(q,self.letters)
        clues = sorted(((self.df[k],k) for k in request if k in self.df))[:16]
        lookup = {}
        result = dict(terms=[k for _,k in clues[:8]])
        for k in ('RareKeys',*POLICIES):
            bucket = self.store['Lex' if k=='RareKeys' else k]
            active = clues[:16 if k=='RareKeys' else 8]
            reached = [i for _,t in active for i in bucket[t]]
            ids = set(reached)
            size = len(ids)
            for low in range(16):
                if len(ids)>=16:
                    break
                ids.add(low)
            assert len(ids)<=256 and len(reached)<=16*len(active)
            for i in ids:
                if i in lookup:
                    continue
                record = events(self.text[i],self.letters)
                matches = request&record
                score = math.fsum(self.weights[t] for t in matches)
                lookup[i] = (-score,i,len(record),len(matches))
            ranked = sorted(lookup[i] for i in ids)
            result[k] = [a[1] for a in ranked[:16]]
            result[k+'_work'] = (len(request),len(active),len(reached),size,len(ids)-size,
                                 sum(a[2] for a in ranked),sum(a[3] for a in ranked))
            if k!='RareKeys':
                result[k+'_visits'] = reached
        result['offline'] = len(lookup)
        return result

    def search(self,q):
        n = len(q)
        trace = dict(terms=np.full((n,8),-1,'i4'),offline=np.empty(n,'i4'))
        for k in ('RareKeys',*POLICIES):
            trace[k] = np.empty((n,16),'i4')
            trace[k+'_work'] = np.empty((n,7),'i4')
            if k!='RareKeys':
                trace[k+'_visits'] = np.full((n,128),-1,'i4')
        for i,row in enumerate(q):
            for k,a in self.lookup(row).items():
                if k=='offline':
                    trace[k][i] = a
                else:
                    trace[k][i,:len(a)] = a
        return trace


def menu(numbers):
    a = numbers['Tree']
    b = numbers['Lex']
    rotated = np.vstack([np.roll(x,Q//2,axis=0) for x in np.split(b,2)])
    mix = alternate(a,b)
    return dict(Even=numbers['Even'],RareKeys=numbers['RareKeys'],Tree=a,Lex=b,Mix=mix,
                Wide=alternate(numbers['Even'],numbers['RareKeys']),Shift=alternate(a,rotated),
                Exact=mix,Reverse=alternate(a,numbers['Reverse']),Sample=alternate(a,numbers['Sample']))


def coverage(z,truth,text,letters):
    """Count accessible sources only in evaluation, after selecting both records."""
    before = np.zeros(len(truth),bool)
    for i in np.flatnonzero(truth>=0):
        before[i] = bool(events(text[truth[i]],letters)&set(z['terms'][i]))
    found = {'Before':before}
    for k in POLICIES:
        after = (truth>=0)&(z[k+'_visits']==truth[:,None]).any(1)
        assert (after<=before).all()
        found[k] = after
    return found
