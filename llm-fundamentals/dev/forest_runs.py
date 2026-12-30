"""F341. Append sealed blocks, publish immutable replacements and route one global beam."""
from dataclasses import dataclass
from hashlib import sha256
import time

import numpy as np

import beam_index as beam
import keyrate_codec as codec
import scale_index as scale
import tinyindex_wire as compact

BLOCK=384
COUNT=256
SIZE=BLOCK*COUNT
WIDTHS=(8,16,32)
STRATEGIES=('Join','Regroup')
OPEN=(128,64,32,16,8,4,2,1,1)
PRIMARY=tuple(n*BLOCK for n in OPEN)


def freeze(x):
    x.flags.writeable=False
    return x


def stamp(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def identity(start,size,order,edges,total,children):
    h=sha256(np.array([start,size],dtype='<i8').tobytes())
    for x in (order,edges,total):
        if x is not None:
            h.update(np.ascontiguousarray(x))
    for r in children:
        h.update(bytes.fromhex(r.key))
    return h.hexdigest()


@dataclass(frozen=True,eq=False)
class Run:
    start: int
    size: int
    order: object
    edges: np.ndarray
    total: np.ndarray
    children: tuple
    key: str

    @property
    def end(self):
        return self.start+self.size

    @property
    def height(self):
        return scale.height(self.size)

    @property
    def local_bytes(self):
        # Array data plus two 64-bit references for a link. Exclude general allocator overhead.
        return self.total.nbytes+self.edges.nbytes+(16 if self.children else self.order.nbytes)

    def validate(self):
        assert self.key==identity(self.start,self.size,self.order,self.edges,self.total,self.children)
        assert not self.total.flags.writeable and not self.edges.flags.writeable
        if self.children:
            assert self.order is None and self.edges.shape==(2,512)
            left,right=self.children
            assert self.start==left.start and left.end==right.start and self.end==right.end
            assert self.size==left.size*2==right.size*2
            for child in self.children:
                child.validate()
        else:
            assert not self.order.flags.writeable
            assert self.edges.shape==(2*self.size//3-2,512)
            np.testing.assert_array_equal(np.sort(self.order.ravel()),np.arange(self.start,self.end))


def sealed(start,keys):
    """Local grouping sees exactly this chronological range of decoded keys."""
    n=len(keys)
    assert start>=0 and start%n==0
    order,summary=scale.construct(keys,'Grouped')
    order=freeze(order+np.int32(start))
    total=freeze(keys.sum(0))
    raw=(start,n,order,freeze(summary),total,())
    return Run(*raw,identity(*raw))


def join(left,right):
    """The new arrays contain only the two children and the root sum."""
    assert left.end==right.start and left.size==right.size and left.start%(2*left.size)==0
    links=freeze(beam.units(np.stack([left.total,right.total])).astype('<f2'))
    total=freeze(left.total+right.total)
    raw=(left.start,2*left.size,None,links,total,(left,right))
    return Run(*raw,identity(*raw))


def layout(sizes):
    start=0
    for n in sizes:
        scale.height(n)
        assert start%n==0
        start+=n
    assert start>0 and tuple(sorted(sizes,reverse=True))==tuple(sizes)
    return start


def counts(sizes,b):
    layout(sizes)
    heights=list(map(scale.height,sizes))
    charged=[]
    active=0
    for level in range(max(heights),0,-1):
        offered=2*(active+heights.count(level))
        active=min(b,offered)
        charged.append(offered)
    return charged,active*3


def retained(runs):
    # Count each array owner exactly once even when a pinned reader shares its handles.
    owners=set(runs)
    todo=list(owners)
    while todo:
        for child in todo.pop().children:
            if child not in owners:
                owners.add(child)
                todo.append(child)
    return sum(r.local_bytes for r in owners)


def publish(stack,prepared,merge):
    """Replace two handles only after verifying that the candidate spans the same positions."""
    if merge:
        left,right=stack[-2:]
        assert prepared.start==left.start and prepared.end==right.end
        assert left.end==right.start and left.size==right.size
        stack=stack[:-2]
    assert prepared.start==(stack[-1].end if stack else 0)
    return (*stack,prepared)


def grow(packets,book,kind,announce=False):
    """One publisher, a pinned snapshot and no writes to published runs."""
    assert kind in STRATEGIES and packets.shape==(SIZE,48) and not packets.flags.writeable
    stack=()
    pinned=()
    events=[]
    starts=time.monotonic()
    costs=[]
    for step in range(1,COUNT+1):
        merge=False
        while True:
            began=time.monotonic()
            end=step*BLOCK
            if merge:
                left,right=stack[-2:]
                start=left.start
                assert left.end==right.start and right.end==end and left.size==right.size
                parents=[left.key,right.key]
            else:
                start=end-BLOCK
                parents=[]
            section=packets[start:end]
            before=stamp(section)
            if merge and kind=='Join':
                item=join(left,right)
            else:
                item=sealed(start,codec.read(section,book)[0])
            assert stamp(section)==before and item.end==end
            peak=retained((*stack,*pinned,item))
            stack=publish(stack,item,merge)
            if merge:
                del left,right
            assert layout([r.size for r in stack])==end
            costs.append(time.monotonic()-began)
            events.append(dict(batch=step,start=start,n=end-start,packets=before,parents=parents,
                               written=item.local_bytes,peak=peak,live=retained(stack),key=item.key))
            if not merge and step==COUNT:
                pinned=stack
                assert tuple(r.size for r in pinned)==PRIMARY
                for r in pinned:
                    r.validate()
            if len(stack)<2 or stack[-1].size!=stack[-2].size:
                break
            merge=True
        if announce and step%32==0:
            print(kind,'published',step,'batches after',round(time.monotonic()-starts,2),'seconds')
    assert len(stack)==1 and stack[0].size==SIZE and len(events)==2*COUNT-1
    for r in (*stack,*pinned):
        r.validate()
    return pinned,stack,events,costs


def flatten(runs):
    """Assemble read-only arrays for the vectorized reader from immutable fragments."""
    sizes=tuple(r.size for r in runs)
    n=layout(sizes)
    spans=np.cumsum((0,*sizes[:-1])).tolist()
    assert spans==[r.start for r in runs]
    depth=max(r.height for r in runs)
    chunks=[[] for _ in range(depth)]
    ordering=[]
    def visit(run):
        height=run.height
        if run.children:
            chunks[height-1].append(run.edges)
            for child in run.children:
                visit(child)
        else:
            ordering.append(run.order)
            for d in range(height):
                length=1<<(height-d)
                chunks[d].append(run.edges[length-2:2*length-2])
    for run in runs:
        visit(run)
    packed=freeze(np.concatenate([layer for level in chunks for layer in level]))
    slots=freeze(np.vstack(ordering))
    assert packed.shape==(2*n//3-2*len(runs),512) and slots.shape==(n//3,3)
    np.testing.assert_array_equal(np.sort(slots.ravel()),np.arange(n))
    return slots,packed


def layers(sizes,packed):
    # A level covers a prefix of the bank. Shallower trees enter only at their own height.
    start=0
    result=[]
    for d in range(max(map(scale.height,sizes))):
        count=sum((n//3)>>d for n in sizes if scale.height(n)>d)
        result.append(packed[start:start+count])
        start+=count
    assert start==len(packed)
    return result


def search(q,sizes,slots,packed,b):
    """Beam IDs address positions within a level. The returned trace adds global heap bases."""
    n=layout(sizes)
    heights=list(map(scale.height,sizes))
    highest=(n//3-1).bit_length()
    depth=layers(sizes,packed)
    assert packed.shape[1]==(64 if packed.dtype==np.uint8 else 512)
    assert packed.dtype in (np.float16,np.uint8)
    active=np.empty((len(q),0),dtype='<i4')
    trajectory=[]
    starts=np.cumsum((0,*sizes[:-1]),dtype='i4')//3
    for d in range(len(depth)-1,-1,-1):
        newer=(starts[np.array(heights)==d+1]>>(d+1))
        roots=np.broadcast_to(newer,(len(q),len(newer)))
        all_nodes=np.column_stack((active,roots))
        children=(all_nodes[...,None]*2+np.arange(2,dtype='<i4')).reshape(len(q),-1)
        assert children.max()<len(depth[d])
        if packed.dtype==np.uint8:
            scores=compact.scores('Q64',depth[d],children,q,None)
        else:
            scores=beam.dot(q,depth[d],children)
        top=np.argsort(-scores,axis=1,kind='stable')[:,:b]
        active=np.take_along_axis(children,top,axis=1)
        trajectory.append(children+(1<<(highest-d)))
    path=np.column_stack(trajectory)
    selected=slots[active].reshape(len(q),-1)
    expected,m=counts(sizes,b)
    assert path.shape[1]==sum(expected) and selected.shape[1]==m
    assert np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
    return path,selected
