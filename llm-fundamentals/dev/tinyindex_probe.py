"""F338. Evaluate after routing, including all costs and the guarded width-eight decision."""
import numpy as np

from breadth_probe import draws,interval
from beam_probe import score,summary
from tinyindex_wire import BEAMS,CANDIDATES,ALL,size

TAIL=.05/(3*len(CANDIDATES))
BASE_BYTES=384*48


def cost(kind,b):
    n=sum(min(2**j,2*b) for j in range(1,8))
    m=3*b
    width=size(kind)
    projected=kind.startswith('Sign')
    fit=kind.startswith('Fit')
    scans=n*width+m*48
    table_refs=m*32+(n*width*2//3 if fit else 0)
    table_bytes=1024*(m+(n if fit else 0))
    extra=4194304 if fit and width!=48 else 0
    project=512*8*width if projected else 0
    return dict(width=width,internal=n,leaf=m,scores=n+m,payload=scans,
                storage=BASE_BYTES+768+254*width,dictionary_entries=table_refs,
                dictionary_bytes=table_bytes,combined=scans+table_bytes,extra_book=extra,
                leaf_order_reads=2*m,combined_projection=scans+table_bytes+4*project,
                projection_bytes=4*project,projection_terms=project,sign_bits=(n*width*8 if projected else 0),
                vector_terms=512*(m+(0 if projected else n)))


def scan_cost(n,compact):
    assert 0<n<=131072
    return dict(entries=n,payload=BASE_BYTES,extra_ids=n*2 if compact else 0,
                projected_coordinates=n*16,dictionary_bytes=n*32,norm_bytes=n*8,
                reads=384*32*2,read_bytes=384*32*16)


def views(rows):
    return {str(b):{k:summary(v) for k,v in bank.items()} for b,bank in rows.items()}


def margin(x):
    ref=interval(x.reshape(48,16))
    values=np.array(ref['episodes'])
    ref['lower']=float(np.quantile(values[draws()].mean(1),TAIL))
    return ref


def consider(rows):
    base=rows['Half']
    tests={}
    for kind in CANDIDATES:
        recall,precision=rows[kind].T
        error=precision-base[:,1]
        contrasts=dict(recall=margin(recall-.90*base[:,0]),minimum=margin(.03+error),
                       maximum=margin(.03-error))
        budget=cost(kind,8)
        point=all(q['estimate']>=-1e-12 for q in contrasts.values()) and budget['payload']<BASE_BYTES
        bounds=point and all(q['lower']>=-1e-12 for q in contrasts.values())
        tests[kind]=dict(margins=contrasts,point=point,bounds=bounds,
                         fraction=float(recall.mean()/base[:,0].mean()),
                         precision_change=float(error.mean()),
                         dictionary_over=budget['combined']>BASE_BYTES+384*1024)
    passed=[k for k,v in tests.items() if v['bounds']]
    best=min(passed,key=lambda k:(size(k),-rows[k][:,0].mean(),k),default=None)
    decision='success' if best else 'inconclusive' if any(v['point'] for v in tests.values()) else 'negative'
    return dict(tests=tests,tail=TAIL,winner=best,decision=decision)


def benchmark(rows,scan_costs):
    costs={str(b):{k:cost(k,b) for k in ALL} for b in BEAMS}
    return dict(views=views(rows),costs=costs,scan=scan_costs,**consider(rows[8]))
