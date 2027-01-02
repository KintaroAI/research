"""F653. A fixed pool lets the two actor projections emit token scores directly.

Scores divide by the token norm only. The omitted actor norm is positive and
common to all 81 candidates for a slot. Margins are in these score units.
"""
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit import require, save
from .model import digest


def unit(table):
    x = table.astype(np.float64)
    lengths = np.sqrt(np.sum(x*x,axis=1))
    require(np.isfinite(lengths).all() and np.all(lengths>1e-12),"invalid pool norm")
    return x/lengths[:,None]


def vocabulary(ids):
    require(ids.shape==(81,) and ids.dtype==np.int64 and 0<=ids[0] and ids[-1]<151643
            and np.all(ids[1:]>ids[:-1]), "ordinary IDs in ascending order")


def source(identity):
    w = np.load(identity/"Aligned.npy",allow_pickle=False)
    with np.load(identity/"pool.npz",allow_pickle=False) as pool:
        ids,table = pool["ids"],pool["table"]
    vocabulary(ids)
    require(w.shape==(1025,4096) and w.dtype==np.float32 and np.isfinite(w).all() and
            table.dtype==np.float32 and table.shape==(81,2048),"F651 actor layout")
    return w,ids,table


def combine(w,q):
    # Column j*81+i scores the ith token at actor position j.
    return np.hstack([block.astype(np.float64)@q.T for block in np.hsplit(w,2)])


def archive(path):
    with np.load(path,allow_pickle=False) as data:
        require(set(data.files)=={"weights","ids"},"folded archive fields")
        weights,ids = data["weights"],data["ids"]
    vocabulary(ids)
    require(weights.shape==(1025,162) and weights.dtype==np.float32 and
            np.isfinite(weights).all(),"folded shape or precision")
    return weights,ids


def build(out,identity):
    """The caller pins the two source files. No example, prompt or label is required."""
    out,identity = Path(out),Path(identity)
    out.mkdir(parents=True,exist_ok=True)
    path = out/"folded.npz"
    require(not path.exists() and not (out/"folded.json").exists(),"fresh fold required")
    start = perf_counter()
    inputs = {name:digest(identity/name) for name in ("Aligned.npy","pool.npz")}
    w,ids,table = source(identity)
    exact64 = combine(w,unit(table))
    packed = exact64.astype(np.float32)
    require(np.isfinite(packed).all(),"invalid folded coefficients")
    with path.open("xb") as f:
        np.savez(f,weights=packed,ids=ids)
    saved,index = archive(path)
    require(np.array_equal(saved,packed) and np.array_equal(index,ids) and
            all(digest(identity/name)==h for name,h in inputs.items()),"fold round trip")
    info = dict(inputs=inputs,files={path.name:digest(path)},shape=list(saved.shape),
                positions=[0,6],vocabulary=len(ids),weights_bytes=saved.nbytes,ids_bytes=ids.nbytes,
                bytes=saved.nbytes+ids.nbytes,file_bytes=path.stat().st_size,
                original_weights_bytes=w.nbytes,table_bytes=table.nbytes,
                original_bytes=w.nbytes+table.nbytes+ids.nbytes,
                build_macs=saved.size*table.shape[1],macs_per_row=saved.size,
                original_macs_per_row=w.size+2*table.size,
                coefficient_max_error=float(np.max(np.abs(exact64-saved))),
                seconds=perf_counter()-start)
    save(out/"folded.json",info)
    return info


def rows(z):
    require(z.dtype==np.float64 and z.shape==(384,1025) and np.isfinite(z).all() and
            np.all(z[:,-1]==1.),"expected float64 [h, scaled E5, 1]")


def top(scores,ids):
    require(np.isfinite(scores).all(),"nonfinite scores")
    # Stable order means the lowest ordinary ID comes first at a tie.
    order = np.argsort(-scores,axis=-1,kind="stable")[...,:2]
    high = np.take_along_axis(scores,order,axis=-1)
    return ids[order[...,0]],ids[order[...,1]],high[...,0]-high[...,1]


def apply(folded_path,design):
    """Return winner, runner-up and margin arrays, each shaped [384,2]."""
    rows(design)
    weights,ids = archive(folded_path)
    scores = design@weights.astype(np.float64)
    return top(scores.reshape(len(design),2,len(ids)),ids)


def bound(z,w,q,stored):
    """Conditional componentwise bound on direct versus folded FP64 products.

    Treat the normalized FP64 table Q and design Z as fixed. Assume ordinary
    IEEE round-to-nearest FP64 multiply/add or FMA dots without overflow or
    underflow. With g(k)=gamma(2k), the direct product (ZW)Q' contributes
    [g(k)+(1+g(k))*g(d)] |Z||W||Q|' for widths k and d. Independently form
    B by summing WQ' in einsum. This adds g(d)|Z||W||Q|'. The remaining terms
    are |Z||B-stored| and g(k)|Z||stored|. The nonnegative bound products
    themselves may round down. At k<=1025, d<=2048, inflation by 1+1e-10
    covers their two dot factors, subtraction and scalar arithmetic.
    """
    def gamma(n):
        v = 2*n*2.**-53
        return v/(1-v)
    k,d = len(w),q.shape[1]
    require(k<=1025 and d<=2048,"unsupported reduction length")
    g,h = gamma(k),gamma(d)
    a = np.abs(z)
    blocks = []
    for block,coeff in zip(np.hsplit(w,2),np.hsplit(stored,2),strict=True):
        block = block.astype(np.float64)
        other = np.einsum("ik,jk->ij",block,q,optimize=False)
        mag = a@(np.abs(block)@np.abs(q).T)
        b = (g+(2+g)*h)*mag+a@np.abs(other-coeff)+g*(a@np.abs(coeff))
        blocks.append(b*(1+1e-10))
    return np.stack(blocks,axis=1)


def diagnostics(z,w,q,ids,stored):
    """Offline only. Reconstruct full actors here for independent comparisons."""
    deployed = stored.astype(np.float64)
    direct = (z@w.astype(np.float64)).reshape(-1,q.shape[1])
    cast = direct.astype(np.float32).astype(np.float64)
    require(np.all(np.linalg.norm(direct,axis=1)>1e-12) and
            np.all(np.linalg.norm(cast,axis=1)>1e-12),"zero actor norm")
    shape = (len(z),2,len(ids))
    ref = (direct@q.T).reshape(shape)
    rounded = (cast@q.T).reshape(shape)
    got = (z@deployed).reshape(shape)
    winners,runners,gap = top(got,ids)
    wanted,second,_ = top(ref,ids)
    previous,_,_ = top(rounded,ids)
    error = np.abs(ref-got)
    limit = bound(z,w,q,deployed)
    require(np.isfinite(limit).all() and (error<=limit).all(),"FP64 bound exceeded")
    # Two times the largest possible class error protects this slot's winner.
    separated = gap>2*limit.max(axis=2)
    require(np.all((winners==wanted)|~separated),"protected winner changed")
    return dict(slots=winners.size,comparisons=got.size,
                disagreements=int((winners!=wanted).sum()),runner_changes=int((runners!=second).sum()),
                ties=int((gap==0).sum()),minimum_margin=float(gap.min()),
                max_error=float(error.max()),max_bound=float(limit.max()),
                within_bound=int((error<=limit).sum()),separated=int(separated.sum()),
                cast_disagreements=int((winners!=previous).sum()),
                cast_max_error=float(np.abs(got-rounded).max()),
                reference_cast_error=float(np.abs(ref-rounded).max()))


def check(folded_path,design,identity):
    """Check a bank against the uncast FP64 reference and actor-rounded scores."""
    rows(design)
    w,ids,table = source(Path(identity))
    weights,index = archive(folded_path)
    q = unit(table)
    require(np.array_equal(ids,index) and
            np.array_equal(weights,combine(w,q).astype(np.float32)),"folded weights or IDs")
    return diagnostics(design,w,q,ids,weights)


def fixtures():
    """Use different token lengths, a tie, and non-representable coefficients."""
    table = np.array([[.125,0],[0,.125],[2,2]],np.float32)
    ids = np.array([3,11,81],np.int64)
    q = unit(table)
    z = np.array([[0.,1.],[.125,1.]])
    w = np.array([[.0625,0,0,.0625],[1,.375,.375,1]],np.float32)
    exact = combine(w,q)
    stored = exact.astype(np.float32)
    scores = (z@stored).reshape(2,2,3)
    best,next_id,gap = top(scores,ids)
    require(best.tolist()==[[3,11],[3,11]] and (next_id==81).all() and (gap>0).all() and
            (combine(w,table)[-1].reshape(2,3).argmax(1)==2).all(),"token normalization")
    a,b,m = top(np.ones((1,2,3)),ids)
    require((a==3).all() and (b==11).all() and (m==0).all(),"stable token tie")
    require((stored!=exact).any(),"missing cast perturbation")
    result = diagnostics(z,w,q,ids,stored)
    require(result["separated"]==4 and result["within_bound"]==12 and
            0<result["max_error"]<=result["max_bound"],"fixture bound")
    wrong = stored[:,[1,0,2,4,3,5]]
    damaged,_,_ = top((z@wrong).reshape(scores.shape),ids)
    require((damaged!=best).all(),"ineffective column exchange")
    for fn,arg in ((unit,np.zeros((2,2),np.float32)),(rows,z)):
        try:
            fn(arg)
        except ValueError:
            continue
        raise ValueError("accepted zero token or malformed design")
    return dict(normalization=1,tie=1,cast=1,bound=1,reject=1)
