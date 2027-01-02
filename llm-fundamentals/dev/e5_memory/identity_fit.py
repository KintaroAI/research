"""F651. Prepare one packed old moment, then fit just two actor positions on CPU."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from . import campaign, moments as m
from .audit import load, require, save
from .model import digest
from .read_fit import FILES, load_adapter, training_data


METHODS = ("Aligned", "Deranged")
N, WIDTH, SEED = 2688, 1025, 651
BASE = np.r_[0:256, 1024]
EXTRA = slice(256, 1024)
COLS = np.r_[0:2048,8192:10240]
OUTPUTS = ("permutation.npy", "Aligned.npy", "Deranged.npy")


def store(path, a):
    with path.open("xb") as f:
        np.save(f, a, allow_pickle=False)
    b = np.load(path, allow_pickle=False)
    require(a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
            ("round trip", path))
    return digest(path)


def unpack(path):
    v = np.load(path, allow_pickle=False)
    require(v.shape == (WIDTH*(WIDTH+1)//2,) and v.dtype == np.float64, "packed moment")
    i,j = np.triu_indices(WIDTH)
    c = np.empty((WIDTH, WIDTH))
    c[i,j] = c[j,i] = v
    return c


def prepare(prior, moments, out):
    """Only this process reads old vectors. Keep the moment unscaled until the update."""
    torch.set_num_threads(1)
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    require(not (out/"old.json").exists(), "fresh preparation required")
    net = load_adapter(prior, "cpu")
    source = prior/"train.npy"
    sha = digest(source)
    require(sha == load(prior/"fit.json")["files"]["train.npy"], "old training vectors")
    x = np.load(source, allow_pickle=False)
    require(x.shape == (N,768) and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5),
            "old E5 archive")
    h = m.hidden(net,x)
    u = np.column_stack((h[:,:-1], x, h[:,-1]))
    c = m.moment(u)
    packed = c[np.triu_indices(WIDTH)]
    path = out/"moment.npy"
    stamp = store(path,packed)
    restored = unpack(path)
    require(np.array_equal(restored,c), "asymmetric moment")
    ref = np.load(moments/"moment.npy",allow_pickle=False)
    ref_sha = digest(moments/"moment.npy")
    previous = load(moments/"Full"/"fit.json")
    require(ref.shape == (257,257) and ref.dtype == np.float64 and
            previous["moment_sha256"] == ref_sha and
            previous["prior_sha256"] == digest(prior/"adapter.pt"), "F637 source")
    err = float(np.max(np.abs(restored[np.ix_(BASE,BASE)]-ref)))
    require(err <= 1e-12, "F637 principal submatrix")
    report = dict(rows=N, features=WIDTH, bytes=packed.nbytes, file_bytes=path.stat().st_size,
                  sha256=stamp, source_sha256=sha, prior_sha256=previous["prior_sha256"],
                  reference_sha256=ref_sha, principal_error=err,
                  **m.inspect(restored), **m.identity(u,restored))
    report["seconds"] = perf_counter()-start
    save(out/"old.json",report)
    return report


def permutation():
    order = np.random.default_rng(SEED).permutation(N)
    p = np.empty(N,np.int64)
    p[order] = np.roll(order,1)
    require(np.array_equal(np.sort(p),np.arange(N)) and (p!=np.arange(N)).all(),
            "invalid extra-feature donors")
    return p


def ingredients(prior,incoming,out):
    net = load_adapter(prior,"cpu")
    x,rows,table,_ = training_data(incoming)
    h = m.hidden(net,x)
    g = m.moment(h)
    energy = float(np.trace(g)/len(g))
    scale = float(np.sqrt(energy/np.mean(np.square(x,dtype=np.float64))))
    ridge = float(1e-4*np.trace(g)/len(g))
    z = np.column_stack((h[:,:-1], scale*x.astype(np.float64), h[:,-1]))
    c = unpack(out/"moment.npy")
    m.inspect(c)
    c[EXTRA,:] *= scale
    c[:,EXTRA] *= scale
    require(np.isfinite(scale) and scale>0 and np.allclose(np.square(z[:,EXTRA]).mean(),
            energy,rtol=1e-13,atol=0) and c[-1,-1]==1., "feature scaling")
    w = np.zeros((WIDTH,len(COLS)))
    w[BASE] = m.weights(net.state_dict())[:,COLS]
    y = table.numpy()[rows.numpy()[:,(0,4)]].reshape(N,len(COLS)).astype(np.float64)
    return z,c,w,y,scale,ridge


def baseline(z,c,w,y,reference=None):
    h = np.ascontiguousarray(z[:,BASE])
    w0 = w[BASE]
    small = c[np.ix_(BASE,BASE)] if reference is None else reference
    a,_,ridge = m.system(m.moment(h),small,"Full")
    rhs = np.empty_like(w0)
    for sl in (slice(0,2048),slice(2048,4096)):
        rhs[:,sl] = h.T@(y[:,sl]-h@w0[:,sl])/N
    cast,stats = m.solve(a,rhs,w0)
    d = cast.astype(np.float64)-w0
    objective = float(np.square(h@cast-y).sum()/N + m.quadratic(small,d)
                      + ridge*np.square(d).sum())
    return cast,objective,stats


def qualification(prior,incoming,moments,out):
    torch.set_num_threads(1)
    old = load(out/"old.json")
    previous = load(moments/"Full"/"fit.json")
    require(old["sha256"] == digest(out/"moment.npy") and
            old["reference_sha256"] == digest(moments/"moment.npy") and
            old["prior_sha256"] == digest(prior/"adapter.pt") == previous["prior_sha256"] and
            previous["incoming"] == {f:digest(incoming/f) for f in FILES}, "reference inputs")
    z,c,w,y,scale,ridge = ingredients(prior,incoming,out)
    reference = np.load(moments/"moment.npy",allow_pickle=False)
    require(np.max(np.abs(c[np.ix_(BASE,BASE)]-reference))<=1e-12 and
            np.isclose(ridge,previous["lambda"],rtol=1e-12,atol=0), "F637 block or ridge")
    cast,cost,stats = baseline(z,c,w,y,reference)
    full = load_adapter(moments/"Full","cpu")
    expected = m.weights(full.state_dict())[:,COLS]
    diff = np.abs(cast-expected)
    require(diff.max() == 0, ("F637 Full actor weights",diff.max()))
    zero = float(np.max(np.abs(z@w - z[:,BASE]@w[BASE])))
    require(zero<=1e-11 and not w[EXTRA].any() and np.all(z[:,-1]==1), "initial actor output")
    p = permutation()
    changed = int(np.any(z[:,EXTRA]!=z[p,EXTRA],axis=1).sum())
    require(changed==N, "ineffective donor damage")
    return dict(scale=scale,ridge=ridge,zero_error=zero,bias=float(c[-1,-1]),
                max_weight_error=float(diff.max()),reproduced=int((diff==0).sum()),
                deranged=changed,objective=cost,full_sha256=previous["sha256"],**stats)


def admitted(prior,incoming,out,spec):
    proof = campaign.verify(out,spec)
    source = dict(prior_sha256=digest(prior/"adapter.pt"),incoming={f:digest(incoming/f) for f in FILES},
                  spec_sha256=digest(spec),moment_sha256=digest(out/"moment.npy"))
    require(proof["files"]["moment.npy"]==source["moment_sha256"] and
            all(proof[k]==source[k] for k in ("prior_sha256","incoming","spec_sha256")),
            "changed fit inputs")
    return source


def run(prior,incoming,out,spec):
    """Both fits receive the F627 checkpoint, the packed moment and incoming examples."""
    torch.set_num_threads(1)
    source = admitted(prior,incoming,out,spec)
    require(not any((out/f).exists() for f in OUTPUTS+("fit.json",)), "fresh fit required")
    start = perf_counter()
    z,c,w,y,scale,ridge = ingredients(prior,incoming,out)
    _,bound,_ = baseline(z,c,w,y)
    initial = float(np.square(y-z@w).sum()/N)
    target = float(np.square(y).sum()/N)
    require(0<target and 0<bound<=initial, "baseline actor costs")
    p = permutation()
    files = {"permutation.npy":store(out/"permutation.npy",p)}
    methods = {}
    prep = perf_counter()-start
    for name in METHODS:
        start = perf_counter()
        features = z.copy()
        if name=="Deranged":
            features[:,EXTRA] = z[p,EXTRA]
        g = m.moment(features)
        require(np.isclose(1e-4*np.trace(g)/len(g),ridge,rtol=1e-12,atol=0), "unequal ridge")
        a = g+c+ridge*np.eye(WIDTH)
        rhs = features.T@(y-features@w)/N
        cast,report = m.solve(a,rhs,w)
        file = name+".npy"
        files[file] = store(out/file,cast)
        d = cast.astype(np.float64)-w
        report["deployed_stationarity"] = m.stationary(a,d,rhs,m.DEPLOY_TOL)
        train = float(np.square(features@cast-y).sum()/N)
        change = m.quadratic(c,d)
        damp = ridge*float(np.square(d).sum())
        cost = train+change+damp
        require(0<=train<=cost<=bound*(1+1e-10), (name,"embedded Full bound",cost,bound))
        methods[name] = dict(**report,sha256=files[file],bytes=cast.nbytes,parameters=cast.size,
                             train_nmse=train/target,old_change=change,damping=damp,
                             objective=cost,seconds=perf_counter()-start)
        print(name,methods[name],flush=True)
    require(files["Aligned.npy"]!=files["Deranged.npy"] and
            source==admitted(prior,incoming,out,spec),"ineffective damage or source change")
    report = dict(**source,scale=scale,ridge=ridge,files=files,methods=methods,seed=SEED,
                  train_rows=N,positions=[0,6],initial_nmse=initial/target,
                  target_mean_square=target/len(COLS),baseline_objective=bound,
                  preparation_seconds=prep)
    save(out/"fit.json",report)
    return report


def least_squares(x,c,ridge,before):
    """Independent augmented QR. Cholesky supplies penalty rows without old examples."""
    root = np.linalg.cholesky(c+ridge*np.eye(len(c))).T
    design = np.vstack((x/np.sqrt(len(x)),root))
    q,r = np.linalg.qr(design,mode="reduced")
    delta = np.linalg.solve(r,-(q[:len(x)].T@before)/np.sqrt(len(x)))
    return delta,float(np.linalg.cond(r)**2)


@torch.no_grad()
def audit(prior,incoming,out,spec):
    """Validate the archived fit by QR, residual gradients and direct input reconstruction."""
    from torch.nn import functional as F
    from .moments_math import close, square

    torch.set_num_threads(1)
    source = admitted(prior,incoming,out,spec)
    doc = load(out/"fit.json")
    files = {f:digest(out/f) for f in OUTPUTS}
    require(doc["files"]==files and all(doc[k]==v for k,v in source.items()) and
            doc["train_rows"]==2688 and doc["seed"]==651 and doc["positions"]==[0,6] and
            set(doc["methods"])=={"Aligned","Deranged"} and
            files["Aligned.npy"]!=files["Deranged.npy"], "fit manifest")
    state = torch.load(prior/"adapter.pt",map_location="cpu",weights_only=True)
    x,ids,table = (np.load(incoming/k,allow_pickle=False) for k in
                   ("train.npy","train_ids.npy","table.npy"))
    require(x.shape==(2688,768) and x.dtype==np.float32 and
            np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5) and ids.shape==(2688,8)
            and ids.dtype==np.int64 and (ids[:,[2,4,7]]==[279,3745,624]).all() and
            table.shape==(len(np.unique(ids)),2048) and table.dtype==np.float32,"input layout")
    vocab,indices = np.unique(ids,return_inverse=True)
    targets = indices.reshape(ids.shape)
    y = np.hstack([table[targets[:,j]] for j in (0,6)]).astype(np.float64)
    u = (torch.from_numpy(x)-state["mean"])/state["std"]
    acts = F.gelu(F.linear(u,state["project.0.weight"],state["project.0.bias"]))
    h = np.column_stack((acts.numpy(),np.ones(2688)))
    layer = state["project.2.weight"].numpy().reshape(5,2048,256)
    bias = state["project.2.bias"].numpy().reshape(5,2048)
    w = np.column_stack([np.vstack((layer[j].T,bias[j])) for j in (0,4)]).astype(np.float64)
    before = h@w-y
    target = square(y)/2688
    energy = square(h)/h.size
    scale = np.sqrt(energy*x.size/square(x.astype(np.float64)))
    ridge = 1e-4*energy
    for k,v in dict(scale=scale,ridge=ridge,initial_nmse=square(before)/2688/target,
                    target_mean_square=target/4096).items():
        close(doc[k],v,k,rtol=1e-12)
    packed = np.load(out/"moment.npy",allow_pickle=False)
    require(packed.shape==(525825,) and packed.dtype==np.float64,"packed length")
    c = np.empty((1025,1025))
    pos = 0
    for i in range(1025):
        end = pos+1025-i
        c[i,i:] = c[i:,i] = packed[pos:end]
        pos = end
    require(c[-1,-1]==1. and np.isclose(np.trace(c[256:-1,256:-1]),1.,atol=1e-5),
            "bias or unit norm")
    # Work in a different order from the production code, with bias before E5.
    order = np.r_[0:256,1024,256:1024]
    units = np.r_[np.ones(257),np.full(768,scale)]
    c = c[np.ix_(order,order)]*np.outer(units,units)
    small = c[:257,:257]
    d0,_ = least_squares(h,small,ridge,before)
    d0 = (d0+w).astype(np.float32).astype(np.float64)-w
    bound = square(h@d0+before)/2688+float(np.sum(d0*(small@d0)))+ridge*square(d0)
    close(doc["baseline_objective"],bound,"Full objective")
    donors = np.load(out/"permutation.npy",allow_pickle=False)
    cycle = np.random.default_rng(651).permutation(2688)
    require(donors.dtype==np.int64 and donors.shape==(2688,) and
            np.array_equal(donors[cycle],cycle[np.arange(-1,2687)]) and
            np.any(x!=x[donors],axis=1).all(),"wrong derangement")
    w0 = np.vstack((w,np.zeros((768,4096))))
    report = {}
    for name,add in (("Aligned",x),("Deranged",x[donors])):
        z = np.column_stack((h,add.astype(np.float64)*scale))
        meta = doc["methods"][name]
        raw = np.load(out/(name+".npy"),allow_pickle=False)
        require(raw.shape==(1025,4096) and raw.dtype==np.float32 and np.isfinite(raw).all()
                and meta["sha256"]==files[name+".npy"] and meta["bytes"]==raw.nbytes and
                meta["parameters"]==raw.size and meta["solve_tol"]==1e-9 and
                meta["deploy_tol"]==1e-5 and 0<=meta["stationarity"]<=1e-9,
                (name,"actor artifact"))
        cast = raw[order]
        d = cast.astype(np.float64)-w0
        qr,condition = least_squares(z,c,ridge,before)
        excess = float(np.maximum(0,np.abs(d-qr)-.5001*np.abs(np.spacing(cast))).max())
        close(meta["condition"],condition,(name,"condition"),rtol=1e-7)
        require(excess<=1e-9,(name,"QR deployment discrepancy",excess))
        norm = np.linalg.norm(z.T@before/2688)
        def residual(delta):
            g = z.T@(z@delta+before)/2688+c@delta+ridge*delta
            return float(np.linalg.norm(g)/norm)
        ideal,actual = residual(qr),residual(d)
        require(ideal<=1e-9 and actual<=1e-5,(name,"gradient",ideal,actual))
        close(meta["deployed_stationarity"],actual,(name,"cast gradient"),atol=1e-11)
        change = float(np.einsum("ij,ij->",d,c@d))
        train = square(z@cast-y)/2688
        damping = ridge*square(d)
        cost = train+change+damping
        require(0<=cost<=bound*(1+1e-10),(name,"objective"))
        costs = dict(train_nmse=train/target,old_change=change,damping=damping,objective=cost)
        for k,v in costs.items():
            close(meta[k],v,(name,k),atol=1e-12)
        report[name] = dict(**costs,condition=condition,qr_stationarity=ideal,
                            deployed_stationarity=actual,max_excess_beyond_half_ulp=excess)
    return dict(files={**files,"fit.json":digest(out/"fit.json")},scale=float(scale),
                ridge=ridge,baseline_objective=bound,methods=report)


if __name__=="__main__":
    mode,*args = sys.argv[1:]
    if mode=="prepare" and len(args)==3:
        print(prepare(*map(Path,args)))
    elif mode=="fit" and len(args)==4:
        run(*map(Path,args))
    else:
        sys.exit("use prepare PRIOR MOMENTS OUT or fit PRIOR INCOMING OUT SPEC")
