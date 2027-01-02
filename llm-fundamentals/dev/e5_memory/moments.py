"""F637. Form one old activation moment, then fit the frozen-feature readout separately."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from . import campaign
from .audit import require, save
from .model import digest
from .read_fit import FILES, POSITIONS, load_adapter, training_data


METHODS = ("Zero", "Full", "Diagonal")
CHANGED = ("project.2.weight", "project.2.bias")
SEED = 637
SOLVE_TOL = 1.e-9
DEPLOY_TOL = 1.e-5


@torch.no_grad()
def hidden(net, x):
    """Keep the exact F627 CPU float32 normalization, linear map and GELU."""
    require(x.dtype == np.float32 and np.isfinite(x).all() and (net.std > 0).all().item(),
            "invalid input or normalizer")
    z = net.project[:2]((torch.from_numpy(x)-net.mean)/net.std)
    require(z.dtype == torch.float32 and torch.isfinite(z).all().item(), "nonfinite hidden layer")
    h = np.ones((len(x), z.shape[1]+1), np.float64)
    h[:, :-1] = z.numpy()
    return h


def weights(state):
    w, b = (state[k].numpy() for k in CHANGED)
    require(w.dtype == b.dtype == np.float32 and w.shape[0] == len(b), "invalid readout")
    return np.vstack((w.T, b)).astype(np.float64)


def moment(h):
    require(h.ndim == 2 and h.dtype == np.float64 and len(h) > 0
            and np.all(h[:, -1] == 1) and np.isfinite(h).all(), "hidden features or bias")
    return (h.T @ h)/len(h)


def inspect(c):
    require(c.ndim == 2 and c.shape[0] == c.shape[1] and c.dtype == np.float64
            and np.isfinite(c).all() and c[-1,-1] == 1., "moment shape, precision or bias")
    scale = np.linalg.norm(c)
    asymmetry = float(np.linalg.norm(c-c.T)/scale)
    eigen = np.linalg.eigvalsh(c)
    cross = float(np.linalg.norm(c-np.diag(c.diagonal()))/scale)
    require(asymmetry <= 1.e-12 and eigen[0] >= -1.e-12*eigen[-1] and cross > 1.e-6,
            "asymmetric, indefinite or degenerate activation moment")
    return dict(symmetry_error=asymmetry, min_eigenvalue=float(eigen[0]),
                max_eigenvalue=float(eigen[-1]), offdiag_fraction=cross)


def quadratic(c, d):
    """Sum of squared output changes per example when c is the feature moment."""
    return float(np.sum(d*(c @ d)))


def identity(h, c):
    """Check trace equality, then independently misalign feature rows, preserving marginals."""
    rng = np.random.default_rng(SEED)
    probes = rng.standard_normal((h.shape[1], 16))
    errors = []
    for d in (probes, probes[:, :1], np.eye(len(c))[:, -1:]):
        direct = np.square(h @ d).sum()/len(h)
        errors.append(abs(quadratic(c,d)-direct)/max(direct, np.finfo(float).tiny))
    require(max(errors) <= 1.e-11, "old prediction cost identity")
    shuffled = h.copy()
    for j in range(h.shape[1]-1):
        rng.shuffle(shuffled[:,j])
    wrong = moment(shuffled)
    require(np.allclose(c.diagonal(), wrong.diagonal(), rtol=1.e-12, atol=1.e-14)
            and np.allclose(c[-1], wrong[-1], rtol=1.e-12, atol=1.e-14),
            "damaged marginal changed")
    # Exercise the largest changed cross term with a two-coordinate output shift.
    mismatch = np.triu(c-wrong, k=1)
    a,b = np.unravel_index(np.abs(mismatch).argmax(), mismatch.shape)
    require(a != b, "damage left all cross terms unchanged")
    d = np.zeros((len(c), 1))
    d[a,0], d[b,0] = 1., np.copysign(1., c[a,b])
    direct = np.square(h @ d).sum()/len(h)
    require(direct > 0, "degenerate contrast")
    errors.append(abs(quadratic(c,d)-direct)/direct)
    damaged = float(abs(quadratic(wrong,d)-direct)/direct)
    require(max(errors) <= 1.e-11 and damaged > 1.e-6, "ineffective alignment control")
    return dict(seed=SEED, identity_error=float(max(errors)), damaged_error=damaged,
                damaged_coordinates=[int(a),int(b)], direct_cost=float(direct),
                damaged_cost=quadratic(wrong,d))


def system(g, c, method):
    require(method in METHODS and g.shape == c.shape, "unknown penalty or dimensions")
    ridge = float(1.e-4*np.trace(g)/len(g))
    require(ridge > 0 and np.isfinite(ridge), "nonpositive damping")
    p = (np.zeros_like(c) if method == "Zero" else c if method == "Full"
         else np.diag(c.diagonal()))
    return g+p+ridge*np.eye(len(g)), p, ridge


def stationary(a, d, rhs, tol):
    relative = float(np.linalg.norm(a@d-rhs)/max(np.linalg.norm(rhs), np.finfo(float).tiny))
    require(relative <= tol, ("stationarity", relative, tol))
    return relative


def solve(a, rhs, w):
    require(a.dtype == rhs.dtype == w.dtype == np.float64 and rhs.shape == w.shape,
            "float64 solve inputs")
    eigen = np.linalg.eigvalsh(a)
    require(eigen[0] > 0, "normal equations not positive definite")
    delta = np.linalg.solve(a, rhs)
    before = stationary(a, delta, rhs, SOLVE_TOL)
    cast = (w+delta).astype(np.float32)
    after = stationary(a, cast.astype(np.float64)-w, rhs, DEPLOY_TOL)
    return cast, dict(stationarity=before, deployed_stationarity=after,
                      condition=float(eigen[-1]/eigen[0]), solve_tol=SOLVE_TOL,
                      deploy_tol=DEPLOY_TOL)


def fixtures():
    # One active feature, original weight 3, input 2, target 11. With
    # penalty .5 and ridge .5 the optimal increment is exactly two.
    w = np.array([[3.]])
    h = np.array([[2.]])
    y = np.array([[11.]])
    updated, _ = solve(h.T@h + .5 + .5, h.T@(y-h@w), w)
    error = float(abs(updated[0,0]-5.))
    require(error == 0., "scalar optimum")
    return dict(scalar_error=error)


def prepare(prior, out):
    """Only this admission step accesses F627 training records."""
    torch.set_num_threads(1)
    path = out/"moment.npy"
    require(not path.exists(), "fresh moment required")
    start = perf_counter()
    net = load_adapter(prior, "cpu")
    source = prior/"train.npy"
    x = np.load(source, allow_pickle=False)
    require(x.shape == (2688, 768) and np.allclose(np.linalg.norm(x,axis=1),1,atol=1.e-5),
            "F627 source vectors")
    h = hidden(net,x)
    c = moment(h)
    require(c.shape == (257,257) and c.nbytes == 528392, "moment storage")
    with path.open("xb") as f:
        np.save(f,c,allow_pickle=False)
    seconds = perf_counter()-start
    saved = np.load(path,allow_pickle=False)
    require(saved.tobytes() == c.tobytes(), "moment round trip")
    return dict(rows=len(x), features=len(c), bytes=c.nbytes, file_bytes=path.stat().st_size,
                sha256=digest(path), prior_sha256=digest(prior/"adapter.pt"),
                source_sha256=digest(source), seconds=seconds, **inspect(saved), **identity(h,saved),
                **fixtures())


def statistics(h, w, rows, table):
    """Construct the incoming RHS by position to avoid a second full target matrix."""
    require(rows.shape == (len(h),5) and table.shape[1] == 2048
            and w.shape == (h.shape[1],10240), "incoming dimensions")
    rhs = np.empty_like(w)
    cost = 0.
    for j in range(rows.shape[1]):
        sl = slice(2048*j, 2048*(j+1))
        y = table[rows[:,j]].astype(np.float64)
        residual = y - h@w[:,sl]
        rhs[:,sl] = (h.T @ residual)/len(h)
        cost += np.square(residual).sum()/len(h)
    require(np.isfinite(rhs).all() and np.isfinite(cost), "invalid incoming statistics")
    return rhs, float(cost)


def deploy(folder, initial, matrix):
    """Save a CPU checkpoint and compare tensor bytes after reloading it."""
    require(matrix.dtype == np.float32 and np.isfinite(matrix).all(), "deployment precision")
    state = dict(initial)
    state[CHANGED[0]] = torch.from_numpy(matrix[:-1].T.copy())
    state[CHANGED[1]] = torch.from_numpy(matrix[-1].copy())
    folder.mkdir()
    target = folder/"adapter.pt"
    torch.save(state,target)
    actual = torch.load(target, weights_only=True, map_location="cpu")
    require(actual.keys() == initial.keys(), "checkpoint fields")
    changed = []
    for key, v in actual.items():
        ref = initial[key]
        require(v.dtype == ref.dtype and v.shape == ref.shape and torch.isfinite(v).all().item(),
                ("invalid checkpoint tensor",key))
        if not torch.equal(v.view(torch.uint8), ref.view(torch.uint8)):
            changed.append(key)
    require(set(changed) == set(CHANGED), ("unexpected tensor changes",changed))
    after = weights(actual)
    require(after.astype(np.float32).tobytes() == matrix.tobytes(), "readout round trip")
    info = dict(sha256=digest(target), bytes=target.stat().st_size,
                permanent_bytes=sum(v.nbytes for v in actual.values()),
                changed=changed, parameters=matrix.size, positions=list(POSITIONS))
    return after, info


def run(prior, incoming, out, spec):
    """Fitting reads no old examples. Only the checkpoint and old statistic enter."""
    torch.set_num_threads(1)
    proof = campaign.verify(out,spec)
    require(all(not (out/k).exists() for k in METHODS), "fresh fit required")
    inputs = {f:digest(incoming/f) for f in FILES}
    require(inputs == proof["incoming"] and
            digest(prior/"adapter.pt") == proof["prior_sha256"], "changed training source")
    path = out/"moment.npy"
    require(digest(path) == proof["files"]["moment.npy"], "unqualified activation moment")
    begin = perf_counter()
    c = np.load(path, allow_pickle=False)
    require(c.shape == (257,257), "activation dimensions")
    inspect(c)
    original = load_adapter(prior, "cpu")
    state = original.state_dict()
    w = weights(state)
    x, rows, table, power = training_data(incoming)
    h = hidden(original,x)
    g = moment(h)
    rhs, initial = statistics(h, w, rows.numpy(), table.numpy())
    del x, rows, table, h
    common = dict(moment_sha256=digest(path), prior_sha256=proof["prior_sha256"], incoming=inputs,
                  spec_sha256=proof["spec_sha256"], train_rows=2688, target_mean_square=power,
                  initial_nmse=initial/(w.shape[1]*power), preparation_seconds=perf_counter()-begin)
    for method in METHODS:
        start = perf_counter()
        a, p, ridge = system(g,c,method)
        update, report = solve(a,rhs,w)
        seconds = perf_counter()-start
        folder = out/method
        restored, stamp = deploy(folder,state,update)
        d = restored-w
        report["deployed_stationarity"] = stationary(a,d,rhs,DEPLOY_TOL)
        # Expand ||Y-H(W+D)||² from the incoming sufficient statistics.
        final = initial + quadratic(g,d) - 2*float(np.sum(d*rhs))
        require(np.isfinite(final) and 0 <= final <= initial, "incoming cost")
        report.update(method=method, seconds=seconds, train_nmse=final/(w.shape[1]*power),
                      old_change=quadratic(c,d), penalty=quadratic(p,d),
                      damping=ridge*float(np.square(d).sum()), **{"lambda":ridge})
        save(folder/"fit.json", dict(**common, **stamp, **report))
        require(np.array_equal(weights(load_adapter(folder,"cpu").state_dict()), restored),
                (method, "reader checkpoint compatibility"))
        print(method, report, flush=True)
    require(digest(path) == common["moment_sha256"] and
            digest(prior/"adapter.pt") == common["prior_sha256"] and
            all(digest(incoming/f) == h for f,h in inputs.items()), "fit inputs changed")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python -B -m e5_memory.moments PRIOR INCOMING OUT SPEC")
    run(*map(Path, sys.argv[1:]))
