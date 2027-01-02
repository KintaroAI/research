"""F637 post-fit CPU audit. Reconstruct old features only after all three fits exist."""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


METHODS = ("Zero", "Full", "Diagonal")
SLOTS = [0, 1, 3, 5, 6]
ROWS, INPUT, HIDDEN, EMBED = 2688, 768, 256, 2048
WEIGHT, BIAS = "project.2.weight", "project.2.bias"


def need(ok, where):
    if not ok:
        raise ValueError(f"F637 numeric audit mismatch at {where}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def close(a, b, where, rtol=1e-9, atol=1e-13):
    need(math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=rtol, abs_tol=atol),
         (where, a, b))


def state(folder, meta):
    path = folder / "adapter.pt"
    need(digest(path) == meta["sha256"] and path.stat().st_size == meta["bytes"], path)
    values = torch.load(path, weights_only=True, map_location="cpu")
    width = EMBED * len(SLOTS)
    shapes = {"mean": (INPUT,), "std": (INPUT,), "project.0.weight": (HIDDEN, INPUT),
              "project.0.bias": (HIDDEN,), WEIGHT: (width, HIDDEN), BIAS: (width,)}
    need(values.keys() == shapes.keys() and meta["positions"] == SLOTS, (folder, "layout"))
    for name, v in values.items():
        need(v.dtype == torch.float32 and v.shape == shapes[name] and torch.isfinite(v).all().item(),
             (folder, name))
    need(sum(v.nbytes for v in values.values()) == meta["permanent_bytes"], "tensor bytes")
    w = torch.cat((values[WEIGHT], values[BIAS][:, None]), dim=1).numpy().T
    return values, w


def training(folder, original):
    names = ("train.npy", "train_ids.npy", "table.npy")
    files = {k: digest(folder/k) for k in names}
    manifest = load(folder/"qualification.json")["files"]
    need(files == load(folder/"fit.json")["files"] and all(files[k] == manifest[k] for k in names),
         (folder, "training pin"))
    x, tokens, table = (np.load(folder/k, allow_pickle=False) for k in names)
    need(x.shape == (ROWS, INPUT) and x.dtype == np.float32 and np.isfinite(x).all()
         and np.max(np.abs(np.linalg.norm(x, axis=1)-1)) < 2e-5, "training features")
    need(tokens.shape == (ROWS, 8) and tokens.dtype == np.int64 and tokens.min() >= 0
         and np.all(tokens[:, [2, 4, 7]] == [279, 3745, 624])
         and np.flatnonzero((tokens != tokens[0]).any(0)).tolist() == SLOTS, "training slots")
    vocab, index = np.unique(tokens, return_inverse=True)
    need(table.shape == (len(vocab), EMBED) and table.dtype == np.float32 and np.isfinite(table).all(),
         "embedding targets")
    t = (torch.from_numpy(x)-original["mean"])/original["std"]
    u = F.gelu(F.linear(t, original["project.0.weight"], original["project.0.bias"]))
    h = np.column_stack((u.numpy(), np.ones(ROWS, dtype=np.float64)))
    need(np.isfinite(h).all(), "CPU activation")
    return files, h, x, index.reshape(tokens.shape)[:, SLOTS], table.astype(np.float64)


def square(x):
    return float(np.einsum("ij,ij->", x, x))


def verify_method(name, meta, h, old, c, w, deployed, ids, table):
    """QR of stacked training rows independently of the production normal equations."""
    n, dim = h.shape
    ridge = 1e-4*square(h)/(n*dim)
    close(meta["lambda"], ridge, "damping coefficient")
    penalty_rows = {"Full": old, "Diagonal": np.diag(np.linalg.norm(old, axis=0)),
                    "Zero": np.empty((0, dim))}[name]
    design = np.vstack((h, penalty_rows, math.sqrt(n*ridge)*np.eye(dim)))
    q, r = np.linalg.qr(design, mode="reduced")
    condition = float(np.linalg.cond(r)**2)
    close(meta["condition"], condition, "condition number", rtol=1e-7)
    target = initial = final = direct = quadratic = penalty = damp = 0.
    scale = grad = ideal_grad = excess = 0.
    for j in range(len(SLOTS)):
        sl = slice(EMBED*j, EMBED*(j+1))
        y = table[ids[:, j]]
        w0 = w[:, sl].astype(np.float64)
        w1 = deployed[:, sl].astype(np.float64)
        d = w1-w0
        before, after = h@w0-y, h@w1-y
        change = old@w1-old@w0
        target += square(y)
        initial += square(before)
        final += square(after)
        direct += square(change)/n
        quadratic += float(np.einsum("ij,ij->", d, c@d))
        damp += ridge*square(d)
        # Differentiate the actual residuals, including old predictions for Full.
        g = h.T@after/n + ridge*d
        if name == "Full":
            g += old.T@change/n
            penalty += square(change)/n
        elif name == "Diagonal":
            g += (penalty_rows.T@(penalty_rows@d))/n
            penalty += square(penalty_rows@d)/n
        grad += square(g)
        scale += square(h.T@before/n)
        # A pre-cast increment was not stored. Recover a separate least-squares solution.
        fit = np.linalg.solve(r, -(q[:n].T@before))
        residual = design@fit
        residual[:n] += before
        ideal_grad += square(design.T@residual/n)
        ulp = np.abs(np.spacing(deployed[:, sl])).astype(np.float64)
        excess = max(excess, float(np.max(np.abs(fit-d)-.5001*ulp)))
    need(target > 0 and scale > 0 and 0 <= final <= initial and direct > 0, (name, "costs"))
    need(excess <= 1e-10, (name, "deployed weights versus QR", excess))
    identity = abs(quadratic-direct)/direct
    qr_grad, cast_grad = math.sqrt(ideal_grad/scale), math.sqrt(grad/scale)
    need(identity <= 1e-10 and qr_grad <= 1e-9 and cast_grad <= 1e-5, (name, "identity or gradient"))
    need(meta["solve_tol"] == 1e-9 and meta["deploy_tol"] == 1e-5 and
         0 <= meta["stationarity"] <= 1e-9, (name, "original solver report"))
    close(meta["deployed_stationarity"], cast_grad, "deployed gradient", atol=1e-11)
    values = dict(initial_nmse=initial/target, train_nmse=final/target, old_change=direct,
                  penalty=penalty, damping=damp, target_mean_square=target/(n*w.shape[1]))
    for key, v in values.items():
        close(meta[key], v, (name, key), atol=1e-12)
    return dict(**values, ridge=ridge, condition=condition, old_quadratic=quadratic,
                identity_error=identity, qr_stationarity=qr_grad, deployed_stationarity=cast_grad,
                max_excess_beyond_half_ulp=excess)


@torch.no_grad()
def check(prior, incoming, out):
    prior, incoming, out = map(Path, (prior, incoming, out))
    need(all((out/m/f).is_file() for m in METHODS for f in ("adapter.pt", "fit.json")),
         "audit requires completed fits")
    torch.set_num_threads(1)
    proof = load(out/"qualification.json")
    stamp = proof["moment"]
    first = load(prior/"fit.json")
    original, w = state(prior, first)
    need(first["sha256"] == proof["prior_sha256"] == stamp["prior_sha256"] ==
         load(incoming/"fit.json")["prior_sha256"], "F627 checkpoint")
    old_files, old, x, _, _ = training(prior, original)
    new_files, h, _, ids, table = training(incoming, original)
    need(old_files["train.npy"] == stamp["source_sha256"] and new_files == proof["incoming"],
         "split hashes")
    for k, fn in (("mean", np.mean), ("std", np.std)):
        expected = fn(x, axis=0, dtype=np.float64).astype(np.float32)
        need(np.array_equal(expected, original[k].numpy()), k)
    path = out/"moment.npy"
    need(digest(path) == proof["files"]["moment.npy"] == stamp["sha256"], "moment file")
    c = np.load(path, allow_pickle=False)
    need(c.shape == (HIDDEN+1, HIDDEN+1) and c.dtype == np.float64 and np.isfinite(c).all()
         and c[-1, -1] == 1 and c.nbytes == stamp["bytes"] and path.stat().st_size == stamp["file_bytes"]
         and stamp["rows"] == ROWS and stamp["features"] == HIDDEN+1, "moment layout")
    ref = np.einsum("ij,ik->jk", old, old)/ROWS
    error = float(np.linalg.norm(c-ref)/np.linalg.norm(ref))
    eigen = np.linalg.eigvalsh(c)
    off = float(np.linalg.norm(c-np.diag(c.diagonal()))/np.linalg.norm(c))
    need(error < 1e-12 and np.max(np.abs(c-c.T)) <= 1e-12 and eigen[0] >= -1e-12*eigen[-1]
         and off > 1e-6, "old second moment")
    results = {}
    for name in METHODS:
        meta = load(out/name/"fit.json")
        need(meta["method"] == name and meta["parameters"] == w.size and meta["train_rows"] == ROWS
             and meta["moment_sha256"] == stamp["sha256"] and meta["incoming"] == new_files
             and meta["prior_sha256"] == first["sha256"] and meta["spec_sha256"] == proof["spec_sha256"],
             (name, "fit provenance"))
        state1, deployed = state(out/name, meta)
        changed = sorted(k for k in original if not torch.equal(original[k].contiguous().view(torch.uint8),
                                                               state1[k].contiguous().view(torch.uint8)))
        need(changed == sorted([WEIGHT, BIAS]) == sorted(meta["changed"]), (name, "tensor changes"))
        results[name] = dict(changed=changed, sha256=meta["sha256"],
                             **verify_method(name, meta, h, old, c, w, deployed, ids, table))
    need(len({v["sha256"] for v in results.values()}) == len(METHODS), "copied checkpoints")
    return dict(prior_sha256=first["sha256"], training=old_files, incoming=new_files, methods=results,
                moment=dict(bytes=c.nbytes, sha256=stamp["sha256"], relative_error=error,
                            min_eigenvalue=float(eigen[0]), offdiag_fraction=off))
