"""F634 passage dictionaries and payload-only reconstructions."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from .audit import require

METHODS = ("Raw", "ID", "Byte", "Nibble", "IDByte", "IDNibble", "PQ", "IDPQ")


def _matrix(x):
    require(x.dtype == np.float32 and x.ndim == 2 and min(x.shape) > 0
            and np.isfinite(x).all(), "expected finite float32 passage vectors")


def _unit(x):
    y = x.astype(np.float64)
    length = np.sqrt(np.square(y).sum(-1, keepdims=True))
    return (y / np.where(length > 0, length, 1)).astype(np.float32)


def _nearest(x, coarse):
    _matrix(coarse)
    require(len(coarse) <= 65536 and x.shape[1] == coarse.shape[1], "ID book")
    centers = coarse.astype(np.float64)
    ids = np.empty(len(x), np.uint16)
    for i in range(0, len(x), 1024):
        scores = x[i:i+1024].astype(np.float64) @ centers.T
        ids[i:i+1024] = scores.argmax(1)
    return ids


def _product(x, book):
    parts, k, width = book.shape
    require(0 < k <= 256 and x.shape[1] == parts * width, "product book")
    codes = np.empty((len(x), parts), np.uint8)
    for j in range(parts):
        a = x[:, j*width:(j+1)*width].astype(np.float64)
        b = book[j].astype(np.float64)
        costs = np.square(a).sum(1)[:, None] + np.square(b).sum(1) - 2 * (a @ b.T)
        codes[:, j] = costs.argmin(1)
    return codes


def encode(x, method, books):
    """Store independent payloads. Every closest-center decision uses float64 on CPU."""
    require(method in METHODS, "unknown passage codec")
    _matrix(x)
    if method == "Raw":
        return {"raw": x.copy()}
    payload = {}
    if method.startswith("ID"):
        ids = _nearest(x, books["coarse"])
        payload["id"] = ids
        if method == "ID":
            return payload
        x = x - books["coarse"][ids]
    if method.endswith("PQ"):
        payload["codes"] = _product(x, books["residual" if "id" in payload else "pq"])
        return payload
    packed = method.endswith("Nibble")
    bound = 7 if packed else 127
    scale = np.abs(x).max(1) / np.float32(bound)
    scale[scale == 0] = 1
    values = np.rint(x / scale[:, None]).clip(-bound, bound).astype(np.int8)
    if packed:
        require(x.shape[1] % 2 == 0, "unpaired nibble")
        unsigned = values.view(np.uint8) & 15
        values = unsigned[:, ::2] | (unsigned[:, 1::2] << 4)
    return dict(payload, values=values, scale=scale)


def decode(payload, method, books):
    """Multiply and add residuals in float32, then normalize in float64 and cast once."""
    require(method in METHODS, "unknown passage codec")
    if method == "Raw":
        _matrix(payload["raw"])
        return payload["raw"].copy()
    center = None
    if method.startswith("ID"):
        ids = payload["id"]
        require(ids.dtype == np.uint16 and ids.ndim == 1 and
                (ids < len(books["coarse"])).all(), "invalid ID")
        center = books["coarse"][ids]
        if method == "ID":
            return _unit(center)
    if method.endswith("PQ"):
        b = books["residual" if center is not None else "pq"]
        codes = payload["codes"]
        require(codes.dtype == np.uint8 and codes.ndim == 2 and
                codes.shape[1] == len(b) and (codes < b.shape[1]).all(), "invalid PQ codes")
        x = b[np.arange(len(b)), codes].reshape(len(codes), -1)
    else:
        values, scale = payload["values"], payload["scale"]
        packed = method.endswith("Nibble")
        require(values.ndim == 2 and values.dtype == (np.uint8 if packed else np.int8)
                and scale.dtype == np.float32 and scale.shape == (len(values),)
                and (scale > 0).all(), "invalid quantizer payload")
        if packed:
            pair = np.stack((values & 15, values >> 4), axis=-1)
            values = pair.reshape(len(values), -1).astype(np.int8)
            values[values >= 8] -= 16
        require((values >= (-7 if packed else -127)).all(), "reserved quantizer code")
        x = values * scale[:, None]
    if center is not None:
        require(x.shape == center.shape, "residual shape")
        x = x + center
    _matrix(x)
    return _unit(x)


def _lloyd(samples, initial, device, steps, sphere=False):
    """Fit independent books in parallel. One label per row and part per update."""
    import torch

    start = perf_counter()
    parts, n, width = samples.shape
    k = initial.shape[1]
    first = samples[np.arange(parts)[:, None], initial]
    if sphere:
        first = _unit(first)
    centers = torch.from_numpy(first).reshape(parts*k, width)
    data = torch.from_numpy(np.ascontiguousarray(samples))
    rows = data.double().view(parts*n, width)
    x = data.to(device)
    if not sphere:
        x2 = x.square().sum(2, keepdim=True)
    offsets = torch.arange(parts)[:, None] * k
    curve = []
    for step in range(steps):
        c = centers.view(parts, k, width).to(device)
        if not sphere:
            c2 = c.square().sum(2).unsqueeze(1)
        labels, scores, ties = [], [], []
        for i in range(0, n, 2048):
            block = slice(i, i+2048)
            metric = torch.bmm(x[:, block], c.transpose(1, 2))
            if sphere:
                best, label = metric.max(2)
            else:
                metric = x2[:, block] + c2 - 2 * metric
                best, label = metric.min(2)
            labels.append(label)
            scores.append(best)
            ties.append(((metric == best.unsqueeze(2)).sum(2, dtype=torch.int32) > 1).sum())

        # Fixed row order on CPU avoids CUDA atomic reductions. Empty centers persist.
        index = (torch.cat(labels, dim=1).cpu() + offsets).reshape(-1)
        count = torch.bincount(index, minlength=parts*k)
        total = torch.zeros((parts*k, width), dtype=torch.float64).index_add_(0, index, rows)
        divisor = total.norm(dim=1) if sphere else count
        keep = divisor > 0
        centers[keep] = (total[keep] / divisor[keep, None]).float()
        occupied = (count.view(parts, k) > 0).sum(1)
        curve.append(dict(step=step+1, occupied=occupied.tolist(),
                          empty=int((count == 0).sum()), ties=int(torch.stack(ties).sum()),
                          mean_best=float(torch.cat(scores, dim=1).cpu().double().mean())))
    book = centers.view(parts, k, width).numpy()
    require(np.isfinite(book).all(), "nonfinite dictionary")
    stats = dict(seed=634 if sphere else 635, initial_sha256=sha256(initial.tobytes()).hexdigest(),
                 metric="cosine" if sphere else "squared_l2", steps=steps, curve=curve,
                 shape=list(book.shape[1:] if sphere else book.shape), bytes=book.nbytes,
                 comparisons=steps*parts*n*k, seconds=perf_counter()-start)
    return book, stats


def fit(x, device="cuda", steps=20, spherical=4096, parts=32, centers=256):
    """Learn three dictionaries solely from the supplied passage matrix."""
    _matrix(x)
    n, d = x.shape
    require(steps > 0 and 0 < spherical <= min(n, 65536) and parts > 0
            and d % parts == 0 and 0 < centers <= min(n, 256), "dictionary dimensions")
    coarse_rows = np.random.default_rng(634).choice(n, spherical, replace=False)[None, :]
    rng = np.random.default_rng(635)
    shared = np.stack([rng.choice(n, centers, replace=False) for _ in range(parts)])
    stats = {}
    coarse, stats["coarse"] = _lloyd(x[None], coarse_rows, device, steps, sphere=True)
    books = {"coarse": coarse[0]}
    start = perf_counter()
    ids = _nearest(x, books["coarse"])
    residual = x - books["coarse"][ids]
    stats["residual_assignment"] = dict(comparisons=n*spherical, seconds=perf_counter()-start,
                                       occupied=int(np.unique(ids).size))
    for name, source in (("pq", x), ("residual", residual)):
        samples = source.reshape(n, parts, -1).transpose(1, 0, 2)
        books[name], stats[name] = _lloyd(samples, shared, device, steps)
    return books, stats
