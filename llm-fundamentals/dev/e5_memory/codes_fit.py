"""F634. Fit once from the pinned F619 training passages only."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from . import campaign
from .audit import load, require, save
from .codes import fit
from .codes_data import MANIFEST
from .model import digest


def main(work, ref, out, spec):
    proof = campaign.verify(out, spec)
    target = out/"books.npz"
    require(not target.exists() and not (out/"fit.json").exists(), "fresh fit required")
    manifest = work/"manifest.json"
    require(proof["manifest"] == digest(manifest) == MANIFEST, "F619 manifest drift")
    train = work/"train.npz"
    train_hash = digest(train)
    require(train_hash == load(manifest)["files"][train.name], "training archive drift")
    with np.load(train, allow_pickle=False) as data:
        x = data["x"]
    require(x.dtype == np.float32 and x.shape == (22530, 768) and
            np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5), "training vectors")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    device = torch.cuda.get_device_name()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    books, stats = fit(x)
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    with target.open("xb") as stream:
        np.savez(stream, **books)
    summary = dict(sha256=digest(target), train_sha256=train_hash, manifest=MANIFEST,
                   rows=len(x), seconds=seconds, device=device, stats=stats,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                   book_bytes=sum(b.nbytes for b in books.values()),
                   archive_bytes=target.stat().st_size, torch=torch.__version__, numpy=np.__version__,
                   assignments="full Lloyd CUDA float32, residual source CPU float64",
                   means="CPU float64 totals in training order, stored float32",
                   initialization="NumPy default_rng choice without replacement")
    save(out/"fit.json", summary)
    print("books", summary["sha256"], seconds, "seconds", flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
