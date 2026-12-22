"""Task 00368. Check the isolated-block exception and three matched arrival paths."""
import argparse
import json
from pathlib import Path

import numpy as np

import absence_check as A
import cohere_check as G
from folio_check import require
import motiongate_check as M
import veto_check as Q


# Previously verified selections and frozen four-frame encodings.
SOURCES = {
    "Short": ("920c6547601f947e533d9323bbd607600e771a78e15b8b8a254b82be7195fd5d",
              "f91afc84f5dbbba3fabdd885aaae0fcc1e9749dc6dd6d975085de2a80d695896",
              "92fb96210def0f4fc32aa1cd779eb34b6223f0ed1e47904cfce767ac60c3915c"),
    "Long": ("cc178724d0734351f55236607229d6f73f0af8b41477b232621fc20e5fff849c",
             "1946cb524f536558d62917e4bf4932f612ae248153de337ace3f885b04ac5866",
             "b0a510afae152d526661075d62c703f26d3372367eecd936f9ee333e0f1e89f6"),
    "Clean": ("45c054b392997b9603cb3914dca3249d6c1a21f75a60b63439be4c70905b6d70",
              "7ffc9cd4d0ac94291accbb8d2f423366797879a8cc42d991f9373ec30d52dce3",
              "b7468d4f208268ad2d200f29ead0b718de99525e914a25cf948755cc2fe0d41a"),
}
STRICT = "e90ea18f3ff5f61e97f229b5fe923ffeca1a65d2ed21e4e0dbf58f7f4679cf86"


def exception(window, sums, counts):
    require(len(window) == 32, "Incomplete block")
    total = np.zeros(sums.shape[1], np.float32)
    for x in window:
        total += x
    length = float(np.linalg.norm(total))/32
    active = sums[counts > 0].astype(np.float64)
    vector = total.astype(np.float64)
    if not length:
        return 0., False
    divisor = np.linalg.norm(active, axis=1)*np.linalg.norm(vector)
    require((divisor > 0).all(), "Empty active center")
    cosine = float(np.max((active @ vector)/divisor))
    return cosine, length >= .50 and cosine < .50 and cosine <= length/2


def replay_control(record, features, flags):
    """Follow the verified pre-split choices, stopping on either policy's first acceptance."""
    s, c, h, m = (record[k][0, :4].copy() for k in M.FIELDS)
    require((c > 0).all() and sorted(m.tolist()) == [0, 1, 2, 3], "Invalid starting keys")
    block, readings = [], []
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j = record["chosen"][i]
        if record["requests"][i]:
            require(flag and (j == Q.REFUSE or record["split"][i]), "Not a high-error refusal")
            block.append(x.copy())
            if len(block) == 32:
                _, size, cut = G.test_block(block, s, c, h)
                closest, isolated = exception(block, s, c)
                original = size >= cut
                require(size == record["agreement"][i] and cut == record["required"][i]
                        and original == record["split"][i], "Different prior decision")
                readings.append(dict(last=i+1, agreement=size, required=cut, cosine=closest,
                                     isolated=isolated, accepted=isolated or original, original=original))
                if original or isolated:
                    break
                block.clear()
        else:
            block.clear()
            if j != Q.REFUSE and m[j] < 3:
                s[j] += x
                c[j] += 1
                h[j] += flag
    return readings


def controls(out, cal, cohere, shuffles, nearby):
    cutoff = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    paths = {"Short": (cohere, cohere/"Cede/selection.npz"),
             "Long": (shuffles, shuffles/"Agreement/selection.npz"),
             "Clean": (nearby, shuffles/"clean.npz")}
    expected = {}
    for name, (folder, path) in paths.items():
        movie, loss = folder/"clips.npy", folder/"loss.npy"
        require(tuple(map(A.digest, (path, movie, loss))) == SOURCES[name], "Different "+name+" inputs")
        with np.load(path) as data:
            record = dict(data)
        n = len(record["chosen"])
        clips = np.load(movie, mmap_mode="r")[:n+28]
        flags = np.load(loss)[:n].sum(1) > cutoff
        expected[name] = replay_control(record, A.features(clips, n), flags)
    actual = json.loads((out/"regression.json").read_text())
    require(set(actual) == set(expected), "Wrong control names")
    for name, rows in expected.items():
        require(len(rows) == len(actual[name]) > 0, "Wrong regression length")
        for a, b in zip(rows, actual[name], strict=True):
            require(a.keys() == b.keys(), "Missing decision fields")
            for k, value in a.items():
                if k == "cosine":
                    np.testing.assert_allclose(value, b[k], atol=1.e-13, rtol=0)
                else:
                    require(value == b[k], "Different regression "+name+" "+k)
    return actual


def strict_control(motiongate, record, tests):
    path = motiongate/"Cede/selection.npz"
    require(A.digest(path) == STRICT, "Changed vm-00352 decisions")
    with np.load(path) as f:
        strict = dict(f)
    stop = min(len(strict["writes"]), M.C.release(record) or len(record["writes"]))
    for k in ("chosen", "writes", "requests", "held", "rescued"):
        np.testing.assert_array_equal(record[k][:stop-1], strict[k][:stop-1], strict=True)
    for t in tests:
        i = t["last"]-1
        if i < stop:
            require(t["agreement"] == strict["agreement"][i] and
                    t["required"] == strict["required"][i], "Changed strict evidence")
    report = json.loads((motiongate/"summary.json").read_text())["arms"]["Cede"]
    require(report["cede"] is None, "Strict policy released")
    rows = {}
    for t in strict["ticks"]:
        r = report["rows"][str(t)]
        original = json.loads((motiongate/"Cede"/f"score_{t}.json").read_text())
        require(all(r[k] == v for k, v in original.items()), "Incorrect strict scores")
        rows[str(t)] = {k: r[k] for k in ("Key", "paddle", "ball", "committed", "writes")}
    return dict(cede=None, rows=rows, rejected=report["rejected"])


def audit(motiongate, cohere, shuffles, nearby, **args):
    comparisons = controls(args["out"], args["cal"], cohere, shuffles, nearby)

    def supplement(record, tests, target):
        strict = strict_control(motiongate, record, tests)
        require(target["rows"]["0"]["Key"] == strict["rows"]["0"]["Key"], "Different start")
        return dict(strict=strict, regression=comparisons)

    M.audit(**args, exception=exception, supplement=supplement)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "previous", "court", "veto", "letter",
                 "parent", "cal", "cede", "relative", "motiongate", "cohere", "shuffles", "nearby"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("Cede",), required=True)
    audit(**vars(p.parse_args()))
