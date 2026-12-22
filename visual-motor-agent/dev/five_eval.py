"""Task 00382. Read five full predictors on the open A, D and Discs histories."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import assignment_eval as base
import cross_discs
import cross_scores
from folio_eval import archive, decode
from folio_train import initial
import joint_scores
from priming_audit import require
from shift_scores import counts
from stream_live import save
from suffix_model import WORLDS


FORCED = ("First", "Second", "Third", "Fourth", "Fifth")


def choose(loss):
    """One model per history. Only predictions of already observed frames enter."""
    require(loss.ndim == 3 and loss.shape[0] == len(FORCED) and loss.shape[2] == 2
            and loss.dtype == np.float32 and np.isfinite(loss).all() and (loss >= 0).all(),
            "Invalid five-model evidence")
    total = loss.sum(-1)
    require(np.isfinite(total).all(), "Nonfinite combined error")
    return total.argmin(0).astype(np.uint8)


def decode_once(arrays):
    """Keep only per-history evidence and decoded answers for each unique model."""
    evidence, answers = {}, {}
    for w, size in base.ROWS.items():
        evidence[w] = arrays[w+"_loss"]
        pixels, sample = arrays[w+"_pixels"], arrays[w+"_sample"]
        require(evidence[w].shape == (size, 2) and pixels.shape == (size, 64, 64)
                and pixels.dtype == sample.dtype == np.uint8
                and sample.shape == (len(base.SAMPLES[w]), 8, 64, 64), "Invalid forecast layout")
        np.testing.assert_array_equal(pixels[list(base.SAMPLES[w])],
                                      sample[:, base.HORIZON[w]-1], strict=True)
        if w == "Discs":
            answers[w] = cross_discs.read(np.arange(size), pixels)
        else:
            ids = np.broadcast_to(np.arange(16), (7, 128, 16))
            glyphs = decode(pixels.reshape(7, 128, 64, 64), ids)
            answers[w] = tuple(x.reshape(size, 16) for x in glyphs)
    return evidence, answers


def motion(answers, indices):
    """Apply the cross_discs.score recording reductions after per-history selection."""
    result = {}
    for kind in cross_discs.KINDS:
        observed = {k:np.stack([a[kind][k] for a in answers])[indices, np.arange(len(indices))]
                    for k in ("n", "hits", "misses")}
        records = {}
        for i, seed in enumerate(cross_discs.OPEN):
            block = slice(i*cross_discs.PER_RECORDING, (i+1)*cross_discs.PER_RECORDING)
            r = {k:int(v[block].sum()) for k, v in observed.items()}
            require(r["n"] == 512, "Invalid motion denominator")
            records[str(seed)] = dict(**r, held=r["hits"]/r["n"], lost=r["misses"]/r["n"])
        total = {k:int(v.sum()) for k, v in observed.items()}
        rates = {k:sum(r[k] for r in records.values())/len(records) for k in ("held", "lost")}
        result[kind] = dict(**total, **rates, recordings=records)
    return result


def scores(candidates, targets):
    """Auto uses suffix losses. Informed uses the best forced model on each open test."""
    choices = {w:choose(np.stack([cost[w] for cost, _ in candidates])) for w in WORLDS}
    answers = {w:[prediction[w] for _, prediction in candidates] for w in WORLDS}

    def measure(indices):
        row, letters, truth = {}, {}, {}
        for w in ("A", "D"):
            idx = indices[w]
            letters[w] = tuple(np.stack(field)[idx, np.arange(len(idx))].reshape(7, 128, 16)
                               for field in zip(*answers[w], strict=True))
            controls = targets[w][1]
            truth[w] = controls["correct"]
            row[w] = counts(truth[w], *letters[w], controls["copy"], controls["opposite"])
        row["Discs"] = motion(answers["Discs"], indices["Discs"])
        row["pairs"] = cross_scores.paired(letters["A"], letters["D"], truth["A"], truth["D"])
        row["pct"] = joint_scores.percentages(row["pairs"], row["Discs"]["food"])
        poison = row["Discs"]["poison"]
        row["pct"]["poison"] = 100*poison["hits"]/poison["n"]
        row["choice"] = {w:np.bincount(idx, minlength=len(FORCED)).tolist()
                         for w, idx in indices.items()}
        return row

    rows = {"Auto":measure(choices)}
    for j, name in enumerate(FORCED):
        rows[name] = measure({w:np.full_like(ids, j) for w, ids in choices.items()})
    best = {w:np.argmax([rows[name]["pct"][w] for name in FORCED]) for w in WORLDS}
    rows["Informed"] = measure({w:np.full_like(ids, best[w]) for w, ids in choices.items()})
    return rows


def store(path, arrays):
    save(path, arrays)
    return decode_once(arrays)


def run(folder, ticks, restore, predict, targets, workers):
    """Cache by the SHA-256 of all model weights. Idle and identical copies share evidence."""
    directory = folder/"forecasts"
    directory.mkdir(exist_ok=True)
    waiting, cache = deque(), {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tick in ticks:
            weights = restore(folder, tick)
            require(weights.shape == (len(FORCED), 2699200) and weights.dtype == np.float32
                    and np.isfinite(weights).all(), "Wrong five-model checkpoint")
            forecasts = []
            for vector in weights:
                key = hashlib.sha256(vector).hexdigest()
                if key not in cache:
                    while len(waiting) >= 2*workers:
                        waiting.popleft().result()
                    future = pool.submit(store, directory/f"{key}.npz", predict(vector))
                    cache[key] = future
                    waiting.append(future)
                forecasts.append(cache[key])
            # Queue scoring behind all five decodes so a single worker is sufficient.
            waiting.append(pool.submit(publish, folder, tick, forecasts, targets))
    for job in waiting:
        job.result()


def publish(folder, tick, forecasts, targets):
    rows = scores([f.result() for f in forecasts], targets)
    archive(folder/f"test_{tick}.json", rows, False)
    print(folder.name, tick, rows["Auto"]["pct"], flush=True)


@torch.inference_mode()
def evaluate(out, vision, workers, arms, ticks, restore):
    require(workers > 0 and len(set(ticks)) == len(ticks) > 0, "Invalid evaluation schedule")
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    cases = {w:base.inputs(codec, w) for w in WORLDS}
    targets = cross_scores.targets()

    def predict(vector):
        return base.candidate(codec, net, vector, cases)

    for arm in arms:
        run(out/arm, ticks, restore, predict, targets, workers)


if __name__ == "__main__":
    from five_train import ARMS, SAVES, load_weights

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vision", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--arm", choices=ARMS)
    args = p.parse_args()
    evaluate(args.out, args.vision, args.workers, (args.arm,) if args.arm else ARMS, SAVES, load_weights)
