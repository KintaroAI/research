"""Task 00407. Matched glyph scores from two independent readers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np

import cliptime as C
import cliptime_eval as E
from folio_check import read_pixels, require
from folio_eval import decode
import shift_check as S

CUT = [0, 1, 6]
STEADY = [2, 3, 4, 5]
LATE = C.TICKS[-6:]


def pct(mask):
    return float(100*np.mean(mask))


def measures(hits):
    """Seven ages x 128 pages x 16 letters at +7."""
    require(hits.shape == (7, 128, 16) and hits.dtype == bool, "Bad outcomes")
    return dict(overall=pct(hits), boundary=pct(hits[CUT]), steady=pct(hits[STEADY]),
                views=[pct(v) for v in hits], correct=int(hits.sum()),
                boards=int(hits.all(-1).sum()), by_view=hits.all(-1).sum(1).tolist(),
                groups=[pct(g) for g in np.split(hits, 4, axis=1)],
                boundary_groups=[pct(g) for g in np.split(hits[CUT], 4, axis=1)])


def examine(path, truth, target):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    require(x.dtype == np.uint8 and x.shape == (896, 8, 64, 64), "Bad layout")
    cells = np.broadcast_to(np.arange(16), (896, 8, 16))
    a, quality = decode(x, cells)
    b, flags = read_pixels(x, cells)
    require(np.array_equal(a, b) and np.array_equal(flags, quality), "Glyph readers disagree")
    hit = (a == truth).reshape(7, 128, 8, 16)
    primary = hit[:, :, 6]
    scores = measures(primary)
    scores.update(mae=float(np.abs(x[:, 6].astype(float)-target[:, 6]).mean()),
                  clear=pct(quality[:, 6] & primary.reshape(896, 16)),
                  horizon=[pct(h) for h in hit.transpose(2, 0, 1, 3)],
                  grid=(100*hit.mean(axis=(1, 3))).tolist(),
                  outside=pct(~np.isin(a[:, 6], S.IDS)))
    return scores, primary.copy()


def compare(left, right, masks):
    diff = {k: left[k]-right[k] for k in ("overall", "boundary", "steady", "boards")}
    new, base = masks
    for field, ids in (("all", list(range(7))), ("mixed", CUT), ("same", STEADY)):
        a, b = new[ids], base[ids]
        gained, lost = int((a & ~b).sum()), int((b & ~a).sum())
        diff[field] = dict(repaired=gained, regressed=lost, total=a.size)
        require(gained-lost == int(a.sum())-int(b.sum()), "Paired count mismatch")
    return diff


def means(rows):
    return {k: np.mean([r[k] for r in rows], axis=0).tolist()
            for k in ("overall", "boundary", "steady", "boards", "views", "groups",
                      "boundary_groups", "horizon", "mae", "clear", "outside")}


def decision(rows):
    require(len(rows) == 6, "Need all late checkpoints")
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("overall", "boundary", "steady")}
    wins = sum(r["boundary"] > 0 for r in rows)
    return dict(**mean, wins=wins, passed=mean["boundary"] >= 5 and wins >= 4 and mean["steady"] >= -2)


def training(folder, group, digest):
    info = json.loads((folder/"info.json").read_text())
    require(info["frames"] == digest and info["parent"] == C.T4 and info["lr"] == 3e-5
            and info["group"] == group and info["ticks"] == list(C.TICKS), "Bad starting point")
    n = 2699200+192*(8//group-2)
    require(info["predictor"] == n, "Wrong parameter count")
    hashes = []
    for t in C.TICKS:
        p = np.load(folder/f"weights_{t}.npy", allow_pickle=False)
        require(p.shape == (n,) and p.dtype == np.float32 and np.isfinite(p).all(), "Bad state")
        hashes.append(hashlib.sha256(p).hexdigest())
    require(len(set(hashes)) == len(hashes) and (group != 4 or hashes[0] == C.T4), "Bad snapshot")
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    moments = np.load(folder/"moments.npy", allow_pickle=False)
    require(losses.shape == (48, 469, 2) and (losses >= 0).all() and np.isfinite(losses).all()
            and moments.shape == (2, n) and (moments[1] >= 0).all() and moments.any()
            and np.isfinite(moments).all(), "Invalid training arrays")
    return {**info, "hashes": hashes, "updates": 48*469}


def run(out, bank, vision):
    _, targets = E.open_movies()
    history, future, last, next_page, _ = S.exam("right")
    require(np.all(future[:, :, 6] == next_page) and np.all(history[:, :, -1] == last),
            "Repeated observations or +7 target changed")
    changes = np.any(future[:, :, 4:] != future[:, :, 6:7], axis=(2, 3))
    require(np.all(changes == np.isin(np.arange(7), CUT)[:, None]), "Wrong boundary groups")
    truth = S.IDS[future].reshape(896, 8, 16)
    movie = np.stack([S.episode(i, 1) for i in range(20000, 20048)])
    digest = hashlib.sha256(S.pixels(movie)).hexdigest()
    parent = E.old_forecast(bank)
    old = np.load(out/"g4/forecast_0.npy", allow_pickle=False)
    require(np.array_equal(parent, old[:, 6]), "Wrong original prediction")
    report = dict(ticks=C.TICKS, late=LATE, arms={}, format={})
    base = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for group in C.GROUPS:
            folder = out/f"g{group}"
            arm = report["format"][group] = dict(source=training(folder, group, digest),
                                                checks={}, changes={})
            todo = {"vision": folder/"reconstruction.npy",
                    **{t: folder/f"forecast_{t}.npy" for t in C.TICKS}}
            work = {t: pool.submit(examine, p, truth, targets) for t, p in todo.items()}
            for t, job in work.items():
                row, mask = job.result()
                arm["checks"][t] = row
                if group == 4:
                    base[t] = row, mask
                arm["changes"][t] = compare(row, base[t][0], (mask, base[t][1]))
            arm["mean"] = means([arm["checks"][t] for t in LATE])
            arm["decision"] = decision([arm["changes"][t] for t in LATE])
            print(group, arm["decision"], flush=True)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run(**vars(C.arguments()))
