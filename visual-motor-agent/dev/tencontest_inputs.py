"""Task 00406. One million new frames for ten predictors, with open histories excluded."""
import argparse
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np

import cadence_tape
import cross_data as X
from world import make_config, make_world

ORDER = ("Discs", "Breakout", "A")
VISIT, VISITS = 2000, 500
TICKS, SEED, FIRST = VISIT * VISITS, 406, 10000


def check_pages(boards, visible):
    """A complete letter cycle is the set of all cyclic rotations of the start."""
    pages = np.concatenate([boards, visible])
    if not np.all(np.sort(pages, axis=1) == np.arange(16)):
        raise ValueError("Expected letter permutations")
    keys = {np.roll(p, -int(p.argmin())).tobytes() for p in pages}
    if len(keys) != len(pages):
        raise ValueError("Overlapping letter rotations")


def letters(target, first=FIRST, previous=()):
    per_visit = target.shape[1] // X.LENGTH
    count = len(target) * per_visit
    boards = np.stack([X.grid("A", first+i) for i in range(count)])
    visible = X.exam("A")["history"][0, :, -1]
    check_pages(boards, visible)
    if previous:
        check_pages(boards, np.stack([X.grid("A", i) for i in previous]))
    for i in range(count):
        j, k = divmod(i, per_visit)
        target[j, k*X.LENGTH:(k+1)*X.LENGTH] = X.render(X.episode("A", first+i))
    return dict(seed_prefix=[241, 1], first=first, boards=count, ticks_per_board=X.LENGTH,
                open_boards=len(visible), disjoint_up_to_rotation=True)


def simulate(target, env, seed):
    w = make_world(len(target), make_config(env, auto_reset=True), seed=seed)
    action = np.zeros((len(target), 3))
    for t in range(target.shape[1]):
        obs = w.observe() if t == 0 else w.step(action)[0]
        target[:, t] = obs["image"][..., 0]


def overlaps(visit, histories):
    """Find every matching 24-frame input, including off-stride training windows.

    Use frame checksums only to narrow candidates. Confirm every match byte for byte.
    """
    lookup = {}
    for i, clip in enumerate(histories):
        lookup.setdefault(zlib.crc32(clip[0]), []).append(i)
    hits = []
    for i, episode in enumerate(visit):
        for j in range(len(episode)-histories.shape[1]+1):
            for k in lookup.get(zlib.crc32(episode[j]), ()):
                if np.array_equal(episode[j:j+histories.shape[1]], histories[k]):
                    hits.append((i, j, k))
    return hits


def motion(target, env, histories, open_seeds, seed_start=SEED):
    """Replace entire visits if their rendering includes an open input, never a target."""
    pending = np.arange(len(target))
    batches = []
    while len(pending):
        seed = seed_start+len(batches)
        if seed in open_seeds or len(batches) > 16:
            raise ValueError("Cannot draw fresh training visits")
        batch = target if not batches else np.empty((len(pending), *target.shape[1:]), np.uint8)
        simulate(batch, env, seed)
        hits = overlaps(batch, histories)
        if batches:
            target[pending] = batch
        batches.append(dict(seed=seed, visits=pending.tolist(), rejected_matches=hits))
        pending = pending[sorted({i for i, j, k in hits})]
    return dict(env=env, batches=batches, open_seeds=list(open_seeds),
                open_histories=len(histories), history_ticks=histories.shape[1],
                retained_matches=0)


def prepare(out, *, visits_count=VISITS, seed=SEED, first=FIRST, previous=()):
    import cross_discs
    import fourth_eval

    out.mkdir(parents=True, exist_ok=True)
    if (out/"frames.npy").exists() or (out/"inputs.json").exists():
        raise FileExistsError("Choose a fresh tape folder")
    ticks = visits_count*VISIT
    frames = np.lib.format.open_memmap(out/"frames.npy", mode="w+", dtype=np.uint8,
                                        shape=(ticks, 64, 64))
    visits = frames.reshape(visits_count, VISIT, 64, 64)
    env = cadence_tape.environments()
    meta = dict(ticks=ticks, visits=visits_count, visit_ticks=VISIT, order=ORDER)
    print("Generating Discs", flush=True)
    meta["Discs"] = motion(visits[::3], env["discs"], cross_discs.cases()[0], cross_discs.OPEN, seed)
    print("Generating Breakout", flush=True)
    meta["Breakout"] = motion(visits[1::3], env["court"], fourth_eval.visible(), fourth_eval.FRAMES, seed)
    print("Generating A", flush=True)
    meta["A"] = letters(visits[2::3], first, previous)
    frames.flush()
    meta["sha256"] = hashlib.sha256(frames).hexdigest()
    (out/"inputs.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out)
