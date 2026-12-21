"""Tasks 00235 and 00238. Independently recount each scored forecast from pixels on CPU.

Rebuild the teams, recording positions, character answers and training-count
baselines before checking each evaluation JSON and the paired summary. Neither
the evaluator nor the table builder is used here. No weights are executed.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

from challenge_check import compare, read, require
import shared_vision
import wm_measures as W
from world.printed_glyphs import ALPHABET, BACKGROUND, INK, glyphs
from world.printed_world import CORPUS_SHA256


DOMAINS = ("court", "discs", "text")
OPEN = {1001: "work", 3001: "spare3001", 3002: "spare3002", 3003: "spare3003"}
SAVES = (0, 6000, 30000, 60000, 120000, 150000, 176000, 178000, 180000, 210000, 240000, 242000, 246000)
STARTS = dict(court=256, discs=256, text=128)
TIMES = dict(court=[8, 16, 32], discs=[8, 16, 32], text=[1, 2, 4, 8, 16, 32])
BASELINES = ("copy", "frequency", "bigram")
BLANK = len(ALPHABET)
LETTERS = glyphs(16)
MOVIE = 16


def lineups(folder, seed, end, size=20):
    """Use the final verdict before a save and the best incumbents before swaps."""
    info = read(folder / "info.json")
    require((info["arm"], info["seed"], info["steps"]) == ("Pages", seed, list(SAVES)), "Run metadata")
    require(size in (4, 20) and info.get("bank", 20) == size, "Wrong predictor count")
    if size == 4:
        require(info["base_sha256"] == shared_vision.SHA256, "Wrong shared vision source")
    with np.load(folder / "calibration.npz") as f:
        errors = f["errors"]
        require(errors.shape == (size,) and np.isfinite(errors).all() and np.unique(errors).size == 1,
                "Expected a cold calibration tie")
        order = sorted(range(size), key=lambda j: (errors[j], j))
        initial = [order[0], order[1], order[-1]]
        np.testing.assert_array_equal(f["selected"], initial)
    with np.load(folder / f"training_{end}.npz") as f:
        active = f["ids"]
    with np.load(folder / f"contests_{end}.npz") as f:
        origin, entrants, errors, after = (f[k] for k in ("origin", "ids", "errors", "after"))
    expected = (500*np.arange(end//500)[:, None]+np.arange(23, 488, 16)).ravel()[1:]
    np.testing.assert_array_equal(origin, expected)
    require(active.shape == (end//500*469, 3), "Incomplete training trace")
    require(active.min() >= 0 and active.max() < size and entrants.shape == (len(origin), 4)
            and entrants.min() >= 0 and entrants.max() < size, "Out-of-range predictor ID")
    if size == 4:
        require(np.all(np.sort(entrants, axis=1) == np.arange(4)), "Missing the sole challenger")
    moving = ("court", "discs") if seed == 1 else ("discs", "court")
    counts = {d: [0]*size for d in DOMAINS}
    for i in np.flatnonzero((origin >= 150000) & (origin < 180000)):
        domain = (*moving, "text")[origin[i]//2000 % 3]
        _, best = min(zip(errors[i, :3], entrants[i, :3], strict=True))
        counts[domain][best] += 1
    teams = {}
    for tick in SAVES:
        if tick > end:
            break
        n = tick//500*469
        ids = initial if not tick else after[np.searchsorted(origin+8, tick)-1].tolist()
        np.testing.assert_array_equal(active[max(n-1, 0)], ids)
        record = torch.load(folder / f"{tick}.pt", mmap=True, map_location="cpu", weights_only=True)
        require((record["arm"], record["seed"], record["tick"], record["updates"], record["base_sha256"])
                == ("Pages", seed, tick, n, info["base_sha256"]), (folder, tick, "Checkpoint"))
        np.testing.assert_array_equal(record["active"].numpy(), ids)
        np.testing.assert_array_equal(record["steps"].numpy(), np.bincount(active[:n].ravel(), minlength=size))
        labels = dict(selected=ids)
        if tick == 180000:
            for d, votes in counts.items():
                require(sum(votes) == 600, (d, "Expected 10,000 ticks of contests"))
                labels[d] = sorted(range(size), key=lambda j: (-votes[j], j))[:3]
        if tick in (240000, 246000):
            labels["original"] = teams[180000]["selected"]
        teams[tick] = labels
    return teams, info["base_sha256"]


def transitions(train):
    """Iterate the full conditional distribution one tick at a time."""
    counts = np.zeros((BLANK, BLANK), np.float64)
    np.add.at(counts, (train[:-1], train[1:]), 1)
    frequency = np.bincount(train, minlength=BLANK)
    counts[~counts.any(1)] = frequency
    matrix = counts / counts.sum(1, keepdims=True)
    probs, modes = np.eye(BLANK), []
    for t in range(1, 33):
        probs = probs @ matrix
        if t in TIMES["text"]:
            modes.append(probs.argmax(1))
    return frequency.argmax(), np.column_stack(modes)


def text_inputs(corpus):
    raw = corpus.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CORPUS_SHA256, "Corpus digest")
    lookup = {ord(c): i for i, c in enumerate(ALPHABET)}
    ids = np.fromiter((lookup[c] for c in raw), np.uint8, count=len(raw))
    cut = len(raw)*9//10
    freq, modes = transitions(ids[:cut])
    return ids[cut:], freq, modes


def text_reference(validation, freq, modes, index):
    e = np.repeat(np.arange(16), 8)
    s = np.array([23 + 37*j % 384 for j in range(128)])
    beginnings = (4*e+index)*1600
    now = beginnings+s
    t = s[:, None]+TIMES["text"]
    # A literal copy can only be correct if that position on the prior page
    # was visible. Use the printed reading order, without invoking the reader.
    cell = t % 16
    last_page = now-s%16
    copied = np.where(cell <= (s%16)[:, None], validation[last_page[:, None]+cell], BLANK)
    fields = dict(episodes=e, origins=s, truth=validation[beginnings[:, None]+t],
                  frequency=np.full(t.shape, freq, np.uint8), bigram=modes[validation[now]].astype(np.uint8),
                  copy=copied.astype(np.uint8), same_page=t//16 == (s//16)[:, None])
    frames = None
    if index == 0:
        frames = np.full((MOVIE, 56, 64, 64), BACKGROUND, np.uint8)
        for j in range(MOVIE):
            for k, tick in enumerate(range(s[j]-23, s[j]+33)):
                for pos in range(tick%16+1):
                    y, x = divmod(pos, 4)
                    char = validation[beginnings[j] + 16*(tick//16) + pos]
                    frames[j, k, y*16:y*16+16, x*16:x*16+16] = LETTERS[char]
    return fields, frames


def decode(images, origins):
    """Integer squared errors on the due cell. Reject ties including equal glyphs."""
    t = origins[:, None]+TIMES["text"]
    row, col = divmod(t.ravel() % 16, 4)
    pages = images.reshape(-1, 4, 16, 4, 16)
    cells = pages[np.arange(len(row)), row, :, col, :].astype(np.int32)
    templates = np.vstack([LETTERS, np.full((1, 16, 16), BACKGROUND, np.uint8)])
    # All templates use two intensities. Replace the paper cost by ink cost
    # exactly where the template has a stroke.
    paper = (cells-BACKGROUND)**2
    delta = (cells-INK)**2-paper
    distance = paper.sum((1, 2))[:, None] + delta.reshape(-1, 256) @ (templates == INK).reshape(BLANK+1, 256).T
    best = distance.min(1)
    ids = distance.argmin(1)
    ids[(distance == best[:, None]).sum(1) != 1] = BLANK
    clear = (ids < BLANK) & (25*best <= (16*(INK-BACKGROUND))**2)
    return ids.reshape(t.shape).astype(np.uint8), clear.reshape(t.shape)


def text_counts(data):
    truth, same = data["truth"], data["same_page"]
    other = ~np.isin(truth, [ALPHABET.index(" "), ALPHABET.index("\n")])
    groups = dict(all=np.ones_like(same), new=truth != data["copy"], same_page=same, crossed_page=~same)
    scores = {str(h): {} for h in TIMES["text"]}
    for group, mask in groups.items():
        for j, h in enumerate(TIMES["text"]):
            keep = mask[:, j]
            row = scores[str(h)][group] = {}
            for key in ("model", *BASELINES):
                hit = (data[key][:, j] == truth[:, j]) & keep
                row[key] = dict(total=int(keep.sum()), correct=int(hit.sum()),
                                nonspace=int((keep & other[:, j]).sum()),
                                nonspace_correct=int((hit & other[:, j]).sum()),
                                blank=int((keep & (data[key][:, j] == BLANK)).sum()))
                if key == "model":
                    row[key].update(clear=int((keep & data["clear"][:, j]).sum()),
                                    clear_correct=int((hit & data["clear"][:, j]).sum()))
    return scores


def motion_reference(shared, domain, seed):
    name = "breakout" if domain == "court" else "discs"
    config = read(Path(__file__).parent / "configs" / f"W1_{name}.json")["env"]
    config.pop("renew", None)
    exam = W.Exam(config, seed=seed)
    path = shared / "exams" / domain / OPEN[seed] / "Shared_s1_240000"
    meta = read(path.with_suffix(".json"))
    require(meta["seed"] == seed and hashlib.sha256(exam.frames).hexdigest()[:16] == meta["frames"],
            (path, "Open recording fingerprint"))
    e, s = np.repeat(np.arange(16), 16), np.tile(np.arange(200, 2076, 125), 16)
    with np.load(path.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(f["e"], e)
        np.testing.assert_array_equal(f["s"], s)
    frames = exam.frames[e[:MOVIE, None], s[:MOVIE, None]+np.arange(-23, 33)] if seed == 1001 else None
    return exam, dict(episodes=e, origins=s), frames


def motion_counts(exam, domain, images, positions):
    """Read the three horizons as independent single-frame targets with the project detector."""
    e, s = positions["episodes"], positions["origins"]
    t = s[:, None]+TIMES[domain]
    dist, found, kinds = W.read_things(exam, np.repeat(e, 3), t.ravel()-1, images.reshape(-1, 1, 64, 64))
    target = "ball" if domain == "court" else "food"
    selected = [i for i, kind in enumerate(kinds) if kind == target]
    require(len(selected) == (1 if domain == "court" else 2), "Object count")
    d, f = (x[selected].reshape(len(selected), len(e), 3).transpose(1, 0, 2) for x in (dist, found))
    eligible = np.isfinite(d)
    fields = dict(eligible=eligible, held=eligible & f & (d <= 2), lost=eligible & ~f)
    scores = {}
    for j, h in enumerate(TIMES[domain]):
        n, hits, lost = (int(fields[k][..., j].sum()) for k in ("eligible", "held", "lost"))
        scores[str(h)] = dict(n=n, hits=hits, held=hits/n, lost=lost/n)
    return fields, scores


def check_archive(path, seed, domain, ids, refs):
    size = STARTS[domain]
    horizons = TIMES[domain]
    scores, answers, valid = {}, [], []
    with np.load(path, allow_pickle=False) as f:
        images = f["images"]
        require(images.dtype == np.uint8 and images.shape == (4, size, len(horizons), 64, 64),
                (path, "Forecast images"))
        for k, expected in dict(ids=ids, horizons=horizons, recordings=list(OPEN)).items():
            np.testing.assert_array_equal(f[k], expected, err_msg=f"{path} {k}")
        if seed == 1:
            truth, movie = refs[0][-1], f["movie"]
            require(movie.shape == (MOVIE, 32, 64, 64), (path, "Forecast video shape"))
            np.testing.assert_array_equal(f["observed"], truth[:, :24], strict=True)
            np.testing.assert_array_equal(f["future"], truth[:, 24:], strict=True)
            np.testing.assert_array_equal(movie[:, np.array(horizons)-1], images[0, :MOVIE], strict=True)
        for i, recording in enumerate(OPEN):
            if domain == "text":
                expected, _ = refs[i]
                guess, clear = decode(images[i], expected["origins"])
                fields = dict(**expected, model=guess, clear=clear)
                scores[str(recording)] = text_counts(fields)
                answers.append(guess[:, 0] == expected["truth"][:, 0])
                valid.append(~np.isin(expected["truth"][:, 0], (0, 1)))
            else:
                exam, positions, _ = refs[i]
                fields, scores[str(recording)] = motion_counts(exam, domain, images[i], positions)
                fields.update(positions)
                answers.append(fields["held"][..., 1])
                valid.append(fields["eligible"][..., 1])
            for k, expected in fields.items():
                np.testing.assert_array_equal(f[k][i], expected, strict=True, err_msg=f"{path} {recording} {k}")
        keys = set(fields) | {"images", "ids", "horizons", "recordings"}
        if seed == 1:
            keys.update(("movie", "observed", "future"))
        require(set(f.files) == keys, (path, "Unexpected fields"))
    return scores, np.stack(answers), np.stack(valid), hashlib.sha256(images).digest()


def domain_scores(folder, seed, domain, labels, shared, corpus):
    if domain == "text":
        data = text_inputs(corpus)
        refs = [text_reference(*data, i) for i in range(4)]
    else:
        refs = [motion_reference(shared, domain, r) for r in OPEN]
    results = {}
    for tick, names in labels.items():
        fingerprints = {}
        for label, ids in names.items():
            path = folder / f"forecast_{tick}_{label}_{domain}.npz"
            scores, hits, valid, digest = check_archive(path, seed, domain, ids, refs)
            key = tuple(sorted(ids))
            require(fingerprints.setdefault(key, digest) == digest, (path, "Same IDs, different predictions"))
            results[tick, label] = scores, hits, valid
    print(folder.name, domain, len(results), "pixel archives verified", flush=True)
    return results


def motion_table(scores):
    rows = {}
    for recording, horizons in scores.items():
        row = {k: [horizons[str(h)][k] for h in (8, 16, 32)] for k in ("held", "lost", "n", "hits")}
        row["misses"] = [round(p*n) for p, n in zip(row["lost"], row["n"], strict=True)]
        rows[recording] = row
    result = dict(recordings=rows)
    for key in ("n", "hits", "misses", "held", "lost"):
        values = np.array([row[key] for row in rows.values()])
        result[key] = (values.mean(0) if key in ("held", "lost") else values.sum(0)).tolist()
    return result


def text_table(scores, label):
    def rate(a, b):
        return a/b if b else None

    result = {}
    for group in ("all", "new", "same_page", "crossed_page"):
        rows = []
        for h in TIMES["text"]:
            parts = [r[str(h)][group][label] for r in scores.values()]
            row = {k: sum(p[k] for p in parts) for k in parts[0]}
            n, good = row["total"], row["correct"]
            row.update(accuracy=rate(good, n), nonspace_accuracy=rate(row["nonspace_correct"], row["nonspace"]),
                       whitespace_accuracy=rate(good-row["nonspace_correct"], n-row["nonspace"]))
            if label == "model":
                row.update(legible=rate(row["clear"], n), clear_accuracy=rate(row["clear_correct"], n))
            rows.append(row)
        result[group] = {k: [r[k] for r in rows] for k in rows[0]}
    return result


def turnover(a, b, mask):
    neither, gained, lost, kept = np.bincount(2*a[mask]+b[mask], minlength=4).tolist()
    return dict(n=neither+gained+lost+kept, initial=kept+lost, final=kept+gained,
                retained=kept, gained=gained, lost=lost)


def compare_run(folder, seed, base, labels, results):
    saves = {}
    for tick, teams in labels.items():
        expected = dict(arm="Pages", seed=seed, tick=tick, base_sha256=base, teams=teams,
                        starts=STARTS, cell=16, recordings=list(OPEN), horizons=TIMES, scores={})
        save = saves[str(tick)] = dict(teams=teams)
        for label in teams:
            scores = {d: results[d][tick, label][0] for d in DOMAINS}
            expected["scores"][label] = scores
            save[label] = {d: text_table(v, "model") if d == "text" else motion_table(v)
                           for d, v in scores.items()}
        compare(expected, read(folder / f"forecast_{tick}.json"), f"{folder.name}/{tick}")
    controls = {k: text_table(results["text"][0, "selected"][0], k) for k in BASELINES}

    def rate(domain, tick=180000, label="selected"):
        row = saves[str(tick)][label][domain]
        return row["all"]["accuracy"][0] if domain == "text" else row["held"][1]

    text = rate("text")
    margins = {k: text-c["all"]["accuracy"][0] for k, c in controls.items()}
    acquisition = dict(score=text, gain=min(margins["frequency"], margins["copy"]), gaps=margins)
    special, retention = {}, {}
    for d in DOMAINS:
        scores = {k: rate(d, label=k) for k in DOMAINS}
        same = [k for k in DOMAINS if k != d and sorted(labels[180000][k]) == sorted(labels[180000][d])]
        special[d] = dict(scores=scores, identical=same, gaps={k: scores[d]-v for k, v in scores.items() if k != d})
        for tick in (240000, 246000):
            if tick not in labels:
                continue
            start, fixed, current = rate(d), rate(d, tick, "original"), rate(d, tick)
            _, old, valid = results[d][180000, "selected"]
            original, selected = (results[d][tick, k][1] for k in ("original", "selected"))
            mask = np.ones_like(old) if d == "text" else valid
            row = dict(start=start, original=fixed, selected=current, weight_change=fixed-start,
                       selection_change=current-fixed, total_change=current-start,
                       original_turnover=turnover(old, original, mask), selected_turnover=turnover(old, selected, mask),
                       selection_turnover=turnover(original, selected, mask))
            if d == "text":
                row["nonspace"] = dict(original=turnover(old, original, valid), selected=turnover(old, selected, valid))
            retention.setdefault(str(tick), {})[d] = row
    return controls, dict(by_save=saves, acquisition=acquisition, specialization=special, retention=retention)


def decisions(runs, end):
    acquired = min(row["acquisition"]["gain"] for row in runs.values()) >= .02
    special = {d: min(v for row in runs.values() for v in row["specialization"][d]["gaps"].values()) >= .02
               for d in DOMAINS}
    decline = {"original": None, "selected": None}
    if acquired and end == 246000:
        for label in decline:
            rows = [r["retention"]["240000"]["text"] for r in runs.values()]
            decline[label] = min(r["start"]-r[label] for r in rows) >= .02
    return dict(text_acquired=acquired, specialization=special, text_decline=decline)


def check(out, corpus, shared, end, size=20):
    summary = read(out / f"summary_{end}.json")
    headers = dict(end=end, saves=[t for t in SAVES if t <= end], recordings=list(OPEN), horizons=TIMES)
    runs, jobs, choices, bases = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed in (1, 2):
            folder = out / f"Pages_s{seed}"
            choices[seed], bases[seed] = lineups(folder, seed, end, size)
            jobs[seed] = {d: pool.submit(domain_scores, folder, seed, d, choices[seed], shared, corpus)
                          for d in DOMAINS}
        require(bases[1] == bases[2], "The two runs must use one frozen visual interface")
        for seed in (1, 2):
            name = f"Pages_s{seed}"
            results = {d: future.result() for d, future in jobs[seed].items()}
            baselines, runs[name] = compare_run(out / name, seed, bases[seed], choices[seed], results)
            compare(baselines, summary["baselines"], f"Baselines/{name}")
    expected = dict(**headers, baselines=baselines, runs=runs, checks=decisions(runs, end))
    compare(expected, summary, "Summary")
    n = sum(len(teams) for seed in choices.values() for teams in seed.values())
    print(f"Verified {3*n} forecast archives ({n*4*3*768:,} scored frames), team choices, "
          "baselines, paired retention, substitutions and decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "corpus", "shared"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--end", choices=(180000, 246000), type=int, required=True)
    parser.add_argument("--size", type=int, choices=(4, 20), default=20)
    check(**vars(parser.parse_args()))
