"""F630 CPU replay of the saved teacher geometry and owner decisions.

Use the independent F627 schedule and scorer. No model imports or execution.
Checkpoint bytes are verified against the run manifest, not deserialized.
"""
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np

import memory_boxes as boxes
from .bridge_audit import verify_request, verify_top
from .read_audit import archive, recount, requests


LAYERS = (12, 24, 36)
BASE = ("Text", "Soft", "Empty")
MODELS = ("intact", "damaged", "start")
POINTERS = {"": "Soft", "_Reverse": "Reverse", "_Fixed": "Fixed", "_Unrelated": "Unrelated"}
ARMS = (*BASE, *(model+suffix for model in MODELS for suffix in POINTERS))
CONTROLS = ("damaged", "intact_Fixed", "intact_Unrelated")
COMPARISONS = ("Text", "Soft", "start", *CONTROLS)


def check(ok, where):
    if not ok:
        raise ValueError(f"F630 audit mismatch at {where}")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def training():
    for pair in boxes.partition(boxes.PEOPLE, "train"):
        for color in boxes.COLORS:
            for x, y in (pair, pair[::-1]):
                yield f"{x} gave the {color} box to {y}."
                yield f"{x} received the {color} box from {y}."


def partitions(prior):
    panels, events = archive(False)
    _, pilot = archive(True)
    orders = {"train": list(training()),
              "pilot": list(dict.fromkeys(text for text, _ in pilot.values())),
              "test": list(dict.fromkeys(text for text, _ in events.values()))}
    summaries, seen = {}, set()
    for split, n, m in (("train", 2688, 84), ("pilot", 60, 9), ("test", 384, 24)):
        text = orders[split]
        saved = json.loads((prior/(split+"_events.json")).read_bytes())
        check(len(set(text)) == len(text) == n and text == saved, (split, "archive order"))
        pairs = {tuple(sorted((s.split()[0], s.split()[-1][:-1]))) for s in text}
        check(len(pairs) == m and seen.isdisjoint(pairs), (split, "pair isolation"))
        seen.update(pairs)
        summaries[split] = dict(events=n, pairs=m)
    ids = np.load(prior/"train_ids.npy", allow_pickle=False)
    check(ids.shape == (2688, 8) and ids.dtype.kind in "iu"
          and np.all(ids[:, [2, 4, 7]] == [279, 3745, 624]), "F627 template")
    # The first name is unspaced and the second includes a preceding space.
    words = [text.removesuffix(".").split() for text in orders["train"]]
    for pos in (0, 1, 3, 5, 6):
        pairs = {(text[pos], int(row[pos])) for text, row in zip(words, ids, strict=True)}
        check(len({w for w, _ in pairs}) == len(pairs) == len({j for _, j in pairs}),
              ("token correspondence", pos))
    return summaries, panels, events


def geometry(teacher, scale):
    check(teacher.dtype == np.float32 and teacher.shape == (2688, 3, 2048)
          and np.isfinite(teacher).all(), "teacher shape or values")
    check(scale.dtype == np.float32 and scale.shape == (2, 3)
          and np.isfinite(scale).all() and (scale > 0).all(), "scale shape or values")
    # F627 stores [gave, received, reversed gave, reversed received].
    # Preserve float32 additions and subtractions, then accumulate in float64.
    states = teacher.reshape(84, 8, 2, 2, 3, 2048)
    left, right = states[:, :, 0], states[:, :, 1]
    center = (left + right)*.5
    direction = (left - right)*.5
    mean = center.mean((0, 1, 2), dtype=np.float64, keepdims=True)
    variance = np.square(center-mean).mean((0, 1, 2, 4))
    energy = np.einsum("...d,...d->...", direction, direction, dtype=np.float64)
    check((energy > 0).all(), "zero directional norm")
    power = energy.mean((0, 1, 2))/2048
    rebuilt = np.stack([variance, power])
    check((rebuilt > 0).all() and np.allclose(rebuilt, scale, rtol=1e-5, atol=1e-10),
          ("training scales", rebuilt, scale))
    # Explicitly omit the target color from each reference mean.
    counts = np.zeros((2, 3), dtype=np.int64)
    for color in range(8):
        others = np.delete(direction, color, axis=1).mean(1, dtype=np.float64)
        dots = np.einsum("...d,...d->...", direction[:, color], others)
        counts += (dots > 0).sum(0)
    positive = {f"l{layer}v{verb}": int(counts[verb, i])
                for i, layer in enumerate(LAYERS) for verb in (0, 1)}
    return dict(layers=LAYERS, V=variance.tolist(), D=power.tolist(), positive=positive,
                comparisons_per_group=672, stable=min(positive.values())*10 >= 9*672,
                reversal_pairs=1344,
                min_direction_norm=np.sqrt(energy.min((0, 1, 2))).tolist())


def verify_rows(rows, previous, panels, events):
    check(len(rows) == len(previous) == 1024, "owner questions")
    expected = requests("owner", False, panels, events)
    by_input = {}
    for i, (row, prior, request) in enumerate(zip(rows, previous, expected, strict=True)):
        verify_request(row, request, ("F630", i))
        verify_request(prior, request, ("F627", i))
        check(row["pred"].keys() == row["top"].keys() == set(ARMS), (i, "arms"))
        for arm in BASE:
            check(all(row[k][arm] == prior[k][arm] for k in ("pred", "top")),
                  (i, arm, "F627 decision"))
        for arm in ARMS:
            verify_top(row["top"][arm], row["pred"][arm], (i, arm))
        key = row["address"]["Soft"], row["suffix"]
        by_input.setdefault(key, i)
    check(len(by_input) == 768, "distinct event and question pairs")
    # Resolve each control to a real unmodified request, including duplicate
    # events. Both top IDs, both scores and the unrestricted answer must match.
    for i, row in enumerate(rows):
        for suffix, field in POINTERS.items():
            other = by_input[row["address"][field], row["suffix"]]
            for model in MODELS:
                check(all(row[k][model+suffix] == rows[other][k][model] for k in ("pred", "top")),
                      (i, model+suffix, "matched request", other))


def bootstrap(panels):
    groups = list(dict.fromkeys(panels))
    check(len(groups) == 24, "test clusters")
    indices = np.array([groups.index(p) for p in panels])
    draws = np.random.default_rng(630).integers(0, 24, (20000, 24))
    # Convert repeated cluster selections into a weight per original panel.
    frequency = np.zeros((20000, 24), dtype=np.int32)
    np.add.at(frequency, (np.arange(len(draws))[:, None], draws), 1)
    return frequency[:, indices]


def outcome(rows, saved, panels):
    check(saved["scores"].keys() == set(ARMS) and saved["pairs"].keys() == set(COMPARISONS),
          "reported arms")
    scores, solved, hits, roles = {}, {}, {}, {}
    for arm in ARMS:
        result, solved[arm] = recount(rows, arm, 8)
        hits[arm] = {i for i, r in enumerate(rows) if r["pred"][arm] == r["gold"]}
        roles[arm] = {i for i in range(0, len(rows), 2) if {i, i+1} <= hits[arm]}
        cells = [[sum(rows[i]["role"] == role and rows[i]["verb"] == verb for i in hits[arm])
                  for verb in (0, 1)] for role in (0, 1)]
        for k in ("rows", "panels", "n", "role", "verb", "reversal_pairs",
                  "distinct_prompts", "distinct_rows", "distinct_panels", "distinct_complete"):
            check(result[k] == saved["scores"][arm][k], (arm, k))
        check(cells == saved["scores"][arm]["role_by_verb"], (arm, "role by verb"))
        scores[arm] = dict(result, role_by_verb=cells, role_pairs=len(roles[arm]),
                           ties=sum(r["pred"][arm] is None for r in rows))
    check([(scores[a]["rows"], scores[a]["panels"]) for a in BASE]
          == [(1015, 119), (1014, 118), (0, 0)], "published F627 owner results")
    weights = bootstrap(panels)
    n = weights.sum(1)
    paired = {}
    active = solved["intact"]
    for arm in COMPARISONS:
        old = solved[arm]
        counts = dict(gained=len(active-old), lost=len(old-active), retained=len(active & old))
        report = saved["pairs"][arm]
        check(all(report[k] == v for k, v in counts.items()), (arm, "paired panel counts"))
        delta = np.array([int(i in active)-int(i in old) for i in range(len(panels))])
        ci = np.percentile(100*(weights @ delta)/n, [2.5, 97.5])
        check(len(report["ci95_pp"]) == 2 and
              np.allclose(ci, report["ci95_pp"], rtol=0, atol=1e-9), (arm, "paired bounds"))
        paired[arm] = dict(**counts, ci95_pp=ci.tolist(),
                           gained_rows=len(hits["intact"]-hits[arm]),
                           lost_rows=len(hits[arm]-hits["intact"]),
                           gained_roles=len(roles["intact"]-roles[arm]),
                           lost_roles=len(roles[arm]-roles["intact"]))
    gates = dict(accuracy=10*scores["intact"]["rows"] >= 7*len(rows),
                 retained=2*paired["Text"]["retained"] >= scores["Text"]["panels"],
                 bounds=all(paired[arm]["ci95_pp"][0] > 0 for arm in CONTROLS))
    passed = all(gates.values())
    check(saved["passed"] is passed, ("quality decision", gates))
    return dict(scores=scores, pairs=paired, gates=gates, passed=passed, seed=630, draws=20000)


def verify_fit(prior, out, hashes):
    fit = json.loads((out/"fit.json").read_bytes())
    for arm in ("intact", "damaged"):
        check(hashes[arm] == fit[arm]["sha256"], (arm, "checkpoint"))
    check(fit["intact"]["initial_sha256"] == fit["damaged"]["initial_sha256"],
          "matched initialization")
    check((fit["seed"], fit["steps"], fit["batch"]) == (630, 1024, 32)
          and fit["spec_sha256"] == hashes["spec"], "fit configuration")
    groups = np.random.default_rng(630).integers(672, size=8192)
    ordered = (4*groups[:, None] + [0, 2, 1, 3]).astype(np.int64)
    check(sha256(ordered.tobytes()).hexdigest() == fit["stream_sha256"], "training schedule")
    check(fit["targets"] == {k+".npy": hashes[k] for k in ("scale", "teacher")}, "fit targets")
    for name in ("train.npy", "train_ids.npy", "table.npy"):
        check(fit["train"][name] == digest(prior/name), (name, "fit inputs"))


def run(prior, out, spec):
    paths = dict(spec=spec, plan=spec.with_suffix(".md"), reference=prior/"test.json",
                 teacher=out/"teacher.npy", scale=out/"scale.npy", probe=out/"teacher.json")
    main = (out/"test.json").exists()
    if main:
        paths.update(fit=out/"fit.json", intact=out/"intact.pt", damaged=out/"damaged.pt",
                     test=out/"test.json")
    for name in ("train_events.json", "pilot_events.json", "test_events.json", "train_ids.npy"):
        paths[name] = prior/name
    hashes = {k: digest(path) for k, path in paths.items()}
    contract = json.loads(spec.read_bytes())
    check(contract["id"] == "memory-reader" and hashes["plan"] == contract["plan_sha256"],
          "frozen plan")
    splits, panels, events = partitions(prior)
    scale = np.load(paths["scale"], allow_pickle=False)
    teacher = geometry(np.load(paths["teacher"], mmap_mode="r", allow_pickle=False), scale)
    saved_teacher = json.loads(paths["probe"].read_bytes())
    check(np.array_equal(saved_teacher["scales"], scale), "reported scales")
    for name, count in teacher["positive"].items():
        cell = saved_teacher["cells"][name]
        check(cell["positive"] == count and cell["n"] == 672, (name, "teacher signs", count))
    report = dict(sha256=hashes, splits=splits, teacher=teacher, teacher_only=not main, passed=None)
    if main:
        check(teacher["stable"], "main after failed stability gate")
        verify_fit(prior, out, hashes)
        previous = json.loads(paths["reference"].read_bytes())["owner"]["rows"]
        saved = json.loads(paths["test"].read_bytes())
        verify_rows(saved["rows"], previous, panels, events)
        report.update(outcome(saved["rows"], saved, panels))
    (out/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("F630 verified teacher signs", teacher["positive"], "owner decision", report["passed"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -B -m e5_memory.prefix_audit PRIOR OUT SPEC")
    run(*map(Path, sys.argv[1:]))
