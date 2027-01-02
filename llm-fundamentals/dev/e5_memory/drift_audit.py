"""F636 CPU audit of frozen sources, updated snapshots and recorded ownership decisions."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

import memory_boxes as boxes
from memory_fetch import FILES as QWEN
from . import codes_audit as codec
from .bridge_audit import verify_request, verify_top
from .campaign import verify
from .graph_audit import digest, load
from .model import FILES as E5
from .prefix_audit import partitions
from .read_audit import TEXT, archive, qualify, recount, requests


CELLS = ("old", "names", "verbs", "new")
STEPS = (16, 64, 256, 1024, 4096)
SLOTS = [0, 1, 3, 5, 6]
ACTORS = "Sarah David Lisa Jeff Joe James June Eric Susan Adam Mary Paul Andy Chris Dan Alex".split()
RENAME = dict(zip(boxes.PEOPLE, ACTORS, strict=True))
PARAMETERS = {"project.0.weight": (256, 768), "project.0.bias": (256,),
              "project.2.weight": (10240, 256), "project.2.bias": (10240,)}
PRIOR = {"qualification.json": "2680ee5044da753f2bc53269f95ba61527947fb0131588cb5f922548ba3a3e75",
         "test.json": "e3a298245b93e437362bab2f8d33794071fd8a7f2e6dabd4ed7764b29ac2033e",
         "fit.json": "915dbcc343db1c4dfc12e0217b5e0ad9ce95c4807e9470e2df2eaedebdef4faa"}


def check(ok, where):
    if not ok:
        raise ValueError(f"F636 audit mismatch at {where}")


def array(path):
    return np.load(path, allow_pickle=False)


def transform(event, cell):
    words = event[:-1].split()
    if cell in ("names", "new"):
        words[0], words[6] = RENAME[words[0]], RENAME[words[6]]
    if cell in ("verbs", "new"):
        words[1] = "took" if words[5] == "from" else "handed"
    return " ".join(words)+"."


def archives(prior, out, tokenizer):
    splits, panels, events = partitions(prior)
    check(set(RENAME).isdisjoint(ACTORS) and len(set(ACTORS)) == 16, "actor bijection")
    old = array(prior/"train_ids.npy")
    all_ids = {}
    for split, count in (("train", 2688), ("pilot", 60), ("test", 384)):
        source = load(prior/(split+"_events.json"))
        for cell in (("old", "new") if split=="train" else CELLS):
            root = prior if cell=="old" else out
            name = split if split=="train" or cell=="old" else cell+"_"+split
            texts = [transform(e, cell) for e in source]
            check(load(root/(name+"_events.json")) == texts and len(set(texts)) == count,
                  (name, "event and split mapping"))
            x = array(root/(name+".npy"))
            codec.units(x, (count, 768), name)
            check(len(np.unique(x, axis=0)) == count, (name, "event collapse"))
            ids = array(root/(name+"_ids.npy"))
            tokens = [tokenizer.encode(e+"\n", add_special_tokens=False).ids for e in texts]
            check(ids.dtype == np.int64 and ids.shape == (count, 8) and np.array_equal(ids, tokens)
                  and np.all(ids[:, [2,4,7]] == [279,3745,624]), (name, "token sequence"))
            all_ids[cell, split] = ids
    ids = all_ids["new", "train"]
    for j in (0, 6):
        check(len(set(ids[:,j])) == 16 and set(ids[:,j]).isdisjoint(old[:,j]), (j, "cast exposure"))
    for j in SLOTS:
        words = set(old[:,j]) | set(ids[:,j])
        check(all(set(v[:,j]) <= words for v in all_ids.values()), (j, "lexical support"))
    table = array(out/"table.npy")
    vocab = np.unique(ids)
    check(table.dtype == np.float32 and table.shape == (len(vocab), 2048)
          and np.isfinite(table).all(), "training token table")
    _, old_rows, new_rows = np.intersect1d(np.unique(old), vocab, return_indices=True)
    check(np.array_equal(array(prior/"table.npy")[old_rows], table[new_rows]), "shared embeddings")
    power = np.square(table).mean(1, dtype=np.float64)[np.searchsorted(vocab, ids[:, SLOTS])].mean()
    return splits, panels, events, float(power)


def sources(prior, codes, books, e5, qwen, out):
    for f,h in PRIOR.items():
        check(digest(prior/f) == h, (f, "F627 source"))
    for f,h in load(prior/"qualification.json")["files"].items():
        check(digest(prior/f) == h, (f, "F627 archive"))
    proof = load(codes/"qualification.json")
    audit = load(codes/"audit.json")
    check(proof["prior"] == PRIOR["test.json"] and
          digest(codes/"summary.json") == audit["sha256"]["summary"] == load(codes/"replay.json")["summary"],
          "F635 decisions")
    for f,h in proof["books"].items():
        check(digest(books/f) == h, (f, "F634 source"))
    for root, pins in ((e5, E5), (qwen, QWEN)):
        for f in ("tokenizer.json", "config.json"):
            check(digest(root/f) == pins[f], (root, f))
    check(digest(codes/"Byte.npz") == digest(out/"old_byte.npz") ==
          proof["files"]["Byte.npz"] == audit["storage"]["Byte"]["file_sha256"], "F635 byte archive")
    hashes = {}
    for cell in ("old", "new"):
        x = array(prior/"test.npy" if cell=="old" else out/"new_test.npy")
        data = codec.archive(out/(cell+"_byte.npz"))
        size = codec.payload("Byte", data, x, (None,)*4)
        y, book = codec.decode(data, {})
        codec.units(y, x.shape, (cell, "byte units"))
        h = sha256(y.tobytes()).hexdigest()
        check(size == 384*772 and not book, (cell, "byte cost"))
        if cell == "old":
            check(h == proof["storage"]["Byte"]["decoded_sha256"] and
                  sha256(x.tobytes()).hexdigest() == proof["storage"]["Raw"]["decoded_sha256"],
                  "frozen records")
        hashes[cell] = dict(file=digest(out/(cell+"_byte.npz")), decoded=h)
    return hashes


def state(file):
    import torch
    raw = torch.load(file, weights_only=True, map_location="cpu")
    shapes = dict(PARAMETERS, mean=(768,), std=(768,))
    check(raw.keys() == shapes.keys(), (file, "state fields"))
    tensors = {k:v.numpy() for k,v in raw.items()}
    check(all(v.shape == shapes[k] and v.dtype == np.float32 and np.isfinite(v).all()
              for k,v in tensors.items()) and (tensors["std"] > 0).all(), (file, "tensors"))
    return {k:sha256(v.tobytes()).hexdigest() for k,v in tensors.items()}


def snapshots(prior, out, spec, proof, power):
    start = prior/"adapter.pt"
    check(digest(start) == proof["prior_sha256"] == load(prior/"fit.json")["sha256"], "initial state")
    original = state(start)
    stream = array(out/"stream.npy")
    random = np.random.default_rng(636).integers(0, 2688, size=(4096, 128))
    check(stream.dtype==np.int64 and np.array_equal(stream, random), "sampled training batches")
    files = {f:digest(out/f) for f in ("train.npy","train_ids.npy","table.npy")}
    check(all(proof["files"][f] == v for f,v in files.items()), "incoming arrays")
    cumulative, curve, result = 0, [], {}
    previous = original
    for step in STEPS:
        folder = out if step==4096 else out/f"step{step:04d}"
        weights = folder/"adapter.pt"
        record = load(folder/"fit.json")
        size = weights.stat().st_size
        cumulative += size
        meta = dict(seed=636, steps=step, batch=128, positions=SLOTS, schedule_steps=4096,
                    weight_decay=.01, clip=1., train_rows=2688, parameters=2828544,
                    permanent_bytes=11320320, bytes=size, cumulative_bytes=cumulative,
                    sha256=digest(weights), files=files, prior_sha256=digest(start),
                    spec_sha256=digest(spec), stream_file_sha256=digest(out/"stream.npy"),
                    stream_bytes=(out/"stream.npy").stat().st_size,
                    stream_sha256=sha256(random[:step].tobytes()).hexdigest())
        for k,v in meta.items():
            check(record[k] == v, (step, k))
        current = state(weights)
        changed = {k for k in current if current[k] != original[k]}
        check(changed == PARAMETERS.keys() == set(record["changed"]) and
              all(current[k] != previous[k] for k in changed), (step, "parameters or normalization"))
        norms = record["min_clipped_grad_norm"]
        check(norms.keys() == changed and all(0 < x <= 1.00001 for x in norms.values())
              and 0 <= record["train_nmse"] < math.inf and record["target_mean_square"] == power,
              (step, "training diagnostics"))
        expected = [i for i in range(1, step+1) if i in (1,16,64,128) or i%256 == 0]
        check(record["curve"][:len(curve)] == curve and
              [p["step"] for p in record["curve"]] == expected, (step, "curve prefix"))
        curve = record["curve"]
        for p in curve:
            rate = .0001+.00045*(1+math.cos(math.pi*(p["step"]-1)/4095))
            check(p["lr"] == rate and 0 <= p["nmse"] < math.inf and
                  0 < p["grad_norm"] < math.inf, (step, p["step"], "loss, learning rate or norm"))
        result[step] = dict(sha256=meta["sha256"], stream=meta["stream_sha256"],
                            changed=sorted(changed), permanent_bytes=meta["permanent_bytes"])
        previous = current
    return result


def arms(cell, pilot):
    if pilot:
        return ("Raw0",) if cell=="new" else ()
    if cell in ("old", "new"):
        return tuple(f"Raw{i}" for i in (0,*STEPS))+("Byte0","Byte4096")
    return ("Raw0", "Raw4096")


def verify_rows(rows, cell, pilot, panels, events, tokenizer):
    targets = arms(cell, pilot)
    choices = dict(Text=("Text","Text"), Empty=("Empty","Empty"), ReverseText=("Text","ReverseText"))
    for arm in targets:
        choices[arm] = arm,"Soft"
        if not pilot:
            for suffix in ("Fixed", "Unrelated"):
                choices[arm+suffix] = arm,suffix
    expected = requests("owner", pilot, panels, events)
    check(len(rows) == 8*len(panels), (cell, pilot, "row count"))
    seen, vocabulary, prompts = {}, {}, set()
    start = "<|im_start|>user\n"
    end = "<|im_end|>\n<|im_start|>assistant\n"
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    for i, (r, wanted) in enumerate(zip(rows, expected, strict=True)):
        where = cell,pilot,i
        coords, source, suffix, gold, address = wanted
        text = transform(source, cell)
        words = text[:-1].split()
        if cell in ("names", "new"):
            gold = RENAME[gold]
        check(gold == (words[0], words[6])[r["role"] ^ (words[1] in ("received","took"))],
              (where, "owner interpretation"))
        verify_request(r, (coords, text, suffix, gold, address), where)
        if (text, suffix) not in prompts:
            prompts.add((text, suffix))
            pieces = encode(start) + encode(text+"\n") + encode(suffix+end)
            check(pieces == encode(start+text+"\n"+suffix+end) and len(pieces) == 32,
                  (where, "Qwen prompt boundary"))
        check(rows[i^4]["suffix"] == suffix and rows[i^4]["gold"] != gold and
              rows[i^2]["gold"] == rows[i^4]["gold"] == rows[i^1]["gold"],
              (where, "counterfactual answers"))
        check(r["pred"].keys() == r["top"].keys() == choices.keys(), (where, "conditions"))
        for arm, (family, pointer) in choices.items():
            pred, top = r["pred"][arm], r["top"][arm]
            winner = verify_top(top, pred, (where, arm))
            if pred is not None:
                if winner not in vocabulary:
                    vocabulary[winner] = tokenizer.decode([winner], skip_special_tokens=False)
                check(vocabulary[winner] == pred, (where, arm, "decoded winner"))
            key = family, address[pointer], suffix
            check(seen.setdefault(key, (pred,top)) == (pred,top), (where, arm, "address replay"))
    for family in ("Text", *targets):
        check(sum(k[0] == family for k in seen) == (120 if pilot else 768),
              (cell, family, "unique requests"))
    return choices


def measures(rows, arm, saved):
    result, solved = recount(rows, arm, 8)
    pred = [r["pred"][arm] for r in rows]
    answers = [p == r["gold"] for p,r in zip(pred,rows,strict=True)]
    result.update(role_pairs=sum(a and b for a,b in zip(answers[::2],answers[1::2])),
                  ties=pred.count(None), old_names=sum(p in boxes.PEOPLE for p in pred),
                  new_names=sum(p in ACTORS for p in pred),
                  other=sum(p is not None and p not in ACTORS and p not in boxes.PEOPLE for p in pred))
    for k,v in result.items():
        if k in ("order","against_reversed") and k not in saved:
            continue
        check(saved[k] == v, (arm, k, v))
    return result, solved


def bootstrap(panels):
    names = sorted(set(panels))
    check(len(names) == 24, "original name clusters")
    cluster = [names.index(p) for p in panels]
    draws = np.random.default_rng(636).multinomial(24, [1/24]*24, size=20000)
    weights = draws[:,cluster]
    total = weights.sum(1)
    def compare(active, base, saved, where):
        counts = dict(retained=len(base & active), gained=len(active-base), lost=len(base-active))
        check(all(saved[k] == v for k,v in counts.items()), (where, "complete panels"))
        shift = np.array([int(i in active)-int(i in base) for i in range(len(panels))])
        samples = (weights @ shift)/total
        ci = np.percentile(samples, [2.5,97.5]).tolist()
        point = float(shift.mean())
        diff = saved["diff"]
        check(diff["articles"] == 24 and diff["point"] == point and
              np.allclose(diff["ci95"], ci, rtol=0, atol=1.e-12), (where, "paired interval"))
        return dict(**counts, diff=dict(articles=24, point=point, ci95=ci))
    return compare


def section(cell, doc, pilot, panels, events, tokenizer, compare=None):
    rows = doc["rows"]
    choices = verify_rows(rows, cell, pilot, panels, events, tokenizer)
    check(doc["scores"].keys() == choices.keys(), (cell, "score coverage"))
    scores, solved = {}, {}
    for arm in choices:
        scores[arm], solved[arm] = measures(rows, arm, doc["scores"][arm])
    gates = qualify(scores, len(rows), len(panels), "owner")
    check(all(gates.values()) and doc.get("qualified", True) is True, (cell,pilot,"reader gates",gates))
    result = dict(scores=scores, gates=gates)
    if pilot:
        if cell == "new":
            check(len(solved["Text"])-len(solved["Raw0"]) >= 4, "new pilot headroom")
        return result
    targets = arms(cell, False)
    check(doc["pairs"].keys() == doc["diagnostic"].keys() == set(targets), (cell, "paired comparisons"))
    result["pairs"] = {}
    for arm in targets:
        diag = doc["diagnostic"][arm]
        correct = diag["correct"]
        check(diag["n"] == 384 and len(correct) == 5 and
              all(type(x) is int and 0 <= x <= 384 for x in correct) and
              max(0, sum(correct)-4*384) <= diag["exact"] <= min(correct),
              (cell, arm, "nearest-token bounds"))
        controls = {"Text", "Raw0", arm+"Fixed", arm+"Unrelated"}
        if arm.startswith("Byte"):
            controls.add("Byte0")
        pair = doc["pairs"][arm]
        check(pair.keys() == controls, (cell, arm, "comparators"))
        result["pairs"][arm] = {b:compare(solved[arm], solved[b], pair[b], (cell,arm,b))
                                for b in sorted(controls)}
    return result


def old_controls(old, prior, codes, replay, initial):
    before = load(prior/"test.json")["owner"]["rows"]
    reference = load(codes/"summary.json")["rows"]
    check(len(old) == len(before) == len(reference) == len(initial) == len(replay["Raw0"]) == len(replay["Byte0"]),
          "replay length")
    for i, (r, base, saved) in enumerate(zip(old, before, reference, strict=True)):
        check(all(r[k] == v for k,v in initial[i].items() if k not in ("top","pred")),
              (i, "frozen control"))
        for k in ("pred", "top"):
            for a in TEXT:
                check(r[k][a] == base[k][a], (i, a, "old text condition"))
            for suffix, field in (("", "Soft"), ("Fixed", "Fixed"), ("Unrelated", "Unrelated")):
                check(r[k]["Raw0"+suffix] == base[k][field], (i, field, "F627 control"))
            for a in ("Raw", "Byte"):
                check(r[k][a+"0"] == initial[i][k][a+"0"] == saved[k][a] == replay[a+"0"][i][k],
                      (i, a, "F635 replay or frozen reload"))


def decide(cells, test):
    old, new = cells["old"], cells["new"]
    before = old["scores"]
    check((before["Raw0"]["rows"], before["Raw0"]["panels"]) == (1014,118), "old baseline")
    check((before["Byte0"]["rows"], before["Byte0"]["panels"],
           old["pairs"]["Byte0"]["Raw0"]["retained"]) == (1012,116,114), "F635 byte baseline")
    fresh = new["scores"]
    pair = new["pairs"]["Raw4096"]
    acquired = (10*fresh["Raw4096"]["rows"] >= 7*1024 and
                2*pair["Text"]["retained"] >= fresh["Text"]["panels"] and
                pair["Raw0"]["gained"]-pair["Raw0"]["lost"] >= 16 and
                all(pair[k]["diff"]["ci95"][0] > 0 for k in
                    ("Raw0","Raw4096Fixed","Raw4096Unrelated")))
    retained = old["pairs"]["Raw4096"]["Raw0"]["retained"] >= 107
    compact = old["pairs"]["Byte4096"]
    byte_pass = (compact["Raw0"]["retained"] >= 107 and
                 10*compact["Byte0"]["retained"] >= 9*before["Byte0"]["panels"])
    decision = dict(acquired=acquired, retained=retained, byte_pass=byte_pass)
    check(all(test[k] is v for k,v in decision.items()), ("decision", decision))
    return dict(**decision, overall=all(decision.values()))


def run(prior, codes, books, e5, qwen, out, spec):
    proof = verify(out, spec)
    check(proof["sources"].keys() == {"summary","audit","qualification"} and
          all(digest(codes/(k+".json")) == h for k,h in proof["sources"].items()), "F635 pins")
    hashes = sources(prior, codes, books, e5, qwen, out)
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    splits, panels, events, power = archives(prior, out, tokenizer)
    pilot = load(out/"pilot.json")
    check(pilot.keys() == set(CELLS[1:]), "changed pilot cells")
    pilot_panels, pilot_events = archive(True)
    initial = {c:section(c, pilot[c], True, pilot_panels, pilot_events, tokenizer) for c in pilot}
    history = snapshots(prior, out, spec, proof, power)
    test = load(out/"test.json")
    replay = load(out/"replay.json")
    check(test["cells"].keys() == set(CELLS), "main cells")
    compare = bootstrap(panels)
    cells = {c:section(c, test["cells"][c], False, panels, events, tokenizer, compare) for c in CELLS}
    old_controls(test["cells"]["old"]["rows"], prior, codes, replay, load(out/"old_replay.json"))
    decision = decide(cells, test)
    files = {f:digest(out/f) for f in ("pilot.json","test.json","replay.json","stream.npy","fit.json")}
    result = dict(splits=splits, byte=hashes, pilot=initial, snapshots=history, files=files,
                  cells=cells, decision=decision, seed=636, draws=20000)
    (out/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("F636 checked archives, adaptation stream, five snapshots and owner panels", decision)


if __name__ == "__main__":
    if len(sys.argv) != 8:
        sys.exit("usage: python -B -m e5_memory.drift_audit PRIOR CODES BOOKS E5 QWEN OUT SPEC")
    run(*map(Path, sys.argv[1:]))
