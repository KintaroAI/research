"""F638 CPU audit of the shared lexicon, lexical choices and owner decisions."""
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from memory_fetch import FILES
from . import moments_audit as panels
from .audit import load, save, require
from .campaign import verify
from .codes_audit import archive, decode
from .graph_audit import digest
from .read_audit import recount


CELLS = ("old","new")
KINDS = ("Raw","Byte")
LABELS = {"SlotFull":"Full", "SlotZero":"Zero", "SlotDiagonal":"Diagonal",
          "PoolFull":"Full", "SwapFull":"Full"}
ARMS = tuple(kind+label for kind in KINDS for label in LABELS)
VARIABLE = (0,1,3,5,6)
CONSTANT = (2,4,7)
COS_TOL = 2.e-6
SLOT_TOL = 5.e-5


def array(path):
    return np.load(path, allow_pickle=False)


def unit(x):
    x = x.astype(np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.isfinite(norm).all() and (norm > 1.e-12).all(), "undefined cosine")
    return x/norm


def vocabulary(prior, incoming, qwen, packed):
    """Establish one ID-indexed table before looking at either evaluation set."""
    ids, table = packed["train_ids"], packed["table"]
    train = [array(f/"train_ids.npy") for f in (prior,incoming)]
    require(ids.shape == (5376,8) and ids.dtype == np.int64 and
            np.array_equal(ids, np.concatenate(train)), "training ID union")
    vocab = np.unique(ids)
    require(table.dtype == np.float32 and table.shape == (len(vocab),2048) and
            np.isfinite(table).all(), "shared embedding layout")
    for root, local in zip((prior,incoming), train, strict=True):
        rows = np.searchsorted(vocab,np.unique(local))
        require(np.array_equal(table[rows], array(root/"table.npy")), "training vocabulary drift")
    # Check the actual input embeddings at these IDs, without loading the decoder.
    key = "model.embed_tokens.weight"
    index = "model.safetensors.index.json"
    require(digest(qwen/index) == FILES[index], "Qwen index")
    shard = load(qwen/index)["weight_map"][key]
    require(digest(qwen/shard) == FILES[shard], "Qwen embedding shard")
    with safe_open(str(qwen/shard), framework="pt", device="cpu") as f:
        rows = f.get_slice(key)
        actual = torch.cat([rows[int(i):int(i)+1] for i in vocab]).bfloat16().float().numpy()
    require(np.array_equal(table,actual), "Qwen ID to embedding alignment")
    slots = {j:np.unique(ids[:,j]) for j in VARIABLE}
    require(np.all(ids[:,CONSTANT] == [279,3745,624]) and
            len(slots[0]) == len(slots[6]) == 32 and
            set(slots[0]).isdisjoint(slots[6]), "actor IDs or template")
    norm = unit(table)
    require(np.array_equal((norm@norm.T).argmax(1), np.arange(len(vocab))),
            "training word self-recognition")
    return vocab, slots, norm


def choose(slots, selected, lexicon, pooled):
    """Use sorted union IDs, never a cell-specific list, for every score comparison."""
    vocab, available, table = lexicon
    z = unit(slots)
    diagnostics = []
    for k,j in enumerate(VARIABLE):
        ids = vocab if pooled else available[j]
        picked = selected[:,j]
        require(np.isin(picked,ids).all(), (j, "word outside allowed vocabulary"))
        values = z[:,k] @ table[np.searchsorted(vocab, ids)].T
        first = values.argmax(1)
        maximum = values.max(1)
        best = ids[first]
        chosen = values[np.arange(len(values)),np.searchsorted(ids,picked)]
        gap = maximum-np.partition(values,-2,axis=1)[:,-2]
        regret = maximum-chosen
        changed = picked != best
        ties = gap == 0
        require((regret <= COS_TOL).all(), (j, "nonmaximal word", float(regret.max())))
        require(not (ties & changed).any(), (j, "tie did not use smallest token ID"))
        diagnostics.append(dict(position=j, candidates=len(ids), ties=int(ties.sum()),
                                close=int((gap <= COS_TOL).sum()), minimum_gap=float(gap.min()),
                                mean_cosine=float(chosen.mean()), min_cosine=float(chosen.min()),
                                max_shortfall=float(regret.max()),
                                changed=[dict(row=int(i), cpu=int(best[i]), saved=int(picked[i]),
                                              shortfall=float(regret[i])) for i in np.flatnonzero(changed)]))
    return diagnostics


def rotate(words, available):
    shifted = words.copy()
    for j in (0,6):
        candidates = available[j]
        original = np.searchsorted(candidates,words[:,j])
        shifted[:,j] = candidates[(original+1)%len(candidates)]
        require(np.all(shifted[:,j] != words[:,j]), "actor rotation fixed point")
    return shifted


def project(state, vectors, slots):
    """Rebuild the frozen projection on CPU and bound CPU versus CUDA drift per position."""
    require(slots.shape == (384,5,2048) and slots.dtype == np.float32 and np.isfinite(slots).all(),
            "predicted embeddings")
    x = (torch.from_numpy(vectors)-state["mean"])/state["std"]
    for j in (0,2):
        x = F.linear(x, state[f"project.{j}.weight"], state[f"project.{j}.bias"])
        if j == 0:
            x = F.gelu(x)
    expected = x.numpy().reshape(slots.shape).astype(np.float64)
    error = np.linalg.norm(slots-expected,axis=2)/np.maximum(np.linalg.norm(expected,axis=2),1.e-12)
    require((error <= SLOT_TOL).all(), ("archived slot drift",float(error.max())))
    return float(error.max())


def check_words(prior, incoming, moments, packed, proof, soft, lexicon):
    expected = {"train_ids","table"} | {f"{cell}_{arm}" for cell in CELLS for arm in ARMS}
    expected |= {f"{cell}_{k}{m}_slots" for cell in CELLS for k in KINDS for m in panels.MODELS}
    require(set(packed.files) == expected and len(packed.files) == len(expected), "word archive fields")
    states = {m:torch.load(moments/m/"adapter.pt", weights_only=True, map_location="cpu")
              for m in panels.MODELS}
    report, words, truth = {}, {}, {}
    for cell in CELLS:
        prefix = prior/"test" if cell=="old" else incoming/"new_test"
        vectors = {"Raw":array(prefix.with_suffix(".npy")),
                   "Byte":decode(archive(incoming/(cell+"_byte.npz")), {})[0]}
        truth[cell] = array(prefix.with_name(prefix.name+"_ids.npy"))
        words[cell] = {arm:packed[f"{cell}_{arm}"] for arm in ARMS}
        require(set(proof["mapping"][cell]) == set(ARMS), (cell,"diagnostic arms"))
        report[cell] = {}
        for arm, value in words[cell].items():
            require(value.dtype == np.int64 and value.shape == (384,8) and
                    np.all(value[:,CONSTANT] == [279,3745,624]), (cell,arm,"record fields"))
        for kind in KINDS:
            for method in panels.MODELS:
                raw = kind+method
                slots = packed[f"{cell}_{raw}_slots"]
                error = project(states[method], vectors[kind], slots)
                for label, model in LABELS.items():
                    if method != model:
                        continue
                    name = kind+label
                    selected = words[cell][name]
                    if label == "SwapFull":
                        shifted = rotate(words[cell][kind+"SlotFull"],lexicon[1])
                        require(np.array_equal(selected,shifted), (cell, name, "damaged names"))
                        quality = None
                    else:
                        quality = choose(slots,selected,lexicon,label=="PoolFull")
                    hit = selected[:,VARIABLE] == truth[cell][:,VARIABLE]
                    mapping = dict(n=len(hit), correct=hit.sum(0).tolist(), exact=int(hit.all(1).sum()))
                    require(mapping == proof["mapping"][cell][name], (cell,name,"word counts"))
                    if label.startswith("Slot"):
                        require(mapping == soft[cell]["diagnostic"][raw], (cell,name,"F637 word recovery"))
                    report[cell][name] = dict(**mapping, max_slot_relative_error=error, cosine=quality)
    return report, words, truth


def sources(prior, codes, books, incoming, moments, qwen, proof):
    require(digest(qwen/"tokenizer.json") == FILES["tokenizer.json"], "tokenizer")
    require(digest(moments/"audit.json") == proof["reference"] ==
            "feacd997718f93963fac30f75da9965f9f1d0a866b6c79d9f2a2397e087235bd", "F637 pins")
    require(digest(incoming/"test.json") == "c6f08de654962ca7953b125e101041056750f7cf948e4ce3ee50d464d24477bc",
            "F636 source")
    known = load(moments/"audit.json")["files"]
    for f in ("test.json","qualification.json", *(m+"/"+x for m in panels.MODELS
                                                  for x in ("fit.json","adapter.pt"))):
        require(digest(moments/f) == known[f], (f,"changed F637 file"))
    for folder, files in ((prior,("train_ids.npy","table.npy","test.npy","test_ids.npy")),
                          (incoming,("train_ids.npy","table.npy","new_test.npy","new_test_ids.npy",
                                     "old_byte.npz","new_byte.npz"))):
        verified = load(folder/"qualification.json")
        require(verified["reader"] == proof["reader"], "frozen Qwen version")
        for f in files:
            require(digest(folder/f) == verified["files"][f], (folder,f))
    previous = load(codes/"qualification.json")
    require(previous["files"]["Byte.npz"] == digest(codes/"Byte.npz") == digest(incoming/"old_byte.npz"),
            "prior Byte record")
    require(all(digest(books/k) == h for k,h in previous["books"].items()), "F634 sources")
    return load(moments/"test.json")["cells"], load(incoming/"test.json")["cells"]


def repeated(rows, words, truth, seen):
    """Identical token sequences and suffixes must yield identical top-two results."""
    for row in rows:
        i = row["address"]["Soft"]
        for arm in ("Text",*ARMS):
            ids = truth[i] if arm == "Text" else words[arm][i]
            key = ids.tobytes(), row["suffix"]
            answer = row["pred"][arm], row["top"][arm]
            require(seen.setdefault(key, answer) == answer, (arm,i,"same tokens, different decision"))


def extra_checks(cell, baseline, complete, weights):
    require(set(cell["extra"]) == set(ARMS), "soft and swap comparisons")
    results = {}
    for kind in KINDS:
        for label, method in LABELS.items():
            arm = kind+label
            _, soft = recount(baseline["rows"], kind+method, 8)
            entry = cell["extra"][arm]
            require(set(entry) == {"soft","swap"}, (arm,"comparators"))
            for k, group in (("soft",soft), ("swap",complete[kind+"SwapFull"])):
                require("retained" in entry[k], (arm,k,"matched panels"))
                panels.contrast(complete[arm], group, entry[k], weights)
            results[arm] = entry
    return results


def decide(data, label, scores, complete):
    old, new = complete["old"], complete["new"]
    raw, byte = "Raw"+label, "Byte"+label
    outcomes = data["cells"]["new"]
    contrasts = outcomes["pairs"][raw]
    acquired = (10*scores["new"][raw]["rows"] >= 7*1024 and
                2*len(new["Text"] & new[raw]) >= len(new["Text"]) and
                len(new[raw])-len(new["Raw0"]) >= 16 and
                all(contrasts[k]["diff"]["ci95"][0] > 0 for k in
                    ("Raw0",raw+"Fixed",raw+"Unrelated")))
    improved = all(outcomes["extra"][raw][k]["diff"]["ci95"][0] > 0 for k in ("soft","swap"))
    require((len(old["Raw0"]),len(old["Byte0"])) == (118,116), "original successes")
    result = dict(acquired=acquired, improved=improved, retained=len(old[raw]&old["Raw0"]) >= 107,
                  byte_pass=(len(old[byte]&old["Raw0"]) >= 107 and
                             10*len(old[byte]&old["Byte0"]) >= 9*len(old["Byte0"])))
    require(result == data["decision"][label], (label, "decision", result))
    return result


@torch.no_grad()
def run(prior, codes, books, incoming, moments, qwen, out, spec):
    torch.set_num_threads(1)
    proof = verify(out,spec)
    soft, source = sources(prior,codes,books,incoming,moments,qwen,proof)
    require(proof["files"]["words.npz"] == digest(out/"words.npz"), "mapping hash")
    with np.load(out/"words.npz", allow_pickle=False) as packed:
        lexicon = vocabulary(prior,incoming,qwen,packed)
        require(tuple(proof["positions"]) == VARIABLE and proof["vocabulary"] == len(lexicon[0]),
                "qualified vocabulary and positions")
        mapping, words, truth = check_words(prior,incoming,moments,packed,proof,soft,lexicon)
    data = load(out/"test.json")
    require(set(data["cells"]) == set(CELLS) and data["decision"].keys() == LABELS.keys(), "coverage")
    tokenizer = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    complete, scores, checks, seen = {}, {}, {}, {}
    weights = panels.resamples(638)
    for name in CELLS:
        cell = data["cells"][name]
        scores[name], solved = panels.recount(cell,source[name]["rows"],tokenizer,ARMS)
        complete[name] = solved
        panels.compare(cell,solved,weights,ARMS)
        checks[name] = extra_checks(cell,soft[name],solved,weights)
        repeated(cell["rows"],words[name],truth[name],seen)
    decisions = {label:decide(data,label,scores,complete) for label in LABELS}
    files = {k:digest(out/k) for k in ("words.npz","test.json","qualification.json")}
    angular = [part for block in mapping.values() for arm in block.values()
               for part in (arm["cosine"] or [])]
    save(out/"audit.json",dict(files=files, decisions=decisions, scores=scores, extra=checks,
                              mapping=mapping, unique_token_prompts=len(seen), vocabulary=len(lexicon[0]),
                              max_cosine_shortfall=max(t["max_shortfall"] for t in angular),
                              cosine_disagreements=sum(len(t["changed"]) for t in angular),
                              cosine_tolerance=COS_TOL, slot_tolerance=SLOT_TOL,
                              draws=20000, seed=638))
    print("F638 verified lexical choices, repeated token prompts, decisions and comparisons",decisions)


if __name__ == "__main__":
    if len(sys.argv) != 9:
        sys.exit("usage: python -B -m e5_memory.lexical_audit PRIOR CODES BOOKS INCOMING MOMENTS QWEN OUT SPEC")
    run(*map(Path,sys.argv[1:]))
