"""Frozen reader evaluation and local reproduction for F603."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile
import time

import torch

from continuous import Journal
from handover_cases import generate, PEOPLE, CITIES, writer_question, english_question
from handover_checks import attach_challenges, check
from handover_trial import replay, score, audit_restart
from memory_fetch import REV, digest
from memory_reader import Reader, START, END, save, load

SPEC = Path(__file__).resolve().parents[1] / "tasks/00591-memory-transfer-history.json"
WRITER = "qwen2.5-3b/" + REV + "/f602"
BATCH = 32


@torch.no_grad()
def predict(reader, prompts, verify_input=False, batch=BATCH):
    """Independent unpadded calls. Keep one output token and record exact ties."""
    bins = defaultdict(list)
    encoded = reader.tokenizer([START+p+END for p in prompts], add_special_tokens=False)["input_ids"]
    for i, seq in enumerate(encoded):
        bins[len(seq)].append(i)
    answers = [None] * len(prompts)
    for width, indices in sorted(bins.items()):
        for pos in range(0, len(indices), batch):
            items = indices[pos:pos+batch]
            tokens = torch.tensor([encoded[j] for j in items], device="cuda")
            embedded = reader.embed(tokens)
            scores = reader.logits(embedded)
            if verify_input:
                assert torch.equal(embedded, reader.embed.weight[tokens])
                direct = reader.net(input_ids=tokens, logits_to_keep=1, use_cache=False).logits[:, -1]
                torch.testing.assert_close(scores, direct.float(), atol=0, rtol=0)
                assert all(reader.tokenizer.decode(encoded[j]) == START+prompts[j]+END for j in items)
            assert torch.isfinite(scores).all()
            top = scores.topk(2, dim=-1)
            for i, ids, values in zip(items, top.indices.tolist(), top.values.tolist(), strict=True):
                answer = reader.tokenizer.decode([ids[0]]) if values[0] > values[1] else ""
                answers[i] = dict(answer=answer, ids=ids, logits=values, width=width)
    return answers


def inference(reader, records, pilot):
    events = [e for r in records for e in r["events"] if "step" in e]
    queries = [q for r in records for q in r["questions"]]
    writer = [writer_question(e["text"],role) for e in events for role in ("before","after")]
    english = [english_question(r["events"], q["item"],q["ask"]) for r in records for q in r["questions"]]
    assert len(writer) == len(english) == 8*len(records)
    cost = {}
    for label, prompts in (("record",writer),("english",english)):
        t = time.monotonic()
        predictions = predict(reader, prompts, pilot)
        cost[label] = dict(calls=len(prompts), positions=sum(x["width"] for x in predictions),
                           ties=sum(x["logits"][0]==x["logits"][1] for x in predictions),
                           seconds=time.monotonic()-t)
        print(label,cost[label],flush=True)
        if label == "record":
            for j,e in enumerate(events):
                e.update(writer=WRITER, tokens=predictions[2*j:2*j+2])
                e["prediction"] = [x["answer"] for x in e["tokens"]]
        else:
            for q,x in zip(queries, predictions, strict=True):
                q.update(english=x["answer"], token=x)
    # The auxiliary duplicates and conflicts reuse the corresponding exact
    # strings after the clean answers are known. These are logical accesses.
    cost["auxiliary"] = dict(cache_hits=8*len(records),
                             positions_if_uncached=2*sum(x["width"] for e in events
                                                  if e["step"]==1 for x in e["tokens"]))
    attach_challenges(records)
    return cost


def execute(reader, folder, pilot):
    folder.mkdir(exist_ok=False, parents=True)
    records = list(generate(pilot))
    identities = [reader.single(s) for s in PEOPLE+CITIES]
    assert len(set(identities)) == len(identities)
    cost = inference(reader, records, pilot)
    with tempfile.TemporaryDirectory() as local:
        filename = Path(local)/"journal.jsonl"
        t = time.monotonic()
        with Journal(filename) as journal:
            stores = replay(records, journal)
            journal.sync()
        elapsed = time.monotonic()-t
        t = time.monotonic()
        with Journal(filename,readonly=True) as restored:
            restart = time.monotonic()-t
            assert restored.bytes == journal.bytes == filename.stat().st_size
            count = audit_restart(records,restored)
        (folder/"journal.jsonl").write_bytes(filename.read_bytes())
    report = score(records)
    extra = [t["visits"] for r in records for p in r["probes"].values()
             for a in p["record"] for t in a["trace"]]
    cost["auxiliary"].update(lookups=len(extra), visits=sum(extra), max_visits=max(extra))
    stats = dict(cost=cost, bytes=journal.bytes, observations=journal.clock, max_write=journal.max_write_visits,
                 total_write=journal.write_visits, height=journal.index.height, cpu_replay_s=elapsed,
                 reopen_s=restart, peak_bytes=torch.cuda.max_memory_allocated(), **reader.info)
    save(folder/"timing.json", stats)
    save(folder/"scores.json", report)
    with (folder/"rows.jsonl").open("x") as f:
        for record in records:
            f.write(json.dumps(record,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    if pilot:
        controls = check(records, stores, count, len(records)*16, len(identities))
        save(folder/"preflight.json", dict(spec_sha256=digest(SPEC), observations=controls, **reader.info))
        print("Setup", controls)
    for k,v in report.items():
        print(k, v["roles"], v["probes"], v["by_arm"]["record"], v["by_arm"]["english"])
    print(stats)


def main(stage, model, out):
    assert stage in ("pilot","run","verify") and __debug__
    path = Path(out)
    reader = Reader(model)
    assert all(not p.requires_grad for p in reader.net.parameters())
    if stage == "pilot":
        execute(reader, path/"pilot", True)
        return
    pre = load(path/"pilot"/"preflight.json")
    assert pre["spec_sha256"] == digest(SPEC) and all(pre[k]==v for k,v in reader.info.items())
    evidence = {item["group"]:item for item in pre["observations"]}
    spec = load(SPEC)
    for group in ["input","control","measurement"]:
        for rule in spec[group]:
            item = evidence[rule["group"]]
            assert item["count"] >= rule["min_count"] and item["value"] == 0
    if stage == "run":
        execute(reader, path/"run", False)
        return
    with tempfile.TemporaryDirectory() as local:
        for mode in ("pilot","run"):
            replay_dir = Path(local)/mode
            execute(reader, replay_dir, mode=="pilot")
            for name in ("journal.jsonl","rows.jsonl","scores.json"):
                assert digest(replay_dir/name) == digest(path/mode/name), (name,mode)
                print("Verified",mode,name,digest(replay_dir/name))


if __name__ == "__main__":
    main(*sys.argv[1:])
