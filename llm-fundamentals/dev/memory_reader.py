"""F590. Single, unpadded Qwen context. No training or retrieval."""
import json
from pathlib import Path
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

import memory_boxes as boxes
import memory_metrics as mm
from memory_fetch import check, digest, REV

SPEC = Path(__file__).resolve().parents[1] / "tasks/00578-memory-reader.json"
START = "<|im_start|>user\n"
END = "<|im_end|>\n<|im_start|>assistant\n"
BATCH = 64


def save(p, value):
    with p.open("x") as fd:
        json.dump(value, fd, indent=2, allow_nan=False)
        fd.write("\n")


def load(p):
    return json.loads(p.read_text())


class Reader:
    def __init__(self, path):
        check(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            attn_implementation="sdpa").eval().requires_grad_(False).cuda()
        self.embed = self.net.get_input_embeddings()
        self.ids = {name: self.single(name) for name in boxes.PEOPLE}
        self.info = dict(revision=REV, torch=torch.__version__, transformers=transformers.__version__,
                         gpu=torch.cuda.get_device_name(), parameters=sum(p.numel() for p in self.net.parameters()))

    def single(self, name):
        token, = self.tokenizer.encode(name, add_special_tokens=False)
        assert self.tokenizer.decode([token]) == name
        return token

    def tokens(self, strings):
        data = self.tokenizer(strings, add_special_tokens=False, return_tensors="pt")
        return data["input_ids"].cuda()

    def logits(self, embeds):
        hidden = self.net.model(inputs_embeds=embeds, use_cache=False).last_hidden_state[:, -1]
        return self.net.lm_head(hidden).float()

    def annotate(self, records, arm, logits, positions):
        names = torch.tensor([[self.ids[n] for n in r["names"]] for r in records], device=logits.device)
        cols = logits.gather(1, names).detach().tolist()
        tops = logits.argmax(1).tolist()
        for r, values, top in zip(records, cols, tops):
            r.setdefault("arms", {})[arm] = dict(logits=values, top=self.tokenizer.decode([top]),
                                                positions=positions)

    @torch.no_grad()
    def text(self, records, arm, explicit, check_path=False):
        then = time.perf_counter()
        ids = self.tokens([START+boxes.prompt(r, explicit, arm)+END for r in records])
        for offset in range(0, len(ids), BATCH):
            x = ids[offset:offset+BATCH]
            logits = self.logits(self.embed(x))
            if check_path and not offset:
                direct = self.net(input_ids=x, logits_to_keep=1, use_cache=False).logits[:, -1]
                torch.testing.assert_close(logits, direct.float(), atol=0, rtol=0)
            self.annotate(records[offset:offset+BATCH], arm, logits, ids.shape[1])
        s = mm.scores(records, arm)
        print(arm, "hint", explicit, s, f"{time.perf_counter()-then:.2f}s", flush=True)
        return s


def preflight(reader, out):
    controls = []
    def add(group, count, value=0, metric="errors"):
        controls.append(dict(group=group, count=count, value=value, metric=metric))
    add("weights", 2)
    add("scores", mm.fixtures(list(boxes.rows("pilot", "direct", 1))))
    pilots = {}
    for explicit in (False, True):
        pilots[int(explicit)] = {}
        for w in boxes.WORDINGS:
            records = list(boxes.rows("pilot", w))
            pilots[int(explicit)][w] = reader.text(records, "full", explicit, check_path=True)
    add("interface", BATCH*4)
    def quality(idx):
        panel = list(pilots[idx].values())
        return min(x["groups"] for x in panel), sum(x["rows"] for x in panel), -idx
    explicit = bool(max(pilots, key=quality))
    erase = 0
    for w in boxes.WORDINGS:
        records = list(boxes.rows("pilot", w))
        s = reader.text(records, "copy", explicit)
        add(w, len(records), s["rows"]/len(records), "accuracy")
        for arm in ("erase_a", "erase_b"):
            u = reader.text(records, arm, explicit)
            erase += u["groups"] + int(u["rows"] > len(records)//2)
    add("erase", 128, erase)
    report = dict(spec_sha256=digest(SPEC), observations=controls,
                  pilots=pilots, explicit=explicit, **reader.info)
    print("setup", controls, "chosen hint", explicit)
    save(out / "preflight.json", report)


def panel(reader, out, verify):
    then = time.perf_counter()
    setup = load(out / "preflight.json")
    assert setup["spec_sha256"] == digest(SPEC)
    assert all(o["value"] >= .95 if o["metric"] == "accuracy" else o["value"] == 0
               for o in setup["observations"])
    allrows, results = [], {}
    for w in boxes.WORDINGS:
        records = list(boxes.rows("test", w))
        results[w] = {arm: reader.text(records, arm, setup["explicit"])
                      for arm in ("full", "erase_a", "erase_b", "compact")}
        results[w]["full_minus_compact"] = mm.delta(records, "full", "compact")
        allrows.extend(records)
    timing = dict(seconds=time.perf_counter()-then, peak_bytes=torch.cuda.max_memory_allocated(),
                  batch=BATCH, **reader.info)
    print(timing)
    store_results(out, allrows, results, timing, verify)


def store_results(out, records, results, timing, verify):
    path = out / "rows.jsonl"
    if verify:
        assert results == load(out / "results.json")
        assert records == [json.loads(x) for x in path.read_text().splitlines()]
        print("Verified all", len(records), "rows and aggregates", digest(path))
        return
    with path.open("x") as fd:
        for row in records:
            fd.write(json.dumps(row, allow_nan=False)+"\n")
    save(out / "results.json", results)
    save(out / "timing.json", timing)


if __name__ == "__main__":
    stage, model, path = sys.argv[1:]
    out = Path(path)
    out.mkdir(exist_ok=True, parents=True)
    reader = Reader(model)
    if stage == "preflight":
        preflight(reader, out)
    elif stage in ("run", "verify"):
        panel(reader, out, stage == "verify")
    else:
        raise ValueError(stage)
