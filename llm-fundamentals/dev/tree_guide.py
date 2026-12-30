"""Build the 29 December five-question guide from small saved JSON files.

Python 3.10+, standard library only. Nothing is installed or evaluated.
Prints one self-contained HTML page by default. The evidence links assume
a sibling llm-fundamentals/ and visual-motor-agent/ under the data root.

  python3 -B tree_guide.py --data ~/data/research -o ~/data/research/2026-12-29-tree/index.html
  python3 -B tree_guide.py --batch saved-runs --f202 saved-runs/202/001_long
  python3 -B tree_guide.py --append search=more.html --append states=reader.html

--batch reads local scratch archives first. Without it all inputs come
from --data. No summary is required for F202 or F214. A missing report is never
inferred from progress or scores alone. Each build is a static snapshot.

To extend the page, supply a trusted HTML fragment with --append, or
call src.evidence(204) and the small plot helpers from a new panel.
New verified runs appear on rebuild. The intended output path is
~/data/research/2026-12-29-tree/index.html.
"""
from argparse import ArgumentParser
from hashlib import sha256
from html import escape
from itertools import accumulate
import json
import math
from pathlib import Path

DATA = Path.home() / "data/research"
SEEDS = ("1461", "1462")
RUNS = {
    195: "001_recall", 196: "001_cost", 197: "001_readout", 198: "001_recursive",
    199: "001_replay", 200: "001_history", 201: "001_pilot",
    202: "001_long", 203: "001_idle", 204: "001_query", 205: "001_budget", 206: "001_credit",
    207: "001_content", 208: "001_menu", 209: "001_moments",
    210: "001_span", 211: "001_transfer", 212: "001_retry", 213: "001_bridge",
    214: "001_bridge", 215: "001_votes", 216: "001_auto", 217: "001_shift",
    218: "001_detail", 219: "001_retry", 220: "001_fold", 221: "001_place",
    222: "001_budget", 223: "001_front", 224: "001_last", 225: "001_reopen",
    226: "001_blend",
    486: "out", 487: "out", 488: "out", 489: "out",
}
BRIDGE = {
    "Bridge": ("Bridge", "#8d3749", ""),
    "Narrow": ("Narrow", "#974c7b", "7 3"),
    "Local4": ("Local4", "#00758c", "3 3"),
}
# The order is also the legend order. Tree and Tree2 are optional on 1462.
ARMS = {
    "Dense": ("Dense", "#244964", ""),
    "Key": ("Key", "#007557", ""),
    "TreeRandom": ("Random", "#b14f0b", "7 3"),
    "Tree2": ("Two means", "#864790", "3 3"),
    "Tree": ("Tree", "#627474", "10 3 2 3"),
}
SECTIONS = ("names", "slots", "states", "search", "vision")


def load(file):
    return json.loads(file.read_bytes())


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def archive(number):
    family = "visual-motor-agent" if number >= 400 else "llm-fundamentals"
    return Path(family) / f"exp_{number:05d}"


class Sources:
    def __init__(self, data, batch=None, f202=None, f214=None):
        self.data = data
        self.paths = {}
        for n, run in RUNS.items():
            path = data / archive(n) / run
            if batch:
                local = batch / (("v" if n >= 400 else "") + str(n)) / run
                if local.is_dir():
                    path = local
            self.paths[n] = path
        if f202:
            self.paths[202] = f202
        if f214:
            self.paths[214] = f214

    def evidence(self, n):
        return load(self.paths[n] / "verified.json")

    def optional(self, n):
        proof = self.paths[n] / "verified.json"
        return load(proof) if proof.is_file() else None

    def link(self, n, label, file="verified.json"):
        if not (self.paths[n] / file).is_file():
            return ""
        href = (Path("..") / archive(n) / RUNS[n] / file).as_posix()
        return f'<a href="{escape(href)}">{escape(label)}</a>'


def validation(folder, arm, seed):
    """Use cumulative 100-update windows, never checkpoint or scoring time."""
    name = f"{arm}-{seed}"
    histories = []
    for suffix in (".json", "-progress.json"):
        path = folder / (name + suffix)
        if not path.is_file():
            continue
        try:
            record = load(path)
        except json.JSONDecodeError:
            if suffix == "-progress.json":  # A writer may be between writes.
                continue
            raise
        if record["arm"] != arm or str(record["seed"]) != seed:
            raise ValueError(f"Wrong training history in {path}")
        elapsed = record["elapsed"]
        if not all(t > 0 and math.isfinite(t) for t in elapsed):
            raise ValueError(f"Invalid elapsed time in {path}")
        seconds = [0.0, *accumulate(elapsed)]
        points = []
        for item in record["validation"]:
            step = item["step"]
            if step < 10_000:
                continue
            if step % 100 or not (step <= len(elapsed)*100 <= 100_000):
                raise ValueError(f"Validation step outside the timing history in {path}")
            points.append([step, seconds[step//100], item["bpb"]])
        histories.append((len(elapsed)*100, points))
    # An older 10k arm JSON can coexist with a newer progress file.
    return max(histories, key=lambda h: h[0], default=(0, []))


def completed(folder, arm, seed):
    """Use exactly the saved files used by branch_long.judge, once checked."""
    name = f"{arm}-{seed}"
    proof = folder / (name + "-verified.json")
    scores = folder / (name + "-scores.json")
    if not proof.is_file() or not scores.is_file():
        return None
    v = load(proof)
    if v["saved"] != digest(scores) or v["name"] != name:
        raise ValueError(f"Verification does not match {scores}")
    r = load(scores)
    if any(r[k] != v[k] for k in ("name", "checkpoint", "seconds")):
        raise ValueError(f"Checkpoint mismatch for {name}")
    if any(r[k]["measure"]["n"] != 128 for k in (("intact",) if arm == "Dense" else ("intact", "erased"))):
        raise ValueError(f"Wrong number of name pairs for {name}")
    result = dict(pairs=r["intact"]["measure"]["both"],
                  erase=None if arm == "Dense" else r["erased"]["measure"]["both"],
                  bits=r["intact"]["report"]["bpb"], seconds=r["seconds"])
    if arm in BRIDGE:
        scope = folder / (name+"-scope.json")
        check = folder / (name+"-scope-verified.json")
        if not scope.is_file() or not check.is_file():
            return None
        checked = load(check)
        if checked["saved"] != digest(scope) or checked["checkpoint"] != r["checkpoint"]:
            raise ValueError(f"F214 scope mismatch for {name}")
        for k in (("far","narrow") if arm == "Bridge" else ("far",)):
            if checked[k]["measure"]["n"] != 128:
                raise ValueError(f"Wrong F214 denominator for {name}")
            result[k] = checked[k]["measure"]["both"]
        if arm == "Local4":
            if r["erased"] != r["intact"]:
                raise ValueError(f"Unexpected Local4 erasure effect for {name}")
            result["erase"] = None
    return result


def training(source):
    page = {}
    for seed in SEEDS:
        rows = {}
        for arm, (label, color, dash) in (ARMS | BRIDGE).items():
            study = 214 if arm in BRIDGE else 202
            folder = source.paths[study]
            step, points = validation(folder, arm, seed)
            result = completed(folder, arm, seed)
            if result and points:
                if step != 100_000 or points[-1][0] != step or not math.isclose(points[-1][1], result["seconds"]):
                    raise ValueError(f"Training and scoring times disagree for {arm}-{seed}")
            if (study == 214 or (seed == "1462" and arm in ("Tree","Tree2"))) and not (step or result):
                continue
            rows[arm] = dict(label=label, color=color, dash=dash,
                             study=study, card="4090" if seed == "1461" or study == 214 else "3090",
                             step=step, points=points, result=result)
        page[seed] = rows
    verdict = source.optional(202)
    if verdict:
        for seed in SEEDS:
            required = ARMS if seed == "1461" else ("Dense", "Key", "TreeRandom")
            if not all(page[seed][a]["result"] for a in required):
                raise ValueError(f"Missing per-reader evidence for the F202 summary on {seed}")
            if verdict["seeds"][seed]["control"] != page[seed]["Dense"]["result"]["pairs"]:
                raise ValueError("F202 summary and Dense control disagree")
    bridge = source.optional(214)
    if bridge:
        for name, expected in bridge["sources"].items():
            arm, seed = name.split("-")[:2]
            path = source.paths[214 if arm in BRIDGE else 202]
            proof = name+".json" if name.endswith("-scope") else name+"-verified.json"
            if digest(path/proof) != expected or not page[seed].get(arm,{}).get("result"):
                raise ValueError(f"Incomplete or stale F214 source {name}")
    return page, verdict


def links(*items):
    return '<div class="links">' + "".join(i for i in items if i) + '</div>'


def meter(n, maximum, tone=""):
    if not 0 <= n <= maximum:
        raise ValueError((n, maximum))
    return (f'<span class="track {tone}" aria-hidden="true">'
            f'<i style="width:{n/maximum*100:.4f}%"></i></span>')


def table(headers, rows, caption, css="", focus=None):
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    body = "".join(('<tr class="focus-row">' if r[0]==focus else '<tr>')+'<th scope="row">' + r[0] + '</th>' +
                   ''.join(f'<td>{v}</td>' for v in r[1:]) + '</tr>' for r in rows)
    return (f'<table class="{css}" aria-label="{escape(caption)}"><thead><tr>{head}</tr>'
            f'</thead><tbody>{body}</tbody></table>')


def bars(label, intact, erased, step=0):
    if intact is None:
        saved = "No saved run" if not step else f"Saved at {step/1000:g}k updates"
        if step == 100_000:
            saved = "Score pending"
        return f'<div class="pair"><strong>{label}</strong><span class="minor">{saved}</span></div>'
    def line(value, tone, name):
        return (f'<div class="lane">{meter(value,128,tone)}'
                f'<b><span class="sr">{name} </span>{value}</b></div>')
    lines = line(intact,"","Intact")
    if erased is not None:
        lines += line(erased,"erased","Erased")
    return f'<div class="pair"><strong>{label}</strong><div>{lines}</div></div>'


def lead(source, runs, verdict):
    bridge = source.optional(214)
    if (verdict and bridge and all(runs[s].get("Bridge", {}).get("result") for s in SEEDS)
            and source.optional(213)):
        def counts(arm, key="pairs"):
            return [runs[seed][arm]["result"][key] for seed in SEEDS]
        def pairs(arm, key="pairs"):
            return " and ".join(map(str, counts(arm, key)))
        far = ("0 of 128 on both starts" if counts("Bridge", "far") == [0, 0]
               else pairs("Bridge", "far") + " of 128")
        speed = runs["1461"]["Dense"]["result"]["seconds"] / runs["1461"]["Bridge"]["result"]["seconds"]
        return (f'<a href="#bridge">Bridge</a> gives the final layer a wider window. '
                f'Across two starts it followed <strong>{pairs("Bridge")} of 128</strong> '
                f'medium-distance name changes. Full attention got {pairs("Dense")}. '
                f'The compressed Key reader got {pairs("Key")}. On the first start, Bridge trained '
                f'at <strong>{speed:.2f}×</strong> full-attention throughput. With gaps of 640 bytes '
                f'or more, Bridge got <strong>{far}</strong>.')
    if all(runs[s][arm]["result"] for s in SEEDS for arm in ("Dense","Key")):
        def pair(arm, field):
            return " and ".join(str(runs[s][arm]["result"][field]) for s in SEEDS)
        speeds = " and ".join(f'{runs[s]["Dense"]["result"]["seconds"]/runs[s]["Key"]["result"]["seconds"]:.2f}×'
                              for s in SEEDS)
        return (f'Keeping one unusual entry and an average for each older range gave <strong>{speeds}</strong> '
                f'the training throughput of full attention. Across the two starts this reader '
                f'followed <strong>{pair("Key","pairs")}</strong> of 128 name changes. '
                f'Full attention followed {pair("Dense","pairs")}.')
    d, k = (runs["1461"][arm]["result"] for arm in ("Dense","Key"))
    if d and k:
        return (f'On the first start, keeping one unusual item and an average for each older range gave '
                f'<strong>{d["seconds"]/k["seconds"]:.2f}×</strong> the training throughput of full attention. '
                f'This reader followed <strong>{k["pairs"]} of 128</strong> name changes. '
                f'Full attention followed {d["pairs"]}. The second comparison is incomplete.')
    old = source.evidence(195)["fits"]
    counts = " and ".join(str(old[f"Tree-{s}"]["stats"][2]["both"]) for s in SEEDS)
    return (f'Averaging older text makes attention cheaper. In two earlier models, the tree '
            f'followed only <strong>{counts}</strong> of 128 name changes. '
            'What happens if it keeps one unusual item from each older range?')


def recall(source, runs, verdict):
    old = source.evidence(195)["fits"]
    panel = []
    for seed in SEEDS:
        def historical(arm):
            row = old[f"{arm}-{seed}"]["stats"][2]
            if row["n"] != 128:
                raise ValueError("Unexpected F195 gap or count")
            return row["both"]
        before = bars("Dense",historical("Dense"),None) + bars("Tree",historical("Tree"),historical("Erased"))
        now, wide, finals = [], [], []
        dense = runs[seed]["Dense"]["result"]
        for arm, info in runs[seed].items():
            result = info["result"]
            label = info["label"]
            group = wide if info["study"] == 214 else now
            group.append(bars(label, result["pairs"] if result else None, result and result["erase"], info["step"]))
            if result:
                comparable = dense and info["card"] == runs[seed]["Dense"]["card"]
                ratio = f'{dense["seconds"] / result["seconds"]:.2f}×' if comparable else "—"
                score_link = source.link(info["study"], label, f"{arm}-{seed}-verified.json")
                finals.append((score_link,f'{result["bits"]:.4f}',ratio))
        if wide:
            wide.insert(0,'<div class="band">F214 &nbsp; Window size · 4090</div>')
        baseline = ""
        if dense:
            count = dense["pairs"]
            baseline = (f'Target for Key · at least {math.ceil(0.8*count)} of 128 pairs.'
                        if count >= 80 else 'Dense fell below the required 80 pairs.')
        report = table(["100k report","Bits/byte","Speed vs Dense"],finals,
                       "Final report and speed against Dense for start " + seed) if finals else ""
        panel.append(f'''<article class="card">
<h3>Start {seed}</h3>
<div class="band">F195 &nbsp; Earlier checkpoints</div>{before}
<div class="band">F202 &nbsp; {"New training" if verdict else "Partial snapshot"}</div>{"".join(now)}
<p class="minor">{baseline}</p>{"".join(wide)}{report}</article>''')
    accounts = source.link(202, "F202 decision")
    if not verdict:
        note = ("Only verified 100k checkpoints have name scores in F202. "
                "The new Dense run sets the target separately on each start.")
    else:
        note = {
            "success": "Key passed all five requirements on both starts.",
            "negative": "Key missed at least one requirement. The check below separates the five tests.",
            "inconclusive": "The Dense control did not qualify on both starts. The combined result is inconclusive.",
        }[verdict["decision"]]
        if verdict["decision"] != "inconclusive":
            note += (" The paired comparison also favored Key over Random on both starts."
                     if verdict["key_gain"] else
                     " The separate test for an advantage over Random did not pass on both starts.")
    return f'''<div class="legend"><span><i></i>Intact</span><span><i class="erase"></i>Remote summaries erased</span>
<span class="minor">Correct name pairs out of 128</span></div>
<div class="twins">{"".join(panel)}</div>
<p class="caption">{note}</p>
<p class="minor">Dense attends to all earlier positions. Tree averages older ranges. Key keeps an unusual entry alongside the average of the rest. Random keeps a random item. The two-mean version splits each range in half. Erasure removes the remote summaries while nearby attention still works. Bits per byte measure how surprising the next byte was. Lower is better.</p>
{gates(verdict)}
{links(source.link(195,"F195 name scores"), accounts)}'''


def gates(verdict):
    rows = []
    if verdict:
        for s in SEEDS:
            summary = verdict["seeds"][s]
            if "comparisons" not in summary:
                continue
            key = summary["comparisons"]["Key"]
            rows.append([s, *['Pass' if key["gates"][k] else '<strong class="rust">Miss</strong>'
                              for k in ("recall","shift","erased","loss","fast")]])
    scored = table(["Start","Pairs","Effect","Erase","Loss","Speed"],rows,
                   "Key's prespecified requirements") if rows else ""
    return f'''<details {"open" if rows else ""}><summary>What would count as success?</summary>
<p>For each start, Dense must first solve at least 80 of 128 pairs. Key needs at least 80% of that start’s Dense count, a positive median effect of the supplied name, and a positive lower 95% bootstrap bound for its gain over erasure. It also needs report loss at or below Dense and at least 1.25× its training throughput.</p>
{scored}<p>The comparison with Random uses a separate paired interval. All stories fit in 2,048 bytes despite the 8,192-byte model capacity.</p></details>'''


def curves(source, runs):
    checkpoints = sorted({p[0] for group in runs.values() for a in group.values() for p in a["points"]})
    if not checkpoints:
        return '<p class="caption">Validation curves will appear after the first saved 10k checkpoint.</p>'
    options = "".join(f'<option value="{n}">{n//1000}k updates</option>' for n in checkpoints)
    plots = []
    family = ""
    if any(v["points"] and v["study"] == 214 for g in runs.values() for v in g.values()):
        family = """<select id="family" aria-label="Compare training runs">
<option value="all">All readers</option><option value="202">F202 only</option>
<option value="214">F214 + Dense and Key</option></select>"""
    mixed = any(r["study"] == 214 for r in runs["1462"].values())
    warning = ""
    if mixed:
        warning = ("F214 used a 4090 for start 1462 while F202 used a 3090. "
                   "Switch to updates to see both together. The minutes plot only includes the 3090 for that start.")
    for s, card in zip(SEEDS, ("4090","3090")):
        plots.append(f'''<article class="card">
<h3>Start {s}<span class="minor">RTX {"3090 / 4090" if mixed and s == "1462" else card}</span></h3>
<div class="axis">Validation bits per byte · lower is better</div>
<div class="plot" id="plot{s}"></div><div id="numbers{s}"></div>
</article>''')
    return f'''<div class="subhead"><h3>Training on TinyStories</h3>
<div class="controls">{family}
<div class="seg" role="group" aria-label="Horizontal axis">
<button id="steps" aria-pressed="true">Updates</button>
<button id="minutes" aria-pressed="false">Minutes</button></div>
<select id="point" aria-label="Inspect validation at an update"><option value="">Last point per run</option>{options}</select></div></div>
<div class="twins">{"".join(plots)}</div>
<p class="minor">Select a point or an update. Select a reader in the table to highlight its curve. Lines connect validation checks from 10k onward. Speed compares throughput to Dense at the same update on the same device. Times include the optimizer and exclude setup, evaluation and saving. A dash means the comparison is unavailable. The final report uses separate passages. {warning}</p>
{links(source.link(196,"F196 failed timing check","setup.json"),source.link(199,"F199 timing controls"),source.link(201,"F201 6k pilot"))}'''


def duo(fn, fmt=""):
    """Represent the two starts in the same order everywhere."""
    return " / ".join(format(fn(s), fmt) for s in SEEDS)


def wins(n, total=128):
    return f"{n}{meter(n,total)}"


def box(title, body):
    return f'<article class="card"><h3>{title}</h3>{body}</article>'


def followup(anchor, title, left, right):
    return (f'<div id="{anchor}" class="subhead"><h3>{title}</h3></div>'
            f'<div class="twins">{left}{right}</div>')


def pilot_panel(source, runs):
    short = source.optional(213)
    if not short:
        return ""
    starts = source.evidence(201)["rows"] | short["rows"]
    rows = [[a, f'{starts[a]["bpb"]:.4f}', f'{starts[a]["seconds"]:.1f}',
             f'{starts[a]["speed"]:.2f}×'] for a in ("Dense","Key","Narrow","Bridge","Local4")]
    chart = table(["Reader","Bits/byte","Seconds","Speed"],rows,"F213 after 6,000 updates")
    left = box("F213 · The first 6,000 updates",
        chart + '<p class="minor">Validation on start 1461. Speed compares training throughput '
        'to Dense on the same card. Dense and Key are from an earlier run. '
        'Bridge improved on Narrow’s loss for about two extra seconds. This pilot did not test names.</p>')
    findings = []
    sources = []
    for seed in SEEDS:
        for arm in BRIDGE:
            info = runs[seed].get(arm)
            if not info or not info["result"]:
                continue
            result = info["result"]
            read = source.link(214, arm, f"{arm}-{seed}-scope-verified.json")
            findings.append([f'{read} {seed}', str(result["pairs"]), str(result["far"]),
                             str(result.get("narrow","—"))])
    outcome = source.optional(214)
    status = ""
    if findings:
        status = table(["Start","Medium","Long","Reduced"],findings,"F214 pairs out of 128","scope")
        status += ('<p class="minor">Each count is out of 128. Medium gaps span 256–511 bytes. '
                   'Long gaps start at 640. Reduced retests the trained Bridge with only one '
                   'previous block in its final layer, on medium gaps.</p>')
    if outcome:
        judgment = "passed" if outcome["decision"] == "success" else "missed"
        remote = ("Erasing summaries reduced recall reliably." if outcome["remote"] else
                  "The separate test for a benefit from remote summaries fell short.")
        labels = dict(recall="medium recall",positive="name effect",fast="speed",loss="text loss",
                      narrow="gain over Narrow",ablation="gain over reduced Bridge")
        missed = ", ".join(labels[k] for k,v in outcome["gates"].items() if not v)
        gaps = f' It fell short on {missed}.' if missed else ""
        status += (f'<p>Bridge {judgment} the combined test on start 1461.{gaps} {remote}</p>'
                   '<details><summary>What did Bridge need to do?</summary>'
                   '<p>Reach 80% of Dense’s medium score and 1.25× its throughput, match or improve '
                   'on its prediction loss, show a positive median name effect and beat both '
                   'Narrow and the reduced Bridge in paired comparisons. The same stories '
                   'influenced the choice of layer.</p></details>')
        sources.append(source.link(214,"F214 decision"))
    elif not findings:
        status = '<p class="minor">F214 will check recall after 100,000 updates. Long gaps can put the first name outside the extended window.</p>'
    else:
        status += '<p class="minor">Only individually verified checkpoints are shown. The F214 decision is pending.</p>'
    if (source.paths[225]/"verified.json").is_file():
        sources.append('<a href="#bridge-request">F225 · Give Bridge four full reads</a>')
    right = box("F214 · How far can the last layer see?",
        '<p>Narrow and Bridge keep Key in the first three layers. Their last layer reads '
        'the current 128-byte block and either one earlier block (Narrow) or four (Bridge). '
        'Local4 uses four earlier blocks everywhere and keeps no remote summaries.</p>'+status)
    return followup("bridge","Give one layer a longer view",left,right)+links(
        source.link(213,"F213 pilot"),*sources)


def window_panel(source):
    wide = source.optional(210)
    if not wide:
        return ""
    def chart(data, choices, title):
        rows = []
        for key, label in choices:
            def cell(s):
                return data[s][key]
            rows.append([label, duo(lambda s:cell(s)["medium"]["both"]),
                         duo(lambda s:cell(s)["far"]["both"]),
                         duo(lambda s:cell(s)["text"]["bpb"],".3f")])
        return table(["Reader","Medium","Long","Bits/byte"],rows,title,"scope")
    first = chart(wide["records"],[("Dense","Dense"),("All1","Local"),("Wide4","Wider last"),
                        ("All4","Wider all")],"F210 recall and text loss")
    left = box("F210 · A limit on recent text",
        '<p>Take a trained Dense reader and restrict each layer to nearby text. '
        'Widening the last layer recovered most medium names. It still missed every '
        'long pair. On ordinary text its prediction loss was over three times Dense’s.</p>'+first+
        '<p class="minor">Local sees the current block and one earlier block. '
        'Wider sees four earlier blocks. These weights stayed fixed.</p>')
    votes = source.optional(215)
    if votes:
        second = chart(votes["records"],[("FirstMass","First eight"),("ZeroMass","Zeros"),
                       ("MeanUnit","Averages"),("MeanMass","Weighted")],"F215 older entries")
        s = votes["summary"]
        restored = duo(lambda k:s["starts"][k]["recovered"]["MeanMass"],".1%")
        note = ("met" if s["decision"]=="success" else "missed")
        right = box("F215 · Put eight entries back",
            '<p>Add eight entries for the missing past to Wider last. Weighted entries '
            'each stand for their share of that past. Even a zero entry can change how much '
            'attention goes to nearby text.</p>'+second+
            f'<p class="minor">Weighted averages closed {restored} of the loss gap to Dense. '
            f'This {note} the joint target of 90% recovery and 80% of Dense’s medium score. '
            'First eight and Zeros also use weights.</p>')
    else:
        right = box("How to read the scores",
            '<p>Read each pair as start 1461 / start 1462. A higher name score is better. '
            'Lower bits per byte mean the model assigned more probability to the ordinary text.</p>'
            '<p class="minor">F215 tests whether eight entries summarizing excluded text help. '
            'Verified results are not in this snapshot.</p>')
    note = ('<p class="minor">Starts 1461 / 1462. Correct name pairs out of 128 at gaps of '
            '256–511 bytes (medium) or 640+ (long). Lower bits per byte are better on '
            '32 ordinary passages. <a href="#requests">See what happens when the reader can ask for another look.</a></p>')
    return followup("windows","Can a reader keep names and still predict ordinary text?",left,right)+note+links(
        source.link(210,"F210 windows"),source.link(215,"F215 older entries"))


def checked_study(source, number):
    """These panels use only the verifier's artifact. Ignore pending run outputs."""
    result = source.optional(number)
    if result is None:
        return None
    setup = source.paths[number] / "setup.json"
    if not result.get("setup") or (setup.is_file() and result["setup"] != digest(setup)):
        raise ValueError(f"Stale setup for study {number}")
    return result


def pair_wins(record, gap):
    group = record[gap]
    if group["n"] != 128 or len(record["scores"]) != 256:
        raise ValueError("Invalid paired comparison")
    start = 128 if gap == "far" else 0
    raw = record["scores"][start:start+128]
    wins = {i for i,((a,b),(c,d)) in enumerate(raw) if a>b and d>c}
    if len(wins) != group["both"]:
        raise ValueError("Paired count disagrees with complete scores")
    return wins


def pair_count(record, gap):
    return len(pair_wins(record,gap))


def switcher(key, title, choices, default):
    """Independent button group inside one card, with a readable default without JS."""
    buttons, panels = [], []
    for name, label, body in choices:
        value = f"{key}-{name}"
        pressed = "true" if name == default else "false"
        buttons.append(f'<button type="button" aria-pressed="{pressed}" aria-controls="{value}">{label}</button>')
        panels.append(f'<div id="{value}"{"" if name == default else " hidden"}>{body}</div>')
    return (f'<div data-reader-options="{key}"><div class="controls"><span class="minor">{title}</span>'
            f'<div class="seg" role="group" aria-label="{title}">{"".join(buttons)}</div></div>'
            f'<div aria-live="polite">{"".join(panels)}</div></div>')


def fold_panel(source):
    result = checked_study(source, 220)
    if result is None:
        return ""
    records, summary = result["records"], result["summary"]
    work = result["costs"]["8192"]
    focus = {s:summary["starts"][s]["contrasts"]["Fold32-Uniform32"] for s in SEEDS}
    missed_loss,missed_names = [],[]
    for s, group in records.items():
        for row in group.values():
            text = row["text"]
            if len(text["windows"]) != 32 or not math.isclose(sum(text["windows"])/32, text["bpb"], abs_tol=1e-7):
                raise ValueError("F220 passage losses disagree")
        diff = group["Uniform32"]["text"]["bpb"] - group["Fold32"]["text"]["bpb"]
        if not math.isclose(diff, focus[s]["gain"], abs_tol=1e-9):
            raise ValueError("F220 paired loss contrast changed")
        if group["Fold32"]["text"]["bpb"] > group["Dense"]["text"]["bpb"] + .05:
            missed_loss.append(s)
        if 5*pair_count(group["Fold32"],"medium") < 4*pair_count(group["Dense"],"medium"):
            missed_names.append(s)
    decision = ("negative" if any(r["gain"] < .005 for r in focus.values()) else
                "inconclusive" if any(r["ci"][0] <= 0 for r in focus.values()) else "success")
    if summary["decision"] != decision or summary["joint"]["Fold32"] != (not missed_loss and not missed_names):
        raise ValueError("F220 verdict disagrees with the two independent checks")
    verdict = {
        "success":"Fold32 beat equal spacing by the required margin on both starts.",
        "negative":"Fold32 missed the required advantage over equal spacing.",
        "inconclusive":"The advantage over equal spacing was too uncertain to confirm.",
    }[decision]
    def missed(metric,starts):
        return f"{metric} on " + ("both starts" if len(starts)==2 else starts[0])
    misses = [missed(metric,starts) for metric,starts in
              (("the loss limit",missed_loss),("the medium recall target",missed_names)) if starts]
    practical = ("Fold32 missed " + " and ".join(misses) + "." if misses else
                 "Fold32 met both quality targets on both starts.")
    gain = duo(lambda s:focus[s]["gain"],"+.4f")
    ci = " and ".join(f'[{r["ci"][0]:+.4f}, {r["ci"][1]:+.4f}]' for r in focus.values())
    left = box("F220 · How to divide the past",
        '<p>Keep nearby blocks exact as in F215. Moving backward through older text, Fold '
        'takes one block, then two, then four and so on. Each band gets the same number '
        'of averages. Uniform spreads the same total evenly across the older text.</p>'
        f'<p><strong>{verdict}</strong> Uniform minus Fold at 32 averages per band was '
        f'{gain} bits per byte. Positive favors Fold.</p>'
        f'<p>Separately, {practical} The targets are at most 0.05 bits per byte above Dense and at '
        'least 80% of its medium wins.</p>'
        '<details><summary>How large a gain counted?</summary>'
        f'<p>At least 0.005 bits per byte and a positive lower 95% bound on both starts. '
        f'The paired intervals across 32 passages were {ci}. Only 32 averages per band '
        'counted toward the decision.</p></details>')
    choices = []
    for k in ("8","32","64"):
        a,b = "Fold"+k,"Uniform"+k
        slots = work[a]["total"]["slots"]
        if work[b]["total"]["slots"] != slots or any(
                records[s][arm]["slots"] != slots for arm in (a,b) for s in SEEDS):
            raise ValueError("F220 compared unequal slot budgets")
        rows = []
        for arm,label in [("Dense","Dense"),("Search","Search"),("MeanMass","F215"),(b,"Uniform"),(a,"Fold"),
                          *([("Unit32","Unit")] if k == "32" else [])]:
            rows.append([label,duo(lambda s:records[s][arm]["text"]["bpb"],".4f"),
                         duo(lambda s:pair_count(records[s][arm],"medium")),
                         duo(lambda s:pair_count(records[s][arm],"far"))])
        def rate(arm):
            def get(s):
                ratio = result["timings"][s]["summary"][arm]["speedup"]
                if not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError("Invalid F220 wall time ratio")
                return ratio
            return duo(get,".2f")
        chart = table(["Reader","Bits/byte","Medium","Long"],rows,f"F220 with {k} averages per band","scope")
        unit = " Unit gives each Fold average one vote regardless of size." if k == "32" else ""
        extra = duo(lambda s:records[s][a]["text"]["bpb"] - records[s]["Dense"]["text"]["bpb"],"+.4f")
        passed = sum(records[s][a]["text"]["bpb"] <= records[s]["Dense"]["text"]["bpb"] + .05 and
                     5*records[s][a]["medium"]["both"] >= 4*records[s]["Dense"]["medium"]["both"] for s in SEEDS)
        result_text = ("Fold missed at least one quality target on both starts.",
                       "Fold met both quality targets on one start.",
                       "Fold met both quality targets on both starts.")[passed]
        choices.append((k,k,chart+
            f'<p>Fold minus Dense was {extra} bits per byte. {result_text}</p>'
            f'<p>Fold and Uniform used {slots/work[a]["dense"]:.1%} of Dense’s legal attention scores '
            f'at 8,192 bytes. Their measured throughput relative to Dense was <strong>{rate(a)}×</strong> '
            f'for Fold and {rate(b)}× for Uniform.</p>'
            f'<p class="minor">Each average carries its group size in votes.{unit} '
            'F215 uses eight averages in total. Search uses archived F189 and F212 results.</p>'))
    right = box('Loss and wins <span class="minor">Starts 1461 / 1462</span>',
                switcher("fold","Averages per band",choices,"32"))
    return followup("folds","Should recent text get more detail?",left,right)+(
        '<p class="minor">Lower loss is better. Wins are out of 128 per gap. Legal scores exclude '
        'padding and the cost of building averages. Speed includes both. It uses four timed '
        'orders on a 4090 for the full forward pass over 32 passages, two at a time. '
        'Above 1× means faster. Training and generation speeds can differ.</p>')+links(
        source.link(220,"F220 age bands and timing"))


def joined(parts):
    return ", ".join(parts[:-1])+" and "+parts[-1] if len(parts)>1 else "".join(parts)


def front_panel(source):
    proof = checked_study(source,223)
    if proof is None:
        return ""
    summary,records = proof["summary"],proof["records"]
    arms = ("Dense","Fold64","Front64","Back64","Fold96","Fold128")
    for length in ("2048","8192"):
        cost = proof["costs"][length]
        if not cost["Front64"]==cost["Fold64"]==cost["Back64"]:
            raise ValueError("F223 matched budgets changed")
    cost = proof["costs"]["8192"]
    def loss(s,a):
        return records[s][a]["text"]["bpb"]
    def speed(s,a):
        return proof["timings"][s]["summary"][a]["speedup"]
    def wins(s,a,gap):
        return pair_count(records[s][a],gap)
    controls = ("Fold64","Back64")
    contrasts = {s:summary["starts"][s]["contrasts"] for s in SEEDS}
    primary = []
    for s in SEEDS:
        for a in arms:
            windows = records[s][a]["text"]["windows"]
            if (len(windows)!=32 or not math.isclose(loss(s,a),sum(windows)/32,abs_tol=1e-8)
                    or not math.isfinite(speed(s,a)) or speed(s,a)<=0):
                raise ValueError("F223 invalid passage losses or throughput")
            if a!="Dense" and records[s][a]["slots"]!=cost[a]["total"]["slots"]:
                raise ValueError("F223 runtime slot budget changed")
        for control in controls:
            pair = contrasts[s]["Front64-"+control]
            if not math.isclose(loss(s,control)-loss(s,"Front64"),pair["gain"],abs_tol=1e-9):
                raise ValueError("F223 comparison disagrees with the underlying losses")
            primary.append(pair)
    decision = ("negative" if any(x["gain"]<.005 for x in primary) else
                "inconclusive" if any(x["ci"][0]<=0 for x in primary) else "success")
    if summary["decision"]!=decision:
        raise ValueError("F223 primary decision changed")
    verdict = {
        "success":"Front64 cleared the required gain over both controls on both starts.",
        "negative":"Front64 missed the required gain on at least one comparison.",
        "inconclusive":"Front64 reached the gain threshold, but at least one comparison was too uncertain.",
    }[decision]
    def passes(s,a):
        return (loss(s,a)<=loss(s,"Dense")+.05 and speed(s,a)>=1.25 and
                5*wins(s,a,"medium")>=4*wins(s,"Dense","medium"))
    joint = {a:all(passes(s,a) for s in SEEDS) for a in arms[1:]}
    if joint!=summary["joint"]:
        raise ValueError("F223 practical targets changed")
    passed = [a for a in joint if joint[a]]
    practical = (f"{joined(passed)} met all three targets on both starts."
                 if passed else "No reader met all three targets on both starts.")
    def gain(a):
        return duo(lambda s:contrasts[s]["Front64-"+a]["gain"],"+.4f")
    left = box("F223 · Reassign Fold64’s votes",
        '<p>With three or more age bands, Front64 keeps all 128 entries just outside the exact window '
        'and gives the other bands fewer averages. Back64 reverses the allocation. '
        'Both spend the same number of votes as Fold64.</p>'
        f'<p><strong>{verdict}</strong> The gain in bits per byte was {gain("Fold64")} '
        f'against Fold64 and {gain("Back64")} against Back64. Positive favors Front64.</p>'
        '<p>Separately, the reader needed at most 0.05 extra bits per byte, 80% of Dense’s medium wins '
        f'and 1.25× its throughput. <strong>{practical}</strong></p>'
        '<details><summary>What counted as a gain?</summary>'
        '<p>At least 0.005 bits per byte and a positive lower 95% bound on the same 32 passages, '
        'for both comparisons on each start. With only one band Front64 uses 64 votes. '
        'With two it uses 96 and 32. Fold96 and Fold128 spend larger budgets in every band.</p></details>')
    quality = [[a,duo(lambda s:loss(s,a),".4f"),duo(lambda s:speed(s,a),".2f")+"×"] for a in arms]
    recall = [[a,duo(lambda s:wins(s,a,"medium")),duo(lambda s:wins(s,a,"far"))] for a in arms]
    choices = [
        ("text","Text",table(["Reader","Bits/byte","Speed"],quality,"F223 text loss and speed","scope","Front64")+
         '<p class="minor">Median throughput relative to Dense in four timed orders. '
         'Each pass reads two 8,192-byte prompts. No new text was generated.</p>'),
        ("names","Names",table(["Reader","Medium","Long"],recall,"F223 wins by distance","scope","Front64")+
         '<p class="minor">Wins out of 128 per gap. Long gaps had no effect on the decision.</p>')]
    right = box('Quality and cost <span class="minor">Starts 1461 / 1462</span>',
        switcher("front","Compare",choices,"text")+
        f'<p>At long gaps, Front64 won {duo(lambda s:wins(s,"Front64","far"))} of 128 pairs. '
        f'Dense won {duo(lambda s:wins(s,"Dense","far"))}.</p>')
    return followup("allocation","Which positions deserve individual votes?",left,right)+links(
        source.link(223,"F223 allocation and speed"))


def place_panel(source):
    result = checked_study(source, 221)
    if result is None:
        return ""
    data,summary = result["records"],result["summary"]
    labels = ("Early","Phase","Late")
    def row(arm,s,view,gap):
        return data[arm+"-"+s][view][gap]
    def count(arm,s,view,gap):
        return pair_count(data[arm+"-"+s][view],gap)
    status = summary["starts"]
    overlap = {}
    for s in SEEDS:
        check = status[s]
        e,p,l = (pair_wins(data["Dense-"+s][v],"far") for v in labels)
        early,phase,late = len(e),len(p),len(l)
        far = result["comparisons"]["Dense-"+s]["far"]
        lower = far["Phase-Early"]["ci"][0]
        if len(l-e)!=far["new_late"] or len((l-e)&p)!=far["shared_rescues"]:
            raise ValueError("F221 shared wins disagree with the story scores")
        overlap[s] = (f"On {s}, Code only won {len((l-e)&p)} of {len(l-e)} such stories."
                      if l-e else f"On {s}, Late added no wins.")
        if (check["added"] != late-early or check["phase_gain"] != phase-early or
                check["qualified"] != (late >= 80 and late-early >= 20) or
                check["passed"] != (5*(phase-early) >= 4*(late-early) and lower > 0)):
            raise ValueError("F221 position check disagrees with the saved name counts")
        for gap in ("medium","far"):
            passed = 5*count("Key",s,"Late",gap) >= 4*count("Dense",s,"Late",gap)
            if passed != check["key"][gap]:
                raise ValueError("F221 Key comparison is inconsistent")
    decision = ("inconclusive" if not all(v["qualified"] for v in status.values()) else
                "success" if all(v["passed"] for v in status.values()) else "negative")
    if summary["decision"] != decision:
        raise ValueError("F221 decision disagrees with the qualified comparisons")
    verdict = {
        "success":"Position codes alone reproduced at least 80% of Dense’s long-gap gain in win count on both starts.",
        "negative":"Position codes alone fell short of explaining Dense’s long-gap gain by this test.",
        "inconclusive":"Dense did not meet the conditions for testing the explanation on both starts.",
    }[decision]
    change = duo(lambda s:status[s]["added"],"+d")
    phase = duo(lambda s:status[s]["phase_gain"],"+d")
    left = box("F221 · Change only the position signal",
        '<p>Use the readers trained in F202, without any extra reads. Early starts the story '
        'at the beginning. Code only tells the reader that each position is 6,144 bytes '
        'later, leaving the words in place. Late actually inserts that much text before the story.</p>'
        f'<p><strong>{verdict}</strong> Compared with Early, Dense’s long-gap win count '
        f'changed by {phase} with the codes alone and {change} with the added text.</p>'
        '<p class="minor">Late also changes how many earlier keys compete. The test cannot '
        'separate that effect from what the added words say.</p>')
    pairs,bits = [],[]
    for gap,group in (("far","long"),("medium","medium")):
        for arm in ("Dense","Key"):
            name = f"{arm} · {group}"
            pairs.append([name,*(duo(lambda s:count(arm,s,v,gap)) for v in labels)])
            bits.append([name,*(duo(lambda s:row(arm,s,v,gap)["correct_bits"],".2f") for v in labels)])
    headings = ["Reader","Early","Code only","Late"]
    hits = [sum(status[s]["key"][g] for s in SEEDS) for g in ("medium","far")]
    right = box('Wins out of 128 <span class="minor">Starts 1461 / 1462</span>',
        table(headings,pairs,"F221 name pairs by position and history","scope")+
        f'<p>In Late, Key reached 80% of Dense’s count on {hits[0]} of 2 starts for medium gaps '
        f'and {hits[1]} of 2 for long gaps.</p>'
        '<details><summary>Decision rule and name costs</summary>'
        '<p>On each start, Dense needed at least 80 long wins in Late and a gain of 20 over Early. '
        'Code only then needed 80% of that gain and a positive lower paired 95% bound.</p>'
        '<p>The same win count can come from different stories. Consider the long stories Dense '
        f'won in Late and missed in Early. {overlap["1461"]} {overlap["1462"]}</p>'
        '<p>These are mean bits for the correct spelling. Lower is better.</p>'+
        table(headings,bits,"F221 bits per correct name","scope")+'</details>')
    return followup("placement","Does the story’s starting position matter?",left,right)+links(
        source.link(221,"F221 position test"))


def last_panel(source):
    result = checked_study(source,224)
    if result is None:
        return ""
    data,text,summary = result["results"],result["text"],result["summary"]
    names = ("Dense","Base","Ask4","Last4","WideLast4")
    regular = ("Dense","Base","Global","Wide","Auto","Delay64")
    charts,misses = [],[]
    for gap,label in (("medium","Medium"),("far","Long")):
        for s in SEEDS:
            status = summary["starts"][s][gap]
            chosen = {a:pair_wins(data[s][a],gap) for a in names}
            last,dense = chosen["Last4"],chosen["Dense"]
            if not dense or (len(last),len(dense))!=(status["last"],status["dense"]):
                raise ValueError("F224 shifted name comparison changed")
            for a in names:
                item = data[s][a][gap]
                start = 0 if gap=="medium" else 128
                raw = data[s][a]["scores"][start:start+128]
                if not math.isclose(item["correct_bits"],-sum(x+w for ((x,y),(z,w)) in raw)/256,abs_tol=1e-7):
                    raise ValueError("F224 correct name cost disagrees with the complete scores")
                if a=="Last4":
                    continue
                pair = status[a]
                if (pair["won"],pair["lost"],pair["shared"])!=(
                        len(last-chosen[a]),len(chosen[a]-last),len(last&chosen[a])):
                    raise ValueError("F224 shifted pair totals disagree")
            ok = 5*len(last)>=4*len(dense) and status["Base"]["ci"][0]>0
            if ok!=status["passed"]:
                raise ValueError("F224 gate disagrees with shift controls")
            if not ok:
                misses.append(label.lower()+" gaps on start "+s)
        rows = [["Last 640" if a=="WideLast4" else a,duo(lambda s:data[s][a][gap]["both"]),
                 duo(lambda s:data[s][a][gap]["correct_bits"],".3f")] for a in names]
        chart = table(["Reader","Wins","Name bits"],rows,"F224 late prompts · "+label,"scope","Last4")
        before = duo(lambda s:data[s]["Last4"][gap]["unshifted"]["both"])
        after = duo(lambda s:data[s]["Last4"][gap]["both"])
        charts.append((gap,label,chart+f'<p>Last4 won {before} of 128 near the start and {after} here.</p>'
                       '<p class="minor">Name bits measure the cost of the correct spelling. Lower is better. '
                       'The earlier and later tests ran on different GPUs.</p>'))
    decision = "negative" if misses else "success"
    if summary["decision"]!=decision:
        raise ValueError("F224 decision disagrees with shifted counts and confidence bounds")
    verdict = ("Last4 missed the target in all four comparisons." if len(misses)==4 else
               "Last4 missed the target at "+joined(misses)+"." if misses else
               "Last4 passed on both starts at both distances.")
    changes = result["changes"]
    for s in SEEDS:
        for a in regular:
            row = text[s][a]["all"]
            if (row["n"]!=32*8192 or not 0<=row["error"]<=1 or
                    not math.isclose(row["bpb"]-text[s]["Base"]["all"]["bpb"],
                                     changes[s][a]["delta_bpb"],abs_tol=1e-7)):
                raise ValueError("F224 ordinary scores disagree with the Base comparison")
        for group,arm in (("automatic","Global"),("remaining","Base")):
            if text[s]["Auto"][group]!=text[s][arm][group]:
                raise ValueError("F224 offline capital schedule changed")
    def delta(arm):
        return duo(lambda s:changes[s][arm]["delta_bpb"],"+.5f")
    rows = [[a,duo(lambda s:text[s][a]["all"]["bpb"],".5f"),delta(a) if a!="Base" else "—"] for a in regular]
    charts.append(("text","Text",table(["Reader","Bits/byte","Δ vs Base"],rows,
        "F224 ordinary text, 32 passages","scope")+
        '<p class="minor">Negative changes mean lower loss. Global reads all earlier keys at every final-layer query. '
        'Wide limits that read to 640 positions. Delay64 shifts each automatic request 64 positions later.</p>'))
    left = box("F224 · The same request later",
        '<p>Add 6,144 bytes before both names. Keep the gaps and the request time relative to the answer fixed. '
        'The shifted Dense and Key controls see all the same added text.</p>'
        f'<p><strong>{verdict}</strong> Last4 needed 80% of Dense’s wins and a positive lower '
        '95% bound against Base in each comparison. The caller supplies the time to ask.</p>'
        '<p>On ordinary text, making every final-layer read global changed loss by '
        f'<strong>{delta("Global")} bits per byte</strong> from Base. Asking after selected capitals '
        f'changed it by {delta("Auto")}. Lower is better.</p>'
        '<details><summary>How did the automatic policy work?</summary>'
        '<p>After the first 256 bytes, a capital can trigger three reads while budget remains. '
        'The test combines Global scores at those positions and Base elsewhere. Global uses quadratic work. It uses the original text '
        'at every step, so it measures neither generation speed nor the impact of feeding back mistakes.</p></details>')
    right = box('Late prompts and text <span class="minor">Starts 1461 / 1462</span>',
                switcher("last","Compare",charts,"medium"))
    return followup("late-requests","Does Last4 still work after a long prefix?",left,right)+links(
        source.link(224,"F224 later requests and ordinary loss"))


def reopen_panel(source):
    proof = checked_study(source,225)
    if proof is None:
        return ""
    data,summary = proof["results"],proof["summary"]
    charts,outcomes,issues = [],{},[]
    criteria = dict(recall="the share of Dense wins",gain="the confidence bound",cost="spelling cost")
    for gap,label in (("far","Long"),("medium","Medium")):
        states = {s:summary["starts"][s][gap] for s in SEEDS}
        failed = []
        for s,check in states.items():
            records = data[s]
            last,base,dense = (pair_wins(records[a],gap) for a in ("Last4","Base","Dense"))
            if not dense or (len(last),len(base),len(dense))!=(check["last"],check["base"],check["dense"]):
                raise ValueError("F225 name counts disagree")
            for a in ("Last4","Base","Dense"):
                start = 128 if gap=="far" else 0
                raw = records[a]["scores"][start:start+128]
                bits = -sum(x+w for ((x,y),(z,w)) in raw)/256
                if not math.isclose(records[a][gap]["correct_bits"],bits,abs_tol=1e-7):
                    raise ValueError("F225 cost disagrees with the complete spelling scores")
            pair = check["Base"]
            if (len(last-base),len(base-last),len(base&last))!=(pair["won"],pair["lost"],pair["shared"]):
                raise ValueError("F225 changed stories disagree")
            cost = check["cost"]["Base"]["correct"]["delta_bits"]
            if not math.isclose(cost,records["Last4"][gap]["correct_bits"]-records["Base"][gap]["correct_bits"],
                                abs_tol=1e-7):
                raise ValueError("F225 cost change disagrees with Bridge")
            gates = (dict(recall=5*len(last)>=4*len(dense),gain=pair["ci"][0]>0,cost=cost<0)
                     if gap=="far" else dict(preserve=len(last)+5>=len(base)))
            if gates!=check["gates"] or all(gates.values())!=check["passed"]:
                raise ValueError("F225 per-start decision changed")
            if not all(gates.values()):
                failed.append(s)
                if gap=="far":
                    miss = joined([criteria[key] for key,v in gates.items() if not v])
                    issues.append(f' On start {s} the long-gap result fell short on {miss}.')
        if summary[gap]!=("negative" if failed else "success"):
            raise ValueError("F225 gap decision changed")
        outcomes[gap] = ("passed on both starts" if not failed else
                         "failed on both starts" if len(failed)==2 else "failed on start "+failed[0])
        rows = [[title,duo(lambda s:data[s][arm][gap]["both"]),
                 duo(lambda s:data[s][arm][gap]["correct_bits"],".3f")]
                for arm,title in (("Dense","Dense"),("Base","Bridge"),("Last4","Bridge + Last4"))]
        chart = table(["Reader","Wins","Name bits"],rows,"F225 Bridge · "+label,"scope","Bridge + Last4")
        added = duo(lambda s:states[s]["Base"]["won"])
        lost = duo(lambda s:states[s]["Base"]["lost"])
        charts.append((gap,label,chart+f'<p>Last4 gained {added} wins and lost {lost} against Bridge.</p>'))
    if summary["decision"]!=("success" if summary["far"]==summary["medium"]=="success" else "negative"):
        raise ValueError("F225 overall decision changed")
    left = box("F225 · Four reads on cue",
        '<p>After 6,144 bytes of added text, Bridge’s last layer normally sees up to 640 positions. '
        'A caller signals just before the repeated name. Last4 opens the full past in this layer '
        'for four predictions. The caller gives no address.</p>'
        f'<p><strong>The primary long-gap test {outcomes["far"]}.</strong> '
        f'The medium check {outcomes["medium"]}.</p>'
        '<details><summary>What had to improve?</summary>'
        '<p>At 640+ intervening bytes, Last4 needed 80% of Dense’s wins, a positive lower 95% bound '
        'on gains over Bridge and a lower mean cost for the correct name. At 256–511 bytes, '
        'its count could fall at most five wins below Bridge on each start.'+"".join(issues)+'</p></details>')
    right = box('Wins out of 128 <span class="minor">Starts 1461 / 1462</span>',
        switcher("reopen","Gap",charts,"far")+
        '<p class="minor">Name bits measure the mean cost of the correct spelling. Lower is better. '
        'The request time was supplied. This test does not measure automatic recall.</p>')
    return followup("bridge-request","Can Bridge reach beyond its window?",left,right)+links(
        source.link(225,"F225 Bridge requests"))


def blend_panel(source):
    proof = checked_study(source,226)
    if proof is None:
        return ""
    data,summary = proof["results"],proof["summary"]
    previous = checked_study(source,225)
    labels = (("Base","0%"),("Mix01","1%"),("Mix10","10%"),("Mix50","50%"),
              ("Last4","100%"),("Swap10","Swap 10%"))
    if proof["shares"] != dict(Base=0,Mix01=.01,Mix10=.1,Mix50=.5,Last4=1,Swap10=.1):
        raise ValueError("F226 shares changed")
    def count(s,arm,gap):
        return data[s][arm][gap]["both"]
    def bits(s,arm,gap):
        return data[s][arm][gap]["correct_bits"]
    passes = {}
    for s in SEEDS:
        for gap in ("medium","far"):
            base = data[s]["Base"][gap]
            for arm in (*proof["shares"],"Dense"):
                item = data[s][arm][gap]
                if (item["n"]!=128 or not 0<=item["both"]<=128 or item["both"]!=item["shared"]+item["won"]
                        or base["both"]!=item["shared"]+item["lost"] or not math.isfinite(item["correct_bits"])
                        or not math.isclose(item["correct_bits"]-base["correct_bits"],item["correct_delta"],abs_tol=1e-8)):
                    raise ValueError("F226 paired counts or costs changed")
                if previous and arm in ("Dense","Base","Last4"):
                    old = previous["results"][s][arm][gap]
                    if old["both"]!=item["both"] or not math.isclose(old["correct_bits"],item["correct_bits"],abs_tol=1e-7):
                        raise ValueError("F226 endpoints disagree with F225")
        far = data[s]["Mix10"]["far"]
        keep = count(s,"Mix10","medium")+5>=count(s,"Base","medium")
        common = keep and far["ci"][0]>0 and far["correct_delta"]<0
        passes[s] = dict(narrow=common and 2*far["both"]>=count(s,"Last4","far"),
                         original=common and 5*far["both"]>=4*count(s,"Dense","far"))
        status = summary["starts"][s]
        if (status["passed"],status["full"])!=(passes[s]["narrow"],passes[s]["original"]):
            raise ValueError("F226 per-start decisions disagree")
    half = duo(lambda s:(count(s,"Last4","far")+1)//2)
    dense = duo(lambda s:(4*count(s,"Dense","far")+4)//5)
    targets = {}
    for key,field in (("narrow","decision"),("original","full")):
        failed = [s for s in SEEDS if not passes[s][key]]
        if summary[field]!=("negative" if failed else "success"):
            raise ValueError("F226 verdict disagrees with the two starts")
        targets[key] = ("passed on both starts" if not failed else
                        "failed on both starts" if len(failed)==2 else "failed on start "+failed[0])
    verdict = (f'The narrower test {targets["narrow"]}. The original F225 test {targets["original"]}.')
    if targets["narrow"]==targets["original"]=="failed on both starts":
        verdict = "Neither start met either target."
    left = box("F226 · Mix the two predictions",
        '<p>For each letter, take 90% of Bridge’s probability and 10% of Last4’s, '
        'then score the whole name. The caller still supplies the time for four full reads.</p>'
        f'<p>At 10%, the blend won <strong>{duo(lambda s:count(s,"Mix10","medium"))} medium pairs</strong> '
        f'and <strong>{duo(lambda s:count(s,"Mix10","far"))} long pairs</strong>.</p>'
        f'<p>The narrower target required half of Last4’s long-gap wins ({half}). '
        f'The original F225 target required 80% of Dense’s ({dense}). {verdict}</p>'
        '<details><summary>What else had to hold?</summary>'
        '<p>Both tests required lower long-gap spelling cost and a positive lower 95% bound '
        'on the win-rate gain over Bridge. Medium counts could drop by at most five per start. '
        'Only the fixed 10% share decided the results. This comparison reused stored scores. '
        'A live blend would still need both predictions.</p></details>')
    charts = []
    for gap,label in (("far","Long"),("medium","Medium")):
        rows = [[title,duo(lambda s:count(s,arm,gap)),duo(lambda s:bits(s,arm,gap),".3f")]
                for arm,title in labels]
        chart = table(["Last4 share","Wins","Name bits"],rows,"F226 mixtures · "+label,"scope","10%")
        charts.append((gap,label,chart))
    right = box('Wins out of 128 <span class="minor">Starts 1461 / 1462</span>',
        switcher("blend","Gap",charts,"far")+
        '<p class="minor">0% uses Bridge alone. Swap takes the 10% from Last4 with the '
        'opposite earlier name and leaves Bridge unchanged. Name bits measure the mean cost '
        'of the correct spelling. Lower is better.</p>')
    return followup("bridge-blend","How much of the full read helps?",left,right)+links(
        source.link(226,"F226 blend results"))


def index_panel(source):
    result = checked_study(source, 489)
    if result is None:
        return ""
    n = 1152
    formats = ("Index","Stream","Full","Zlib")
    charts = []
    for key,caption in (("Clean","None"),("Single","1 frame"),("Paired","2 frames")):
        rows = []
        for arm in formats:
            item = result["results"][key][arm]
            point,mixed = (item["touch"][k] for k in ("point","all"))
            seconds = item["seconds"]["queries"]
            if (item["exact_pixels"] != n*64**3 or point["count"] != n*8 or mixed["count"] != n*12
                    or not all(math.isfinite(x) and x>0 for x in (
                        item["file_bytes"],point["mean"],mixed["mean"],seconds))):
                raise ValueError("V489 record size or query coverage changed")
            rows.append([arm,f'{item["file_bytes"]/n:,.1f}',f'{point["mean"]:,.1f}',
                         f'{mixed["mean"]:,.1f}',f'{seconds:.3f}'])
        chart = table(["Format","Stored","Patch","Mixed","Sec"],rows,"V489 bytes and query time · "+caption,"scope")
        charts.append((key,caption,chart))
    stats = result["results"]["Paired"]
    info = result["comparisons"]["Paired"]
    saved = info["smaller"]
    if not 0 <= saved <= n or (saved==n) != (info["minimum_saved"]>0):
        raise ValueError("V489 per-history storage check is inconsistent")
    passed = saved==n
    for arm in formats[1:]:
        for mode in ("point","all"):
            gain = stats[arm]["touch"][mode]["mean"] - stats["Index"]["touch"][mode]["mean"]
            if not math.isclose(gain,info["reads"][arm][mode]["mean_saved"],abs_tol=1e-8):
                raise ValueError("V489 lookup accounting changed")
            passed &= gain>0
    if result["decision"] != ("success" if passed else "negative"):
        raise ValueError("V489 verdict disagrees with storage or lookup costs")
    verdict = ("Index passed both the storage and lookup tests." if passed else
               "Index missed at least one storage or lookup requirement.")
    smaller = [k for k in formats[1:] if stats[k]["file_bytes"] < stats["Index"]["file_bytes"]]
    trade = (" Smaller files came from " + joined(smaller) + "." if smaller else "")
    faster = [k for k in formats[1:] if stats[k]["seconds"]["queries"] < stats["Index"]["seconds"]["queries"]]
    if faster:
        trade += " " + joined(faster) + " ran these queries faster than Index."
    left = box("V489 · Questions after storage",
        '<p>Index saves each distinct 4 × 4 patch once per clip. It lists when each location '
        'changes. A later question names a time and a place. The reader can look up a command '
        'and a flash at different times without reconstructing a whole frame.</p>'
        f'<p><strong>{verdict}</strong> With two-frame flashes, Index including its offsets '
        f'was smaller than Full’s payload in {saved:,} of {n:,} clips.{trade}</p>'
        '<p class="minor">The read target was fewer bytes on average than all three alternatives '
        'for random patches and for the full mix. These are exact lookups of recorded images. '
        'The test does not predict future frames.</p>')
    right = box("Bytes and time per format",
        switcher("index","Flash duration",charts,"Paired")+
        '<p class="minor">Stored is mean bytes per 64-frame clip. Patch is mean bytes '
        'read for one random 4 × 4 patch. Mixed averages all twelve questions per clip. '
        'Sec is one run of 13,824 in-memory reads. Byte counts exclude disk and cache effects.</p>'
        '<details><summary>What did the controls store?</summary>'
        '<p>Stream uses the same patch dictionary without direct addresses. Full keeps '
        'the first frame and patches that differ from that frame. Zlib expands the entire clip on every read. '
        'Uncompressed pixels take 262,144 bytes per clip and just 16 bytes per patch.</p></details>')
    media = []
    for path,title,caption in (("comparison.html","Inspect a patch","Pick a time, board location and flash duration."),
                               ("videos/forecast.mp4","Watch the replay","Follow two lookups at different times.")):
        # Published archives expose aliases at the root. Also support a direct out/ copy.
        if (source.paths[489].parent/path).is_file() or (source.data/archive(489)/path).is_file():
            target = archive(489)/path
        elif (source.paths[489]/path).is_file():
            target = archive(489)/RUNS[489]/path
        else:
            continue
        media.append(f'<a href="../{target.as_posix()}"><b>V489 &nbsp; {title} →</b><span>{caption}</span></a>')
    viewers = f'<div class="viewers">{"".join(media)}</div>' if media else ""
    return followup("visual-index","Can we look up either event later?",left,right)+viewers+links(
        source.link(489,"V489 exact lookups"))


def address_panel(source):
    first = source.optional(204)
    if not first:
        return ""
    data = first["results"]
    rows = [[label, *(wins(data[k+str(n)]["strict"]) for n in (4,64))]
            for k,label in (("Rise","Rise"),("Mass","Most attention"),("Early","First"),
                            ("Random","Random"),("Oracle","Known address"))]
    page = data["Early64"]["coverage"]["all_four"]
    chart = table(["Choose by","4 states","64 states"],rows,"F204 strict wins out of 128","minibars")
    left = box("F204 · Which address to open?",
        '<p>Rise looks where attention increased just before the answer. The reader chooses '
        'a span before scoring either candidate. Counts use the stricter test above.</p>'+chart+
        f'<p class="minor">The first 64 positions already contained the complete name in '
        f'{page} of 128 stories. Always opening that first page was a strong shortcut.</p>')
    detail = source.optional(218)
    if detail:
        x = detail["results"]
        rows = []
        for k,label in (("Root","One summary"),("Child","Eight messages"),("Raw","Full scan")):
            v = x[k+"Rise4"]
            rows.append([label,str(v["strict"]),str(v["coverage"]["all_four"]),str(x[k+"TransferRise4"]["strict"])])
        chart = table(["Search sees","Wins","Found","Borrowed"],rows,"F218 four-state reads")
        result = {"success":"Eight messages improved both wins and coverage against the controls.",
                  "negative":"Eight messages failed to improve both wins and coverage against every required control.",
                  "inconclusive":"The gains from eight messages were too uncertain for a verdict."}[detail["decision"]]
        target = detail["checks"]["ChildRise4"]
        close = " It also met both targets against a known address." if target["count"] and target["influence"] else ""
        more = (chart+'<p class="minor">Found counts names fully covered in all four combinations. '
                'Borrowed shows wins using addresses from prompts with equally long older histories. '
                f'All counts are out of 128. {result}{close}</p>')
    else:
        more = '<p class="minor">F218 compares these three views. Verified results are not in this snapshot.</p>'
    right = box("F218 · What should the search see?",
        '<p>Give Rise a single summary, eight messages or all earlier states to find the address. '
        'The answering reader always receives the same summaries and the four states chosen. '
        'The full scan still costs a read of every old state.</p>'+more)
    return followup("addresses","Can the reader find the missing detail?",left,right)+links(
        source.link(204,"F204 addresses"),source.link(218,"F218 search detail"))


def budget_panel(source):
    proof = checked_study(source,222)
    if proof is None:
        return ""
    rows = proof["results"]
    oracle = proof["references"]["Oracle4"]
    main = rows["ChildRise16"]
    groups = ("ChildRise","ChildTransferRise","Early")
    budgets = (4,8,16,32,64)
    if (len(proof["rows"])!=128 or oracle["strict"]!=92 or oracle["memory"]["median"]<=0 or
            rows["ChildRise4"]["strict"]!=26):
        raise ValueError("F222 failed to recover the reference readings")
    for key,row in rows.items():
        cost = row["cost"]
        if not (0<=row["strict"]<=128 and 0<=row["coverage"]["all_four"]<=128
                and cost["read_bytes"]>=cost["exact_read_bytes"]>0):
            raise ValueError("F222 invalid coverage or read cost")
        count = 5*row["strict"]>=4*oracle["strict"]
        influence = row["memory"]["median"]>=.8*oracle["memory"]["median"]
        check = proof["checks"][key]
        if (count,influence,count and influence)!=(check["count"],check["influence"],check["practical"]):
            raise ValueError("F222 known-address thresholds disagree")

    def contrast(other):
        pair = proof["contrasts"]["ChildRise16-"+other]["strict"]
        if (pair["won"]+pair["shared"]!=main["strict"] or
                pair["lost"]+pair["shared"]!=rows[other]["strict"] or
                pair["gain"]!=(pair["won"]-pair["lost"])/128):
            raise ValueError("F222 paired changes disagree")
        return pair

    tests = [contrast(a) for a in ("Early16","ChildTransferRise16")]
    decision = ("negative" if min(p["gain"] for p in tests)<=0 else
                "success" if min(p["ci"][0] for p in tests)>0 else "inconclusive")
    if proof["decision"]!=decision:
        raise ValueError("F222 decision disagrees with both comparisons")
    verdict = {
        "success":"At 16 positions, Rise beat both controls with positive lower confidence bounds.",
        "negative":"At 16 positions, Rise failed to beat at least one control.",
        "inconclusive":"At 16 positions, Rise won more stories than either control. The gains were too uncertain to confirm.",
    }[decision]
    practical = ("It passed both targets against a known address."
                 if proof["checks"]["ChildRise16"]["practical"] else
                 "It missed at least one target against a known address.")
    earlier = contrast("ChildRise4")
    intervals = " and ".join(f'[{p["ci"][0]:+.1%}, {p["ci"][1]:+.1%}]' for p in tests)
    left = box("F222 · Several short reads",
        '<p>Rise chooses the highest scoring four positions in a row, then repeats without overlap. '
        'Borrowed uses addresses from another story. First reads from the start. '
        'All three reload the chosen states from this story’s original history.</p>'
        f'<p><strong>{verdict}</strong> Rise won {main["strict"]} of 128 pairs. A single 16-position '
        f'span chosen by the same score won {rows["Window16"]["strict"]}.</p>'
        f'<p>Of the original 26 wins with four positions, Rise kept {earlier["shared"]} and lost '
        f'{earlier["lost"]}. It gained {earlier["won"]} others. {practical}</p>'
        '<details><summary>How strong was the evidence?</summary>'
        f'<p>The 95% intervals for the change in win rate against First and Borrowed were {intervals}. '
        'Stories sharing addresses stayed together when resampled.</p>'
        f'<p>At a known address, four states won 92 pairs. Rise needed at least 74 wins and 80% '
        'of the median effect of the older name on the score. The measured median was '
        f'{main["memory"]["median"]:.2f} bits, against {oracle["memory"]["median"]:.2f} at the known address.</p></details>')
    charts = []
    for key,label,get,note in (
        ("wins","Wins",lambda r:str(r["strict"]),"Both names must win under both recent histories."),
        ("covered","Found",lambda r:str(r["coverage"]["all_four"]),
         "All selected spans together must cover the complete earlier name in all four combinations."),
        ("bytes","KiB",lambda r:f'{r["cost"]["read_bytes"]/1024:,.1f}',
         "Mean KiB read for one history, including summaries, chosen states and addresses. Borrowed pays for the original search.")):
        values = [[str(n),*(get(rows[a+str(n)]) for a in groups)] for n in budgets]
        chart = table(["Positions","Rise","Borrowed","First"],values,f"F222 {label} by read budget","scope","16")
        charts.append((key,label,chart+f'<p class="minor">{note}</p>'))
    right = box("What each budget buys",switcher("budget","Measure",charts,"wins")+
        '<p class="minor">One frozen reader, 128 stories. Only 16 positions decided the outcome. '
        'This test still stores every raw state and runs the full answering layers.</p>')
    return followup("spans","Should a second look cover several places?",left,right)+links(
        source.link(222,"F222 separate reads"))


def transfer_panel(source):
    x = source.optional(211)
    if not x:
        return ""
    rows = []
    for k,label in (("Full","Dense"),("Time8","Time8"),("Early","Short first"),
                    ("Static","Width"),("Tuned","Tuned")):
        rows.append([label,*[f'{x["seeds"][s]["arms"][k]["bpb"]:.5f}' for s in SEEDS]])
    chart = table(["Reader","1461","1462"],rows,"F211 bits per byte on 32 passages")
    result = duo(lambda s:x["seeds"][s]["arms"]["Time8"]["bpb"]-
                 x["seeds"][s]["arms"]["Static"]["bpb"],".4f")
    return f'''<div class="twins unequal extra"><div><h3>Does this help the whole reader?</h3>
<p>F211 let each answer affect later layers. Giving shorter intervals extra attention in the first two layers lost to Time8 on both starts.</p>
<p>Using interval width separately for each head saved <strong>{result} bits per byte</strong> over Time8. Only the second saving cleared 0.005. Adding key scores gave no clear further benefit.</p></div>
<article class="card"><h3>F211 · Predict the next byte</h3>{chart}
<p class="minor">Lower is better. Dense was more accurate and faster on these 32 passages. All sparse readers had the same number of attention entries.</p></article></div>
{links(source.link(211,"F211 reader transfer"))}'''


def slot_panel(source):
    r = source.evidence(205)
    pairs = r["pairs"]
    def metric(arm, seed):
        return r["cases"]["report-"+seed]["arms"][arm]["quality"]
    retained = [metric("QueryPool",s)["retained"] for s in SEEDS]
    rows = []
    for k,label in (("QueryPool","Shared"), ("QueryFixed","Fixed"), ("Time16","16 means")):
        rows.append([label, f'{pairs[k]["distractors"]} / 64',
                     *[f'{metric(k,s)["late"]:.4f}' for s in SEEDS]])
    chart = table(["Reader","Pairs","1461","1462"], rows, "Synthetic pairs and late relative RMS on text")
    return f'''<div class="twins unequal"><div>
<p>Eight regions share eight places for exact entries. In constructed examples, two needed items sit together while larger distractions compete elsewhere. Asking the query to choose across regions rescued all 64 pairs.</p>
<p>On ordinary text, only <strong>{retained[0]} and {retained[1]} of 132</strong> strong old attention peaks survived the index. Fixed already read every surviving peak. Sharing cut error by less than 0.5%. Sixteen chronological means did better than either.</p>
<p class="minor">F203 moved 33.75% of the modeled work into idle periods. The same work still had to happen, and peak storage rose to 1.72× the immediate schedule.</p></div>
<article class="card"><h3>F205 · Shared or fixed?</h3>{chart}
<p class="minor">Pairs count successes amid distractions. The two right columns show late head error on text, 528 reads per start. Lower is better. Each reader uses 16 entries per older root.</p></article></div>
{links(source.link(205,"F205 allocation"),source.link(203,"F203 maintenance"))}'''


def state_panel(source):
    results = source.evidence(200)["results"]
    rows = []
    for key, label in (("Raw","Original"), ("Children","Eight messages"), ("Ordered","One root"),
                       ("Oracle","Root + known four"), ("Random","Root + random four")):
        r = results[key]
        rows.append([label, f'{r["strict"]}{meter(r["strict"],128)}',f'{r["cost"]["mean"]:,.0f}'])
    chart = table(["Old history","Wins / 128","Bytes"],rows,"F200 strict old-name control and mean payload","minibars")
    return f'''<div class="twins unequal"><div>
<p>Recent states may already carry the name. F200 crossed older and more recent states from the two versions of each story. A win means the reader followed the older name under both recent contexts for both possible names.</p>
<p>Eight messages per 64 older states recovered 64 pairs. Compressing each set into one ordered summary lost all 64. Keeping four states at the <em>known</em> first mention restored 92. Choosing a random span restored none.</p>
<p class="minor">In F198 those eight messages recovered 99.50% of the original bytes in a separate reconstruction test. Even a small error can change a name.</p></div>
<article class="card"><h3>F200 · Which name wins?</h3>{chart}
<p class="minor">One frozen Dense model, start 1461. Bytes count the average older-state payload. Locating the correct span would cost extra. The reader expands each summary before attention.</p></article></div>
{links(source.link(200,"F200 history scores"),source.link(198,"F198 reconstruction"),source.link(197,"F197 word pairs"))}'''


def search_panel(source):
    records = source.evidence(208)["records"]
    def reduction(seed, key, field):
        data = records[seed]["results"]
        return 100*(1 - data[key][field] / data["Time8"][field])
    total = " and ".join(f'{reduction(s,"Tuned","rms"):.2f}%' for s in SEEDS)
    choices = [("Tuned","Tuned"),("Static","Width"),("Shallow","Key score"),
               ("Random","Shuffled"),("Reverse","Reversed"),("UnionOracle","Oracle")]
    charts = []
    for field, label in (("rms","All"), ("tail","Hard"), ("ordinary","Ordinary")):
        rows = []
        for key, name in choices:
            row = [name]
            for seed in SEEDS:
                gain = reduction(seed, key, field)
                css = "loss" if gain < 0 else ""
                row.append(f'{gain:+.2f}%<span class="zero {css}" aria-hidden="true"><i style="width:{min(abs(gain)*5,50):.3f}%"></i></span>')
            rows.append(row)
        chart = table(["Rule", "1461","1462"], rows, label + " relative RMS reduction versus Time8", "changes")
        charts.append(f'<div data-view="{field}" {"" if field=="rms" else "hidden"}>{chart}</div>')
    return f'''<div class="twins unequal"><div>
<p>Time8 gives eight consecutive groups to every interval skipped by the search. Tuned redistributes those groups within a query, using a rule chosen on separate text for each head. It reduced aggregate error <strong>{total}</strong> at the same charged cost.</p>
<p>Across all queries, using only width or only the key score after the common search came within 1% of Tuned. The test could not establish that combining them helps. The oracle sees the correct answer and picks the better of two searches.</p>
<p class="minor">One reused report passage, 8,192 head queries per start. Hard takes the 13 largest errors under a cheaper reader in each head and window, 832 queries in all. These local errors do not establish language quality or speed.</p></div>
<article class="card"><h3>F208 · Error reduction</h3>
<div class="seg" id="subset" role="group" aria-label="Report query subset">
<button data-mode="rms" aria-pressed="true">All</button><button data-mode="tail" aria-pressed="false">Hard</button><button data-mode="ordinary" aria-pressed="false">Ordinary</button></div>
{"".join(charts)}<p class="minor">Relative RMS reduction from Time8. Right of center is better. Each side spans ten percentage points.</p></article></div>
{links(source.link(208,"F208 choices"), source.link(206,"F206 budgets across queries"),
       source.link(207,"F207 grouping"), source.link(209,"F209 projected moments"))}'''


def requested(row, number, gap):
    """Return wins and mean loss on the two correct complete spellings, in bits."""
    if number == 212:
        scores = row["scores"][:128] if gap == "medium" else row["scores"][128:]
        hits = sum(a > b and d > c for ((a,b),(c,d)) in scores)
        if len(scores) != 128 or hits != row[gap]["both"]:
            raise ValueError("F212 paired count disagrees with its saved scores")
        return hits, -sum(a+d for ((a,b),(c,d)) in scores)/256
    entry = row[gap] if number == 217 else row[gap]["all"]
    if entry["n"] != 128 or not math.isfinite(entry["correct_bits"]):
        raise ValueError(f"Invalid F{number} name scores")
    return entry["both"], entry["correct_bits"]


def native_link(source):
    study = checked_study(source,219)
    if study is None:
        return ""
    hits = duo(lambda s:study["results"][s]["Last4"]["medium"]["all"]["both"])
    late = checked_study(source,224)
    follow = ""
    if late:
        later = duo(lambda s:late["results"][s]["Last4"]["medium"]["both"])
        follow = (f' After <a href="#late-requests">adding a 6,144-byte prefix</a>, '
                  f'the same cue gave <strong>{later} of 128</strong>.')
    return ('<p class="lookback">With an outside cue for '
            '<a id="native-link" href="#requests">four reads in the final layer</a>, '
            f'Key followed <strong>{hits} of 128</strong> medium name changes near the start.'
            +follow+'</p>')


def native_description(data, pair):
    """Keep diagnostic Last4 and the registered Ask4 decision distinct."""
    summary, rows = data["summary"], data["results"]
    def measure(s, arm, gap="medium"):
        d = rows[s][arm][gap]["all"]
        if (d["n"] != 128 or not 0 <= d["both"] <= 128 or
                not math.isclose(d["correct_bits"],d["initial_bits"]+d["suffix_bits"],abs_tol=1e-6)):
            raise ValueError("F219 name totals disagree")
        return d
    passes = []
    for s in SEEDS:
        entry = summary["starts"][s]
        for arm in rows[s]:
            for gap in ("medium","far"):
                measure(s,arm,gap)
        ask = measure(s,"Ask4")["both"]
        dense = measure(s,"Dense")["both"]
        if (entry["ask"],entry["dense"]) != (ask,dense):
            raise ValueError("F219 primary counts changed")
        for arm in ("Base","Dense","Last4","WideLast4","Stale4"):
            change = entry[arm]
            if change["added"]-change["lost"] != ask-measure(s,arm)["both"]:
                raise ValueError("F219 paired changes disagree")
        passes.append(5*ask >= 4*dense and min(entry[a]["ci"][0] for a in ("Base","Stale4"))>0)
    if summary["decision"] != ("success" if all(passes) else "negative"):
        raise ValueError("F219 decision differs from the comparison")
    decision = "passed" if all(passes) else "missed"
    trade = ""
    if all(measure(s,"Ask4")["both"] > measure(s,"Base")["both"] and
           measure(s,"Ask4")["correct_bits"] > measure(s,"Base")["correct_bits"] for s in SEEDS):
        trade = " Ask4 picked the right name more often than Base, yet the correct spelling cost more bits."
    return f"""<p>Compare the trained Key reader (Base) with its Dense counterpart from F202.
Tell Key when the name is due, without revealing its earlier location.
<strong>Last4</strong> reopens the whole past for four predictions in the final layer alone.
Ask4 reopens it in all four layers.</p>
<p>At medium gaps, Last4 won <strong>{pair("Last4")} of 128</strong> pairs.
Its average cost was <strong>{pair("Last4","medium",1)} bits per correct name</strong>.
Base cost {pair("Base","medium",1)}, Ask4 {pair("Ask4","medium",1)} and Dense {pair("Dense","medium",1)}.{trade}</p>
<p>Limit Last4 to the last 640 positions. The source is inside that limit at medium gaps
({pair("WideLast4")} wins) and outside at long gaps ({pair("WideLast4","far")} versus {pair("Last4","far")} with all positions).</p>
<details><summary>Which comparison was planned?</summary>
<p>Ask4 {decision} the test to reach 80% of Dense’s medium count and reliably beat both Base and
an early call on both starts. Last4 was a separate diagnostic. Dense trained with full attention.
Always full changes Key’s attention everywhere. Early calls 64 positions
sooner and Late calls one later. The stories fit within the first 2,048 bytes of 8,192.</p></details>"""


def request_panel(source):
    timed = [("Dense","Dense"),("LocalBase","Local"),("LocalAsk","Local + Ask"),
             ("LocalStale","Local + early"),("SearchBase","Search"),("SearchAsk","Search + Ask"),
             ("SearchStale","Search + early")]
    choices = {
        212: ("A timed request", timed[:4]+[("LocalLate","Local + late")]+timed[4:]),
        216: ("Capital letters", [("Dense","Dense"),("LocalBase","Local"),("LocalAuto","Local + Auto"),
            ("LocalDelay1","Local + 1 late"),("LocalDelay64","Local + 64 late"),("SearchBase","Search"),
            ("SearchAuto","Search + Auto"),("SearchDelay64","Search + 64 late")]),
        217: ("A later story", timed),
        219: ("Trained Key", [("Dense","Dense"),("Base","Base"),("Ask4","Ask4"),
            ("Last4","Last4"),("WideLast4","Last 640"),("Stale4","Early"),
            ("Late4","Late"),("KeyDense","Always full")]),
    }
    missing = {
        212: "Does reopening the past at just the right time help?",
        216: "Can the reader decide to look back when it sees a capital letter?",
        217: "Do the same four reads help if both names appear 6,144 bytes later?",
        219: "Does the request still help when the reader trained with Key from the start?",
    }
    panels, options, evidence = [], [], []
    trained = checked_study(source,219)
    default = 219 if trained else 212
    for number, (label, arms) in choices.items():
        data = trained if number==219 else source.optional(number)
        title = f'F{number} · {label}'
        suffix = "" if data else " · pending"
        selected = " selected" if number==default else ""
        options.append(f'<option value="{number}"{selected}>{title}{suffix}</option>')
        opening = f'<div data-request="{number}" {"" if number == default else "hidden"}>'
        if not data:
            status = "No verified comparison in this snapshot."
            if number == 217:
                folder = source.paths[number]
                if (folder/"setup.json").exists() and (folder/"dense.json").exists():
                    check = load(folder/"setup.json")
                    dense = load(folder/"dense.json")
                    if check["dense"] != digest(folder/"dense.json"):
                        raise ValueError("F217 control file changed")
                    if any(dense[s]["medium"]["both"] < 32 or dense[s]["medium"]["median"] <= 0 for s in SEEDS):
                        counts = duo(lambda s:dense[s]["medium"]["both"])
                        status = (f'Dense won {counts} medium pairs out of 128. The control needed at '
                                  'least 32 and a positive median effect on each start. The comparison stopped.')
                        evidence.append(source.link(217,"F217 control","dense.json"))
            panels.append(opening+box(title,f'<p>{missing[number]}</p><p class="minor">{status}</p>')+'</div>')
            continue
        evidence.append(source.link(number,title))
        summary = data["summary"]
        def pair(arm, gap="medium", index=0):
            precision = ".3f" if number==219 else ".2f"
            return duo(lambda s:requested(data["results"][s][arm],number,gap)[index], precision if index else "")
        if number == 212:
            prose = f"""<p>A caller marks the last position before the name. Ask reopens the full history for four predictions in every layer. Early starts 64 positions sooner. Late starts one position later. The reader still has to find the earlier name.</p>
<p>On medium gaps, Search went from <strong>{pair("SearchBase")} to {pair("SearchAsk")}</strong> wins. Local jumped from zero to {pair("LocalAsk")}. Yet Local + Ask still gave the right spelling less probability than Dense.</p>
<p class="minor">On both starts, Search + Ask beat ordinary Search and the early call. In 124 medium stories the earlier name ended inside the first 256 bytes, where Local still saw the entire past.</p>"""
        elif number == 216:
            different = [summary["starts"][s]["Local"]["different"] for s in SEEDS]
            if different != [17,17] or any(summary["starts"][s]["Local"]["delta_bpb"] <= .005 for s in SEEDS):
                raise ValueError("Check the F216 text against the archived capital-letter control")
            loss = duo(lambda s:summary["starts"][s]["Local"]["delta_bpb"],"+.3f")
            prose = f"""<p>After the first 256 bytes, a capital letter can trigger three full reads while the reader has credit left. Auto sees that capital before acting, so it can only help with later letters on that call.</p>
<p>Local + Auto won <strong>{pair("LocalAuto")} medium pairs</strong>. Each start won 17 of the 43 pairs whose first letters differ. Delaying the calls by one byte cost many wins.</p>
<p class="minor">Both starts missed the ordinary text target. Loss changed by {loss} bits per byte from Local. The allowed increase was 0.005.</p>"""
        elif number == 217:
            near = duo(lambda s:data["results"][s]["LocalAsk"]["medium"]["unshifted"]["both"])
            prior = data["results"][SEEDS[0]]["Dense"]["medium"]["splits"]["prior"]["n"]
            def passes(base,gate):
                return any(summary["starts"][s][base]["medium"]["gates"][gate] for s in SEEDS)
            if passes("Local","recall") or passes("Search","base") or passes("Search","stale"):
                raise ValueError("Check the F217 explanation against the archived timing controls")
            old_dense = duo(lambda s:data["results"][s]["Dense"]["medium"]["unshifted"]["both"])
            threshold = ('<details><summary>What did each reader need?</summary>'
                '<p>On both starts, reach 80% of the shifted Dense count, show a positive median '
                'effect of the name and reliably beat both the ordinary reader and the early call. '
                'Only medium gaps count toward this decision.</p></details>')
            prose = f"""<p>Put 6,144 bytes of other stories before each pair, keeping the distance between names fixed. As in F212, Ask requests four full reads just before the answer. Early starts 64 positions sooner.</p>
<p>Local + Ask won <strong>{pair("LocalAsk")} medium pairs</strong>, down from {near}. Dense rose from {old_dense} to {pair("Dense")}. Local fell short of 80% of Dense. Search already won {pair("SearchBase")} without asking. Its extra reads gave no reliable gain over either control.</p>
<p class="minor">Both position and competing text changed. In {prior} medium stories the added text even contained one or both names. All cases stayed in the test.</p>{threshold}"""
        else:
            prose = native_description(data,pair)
        charts = []
        for gap, name in (("medium","256–511 bytes"),("far","640+ bytes")):
            rows = [[reader,pair(a,gap),pair(a,gap,1)] for a,reader in arms]
            values = table(["Reader","Wins","Name bits"],rows,f"{title}, {name}","scope","Last4" if number==219 else None)
            charts.append(f'<div data-gap="{gap}" {"" if gap == "medium" else "hidden"}>{values}</div>')
        chart = box('Name pairs <span class="minor">Starts 1461 / 1462</span>',
                    "".join(charts)+'<p class="minor">A win requires the right answer in both versions of a story. There are 128 stories per gap. '
                    'Name bits measure surprise at the correct spelling. Lower is better. '
                    'Later letters are scored after supplying earlier letters.</p>')
        panels.append(opening+f'<div class="twins unequal"><div>{prose}</div>{chart}</div></div>')
    return f'''<div id="requests"><div class="subhead"><h3>When can a second look help?</h3>
<div class="controls"><select id="request-study" aria-label="Choose a second-look test">{"".join(options)}</select>
<div class="seg" role="group" aria-label="Distance between names">
<button data-distance="medium" aria-pressed="true">256–511 bytes</button>
<button data-distance="far" aria-pressed="false">640+ bytes</button></div></div></div>
<div aria-live="polite">{"".join(panels)}</div>
<p class="minor">Local reads nearby blocks. Search uses a few exact blocks and summaries of the rest. Both use Dense-trained weights. A full read needs the saved history even when ordinary reads skip it. The tests rank two supplied names.</p>
{links(*evidence)}</div>'''


def flash_panel(source):
    data = source.evidence(488)["results"]
    clean = source.evidence(487)["results"]
    def count(arm):
        cases = [d["complete"] for d in arm.values()]
        if sum(total for _,total in cases) != 288:
            raise ValueError("Unexpected number of maze cases")
        return sum(correct for correct,_ in cases)
    rows = []
    for arm in ("Raw","Median","Balanced","Mask","Random"):
        row = [arm]
        for condition in ("Clean","Single","Paired"):
            n = count(data[condition][arm])
            row.append(f'{n}{meter(n,288)}')
        rows.append(row)
    chart = table(["Reader","Clean","Single","Paired"],rows,"Complete mazes out of 288 by flash duration","minibars")
    return f'''<div class="twins unequal"><div>
<p>In V486 the learned visual path missed all 572 cursor and goal overlap pairs in each packing. V487 kept the original pixels with a patch code. Four groups chosen across the history plus two averages preserved every required field in <strong>{count(clean["Adaptive"])} mazes</strong>. A fixed split did so in {count(clean["Fixed"])}.</p>
<p>V488 added eight single-frame flashes or four two-frame flashes. A three-frame median ignored isolated flashes during selection. It preserved the longer flashes just as it preserved two-frame commands.</p>
<p class="minor">Mask knows the flash location. Full histories still fit in 12,592 unpadded bytes, below the six-slot allowance of 24,592. This tests placement across six slots on recorded images.</p></div>
<article class="card"><h3>V488 · Complete mazes out of 288</h3>{chart}
<p class="minor">Every board and lamp must be correct in both event orders and both temporal packings. Flash count and placement also change with duration.</p></article></div>
<div class="viewers"><a href="../visual-motor-agent/exp_00487/comparison.html"><b>V487 &nbsp; Follow the cursor →</b><span>Move the events between halves of the history.</span></a>
<a href="../visual-motor-agent/exp_00488/comparison.html"><b>V488 &nbsp; Try the flashes →</b><span>Switch the lighting while keeping the same frame.</span></a></div>
{links(source.link(486,"V486 observation check","setup.json"),source.link(487,"V487 scores"),source.link(488,"V488 scores"),
       '<a href="../visual-motor-agent/exp_00488/videos/forecast.mp4">V488 video</a>')}'''


STYLE = """
:root{--paper:#f6f7f1;--ink:#142e34;--green:#007557;--soft:#e7f0e9;--muted:#49636a;--line:#ccd9d4;--gold:#b75009;--navy:#244964}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:24px clamp(15px,4vw,46px) 40px}
a{color:#00684e;text-underline-offset:3px;text-decoration-thickness:1px}
a:hover{text-decoration-thickness:2px}
:focus-visible{outline:3px solid var(--gold);outline-offset:4px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
header,nav,.links,.subhead,.controls,.legend,.legend span,h3{display:flex;align-items:center;gap:10px 18px;flex-wrap:wrap}
header,h3,.subhead{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:16px}
nav,.links,.minor,.caption{font-size:14px;color:var(--muted)}
h1,h2,h3,p{margin:0}
p+p{margin-top:12px}
h1,h2{font:400 clamp(28px,3.7vw,42px)/1.1 Georgia,serif;letter-spacing:-.038em}
h1{font-size:clamp(38px,6.3vw,70px);margin:24px 0 14px;max-width:970px}
h2{margin:6px 0 20px}
h3{font-size:18px;line-height:1.3;letter-spacing:-.02em;gap:6px}
h3 .minor{font-weight:500;letter-spacing:0}
.eyebrow,.band{font-size:12px;font-weight:760;color:var(--green);text-transform:uppercase;letter-spacing:.105em}
.lead{max-width:810px;font-size:clamp(17px,2.2vw,21px);line-height:1.43}
.lookback{max-width:810px;margin-top:15px;border-left:3px solid var(--navy);padding-left:13px}
section{border-top:1px solid var(--line);margin-top:32px;padding-top:26px}
.twins{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
.twins>*,.card,.plot{min-width:0}
.unequal{grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);align-items:center;gap:clamp(18px,3.5vw,48px)}
.card{background:white;border-radius:15px;border:1px solid var(--line);padding:clamp(13px,2.25vw,24px)}
.card p{margin-top:12px}
.card p:empty{display:none}
.intro{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:20px;align-items:center}
.demo{border-left:3px solid #79a998;background:var(--soft);padding:14px 18px;border-radius:0 10px 10px 0}
.demo p{display:flex;align-items:center;justify-content:space-between;font-size:14px;gap:8px}
.demo i{flex:1;border-top:2px dotted #7ca193}
.demo b{font-weight:690;color:var(--green)}
.band{margin-top:16px;border-top:1px solid var(--line);padding:10px 0 2px;letter-spacing:.075em;font-size:11px}
.legend{font-size:14px;margin:20px 0 11px}
.legend span{gap:6px}
.legend i{width:24px;height:8px;border-radius:2px;background:var(--green)}
.legend .erase,.track.erased i{background:repeating-linear-gradient(-55deg,#b04d0d 0 3px,#dc9059 3px 5px)}
.pair{display:grid;grid-template-columns:27% minmax(0,1fr);align-items:center;gap:10px;margin:12px 0 0;font-size:14px}
.pair strong{font-weight:600}
.lane{display:grid;grid-template-columns:minmax(0,1fr) 32px;gap:5px;align-items:center;line-height:1.35;text-align:right}
.lane+.lane{color:#9e470b}
.track{display:block;border-radius:3px;background:#e6ede9;height:8px}
.track i{height:100%;display:block;background:var(--green);border-radius:3px}
.caption{font-weight:650;color:var(--ink);margin:14px 0 6px}
.links{margin-top:15px}
details{margin-top:14px}
details p{font-size:14px;max-width:800px;color:var(--muted);margin-top:9px}
details table{max-width:590px}
summary{font-weight:650;color:#00684e;cursor:pointer;font-size:15px}
.rust{color:#9e470b}
.subhead{margin:30px 0 12px}
.subhead h3{font-size:22px}
.controls{gap:9px}
button,select{font:600 14px/1.3 system-ui,sans-serif;color:var(--ink);cursor:pointer;padding:8px 12px;border-radius:7px;background:white;border:1px solid #a0b5ae;max-width:100%}
.seg{display:inline-flex;border:1px solid #9cb8ae;border-radius:9px;background:white;padding:2px}
.seg button{border:0;padding:7px 12px}
button:hover{background:var(--soft)}
button:disabled{opacity:.55;cursor:default}
#requests .minor{margin-top:12px}
[data-reader-options] .controls{margin:12px 0 6px;justify-content:space-between;gap:6px}
[data-reader-options] table+p{margin-top:12px}
#requests h3 .minor{margin:0}
button[aria-pressed=true]{background:var(--ink);color:#fff}
#subset{margin-top:15px}
.axis{font-size:13px;color:var(--muted);margin:13px 0 3px}
.plot svg{font:11.5px system-ui,sans-serif;display:block;overflow:visible;cursor:crosshair}
.plot svg text{fill:var(--muted)}
.plot:empty{min-height:80px}
.twins+.minor{margin-top:11px}
table{width:100%;border-collapse:collapse;margin-top:12px;font-size:14px;line-height:1.3}
th,td{border-bottom:1px solid #e3eae6;padding:8px 4px;text-align:right;font-weight:500}
thead th{font-size:12px;color:var(--muted);font-weight:600;border-color:var(--line)}
th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
tbody th{font-weight:600}
.focus-row>*{background:#e3eef3;font-weight:700;color:var(--navy)}
tbody tr:last-child>*{border:0}
.measure{font-size:13px}
.measure th,.measure td{padding:6px 3px}
.measure th:first-child{padding-left:0}
.measure th:last-child,.measure td:last-child{padding-right:0}
.measure svg{margin-right:4px;vertical-align:middle}
.measure button{padding:2px 0;font:inherit;border:0;color:inherit;background:none;text-align:left;border-radius:0}
.measure button[aria-pressed=true],.measure button:hover{text-decoration:underline;text-underline-offset:3px}
.faded{opacity:.13}
.minibars .track,.zero{margin-top:5px;height:5px}
.minibars td{min-width:23%}
.minibars th:first-child{min-width:26%}
.changes,.minibars{table-layout:fixed}
.changes th:first-child{width:28%}
.changes td{color:var(--green);font-weight:650}
.changes td:has(.loss){color:var(--gold)}
.zero{display:block;position:relative;background:#e6ede9;border-radius:2px}
.zero:after{content:"";position:absolute;top:-2px;bottom:-2px;left:50%;width:1px;background:#5c7574}
.zero i{position:absolute;top:0;bottom:0;left:50%;background:var(--green)}
.zero.loss i{left:auto;right:50%;background:var(--gold)}
.viewers{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:20px}
.viewers a{display:block;text-decoration:none;color:white;background:var(--ink);padding:15px 18px;border-radius:11px}
.viewers a:hover{background:#075f4d}
.viewers span{display:block;font-size:14px;color:#d6eae4;margin-top:2px}
.extra{margin-top:24px}.extra h3+p{margin-top:12px}
.scope{font-size:13px}.scope td{white-space:nowrap}
footer{margin-top:30px;padding-top:16px;border-top:1px solid var(--line)}
@media(max-width:850px){.twins,.intro{grid-template-columns:1fr;gap:14px}.intro{max-width:670px}.card{padding:18px}.viewers{grid-template-columns:1fr}}
@media(max-width:530px){
 main{padding-top:17px}header{gap:9px}nav,.links,.legend{gap:6px 13px}
 .card{padding:14px 11px}.pair{font-size:13px;gap:5px}
 .band{font-size:10px}.legend,.minor,.caption,.links{font-size:13px}
 .seg button,select{font-size:13px;padding:7px 9px}
 .measure,.measure th{font-size:12px}.measure thead th{font-size:11px}
 table,thead th{font-size:12px}td,th{padding:7px 2px}
 details table,details thead th,.scope,.scope thead th{font-size:11px}
 .demo{padding:11px}.demo p{font-size:13px}
 .measure svg{width:12px;margin-right:3px}
}
@media print{header,.controls,#subset{display:none}.card,.demo,table{break-inside:avoid}body{background:white}}
"""


SCRIPT = r"""
(()=>{
const runs=JSON.parse(document.getElementById('runs').textContent);
const byId=id=>document.getElementById(id);
const checkpoints=byId('point');
let mode='steps',focused='';
function highlight(){
 for(const el of document.querySelectorAll('.plot')){
   const curves=Array.from(el.querySelectorAll('[data-curve]'));
   const active=curves.some(g=>g.dataset.curve===focused);
   for(const g of curves)g.classList.toggle('faded',active&&g.dataset.curve!==focused);
 }
 for(const b of document.querySelectorAll('[data-highlight]')){
   b.setAttribute('aria-pressed',String(focused===b.dataset.highlight));
 }
}
document.addEventListener('click',e=>{
 const reader=e.target.closest('[data-highlight]');
 if(!reader)return;
 focused=focused===reader.dataset.highlight?'':reader.dataset.highlight;
 highlight();
});
function chart(seed){
 const el=byId('plot'+seed), selected=Number(checkpoints.value);
 const family=byId('family')?.value||'all';
 const rows=Object.fromEntries(Object.entries(runs[seed]).filter(([name,row])=>
    (family==='all'||String(row.study)===family||['Dense','Key'].includes(name))&&
    (mode==='steps'||row.card===runs[seed].Dense.card)));
 const all=Object.values(rows).flatMap(r=>r.points);
 if(!all.length){el.textContent='Awaiting the first 10k checkpoint.';byId('numbers'+seed).innerHTML='';return;}
 const w=Math.max(208,Math.floor(el.clientWidth)),h=220,l=35,r=15,b=28,t=12;
 const dx=w-l-r,dy=h-t-b;
 const data=Object.values(runs).flatMap(group=>Object.values(group).flatMap(a=>a.points.map(p=>p[2])));
 const ymin=Math.floor(Math.min(.61,...data)*5)/5,ymax=Math.ceil(Math.max(1.59,...data)*5)/5;
 const step=mode==='steps',minutes=Math.max(...all.map(p=>p[1]))/60;
 const spacing=step?25:(minutes<=40?10:20),max=step?100:Math.ceil(minutes/spacing)*spacing;
 const x=p=>l+dx*(step?p[0]/1000:p[1]/60)/max;
 const y=p=>t+dy*(ymax-p[2])/(ymax-ymin);
 const xUnit=step?'k':'m';
 const text=(a,b,s,align)=>'<text x="'+a+'" y="'+b+'" text-anchor="'+align+'">'+s+'</text>';
 const line=(a,b,c,d,color,dash='')=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
 let svg='';
 for(let k=Math.round(5*ymin);k<=Math.round(5*ymax);k++){
   const yy=y([0,0,k/5]);
   svg+=line(l,yy,w-r,yy,'#d6e1dc')+text(l-7,yy+4,(k/5).toFixed(1),'end');
 }
 const ticks=max/spacing;
 for(let k=0;k<=ticks;k++){
   const val=Math.round(k*max/ticks);
   svg+=text(l+dx*val/max,h-7,val===0?'0':val+xUnit,'middle');
 }
 if(selected&&step)svg+=line(x([selected]),t,x([selected]),h-b,'#778b86','3 2');
 let table='<table class="measure" aria-label="Validation readings for start '+seed+'"><thead><tr><th scope="col">Reader</th><th scope="col">Step</th><th scope="col">Min</th><th scope="col">Bits/B</th><th scope="col">Speed</th></tr></thead><tbody>';
 const marks=[];
 for(const [arm,row] of Object.entries(rows)){
   if(!row.points.length)continue;
   const points=row.points.map(p=>x(p)+','+y(p)).join(' ');
   svg+='<g data-curve="'+arm+'">';
   svg+='<polyline points="'+points+'" fill="none" stroke="'+row.color+'" stroke-width="2.3" stroke-linejoin="round" stroke-dasharray="'+row.dash+'"/>';
   const picked=selected?row.points.find(p=>p[0]===selected):row.points.at(-1);
   for(const p of row.points){
     const hint=row.label+' · '+(p[0]/1000)+'k · '+(p[1]/60).toFixed(2)+' min · '+p[2].toFixed(4)+' bits/byte';
     svg+='<circle cx="'+x(p)+'" cy="'+y(p)+'" r="'+(p===picked?4.5:2.5)+'" stroke="white" stroke-width="1" fill="'+row.color+'"><title>'+hint+'</title></circle>';
     marks.push([x(p),y(p),p[0],arm]);
   }
   svg+='</g>';
   const key='<svg viewBox="0 0 19 8" width="19" height="8" aria-hidden="true"><path d="M0 4H19" stroke="'+row.color+'" stroke-width="3" stroke-dasharray="'+row.dash+'"/></svg>';
   const comparable=row.card===rows.Dense.card;
   const dense=picked&&comparable&&rows.Dense.points.find(p=>p[0]===picked[0]);
   const vals=picked?[picked[0]/1000+'k',comparable?(picked[1]/60).toFixed(1):'—',picked[2].toFixed(3),dense?(dense[1]/picked[1]).toFixed(2)+'×':'—']:['—','—','—','—'];
   table+='<tr><th scope="row"><button type="button" data-highlight="'+arm+'">'+key+row.label+'</button></th>'+vals.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }
 table+='</tbody></table>';
 const key=rows.Key.points.filter(p=>(!selected||p[0]===selected)&&rows.Dense.points.some(q=>q[0]===p[0])).at(-1);
 if(key){
   const dense=rows.Dense.points.find(p=>p[0]===key[0]);
   table+='<p class="minor">At '+key[0]/1000+'k updates, Key trained at <strong>'+(dense[1]/key[1]).toFixed(2)+'×</strong> Dense throughput.</p>';
 }
 byId('numbers'+seed).innerHTML=table;
 el.innerHTML='<svg role="img" aria-label="Validation loss by '+(step?'updates':'training minutes')+' for start '+seed+'. Exact values follow." width="100%" height="'+h+'" viewBox="0 0 '+w+' '+h+'">'+svg+'</svg>';
 el.onclick=e=>{
   const box=el.getBoundingClientRect(), mx=(e.clientX-box.left)*w/box.width,my=e.clientY-box.top;
   const dist=p=>Math.hypot(mx-p[0],my-p[1]);
   const chosen=marks.filter(p=>p[3]===focused);
   const pick=(chosen.length?chosen:marks).reduce((a,b)=>dist(a)<=dist(b)?a:b);
   if(dist(pick)<24){checkpoints.value=String(pick[2]);refresh();}
 };
}
function refresh(){if(checkpoints){Object.keys(runs).forEach(chart);highlight();}}
if(checkpoints){
 for(const key of ['steps','minutes'])byId(key).onclick=()=>{
   mode=key;
   for(const flag of ['steps','minutes'])byId(flag).setAttribute('aria-pressed',String(mode===flag));
   refresh();
 };
 checkpoints.onchange=refresh;
 if(byId('family'))byId('family').onchange=()=>{focused='';refresh();};
 refresh();
 if('ResizeObserver' in window){
   const observer=new ResizeObserver(refresh);
   Object.keys(runs).forEach(seed=>observer.observe(byId('plot'+seed)));
 }else window.addEventListener('resize',refresh);
}
for(const group of document.querySelectorAll('[data-reader-options]')){
 const buttons=group.querySelectorAll('button[aria-controls]');
 for(const btn of buttons)btn.onclick=()=>{
   for(const item of buttons){
     item.setAttribute('aria-pressed',String(item===btn));
     byId(item.getAttribute('aria-controls')).hidden=item!==btn;
   }
 };
}
const study=byId('request-study');
const distances=document.querySelectorAll('[data-distance]');
function showStudy(){
 for(const panel of document.querySelectorAll('[data-request]')){
   panel.hidden=panel.dataset.request!==study.value;
   if(!panel.hidden)for(const button of distances)button.disabled=!panel.querySelector('[data-gap]');
 }
}
if(study){study.onchange=showStudy;showStudy();}
for(const btn of distances)btn.onclick=()=>{
 for(const other of distances)other.setAttribute('aria-pressed',String(other===btn));
 for(const item of document.querySelectorAll('[data-gap]'))item.hidden=item.dataset.gap!==btn.dataset.distance;
};
if(byId('native-link'))byId('native-link').onclick=()=>{
 study.value='219';
 showStudy();
 document.querySelector('[data-distance="medium"]').click();
};
for(const btn of document.querySelectorAll('#subset button')){
 btn.onclick=()=>{
   for(const other of document.querySelectorAll('#subset button'))other.setAttribute('aria-pressed',String(other===btn));
   for(const panel of document.querySelectorAll('[data-view]'))panel.hidden=panel.dataset.view!==btn.dataset.mode;
 };
}
})();
"""


def render(data=DATA, batch=None, f202=None, extras=None, f214=None):
    """Return standalone HTML. extras maps section ids to trusted HTML strings."""
    src = Sources(data, batch, f202, f214)
    runs, verdict = training(src)
    extras = extras or {}
    def section(number, anchor, eyebrow, title, body):
        tail = f'<div class="extra">{extras[anchor]}</div>' if anchor in extras else ""
        return f'''<section id="{anchor}" aria-labelledby="title-{anchor}">
<p class="eyebrow">0{number} &nbsp; / &nbsp; {eyebrow}</p>
<h2 id="title-{anchor}">{title}</h2>{body}{tail}</section>'''

    intro = '''<div class="intro"><p>Change the first mention of a name. The model earns one point only if the preferred complete name changes correctly in <strong>both</strong> versions of the story. Each training comparison uses the same 128 stories with 256–511 bytes between mentions. A byte is usually a letter, space or punctuation mark. Each start trains from different initial weights.</p>
<div class="demo" aria-label="Illustration of one paired story">
<p><b>Lily</b><i></i>256–511 bytes<i></i>prefer <b>Lily</b></p>
<p><b>Lucy</b><i></i>same passage<i></i>prefer <b>Lucy</b></p></div></div>'''
    # Add future comparisons here, or keep them in separate trusted fragments.
    sections = [
        section(1, "names", "Long-context training", "Change one name, then ask again",
                intro + recall(src, runs, verdict) + curves(src, runs) + pilot_panel(src, runs)),
        section(2, "slots", "Adaptive storage", "Can the index still reach the answer?",
                slot_panel(src) + window_panel(src) + fold_panel(src) + front_panel(src)),
        section(3, "states", "Learned summaries", "Can one message carry an old name?",
                state_panel(src) + address_panel(src) + budget_panel(src)),
        section(4, "search", "Attention replay", "Which intervals deserve more detail?",
                search_panel(src) + transfer_panel(src) + request_panel(src) + place_panel(src) +
                last_panel(src) + reopen_panel(src) + blend_panel(src)),
        section(5, "vision", "Visual memory", "When does a flash displace an event?", flash_panel(src) + index_panel(src)),
    ]
    nav = ''.join(f'<a href="#{section}">{name}</a>' for section, name in
                  zip(SECTIONS, ("Names","Slots","Summaries","Search","Vision")))
    state = "Verified comparison" if verdict else "Partial training snapshot"
    packed = json.dumps(runs, ensure_ascii=False, separators=(",",":"), allow_nan=False).replace("<", r"\u003c")
    return f'''<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>Can a fast reader remember a name? · 29 December 2026</title>
<style>{STYLE}</style></head>
<body><main>
<header><div class="eyebrow">Long context &nbsp; / &nbsp; 29 Dec 2026</div>
<nav aria-label="Five research questions">{nav}</nav></header>
<h1>Can a fast reader remember a name?</h1>
<p class="lead">{lead(src, runs, verdict)}</p>
{native_link(src)}
{''.join(sections)}
<footer class="minor">Five questions about reading and remembering &nbsp; · &nbsp; F202 {state.lower()}.<br>
This page contains the plotted data. The evidence links open files in the adjacent research archives.</footer>
</main><script id="runs" type="application/json">{packed}</script>
<script>{SCRIPT}</script></body></html>
'''


def main():
    parser = ArgumentParser(description="Print the offline five-question reader guide.")
    parser.add_argument("--data", type=Path, default=DATA, help="Root containing the two topic archives")
    parser.add_argument("--batch", type=Path, help="Optional scratch root with 195/, 202/, v488/ etc.")
    parser.add_argument("--f202", type=Path, help="Override the 001_long directory only")
    parser.add_argument("--f214", type=Path, help="Override F214's 001_bridge directory only")
    parser.add_argument("--append", default=[], action="append", metavar="SECTION=FILE",
                        help="Append trusted HTML to " + ", ".join(SECTIONS))
    parser.add_argument("-o","--output",type=Path,help="Write one HTML file instead of stdout")
    args = parser.parse_args()
    extras = {}
    for item in args.append:
        key, sep, path = item.partition("=")
        if not sep or key not in SECTIONS:
            parser.error("Use --append SECTION=FILE with a listed section")
        extras[key] = extras.get(key, "") + Path(path).read_text(encoding="utf-8")
    html = render(args.data, args.batch, args.f202, extras, args.f214)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(html, encoding="utf-8")
    else:
        print(html, end="")


if __name__ == "__main__":
    main()
