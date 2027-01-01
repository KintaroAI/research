"""Root entry point for the open memory evaluations."""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
from itertools import islice
import json
from pathlib import Path
import platform
import subprocess
import sys
import unittest

from . import VERSION, compare, probes, public, systems
from .metrics import summarize
from .report import markdown, save
from .run import evaluate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PUBLIC = {
    "public": "pinned directory of all four datasets (see MEMORY_EVAL.md)",
    "nolima-fixed": "NoLiMa directory, stand-alone target and identical prefix",
    "nolima": "main needle directory, host-line diagnostic only",
    "longmemeval": "cleaned S session array",
    "musique": "MuSiQue-Ans v1.0 dev JSONL",
    "locomoplus": "locomo_plus.json with sibling locomo10.json",
    "jsonl": "custom Case JSONL, see MEMORY_EVAL.md",
}
MENU = """Offline diagnostics · use ./memory-eval run NAME
  local         all five open probes at 16 and 256 records
  mqar          random bindings, or --data exported Zoology JSONL
  bridges       direct vs indirect cues and lexical decoys
  revisions     past, updated, unchanged and missing facts
  chains        two to four required records
  constraints   implicit preferences under a counterfactual edit
Additional inputs require --data PATH. Scores use the local retrieval protocol.
""" + "".join(f"  {key:14}{value}\n" for key, value in PUBLIC.items()) + """
Systems     notebook (default), newest, spaced, recent, random, empty, oracle, FILE.py
Readers     omitted for retrieval only, qwen or FILE.py
Guide       MEMORY_EVAL.md
"""


def cases(args):
    dataset = args.dataset
    if args.data is not None or dataset in PUBLIC:
        if not args.data or dataset not in (*PUBLIC, "mqar"):
            raise ValueError("check --data for this dataset with ./memory-eval list")
        if args.sizes or args.seeds:
            raise ValueError("--sizes and --seeds apply to generated probes only")
        if dataset == "public":
            if args.limit:
                raise ValueError("public runs all four datasets, use a named dataset for --limit")
            yield from public.cases(args.data.expanduser())
            return
        module = {"jsonl": "schema", "nolima-fixed": "nolima"}.get(dataset, dataset)
        loader = importlib.import_module("." + module, __package__)
        source = dataset + ("-import" if dataset == "mqar" else "")
        options = {"fixed": True} if dataset == "nolima-fixed" else {}
        for case in loader.load(args.data.expanduser(), **options):
            scale = len(case.records) if module in {"nolima", "schema", "mqar"} else "mixed"
            yield source, scale, case
    else:
        sizes = numbers(args.sizes or "16,256", 16)
        seeds = numbers(args.seeds or "610", 0)
        families = probes.FAMILIES if dataset == "local" else [dataset]
        for family in families:
            for size in sizes:
                for seed in seeds:
                    for case in probes.build(family, size, seed):
                        yield family, size, case


def numbers(raw, minimum):
    vals = [int(x) for x in raw.split(",")]
    if len(set(vals)) != len(vals) or min(vals) < minimum:
        raise ValueError(f"expected distinct integers >= {minimum}")
    return vals


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def fingerprint(files):
    h = sha256()
    for path in sorted(files):
        h.update(path.name.encode()+b"\0")
        h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


def run(args):
    if not 1 <= args.k <= 32 or args.limit is not None and args.limit < 1:
        raise ValueError("expected k in 1..32 and a positive case limit")
    names = args.system or ["notebook"]
    if len(names) != len(set(names)):
        raise ValueError("duplicate system")
    factories = {name: systems.system(name, args.random_seed) for name in names}
    reader = systems.reader(args.reader)
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
    histories, queries, inputs = [], [], []
    seen, answers = set(), {}
    for dataset, scale, case in islice(cases(args), args.limit):
        if (dataset, case.id) in seen:
            raise ValueError(f"duplicate case {case.id}")
        seen.add((dataset, case.id))
        inputs.append([dataset, scale, case.digest()])
        for name, factory in factories.items():
            history, rows = evaluate(case, dataset, scale, name, factory, reader, args.k)
            for row in rows:
                if answers.setdefault(name, "answer" in row) != ("answer" in row):
                    raise ValueError("inconsistent answer coverage, use null to abstain")
            histories.append(history)
            queries.extend(rows)
        if args.dataset == "public" and len(seen) % 250 == 0:
            print(f"Processed {len(seen)} histories · {dataset}", file=sys.stderr, flush=True)
    if not seen:
        raise ValueError("no cases selected")
    if args.limit and len(seen) != args.limit:
        raise ValueError(f"requested {args.limit} cases, found only {len(seen)}")
    status = git("status", "--porcelain")
    files = [*HERE.glob("*.py"), *HERE.parent.glob("reading_*.py"), ROOT / "memory-eval",
             HERE.parent / "memory_fetch.py", HERE.parent / "memory_reader.py"]
    report = dict(version=VERSION, cases=len(seen), k=args.k, reader=args.reader,
                  digest=sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest(),
                  argv=sys.argv[1:], python=platform.python_version(), platform=platform.platform(),
                  revision=git("rev-parse", "HEAD"), dirty=None if status is None else bool(status),
                  code_digest=fingerprint(files),
                  plugins={p: fingerprint([Path(p).expanduser()]) for p in names+[args.reader]
                           if p and p.endswith(".py")}, results=summarize(histories, queries))
    if args.reader == "qwen":
        from memory_fetch import REV
        report["model_revision"] = REV
    try:
        import resource
        report["process_maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:
        pass
    if args.out:
        save(args.out, report, histories, queries)
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print(markdown(report, brief=True))
        if args.out:
            print(f"\nSaved {args.out / 'report.md'}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Open associative memory evaluation. See MEMORY_EVAL.md.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="show probes, systems and public inputs")
    check = commands.add_parser("check", help="offline tests, no downloads or GPU")
    check.add_argument("--sources", type=Path, help="also verify the pinned input folder and all public cases")
    diff = commands.add_parser("compare", help="count gains and losses on matched saved outputs")
    diff.add_argument("folder", type=Path, help="saved run")
    diff.add_argument("baseline")
    diff.add_argument("candidate")
    diff.add_argument("--other", type=Path, help="use candidate from another matched run")
    diff.add_argument("--metric", choices=compare.METRICS, default="all")
    diff.add_argument("--json", action="store_true", help="include IDs for changed cases")
    p = commands.add_parser("run", help="evaluate on a shared chronological stream")
    p.add_argument("dataset", nargs="?", default="local", choices=("local", *probes.FAMILIES, *PUBLIC))
    p.add_argument("--data", type=Path, help="local public input or custom JSONL")
    p.add_argument("--sizes", help="comma-separated record counts, default 16,256")
    p.add_argument("--seeds", help="comma-separated generator seeds, default 610")
    p.add_argument("--random-seed", type=int, default=610, help="random retrieval control only")
    p.add_argument("--limit", type=int, help="exact number of cases from the start, across all groups")
    p.add_argument("-k", "--k", type=int, default=4, help="maximum distinct records per question (1..32)")
    p.add_argument("--system", action="append", help="system name or trusted Python file, repeat for paired runs")
    p.add_argument("--reader", help="optional answer function for retrieved evidence, qwen or trusted Python file")
    p.add_argument("--out", type=Path, help="new output directory for JSON, JSONL and Markdown")
    p.add_argument("--json", action="store_true", help="emit the full summary on stdout")
    args = parser.parse_args()
    if args.action == "list":
        print(MENU)
        return 0
    try:
        if args.action == "check":
            tests = unittest.defaultTestLoader.discover(str(HERE), top_level_dir=str(HERE.parent))
            if not unittest.TextTestRunner().run(tests).wasSuccessful():
                return 1
            if args.sources:
                public.check(args.sources.expanduser())
            return 0
        if args.action == "compare":
            data = compare.paired(args.folder, args.baseline, args.candidate, args.other, args.metric)
            if args.json:
                print(json.dumps(data))
            else:
                compare.show(data)
            return 0
        return run(args)
    except (OSError, ValueError, KeyError, ImportError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
