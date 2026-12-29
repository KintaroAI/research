"""Commands for checking setups, managing research budgets and reproducing comparisons."""

import argparse
import json
import subprocess
from pathlib import Path
import time

from . import campaign, runner, vision


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path, default=runner.DATA/"lab", help="campaign directory")
    commands = cli.add_subparsers(dest="cmd")
    commands.add_parser("page", help="write an offline queue with links to local evidence")
    q = commands.add_parser("queue", help="ranked hypotheses or one study's design")
    q.add_argument("id", nargs="?")
    commands.add_parser("check", help="validate the queue and run lab unit tests")
    b = commands.add_parser("benchmark", help="open learning and reuse fixture")
    b.add_argument("--seed", type=int, default=123)
    b.add_argument("--json", action="store_true")
    v = commands.add_parser("vision", help="check a paired-frame summary or V450/V451 regression")
    v.add_argument("--summary", type=Path)
    v.add_argument("--vision-sha256", help="expected checkpoint identifier")
    r = commands.add_parser("run", help="bounded CPU reproduction including preflight and audit")
    r.add_argument("study", choices=["reentry"])
    r.add_argument("--source", type=Path, default=runner.DATA/"llm-fundamentals/exp_00141")
    r.add_argument("--out", type=Path, required=True, help="new output directory")
    r.add_argument("--minutes", type=int, default=10)
    s = commands.add_parser("start", help="open an agent-directed campaign without launching jobs")
    s.add_argument("name")
    s.add_argument("--objective", required=True)
    s.add_argument("--success", required=True)
    s.add_argument("--minutes", type=int, required=True)
    s.add_argument("--limit", type=int, required=True)
    s.add_argument("--items", nargs="+", required=True, help="approved queue IDs in order")
    commands.add_parser("status", help="show progress and what to do next").add_argument("name")
    a = commands.add_parser("admit", help="check measurements against a study's locked setup")
    a.add_argument("name")
    a.add_argument("id")
    a.add_argument("--spec", type=Path, required=True)
    a.add_argument("--evidence", type=Path, required=True)
    f = commands.add_parser("finish", help="record an outcome, then reassess the remaining budget")
    f.add_argument("name")
    f.add_argument("id")
    f.add_argument("outcome", choices=["progress", "success", "negative", "inconclusive", "blocked"])
    f.add_argument("--finding", required=True)
    f.add_argument("--report", type=Path, required=True)
    return cli


def show_status(state):
    item, reason = campaign.next_item(state)
    left = max(0, state['deadline']-time.time())
    print(f"{state['name']} · {state['objective']}\nSuccess requires {state['success']}")
    print(f"{len(state['history'])}/{state['limit']} studies closed · {left/60:.1f} min left · {reason}")
    for row in state["history"]:
        print(f"  {row['id']} [{row['outcome']}] {row['finding']}")
    elapsed = {k: 0. for k in campaign.SHARES}
    for completed, entry in zip(state['queue'], state['history']):
        elapsed[completed["track"]] += (entry["ended"]-entry["started"])/60
    print("Recorded minutes / suggested share", " · ".join(
        f"{k} {elapsed[k]:.1f}/{state['minutes']*pct/100:.1f}" for k, pct in campaign.SHARES.items()))
    if state["active"]:
        print("Active", state["active"]["id"], "·", state['active']['preflight']['evidence_path'])
    if item:
        print("Next", item["id"], "·", item["prerequisite"])


def benchmark(args):
    from .benchmark import run
    result = run(args.seed)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"Open fixture v{result['version']} · seed {args.seed} · correct out of 32")
    print("predictor          new     retained   return   unseen    bytes   online ms")
    for name, data in result["results"].items():
        on, fr, cost = data['online'], data['frozen'], data['cost']

        def span(a, b):
            return f"{a['correct']:2}→{b['correct']:2}"

        print(f"{name:17} {span(on['new'][0],on['new'][-1])}     "
              f"{span(fr['before_absence']['old'],fr['before_return']['old'])}     "
              f"{span(on['return'][0],on['return'][-1])}     {fr['before_return']['unseen']['correct']:2}"
              f"     {cost['peak_checkpoint_bytes']:5}    {cost['online_ns']/1e6:7.3f}")
    print("Supplied order has the composition rule built in. See research_lab/BENCHMARK.md.")


def show_checks(report):
    print("PASS" if report["passed"] else "BLOCK", report["claim"])
    for row in report['checks']:
        if not row["passed"]:
            print(f"  {row['group']} · {row['metric']} = {row['value']} (n={row['count']}), "
                  f"need {row['op']} {row['limit']} with n >= {row['min_count']}")
    if 'vision' in report and isinstance(report['vision'], dict):
        show_checks(report['vision'])


def dispatch(args):
    cmd = args.cmd
    if cmd in (None, 'queue'):
        items = campaign.queue()
        if getattr(args, 'id', None):
            for k, v in items[args.id].items():
                print(k.upper(), '·', v if isinstance(v, str) else ' '.join(v))
        else:
            for i, (key, item) in enumerate(items.items(), 1):
                print(f"{i}  {key:18} {item['title']}  [{' '.join(item['evidence'])}]")
            print("Proposed studies. See ./lab queue ID or LAB.md.")
    elif cmd == "page":
        from .page import render
        print(render(args.home))
    elif cmd == "check":
        print(f"Validated {len(campaign.queue())} queue entries and their reports.")
        subprocess.run(["python3", "-B", "-m", "unittest", "discover", "-s", "research_lab"],
                       cwd=runner.ROOT, check=True)
    elif cmd == "benchmark":
        benchmark(args)
    elif cmd == "vision":
        if bool(args.summary) != bool(args.vision_sha256):
            raise ValueError("provide both --summary and --vision-sha256, or neither for regression")
        if args.summary:
            report = vision.read(args.summary, args.vision_sha256)
            show_checks(report)
            if not report['passed']:
                raise SystemExit(1)
        else:
            for name, report in vision.regression(runner.DATA):
                print(name, "passed" if report['passed'] else "blocked", "as expected")
                for row in report['checks']:
                    if '/' not in row['group']:
                        print(' ', row['group'], round(row['value']*row['count']), '/', row['count'])
    elif cmd == 'run':
        if args.minutes < 1:
            raise ValueError("positive minutes required")
        report = runner.reentry(args.source, args.out, args.minutes*60)
        print('Verified', report['checks'], args.out/'001_reentry/comparison.html')
    elif cmd == 'start':
        show_status(campaign.start(args.home, args.name, args.objective, args.success,
                                   args.minutes, args.limit, args.items))
    elif cmd == 'status':
        path = args.home / campaign.slug(args.name) / 'state.json'
        show_status(json.loads(path.read_text()))
    else:
        with campaign.locked(args.home, args.name) as state:
            if cmd == 'admit':
                report = campaign.admit(state, args.id, args.spec, args.evidence)
                show_checks(report)
            else:
                campaign.finish(state, args.id, args.outcome, args.finding, args.report)
        show_status(state)
        if cmd == 'admit' and not report['passed']:
            raise SystemExit(1)


def main():
    cli = parser()
    try:
        dispatch(cli.parse_args())
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
