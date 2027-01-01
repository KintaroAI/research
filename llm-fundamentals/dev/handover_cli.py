"""Read/write a single journal from stdin. No network service or API key."""
import argparse
import json
import sys

from continuous import Journal
from handover_stream import answer, observe, TRANSFER, VISIT, CONTENTS


DEMO = """desk library
1 Alice gave the green box to Bob.
Alice is in Paris.
desk workshop
1 Bob received the green box from Jane.
The green box has contained the badge throughout.
desk library
2 Charlie took the green box from Bob.
Alice is in London.
The green box has contained the diamond throughout.
? diamond initial
? diamond middle
? diamond current
? diamond city
desk workshop
? badge current
? badge middle
desk library
1 Sam gave the green box to Bob.
? diamond initial
? diamond initial 7
"""


class Desk:
    def __init__(self, journal, model=None):
        self.store = journal
        self.model = model
        self.reader = None
        self.name = "here"

    def step(self, line):
        if line.startswith("desk "):
            name = line[5:].strip()
            if not name or len(name)>512:
                raise ValueError("supply a short activity name")
            self.name = name
            return dict(activity=name)
        if line.startswith("? "):
            parts = line.split()
            if len(parts) not in (3, 4):
                raise ValueError("? ITEM initial|middle|current|city [AS_OF]")
            _, item, role, *rest = parts
            at = int(rest[0]) if rest else self.store.clock
            result = answer(self.store, self.name, item, role, at)
            sources = [self.store.source(i) for t in result["trace"] for i in t["stamps"]]
            return dict(activity=self.name, item=item, role=role, at=at, **result,
                        evidence=[dict(stamp=f.stamp, source=f.text, writer=f.writer) for f in sources])
        step, text = None, line
        if line.startswith(("1 ", "2 ")):
            step, text = int(line[0]), line[2:]
        if step and TRANSFER.fullmatch(text):
            options = {}
            if self.model:
                from memory_reader import Reader
                from handovers import predict, WRITER
                from handover_cases import writer_question
                if self.reader is None:
                    self.reader = Reader(self.model)
                predictions = predict(self.reader,[writer_question(text, r) for r in ("before","after")])
                options = dict(roles=[p["answer"] for p in predictions], writer=WRITER)
            stamp = observe(self.store, self.name, text, step=step, **options)
        elif step is None and (VISIT.fullmatch(text) or CONTENTS.fullmatch(text)):
            stamp = observe(self.store, self.name, text)
        else:
            raise ValueError("expected a numbered transfer, contents report, city update, desk or question")
        fact = self.store.source(stamp)
        return dict(activity=self.name, stamp=stamp, source=fact.text, writer=fact.writer, saved=fact.value)


def show(result):
    if "status" in result:
        prefix = f"@{result['at']} {result['item']} · {result['role']}"
        print(prefix, "→", result["answer"] if result["status"]=="ok" else result["status"])
        for f in result["evidence"]:
            print(f"  #{f['stamp']} {f['source']} ({f['writer']})")
        if result["status"] != "ok":
            print("  Check", " / ".join(result["trace"][-1]["key"]))
    elif "stamp" in result:
        print(f"#{result['stamp']} {result['source']}", "→", " / ".join(result["saved"]))
    else:
        print(f"\n[{result['activity']}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=DEMO, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--journal", help="append-only JSONL file, replayed at startup")
    parser.add_argument("--read-only", action="store_true", help="reopen saved predictions without inference")
    parser.add_argument("--model", help="path to pinned local Qwen. Without it use a literal parser on new reports")
    parser.add_argument("--demo", action="store_true", help="use an empty journal and run the example")
    parser.add_argument("--json", action="store_true", help="one JSON result per line")
    args = parser.parse_args()
    if args.read_only and (not args.journal or args.model or args.demo):
        parser.error("--read-only requires a journal and neither --model nor --demo")
    with Journal(args.journal, readonly=args.read_only) as store:
        if args.demo and store.clock:
            parser.error("demo needs an empty journal")
        desk = Desk(store, args.model)
        source = DEMO.splitlines() if args.demo else sys.stdin
        for i,line in enumerate(source,1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                if args.read_only and not line.startswith(("? ", "desk ")):
                    raise ValueError("read-only journal")
                record = desk.step(line)
            except ValueError as e:
                if not sys.stdin.isatty() or args.demo:
                    raise SystemExit(f"line {i}: {e}") from e
                print(e, file=sys.stderr)
                continue
            if args.json:
                print(json.dumps(record,ensure_ascii=False), flush=True)
            else:
                show(record)
                sys.stdout.flush()
        store.sync()


if __name__ == "__main__":
    main()
