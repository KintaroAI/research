"""Ask about one item in a saved journal. No benchmark labels or sidecars."""
import argparse
import json
import sys

from continuous import Journal
from memory_policy import Request, Browsing, response_prompt, caption


def ask(reader, journal, request):
    from memory_choices import route, evaluate
    cursor = Browsing(journal,request)
    choices, = route(reader,[cursor],False)
    final = response_prompt(request.question,cursor.hits)
    token, = evaluate(reader,[final])
    return dict(answer=token["answer"] or None, tied=not token["answer"],
                choice_tie=any(c["action"] is None for c in choices),
                evidence=[dict(h.trace(),summary=caption(h),
                               sources=[journal.source(j).text for j in h.stamps]) for h in cursor.hits],
                choices=choices, prompt=final, positions=sum(c["width"] for c in choices)+token["width"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("journal",help="a saved transfer journal")
    p.add_argument("--model",default="/tmp/frozen590/Qwen2.5-3B-Instruct")
    p.add_argument("--desk",required=True,help="activity name")
    p.add_argument("--item",required=True)
    p.add_argument("--at",type=int,help="latest observation allowed, inclusive")
    p.add_argument("--json",action="store_true")
    p.add_argument("question",nargs="?",help="one question or read questions from stdin")
    args = p.parse_args()
    from contextlib import redirect_stdout
    from memory_reader import Reader
    with Journal(args.journal,readonly=True) as store:
        at = store.clock if args.at is None else args.at
        store.read((args.desk,"contains",args.item),at)
        with redirect_stdout(sys.stderr):
            reader = Reader(args.model)
        for question in [args.question] if args.question else sys.stdin:
            if not question.strip():
                continue
            with redirect_stdout(sys.stderr):
                result = ask(reader,store,Request(args.desk,args.item,question.strip(),at))
            if args.json:
                print(json.dumps(result,ensure_ascii=False),flush=True)
            else:
                print(question.strip())
                for e in result["evidence"]:
                    print(e["stamps"], e["summary"])
                print("Answer", result["answer"], "·", result["positions"], "input positions")
                if result["choice_tie"]:
                    print("The model tied on an operation and stopped.")
                print(flush=True)


if __name__=="__main__":
    main()
