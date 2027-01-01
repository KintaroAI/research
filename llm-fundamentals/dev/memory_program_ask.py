"""Ask for a name or city at one of three points in a transfer history."""
import argparse
from contextlib import redirect_stdout
import json
import sys

from continuous import Journal
from memory_execute import execute
from memory_program_text import literal


def interpret(question,reader):
    if reader is None:
        return literal(question),{}
    from memory_program import parse
    (choices, log),=parse(reader,[question])
    agreed=choices[0] if choices[0]==choices[1] else None
    return agreed,dict(choices=choices,decision_words=[v["word"] for v in log],
                       positions=sum(v["width"] for v in log))


def respond(journal, reader, activity, item, question, at):
    program,details=interpret(question, reader)
    if program:
        result=execute(journal,activity,item,at,program)
    else:
        result=dict(status="uncertain-question",answer=None,proof=[],steps=[],visits=0)
    return dict(question=question,program=program,**details,**result,
                evidence=[journal.source(i).text for i in result["proof"]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("journal")
    p.add_argument("--desk",required=True)
    p.add_argument("--item",required=True)
    p.add_argument("--at",type=int)
    p.add_argument("--model",help="path to pinned Qwen, otherwise use the lexical baseline")
    p.add_argument("--json",action="store_true")
    p.add_argument("question",nargs="?")
    args=p.parse_args()
    with Journal(args.journal,readonly=True) as store:
        at=store.clock if args.at is None else args.at
        if at<0 or at>store.clock:
            p.error("time outside this journal")
        reader=None
        if args.model:
            with redirect_stdout(sys.stderr):
                from memory_reader import Reader
                reader=Reader(args.model)
        for text in ([args.question] if args.question else sys.stdin):
            if not text.strip():
                continue
            r=respond(store,reader,args.desk,args.item,text.strip(),at)
            if args.json:
                print(json.dumps(r,ensure_ascii=False),flush=True)
            else:
                print(r["question"])
                print(r["program"] or r.get("choices"),"→",r["answer"] or r["status"])
                for i,source in zip(r["proof"],r["evidence"]):
                    print(f"  #{i}",source)
                print(flush=True)


if __name__=="__main__":
    main()
