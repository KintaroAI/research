"""A self-contained example. No user notebook is opened and no writes are retained."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from reading_assist import Assistant
from reading_context import context, citation_status
from reading_index import Library
from reading_timeline import Notebook

CLUE = "The boat rocked gently on the lake as the fishing line began to move."
QUESTION = "Who set off in the fishing boat, and which city is that person visiting now?"


def example(folder, assistant=None):
    path = Path(folder)/"example.db"
    events = []
    def add(book, text, label):
        events.append(dict(at=book.append(text,label),label=label,text=text))
    def visit(book,who,city):
        events.append(dict(at=book.record(who,"city",city),label="city",text=who+" is in "+city+"."))
    if assistant:
        extra = dict(names=["Lily","Lucy"],follow="city",rank="note",reopen=4,score=assistant.score,
                     choose=assistant.choose,draft=assistant.draft)
    else:
        extra = dict(include=[("Lily","city")])
    def read(book,at=None):
        return context(book,CLUE,QUESTION,label="reading",mode="book",at=at,**extra)
    with Library(path,create=True,ignored=("Lily","Lucy")) as db:
        book = Notebook(db)
        add(book, "Lily and her father set off in their little fishing boat. They wanted to try their luck on the lake before sunrise.", "reading")
        visit(book,"Lily","Boston")
        add(book,"Bring home lemons from the market for tea.","errands")
        add(book,"Lucy caught a yellow butterfly in a net. She opened her hands and watched it fly past the pond.","reading")
        visit(book,"Lucy","Paris")
        if assistant:
            book.summarize(assistant.writer,assistant.generate)
        before = read(book)
        visit(book,"Lily","Chicago")
        after = read(book)
        missing = context(book,CLUE,QUESTION,at=1,include=[("Lily","city")])
    with Library(path,readonly=True) as db:
        book = Notebook(db)
        reopened = read(book,at=5)
        # A generation can vary with the device. Compare the evidence handed to the model.
        def evidence(r):
            return {k:v for k,v in r["context"].items() if k not in ("draft","citations")}
        return dict(events=events,cue=CLUE,question=QUESTION,reader=bool(assistant),before=before,
                    after=after,missing=missing,restored=evidence(before)==evidence(reopened),
                    writes=book.clock)


def main(argv,console):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader",action="store_true",help="also run the local frozen reader on GPU 0")
    p.add_argument("--model",default="/tmp/frozen590/Qwen2.5-3B-Instruct")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--json",action="store_true")
    mode.add_argument("--console",action="store_true",help="try commands in the disposable demo notebook")
    args = p.parse_args(argv)
    with TemporaryDirectory() as t:
        assistant = Assistant(args.model)
        data = example(t,assistant if args.reader else None)
        display(args,data)
        if args.console:
            print("This notebook will be discarded on exit.")
            print("Try history Lily city or lookup Lily city --at 5")
            print('Try resume "The fishing boat was on the lake." --label reading --include Lily city --question "Where is Lily now?"')
            with Library(Path(t)/"example.db") as db:
                console(db,assistant)


def display(args,data):
    if args.json:
        print(json.dumps(data,ensure_ascii=False))
        return
    print("One notebook · two activities · six observations")
    for e in data["events"]:
        print("#%d  %-8s  %s"%(e["at"],e["label"],e["text"]))
    print("\nReturning fragment\n"+data["cue"])
    print("\n"+data["question"])
    if args.reader:
        print("The model chooses between Lily and Lucy in both orders. Drafts are unverified.")
    else:
        print("CPU example. We supply Lily as the lookup key. Add --reader to infer the name.")
    for name in ("before","after","missing"):
        result = data[name]
        packet = result["context"]
        label = "At #"+str(result["at"])
        if packet["status"]=="clarify":
            print(label,"·",packet["request"])
            continue
        evidence = json.loads(packet["message"]["content"].split("\n",1)[1])["observations"]
        fact, = evidence["facts"]
        print(label,"·",fact["subject"],"→",fact["value"],"· sources",
              ", ".join("#"+str(i) for i in packet["sources"]))
        if "draft" in packet:
            print("Draft",packet["draft"]["text"])
            print(citation_status(packet["citations"]))
    print("After restart · same earlier context",data["restored"],"· saved observations",data["writes"])
