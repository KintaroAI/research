"""Keep a searchable chronological notebook. Basic use needs only Python and SQLite."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sqlite3
import sys

from reading_assist import Assistant
from reading_book import append,enable,resume,saved,summarize
from reading_index import Library


def actions(p):
    child=p.add_subparsers(dest="action",required=True)
    init=child.add_parser("init",help="create a new database without replacing any existing one")
    init.add_argument("--pairs",action="store_true",help="also index pairs of words")
    note=child.add_parser("add",help="write an observation, using '-' to read standard input")
    note.add_argument("body")
    note.add_argument("--label",default="")
    child.add_parser("index",help="build or catch up a directory of word pairs")
    read=child.add_parser("open",help="show an original passage by number")
    read.add_argument("stamp",type=int)
    read.add_argument("--note",action="store_true",help="show the saved short note")
    query=child.add_parser("search",help="find passages by their most recent word matches")
    query.add_argument("cue")
    recent=child.add_parser("recent",help="show the latest passages")
    write=child.add_parser("summarize",help="save missing short notes with the frozen model")
    recall=child.add_parser("resume",help="select one passage for a returning fragment")
    recall.add_argument("cue",help="observed next fragment, not the answer")
    recall.add_argument("--mode",choices=["auto","newest","rescore","spaced","pairs_recent","pairs"],default="auto",
                        help="auto uses paired and spaced search if indexed")
    recall.add_argument("--rank",choices=["lexical","source","note"],default="lexical",
                        help="use the model to rank past text by how well it predicts the fragment")
    recall.add_argument("--read",choices=["source","note"],default="source")
    recall.add_argument("--names",nargs=2,metavar=("FIRST","SECOND"),
                        help="ask the model which name the selected passage mentioned")
    for ap in (read,query,recent,write,recall):
        ap.add_argument("--at",type=int,help="last visible observation number")
    for ap in (query,recent,recall):
        ap.add_argument("--label",help="limit to the 32 latest entries under this exact label")
        ap.add_argument("-k",type=int,default=16 if ap==recall else 4,help="number of passages, at most 32")
    for ap in (write,recall):
        ap.add_argument("--model",default="/tmp/frozen590/Qwen2.5-3B-Instruct",help="pinned model folder")
    for ap in (read,recall):
        ap.add_argument("--writer",help="select an older note writer by its exact ID")


def run(db,args):
    if args.action=="init":
        if args.pairs:
            enable(db)
        return dict(created=str(args.file),at=db.clock)
    if args.action=="index":
        return enable(db)
    if args.action=="add":
        body=sys.stdin.read(8193) if args.body=="-" else args.body
        return dict(added=append(db,body,args.label))
    at=db.cutoff(args.at)
    if args.action=="search":
        r=db.search(args.cue,k=args.k,at=at,label=args.label)
        return dict(r,passages=[db.read(hit["stamp"],at) for hit in r["hits"]])
    if args.action in ("summarize","resume"):
        assistant=Assistant(args.model)
        if args.action=="summarize":
            return summarize(db,assistant.writer,assistant.generate,at=at)
        return resume(db,args.cue,at=at,label=args.label,k=args.k,mode=args.mode,
                      writer=args.writer,rank=args.rank,read=args.read,score=assistant.score,
                      names=args.names,choose=assistant.choose)
    if args.action=="open" and args.writer and not args.note:
        raise ValueError("--writer requires --note when opening a passage")
    if args.action=="open" and args.note:
        note=saved(db,args.stamp,at=at,writer=args.writer)
        return dict(at=at,writer=note["writer"],passages=[
            dict(stamp=args.stamp,label="short note",body=note["text"])])
    stamps=[args.stamp] if args.action=="open" else db.recent(args.k,at,args.label)
    return dict(at=at,passages=[db.read(i,at) for i in stamps])


def render(result):
    if "created" in result:
        print("Created",result["created"])
    elif "added" in result:
        print("Saved #"+str(result["added"]))
    elif "indexed" in result:
        print("Indexed through",result["indexed"],"· added",result["added_pairs"],"word pairs")
    elif "added_notes" in result:
        print("New notes",result["added_notes"],"· through",result["at"])
        print("Writer",result["writer"])
    else:
        print("Through observation",result["at"])
        if "trace" in result:
            trace=result["trace"]
            print(trace["mode"],"·",len(trace["candidates"]),"candidates ·",len(trace["hits"]),
                  "on shortlist · ranked by",result["rank"])
        if "keys" in result:
            print("Search terms",", ".join(result["keys"]) or "(none)")
            print("Retrieved",len(result["candidates"]),"candidates in",result["reads"],"reads")
        if result.get("writer"):
            print("Writer",result["writer"])
        for row in result["passages"]:
            print("\n#"+str(row["stamp"]),row["label"])
            print(row["body"])
        if not result["passages"]:
            print("No matching passages.")
        if "proposals" in result:
            print("\nName from this passage",result["answer"] or result["status"])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path,help="local SQLite file")
    p.add_argument("--json",action="store_true",help="include retrieval details")
    actions(p)
    args=p.parse_args(argv)
    try:
        writable=args.action in ("init","add","index","summarize")
        with Library(args.file,create=args.action=="init",readonly=not writable) as db:
            with redirect_stdout(sys.stderr):
                result=run(db,args)
        if args.json:
            print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        else:
            render(result)
    except (OSError,ValueError,RuntimeError,ImportError,sqlite3.Error) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
