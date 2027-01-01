"""Keep a single searchable chronological notebook. No model or network required."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys

from reading_index import Library


def actions(p):
    child=p.add_subparsers(dest="action",required=True)
    child.add_parser("init",help="create a new database without replacing any existing one")
    note=child.add_parser("add",help="write an observation, using '-' to read standard input")
    note.add_argument("body")
    note.add_argument("--label",default="")
    read=child.add_parser("open",help="show an original passage by number")
    read.add_argument("stamp",type=int)
    query=child.add_parser("search",help="search the words in a fragment or question")
    query.add_argument("cue")
    recent=child.add_parser("recent",help="show the latest passages")
    for ap in (read,query,recent):
        ap.add_argument("--at",type=int,help="last visible observation number")
    for ap in (query,recent):
        ap.add_argument("--label",help="limit to the 32 latest entries under this exact label")
        ap.add_argument("-k",type=int,default=4,help="number of passages to show, at most 32")


def run(db,args):
    if args.action=="init":
        return dict(created=str(args.file),at=db.clock)
    if args.action=="add":
        body=sys.stdin.read(8193) if args.body=="-" else args.body
        return dict(added=db.append(body,args.label))
    at=db.cutoff(args.at)
    if args.action=="search":
        r=db.search(args.cue,k=args.k,at=at,label=args.label)
        return dict(r,passages=[db.read(hit["stamp"],at) for hit in r["hits"]])
    stamps=[args.stamp] if args.action=="open" else db.recent(args.k,at,args.label)
    return dict(at=at,passages=[db.read(i,at) for i in stamps])


def render(result):
    if "created" in result:
        print("Created",result["created"])
    elif "added" in result:
        print("Saved #"+str(result["added"]))
    else:
        print("Through observation",result["at"])
        if "keys" in result:
            print("Search terms",", ".join(result["keys"]) or "(none)")
            print("Retrieved",len(result["candidates"]),"candidates in",result["reads"],"reads")
        for row in result["passages"]:
            print("\n#"+str(row["stamp"]),row["label"])
            print(row["body"])
        if not result["passages"]:
            print("No matching passages.")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path,help="local SQLite file")
    p.add_argument("--json",action="store_true",help="include retrieval details")
    actions(p)
    args=p.parse_args(argv)
    try:
        with Library(args.file,create=args.action=="init",readonly=args.action not in ("init","add")) as db:
            result=run(db,args)
        if args.json:
            print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        else:
            render(result)
    except (OSError,ValueError,sqlite3.Error) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
