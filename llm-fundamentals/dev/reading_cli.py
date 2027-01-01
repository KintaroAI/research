"""Keep a searchable chronological notebook. Basic use needs only Python and SQLite."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sqlite3
import sys

from reading_assist import Assistant
from reading_timeline import Notebook
from reading_index import Library
from reading_context import context, citation_status


def actions(p,*,nested=False):
    child=p.add_subparsers(dest="action",required=True)
    if not nested:
        terminal=child.add_parser("console",help="run notebook commands interactively, keeping one reader loaded")
        terminal.add_argument("--read-only",action="store_true",help="prevent new observations and maintenance")
        terminal.add_argument("--model",default="/tmp/frozen590/Qwen2.5-3B-Instruct",help="pinned model folder")
        backup=child.add_parser("snapshot",help="save a checked copy to a new local file")
        backup.add_argument("destination",type=Path,help="unused SQLite filename")
        child.add_parser("verify",help="offline structural checks on the entire notebook")
        stream=child.add_parser("stream",help="read one JSON argument list per line, keeping the same reader loaded")
        stream.add_argument("--model",default="/tmp/frozen590/Qwen2.5-3B-Instruct",help="pinned model folder")
        init=child.add_parser("init",help="create a new database without replacing any existing one")
        init.add_argument("--pairs",action="store_true",help="also index pairs of words")
        init.add_argument("--ignore",nargs="+",metavar="NAME",help="exclude these terms from search and mask names for model ranking")
    fact=child.add_parser("fact",help="record a new version of a named fact")
    lookup=child.add_parser("lookup",help="read a named fact at the requested observation")
    history=child.add_parser("history",help="show previous versions of one fact, newest first")
    timeline=child.add_parser("timeline",help="see a page of passages and facts together in observation order")
    activities=child.add_parser("activities",help="browse activity labels in the last 256 passages")
    for ap in (fact,lookup,history):
        ap.add_argument("subject")
        ap.add_argument("field")
    fact.add_argument("value")
    note=child.add_parser("add",help="write an observation, using '-' to read standard input")
    note.add_argument("body")
    note.add_argument("--label",default="")
    for ap in (note,fact):
        ap.add_argument("--if-at",type=int,metavar="N",help="write only if the last observation is still N")
    status=child.add_parser("status",help="show passage, fact and note counts at a cutoff")
    child.add_parser("index",help="build or catch up a directory of word pairs")
    read=child.add_parser("open",help="show any original observation by number")
    read.add_argument("stamp",type=int)
    read.add_argument("--note",action="store_true",help="show the saved short note")
    query=child.add_parser("search",help="find passages by their most recent word matches")
    query.add_argument("cue")
    recent=child.add_parser("recent",help="show the latest passages")
    write=child.add_parser("summarize",help="save missing short notes with the frozen model")
    write.add_argument("--whole-batches",action="store_true",help="defer incomplete groups of 32 passages")
    write.add_argument("--limit",type=int,metavar="N",help="process at most N pending passages, oldest first")
    recall=child.add_parser("resume",help="select one passage for a returning fragment")
    recall.add_argument("cue",help="observed next fragment, not the answer")
    recall.add_argument("--mode",choices=["auto","book","newest","rescore","spaced","pairs_recent","pairs"],default="auto",
                        help="auto uses paired and spaced search if indexed. book ranks the last 256 passages of a label including zero overlaps")
    recall.add_argument("--rank",choices=["lexical","source","note"],default="lexical",
                        help="use the model to rank past text by how well it predicts the fragment")
    recall.add_argument("--reopen",type=int,default=0,metavar="N",
                        help="rerank the N strongest notes with the original passages")
    recall.add_argument("--pending",choices=["error","source"],default="error",
                        help="if notes are missing, optionally rank the whole shortlist by original text")
    recall.add_argument("--min-gap",type=float,metavar="LOSS",
                        help="request more evidence unless the two best final model losses differ by at least LOSS")
    recall.add_argument("--follow",metavar="FIELD",
                        help="look up a fact only for a name supported by both answers and the source")
    recall.add_argument("--question",help="prepare one message for a reasoning model after selecting evidence")
    recall.add_argument("--include",action="append",nargs=2,metavar=("SUBJECT","FIELD"),default=[],
                        help="include this fact when building a question, up to four facts in all")
    recall.add_argument("--draft",action="store_true",help="also draft a local, unverified response to --question")
    recall.add_argument("--read",choices=["source","note"],default="source")
    recall.add_argument("--names",nargs=2,metavar=("FIRST","SECOND"),
                        help="ask the model which name the selected passage mentioned")
    history.add_argument("-k",type=int,default=8,help="number of versions, at most 32")
    timeline.add_argument("-k",type=int,default=8,help="number of observations, at most 32")
    for ap in (read,query,recent,write,recall,lookup,status,activities,history,timeline):
        ap.add_argument("--at",type=int,help="last visible observation number")
    for ap in (query,recent,recall):
        ap.add_argument("--label",help="limit to this exact label (latest 32 passages, 256 with resume --mode book)")
        ap.add_argument("-k",type=int,default=16 if ap==recall else 4,help="number of passages, at most 32")
    for ap in (() if nested else (write,recall)):
        ap.add_argument("--model",default="/tmp/frozen590/Qwen2.5-3B-Instruct",help="pinned model folder")
    for ap in (read,recall):
        ap.add_argument("--writer",help="select an older note writer by its exact ID")


def run(store,args,assistant=None):
    db=Notebook(store)
    if args.action=="init":
        if args.pairs:
            db.index()
        return dict(created=str(args.file),at=db.clock)
    if args.action=="snapshot":
        from reading_integrity import snapshot
        return snapshot(store,args.destination)
    if args.action=="verify":
        from reading_integrity import verify
        return verify(store)
    if args.action=="status":
        return db.status(at=args.at)
    if args.action=="index":
        return db.index()
    if args.action=="add":
        body=sys.stdin.read(8193) if args.body=="-" else args.body
        return dict(added=db.append(body,args.label,if_at=args.if_at))
    if args.action=="fact":
        return dict(added=db.record(args.subject,args.field,args.value,if_at=args.if_at))
    if args.action=="timeline":
        return db.timeline(at=args.at,k=args.k)
    if args.action=="activities":
        return db.activities(at=args.at)
    if args.action=="history":
        return db.history(args.subject,args.field,at=args.at,k=args.k)
    if args.action=="lookup":
        at=db.cutoff(args.at)
        return dict(at=at,fact=db.lookup(args.subject,args.field,at=at))
    if args.action=="search":
        return db.search(args.cue,k=args.k,at=args.at,label=args.label)
    if args.action in ("summarize","resume"):
        assistant=assistant or Assistant(args.model)
        if args.action=="summarize":
            if args.limit is not None and args.limit < 1:
                raise ValueError("--limit must be at least one passage")
            return db.summarize(assistant.writer,assistant.generate,at=args.at,limit=args.limit,
                                whole_batches=args.whole_batches)
        options=dict(at=args.at,label=args.label,k=args.k,mode=args.mode,writer=args.writer,
                     rank=args.rank,read=args.read,score=assistant.score,names=args.names,
                     choose=assistant.choose,follow=args.follow,reopen=args.reopen,min_gap=args.min_gap,
                     pending=args.pending)
        if args.question is not None:
            return context(db,args.cue,args.question,include=args.include,
                           draft=assistant.draft if args.draft else None,**options)
        if args.draft or args.include:
            raise ValueError("--draft and --include need --question")
        return db.resume(args.cue,**options)
    if args.action=="open":
        return db.open(args.stamp,at=args.at,note=args.note,writer=args.writer)
    return db.recent(at=args.at,label=args.label,k=args.k)


def show_fact(row):
    if row is None:
        print("No matching fact at this time.")
    else:
        print("#"+str(row["stamp"]),row["subject"],"·",row["field"],"·",row["value"])


def render(result):
    if "created" in result:
        print("Created",result["created"])
    elif "added" in result:
        print("Saved #"+str(result["added"]))
    elif "indexed" in result:
        print("Indexed through",result["indexed"],"· added",result["added_pairs"],"word pairs")
    elif "history" in result or "activities" in result or "timeline" in result:
        print("Through observation",result["at"])
        if "timeline" in result:
            for row in result["timeline"]:
                if row["kind"]=="fact":
                    show_fact(row)
                else:
                    print("#"+str(row["stamp"]),json.dumps(row["label"],ensure_ascii=False),"·",row["body"])
        elif "history" in result:
            for row in result["history"]:
                show_fact(row)
            if not result["history"]:
                print("No matching fact at this time.")
        else:
            print("Passages in this window",result["scanned"])
            for entry in result["activities"]:
                print("#"+str(entry["last"]),json.dumps(entry["label"],ensure_ascii=False),
                      "·",entry["count"],"in this window")
        if result["next_at"] is not None:
            print("See earlier entries with --at",result["next_at"])
    elif "snapshot" in result:
        print("Saved",result["snapshot"],"through observation",result["at"],"·",result["bytes"],"bytes")
        print("SHA256",result["sha256"])
    elif result.get("verified"):
        print("Structure checked through observation",result["at"])
        print(result["passage_count"],"passages ·",result["fact_count"],"fact versions ·",
              result["notes"],"notes")
        print(result["postings"],"word postings ·",result["pairs"],"word pairs")
        print("Content accuracy and completeness require separate checks.")
    elif "passage_count" in result:
        print("Through observation",result["at"],"·",result["passage_count"],"passages ·",
              result["fact_count"],"fact versions")
        if result["paired"] is not None:
            print("Word pairs indexed for",result["paired"],"passages")
        for record in result["writers"]:
            print("Writer",record["writer"])
            print("Notes",record["ready"],"· last source #"+str(record["through"]),
                  "· pending",record["remaining"])
        if not result["writers"]:
            print("No saved notes for these passages.")
    elif "added_notes" in result:
        print("New notes",result["added_notes"],"· through",result.get("through",result["at"]))
        if "remaining" in result:
            print("Pending in this cutoff",result["remaining"])
        if result.get("batch_size") and result["remaining"] and not result["added_notes"]:
            print("Waiting for a complete group of",result["batch_size"],"and a sufficient limit.")
        print("Writer",result["writer"])
    else:
        print("Through observation",result["at"])
        if "fact" in result:
            show_fact(result["fact"])
            return
        if "trace" in result:
            trace=result["trace"]
            print(trace["mode"],"·",len(trace["candidates"]),"candidates ·",len(trace["hits"]),
                  "on shortlist · ranked by",result["rank"])
            if result.get("fallback")=="pending-notes":
                print("Some notes are pending. Ranked every shortlisted original.")
            if "reopened" in result:
                print("Reopened",", ".join("#"+str(x["stamp"]) for x in result["reopened"]))
            if "gap" in result:
                gap=result["gap"]
                if gap is None:
                    print("No second model score to compare.")
                else:
                    print(f"First to second gap · {gap:.4f} nats per token")
            if trace["mode"]=="book" and trace["hits"] and not trace["hits"][0]["matched"]:
                print("No shared terms. The shortlist is ordered by recency.")
        if "keys" in result:
            print("Search terms",", ".join(result["keys"]) or "(none)")
            print("Retrieved",len(result["candidates"]),"candidates in",result["reads"],"reads")
        if result.get("writer"):
            print("Writer",result["writer"])
        for row in result["passages"]:
            print("\n#"+str(row["stamp"]),row["label"])
            print(row["body"])
        if result.get("status")=="uncertain-source":
            print("No passage cleared the requested comparison. Try more words or a known label.")
        elif not result["passages"]:
            print("No matching passages.")
        if "proposals" in result:
            print("\nName from this passage",result["answer"] or result["status"])
        if "other_name_present" in result:
            print("The source or note also mentions",result["other_name_present"]+". Check the passage.")
        if "follow" in result:
            if result["follow"]["status"]=="skipped":
                print("Skipped the fact lookup because the name lacks support.")
            else:
                show_fact(result["follow"]["fact"])

        if "context" in result:
            packet=result["context"]
            if packet["status"]=="clarify":
                print("More evidence needed.",packet["request"])
            else:
                print("\nPrepared message ·",packet["bytes"],"bytes · observations",
                      ", ".join("#"+str(i) for i in packet["sources"]))
                print(packet["message"]["content"])
                if "draft" in packet:
                    draft=packet["draft"]
                    print("\nUnverified local draft")
                    print(draft["text"])
                    print(citation_status(packet["citations"]))
                    if not draft["ended"]:
                        print("Generation reached its limit.")


class LineParser(argparse.ArgumentParser):
    def __init__(self,*args,**kw):
        super().__init__(*args,**dict(kw,allow_abbrev=False))

    def error(self,message):
        raise ValueError(message)

    def exit(self,status=0,message=None):
        raise ValueError(message or "use command help outside the stream")


ERRORS=(OSError,ValueError,RuntimeError,ImportError,sqlite3.Error)


def session(db,model,source,sink):
    """One reader, no prompt carry-over and no database writes on searches."""
    parser=LineParser(prog="memory stream")
    actions(parser,nested=True)
    assistant=Assistant(model)
    for sequence,line in enumerate(source,1):
        try:
            tokens=json.loads(line)
            if not isinstance(tokens,list) or not tokens or not all(type(s) is str for s in tokens):
                raise ValueError("each command must be a JSON list of strings")
            for token in tokens:
                token.encode("utf-8")
            with redirect_stdout(sys.stderr):
                request=parser.parse_args(tokens)
                if request.action=="init" or request.action=="add" and request.body=="-":
                    raise ValueError("initialize before streaming and supply each passage in the list")
                result=run(db,request,assistant=assistant)
            payload=dict(line=sequence,ok=True,result=result)
        except ERRORS as exc:
            payload=dict(line=sequence,ok=False,error=str(exc))
        print(json.dumps(payload,ensure_ascii=False,allow_nan=False),file=sink,flush=True)


def console(db,assistant,*,readonly=False):
    """Read argument lines or pasted viewer requests. No shell, no commands from model output."""
    import shlex
    class ConsoleParser(LineParser):
        def exit(self,status=0,message=None):
            if status:
                super().exit(status,message)
            raise HelpPrinted()
    class HelpPrinted(Exception):
        pass

    parser=ConsoleParser(prog="memory")
    actions(parser,nested=True)
    print("Notebook console · "+("read only" if readonly else "writes saved immediately"))
    print("Try timeline, status, activities, or help resume. Type exit to close.")
    try:
        while True:
            try:
                line=input("memory> " if sys.stdin.isatty() else "").strip()
                if not line:
                    continue
                if line in ("exit","quit"):
                    return
                tokens=json.loads(line) if line.startswith("[") else shlex.split(line)
                if not isinstance(tokens,list) or not tokens or not all(isinstance(t,str) for t in tokens):
                    raise ValueError("enter a command or a JSON list of strings")
                for t in tokens:
                    t.encode("utf-8")
                if tokens[0]=="help":
                    tokens=tokens[1:]+["--help"]
                request=parser.parse_args(tokens)
                if request.action=="init" or (request.action=="add" and request.body=="-"):
                    raise ValueError("use an existing notebook and supply the passage on this line")
                if readonly and request.action in ("add","fact","index","summarize"):
                    raise ValueError("read-only notebook")
                with redirect_stdout(sys.stderr):
                    result=run(db,request,assistant=assistant)
                render(result)
            except HelpPrinted:
                continue
            except ERRORS as exc:
                print("Could not complete the command.",str(exc),file=sys.stderr)
    except (EOFError,KeyboardInterrupt):
        if sys.stdin.isatty():
            print()


def main(argv=None):
    argv=sys.argv[1:] if argv is None else argv
    if argv[:1]==["--demo"]:
        from reading_demo import main as demo
        return demo(argv[1:],console)
    p=argparse.ArgumentParser(description=__doc__,epilog="Try ./memory --demo or ./memory --demo --reader")
    p.add_argument("file",type=Path,help="local SQLite file")
    p.add_argument("--json",action="store_true",help="include retrieval details")
    actions(p)
    args=p.parse_args(argv)
    try:
        writable=args.action in ("init","add","fact","index","summarize","stream")
        if args.action=="console":
            if args.json:
                p.error("use stream for JSON output")
            writable=not args.read_only
        ignored=getattr(args,"ignore",None)
        if ignored and not all(s.isascii() and s.isalpha() and len(s)<=48 for s in ignored):
            raise ValueError("--ignore requires names of up to 48 ASCII letters")
        with Library(args.file,create=args.action=="init",readonly=not writable,ignored=ignored) as db:
            if args.action=="console":
                return console(db,Assistant(args.model),readonly=args.read_only)
            if args.action=="stream":
                return session(db,args.model,sys.stdin,sys.stdout)
            with redirect_stdout(sys.stderr):
                result=run(db,args)
        if args.json:
            print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        else:
            render(result)
    except ERRORS as e:
        p.error(str(e))


if __name__=="__main__":
    main()
