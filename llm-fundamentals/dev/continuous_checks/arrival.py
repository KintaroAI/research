"""Software acceptance check using the archived reader, without scoring new examples.

Use the pinned virtual environment. Pass paths to the extracted memory command,
the tagged source tree and the model. Run once per split, pilot then run.
Work on temporary private copies. Never modify a published database.
"""
from contextlib import closing
import json,os,select,shutil,sqlite3,subprocess,sys,tempfile,time
from pathlib import Path
from locations import measurements
from ingest import sha

class Client:
    def __init__(self,cli,db,model,reader):
        env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",
                   CUDA_VISIBLE_DEVICES="0" if reader else "",HF_HUB_DISABLE_PROGRESS_BARS="1",
                   OMP_NUM_THREADS="3",TOKENIZERS_PARALLELISM="false",
                   PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"])
        self.proc=subprocess.Popen([cli,db,"stream","--model",model if reader else db.parent/"missing"],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=db.parent,env=env,text=True)
        self.sent=self.read=0
    def send(self,cmd):
        assert self.read==self.sent
        print(json.dumps(cmd),file=self.proc.stdin,flush=True)
        self.sent+=1
    def waiting(self):
        return not select.select([self.proc.stdout],[],[],0)[0]
    def receive(self):
        self.read+=1
        x=json.loads(self.proc.stdout.readline())
        assert x["line"]==self.read and x["ok"],x
        return x["result"]
    def run(self,cmd):
        self.send(cmd)
        return self.receive()
    def __enter__(self):return self
    def __exit__(self,*unused):
        self.proc.stdin.close()
        self.proc.stdout.close()
        assert self.proc.wait(timeout=90)==0

def load(file):
    return [json.loads(row) for row in file.open()]

def early_copy(ref,db,first):
    # Reconstruct only the initial prefix of a temporary copy. Preserve issued notes.
    assert ref!=db and not db.exists()
    shutil.copyfile(ref,db)
    with closing(sqlite3.connect(db)) as c:
        with c:
            for table in ("notes","postings","pairs","events"):
                c.execute(f"DELETE FROM {table} WHERE stamp>?",(first,))
            c.execute("DELETE FROM facts WHERE stamp>?",(first+16,))
            c.execute("UPDATE pair_state SET last=?",(first,))
    return first+16

def current(row,at,visit=None):
    x=dict(row["output"])
    x.update(at=at,trace=dict(x["trace"],at=at))
    if visit is not None:
        x["follow"]=dict(field="city",status="found",fact=dict(stamp=visit["time"],
                       subject=visit["name"],field="city",value=visit["city"]))
    return x

def check(cli,source,model,split,out):
    sys.path.insert(0,str(source/"llm-fundamentals/dev"))
    from pickup_writer import join
    root=measurements()/split
    requests=load(root/"restore/saved/live.jsonl")
    visits=load(root/"visits.jsonl")
    docs=load(root/"docs.jsonl")
    first=len(docs)//4
    extra=32 if split=="pilot" else 256
    assert len(requests)==(24 if split=="pilot" else 384)
    assert len(visits)==32
    by_name={}
    for row in requests:
        assert row["stage"]=="early"
        by_name.setdefault(row["output"]["answer"],row)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/"arrival.db"
        ref=Path(tmp)/"original.db"
        original=root/"writer/incremental.db"
        shutil.copyfile(original,ref)
        pin=sha(ref)
        assert pin==sha(original)
        initial=at=early_copy(ref,db,first)
        def audit():
            result=json.loads(subprocess.check_output([cli,db,"--json","verify"],cwd=tmp))
            assert result["verified"] and result["at"]==at
            return result
        assert audit()["notes"]==first
        print("Checked prefix",at,flush=True)
        records=[]
        overlapped=0
        with Client(cli,db,model,False) as cpu,Client(cli,db,model,True) as gpu:
            assert cpu.run(["status"])["at"]==initial
            warm=requests[0]
            assert gpu.run(warm["command"])==warm["output"]
            for v in visits[16:]:
                assert v["time"]==at+1
                row=by_name.get(v["name"])
                if row:
                    # Remove the explicit cutoff. Ask the live command to choose it.
                    cmd=row["command"].copy()
                    j=cmd.index("--at")
                    assert cmd[j+1]==str(initial)
                    del cmd[j:j+2]
                    t=time.monotonic()
                    gpu.send(cmd)
                    time.sleep(.09)
                assert cpu.run(["fact",v["name"],"city",v["city"],"--if-at",str(at)])==dict(added=at+1)
                if row:
                    outstanding=gpu.waiting()
                    ack=time.monotonic()-t
                    earlier=gpu.receive()
                    elapsed=time.monotonic()-t
                    assert earlier==current(row,at),(v,earlier["at"],at)
                    later=gpu.run(cmd)
                    assert later==current(row,at+1,v)
                    records.append(dict(request=row["i"],name=v["name"],prior=earlier["follow"]["fact"],
                                        new=later["follow"]["fact"],before=at,after=at+1,
                                        outstanding=outstanding,commit=ack,response=elapsed))
                at+=1
            print("Checked current visits",len(records),"pending at update",sum(x["outstanding"] for x in records),flush=True)
            def append(j,at):
                row=docs[first+j]
                assert cpu.run(["add","--if-at",str(at),"--label",row["label"],"--",row["body"]])==dict(added=at+1)
                return at+1
            for j,row in enumerate(requests):
                gpu.send(row["command"])
                if j<extra:
                    time.sleep(.06)
                    at=append(j,at)
                    overlapped+=int(gpu.waiting())
                assert gpu.receive()==row["output"],row["i"]
                if (j+1)%64==0:print("Replayed",j+1,"through",at,flush=True)
            for j in range(len(requests),extra):
                at=append(j,at)
            initial_status=cpu.run(["status"])
            assert initial_status["at"]==at and initial_status["writers"][0]["remaining"]==extra
            added=gpu.run(["summarize","--whole-batches"])
            assert added["remaining"]==0 and added["added_notes"]==extra
            assert cpu.run(["status"])["at"]==at
        checks=audit()
        assert checks["notes"]==first+extra
        matched=join(db,ref,first+extra,out)
        assert matched["different_passages"]==0 and pin==sha(original)
        report=dict(versions=records,overlap=overlapped,replayed=len(requests),
                    from_at=initial,through_at=at,verified=checks,equal=matched,seconds=time.monotonic()-start)
        (out/"arrival.json").write_text(json.dumps(report,indent=2)+"\n")
        assert records and all(r["outstanding"] for r in records)
        assert overlapped>0
        if split=="run":assert len(records)==16
        print("Passed",split,report["replayed"],"fixed responses,",overlapped,
              "passages committed while request outstanding, compared",checks["at"],"records",flush=True)

if __name__=="__main__":
    if not __debug__:raise ValueError("assertions required")
    cli,source,model,split,dest=sys.argv[1:]
    assert split in ("pilot","run")
    out=Path(dest).resolve()
    out.mkdir()
    check(*[Path(x).resolve() for x in (cli,source,model)],split,out)
