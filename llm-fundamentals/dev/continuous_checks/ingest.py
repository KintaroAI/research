"""Tagged CPU release check. No notes or GPU.

In this folder, use python3 -u ingest.py /absolute/path/to/kit/memory /local/temporary/dir
It creates a new notebook under that scratch dir then discards the working copy.
The recorded pass used a deadline argument in seconds for the stream of writes alone.
"""
from contextlib import closing
from pathlib import Path
from locations import measurements
import argparse, hashlib, json, os, shutil, sqlite3, subprocess, sys, tempfile, time

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def compare(new,old):
    rows={}
    with closing(sqlite3.connect(new.resolve().as_uri()+"?mode=ro",uri=True)) as a, \
         closing(sqlite3.connect(old.resolve().as_uri()+"?mode=ro",uri=True)) as b:
        for table,order in [('configuration','version'),('facts','stamp'),('events','stamp'),
                            ('postings','term,stamp'),('pair_state','version'),('pairs','term,stamp')]:
            sql=f"SELECT * FROM {table} ORDER BY {order}"
            x,y=a.execute(sql),b.execute(sql)
            n=0
            while True:
                block=x.fetchmany(8192)
                assert block==y.fetchmany(8192),(table,n)
                if not block:break
                n+=len(block)
            rows[table]=n
            print(table,n,"equal")
    return rows

def run(cli,folder,limit):
    start=time.monotonic()
    root=measurements()/"run"
    db=folder/"import.db"
    reference=folder/"reference.db"
    shutil.copyfile(root/"notebook.db",reference)
    assert sha(reference)==sha(root/"notebook.db")
    conn=sqlite3.connect(reference.resolve().as_uri()+"?mode=ro",uri=True)
    ignored=json.loads(conn.execute("SELECT ignored FROM configuration").fetchone()[0])
    conn.close()
    facts={x["time"]:x for x in map(json.loads,(root/"visits.jsonl").read_text().splitlines())}
    docs=[json.loads(line) for line in (root/"docs.jsonl").read_text().splitlines()]
    n=len(docs)+len(facts)
    assert n==65568
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH="",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1")
    def single(*args):
        return json.loads(subprocess.check_output([cli,db,"--json",*args],env=env,cwd=folder))
    assert single("init","--ignore",*ignored)["at"]==0
    passages=iter(docs)
    previous=cmd=None
    pos=blocked=0
    checks=[]
    begin=time.monotonic()
    for final in (1,16,4096,16400,16416,32768,49152,n):
        with subprocess.Popen([cli,db,"stream","--model",folder/"absent"],text=True,stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,env=env,cwd=folder) as proc:
            def request(args,stale=False):
                print(json.dumps(args),file=proc.stdin,flush=True)
                rec=json.loads(proc.stdout.readline())
                if stale:
                    assert not rec["ok"] and f"found #{pos}." in rec["error"],rec
                    return
                assert rec["ok"],(pos,rec)
                return rec["result"]
            try:
                if cmd:
                    request(cmd,True)
                    blocked+=1
                    assert request(["timeline","-k","1"])["timeline"]==[previous]
                assert request(["status"])["at"]==pos
                while pos<final:
                    stamp=pos+1
                    if stamp in facts:
                        x=facts[stamp]
                        cmd=["fact",x["name"],"city",x["city"],"--if-at",str(pos)]
                        previous=dict(kind="fact",stamp=stamp,subject=x["name"],field="city",value=x["city"])
                    else:
                        x=next(passages)
                        cmd=["add","--label",x["label"],"--if-at",str(pos),"--",x["body"]]
                        previous=dict(kind="passage",stamp=stamp,label=x["label"],body=x["body"])
                    assert request(cmd)=={"added":stamp}
                    pos=stamp
                    if pos%1024==0:
                        seconds=time.monotonic()-begin
                        print("through",pos,"elapsed",round(seconds,1),"projected writes",int(seconds*n/pos))
                        if limit and (seconds>limit or pos>=4096 and seconds*n/pos>limit*1.15):
                            raise TimeoutError("input stream exceeds the time allowance on this filesystem")
                state=request(["status"])
                assert state["at"]==pos and not state["writers"]
                assert request(["timeline","-k","1"])["timeline"]==[previous]
                for v in facts.values():
                    if v["time"]<=pos:
                        actual=request(["lookup",v["name"],"city","--at",str(v["time"])])
                        assert actual["fact"]==dict(stamp=v["time"],subject=v["name"],field="city",value=v["city"])
                checks.append(state)
                print("through",final,"checked and closing")
            finally:
                proc.stdin.close()
            assert proc.wait(timeout=15)==0
    assert pos==n and next(passages,None) is None
    t1=time.monotonic()
    assert single("index")["indexed"]==n
    t2=time.monotonic()
    integrity=single("verify")
    assert integrity["at"]==n and integrity["notes"]==0
    assert single("index")["added_pairs"]==0
    rows=compare(db,reference)
    print(json.dumps(dict(processes=len(checks),stale_retries_blocked=blocked,cutoffs=checks,
                          seconds=time.monotonic()-start,write_seconds=t1-begin,index_seconds=t2-t1,
                          refs=sha(reference),database=sha(db),bytes=db.stat().st_size,
                          command=sha(cli),integrity=integrity,equal=rows),indent=2))

if __name__=="__main__":
    if not __debug__:raise ValueError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("cli",type=Path)
    p.add_argument("scratch",type=Path)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    with tempfile.TemporaryDirectory(dir=a.scratch) as tmp:
        run(a.cli.resolve(),Path(tmp).resolve(),a.limit)
