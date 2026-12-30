"""Verify the source named in each archive and package the tested offline guide."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo
from site_core import HERE,require,read,checked
from overview import CARDS,home

ROOT=HERE.parents[2]


def git(*args):
    return subprocess.check_output(['git','-C',ROOT,*args])


@lru_cache(None)
def git_digest(blob):
    return sha256(git('cat-file','blob',blob)).hexdigest()


def archive(path,files):
    dest=path.with_suffix('.part')
    with ZipFile(dest,'w') as z:
        for name,content in sorted(files.items()):
            info=ZipInfo(name,(2026,12,30,0,0,0))
            info.external_attr=0o100644<<16
            z.writestr(info,content,compress_type=ZIP_DEFLATED,compresslevel=8)
    with ZipFile(dest) as z:
        require(z.testzip() is None and set(z.namelist())==set(files),'Invalid ZIP directory')
        for name,content in files.items():
            require(z.read(name)==content,'Corrupt entry '+name)
    dest.replace(path)


def provenance(repo,row,logs):
    key=row['id']
    n=int(key.removeprefix('F'))
    rev=row['commit']
    require(git('rev-parse',row['tag']+'^{commit}').decode().strip()==rev,key+' tag changed')
    data=checked(repo/row['file'],row['sha256'])
    config=read(data.parent/'setup.json')
    if n!=372:
        checked(data.parent/'scores.json',row['sha256'])
        checked(data.parent/'setup.json',read(data)['setup'])
    require(config['code'],key+' code missing')
    entries={}
    for line in git('ls-tree','-r',rev,'llm-fundamentals').decode().splitlines():
        attrs,name=line.split('\t',1)
        entries[name]=attrs.split()[-1]
    code={}
    for mod,pin in config['code'].items():
        name='llm-fundamentals/dev/'+mod+'.py'
        require(name in entries and git_digest(entries[name])==pin,key+' wrong source '+name)
        code[name]=pin
    prefix=f'llm-fundamentals/{n:05d}-'
    folders={k.split('/')[1] for k in entries if k.startswith(prefix)}
    folder,=folders
    stem=f'llm-fundamentals/tasks/{n-12:05d}-'+folder[6:]
    spec=stem+'.json'
    require(git_digest(entries[spec])==config['spec_sha256'],key+' wrong registered plan')
    meta=json.loads(git('cat-file','blob',entries[spec]))
    require(git_digest(entries[stem+'.md'])==meta['plan_sha256'],key+' wrong plan text')
    for ending in ('Makefile','README.md'):
        name='llm-fundamentals/'+folder+'/'+ending
        checked(ROOT/name,git_digest(entries[name]))
    # The invocation and verdict are recorded by the independent recheck.
    record,=logs.rglob(key+'.json')
    state=read(record)
    expect='blocked as expected' if n==372 else 'passed'
    require(state==dict(id=n,test='passed',audit=expect),key+' missing recheck')
    evidence={key+'/check.json':record.read_bytes()}
    for step in ('audit','test'):
        content=(record.parent/(key+'-'+step+'.log')).read_bytes()
        require(len(content)>0,key+' empty '+step)
        evidence[key+'/'+step+'.log']=content
    extra={}
    if n in (381,411):
        # Separate independent audit repair after capturing the original manifest.
        module={381:'audit381_paths',411:'audit411_chain'}[n]
        path='llm-fundamentals/dev/'+module+'.py'
        extra[path]=git_digest(entries[path])
        checked(ROOT/path,extra[path])
    details=dict(tag=row['tag'],commit=rev,result=row['result'],report=folder,
                 plan=spec,required=config['spec_sha256'],code=code,additional=extra,
                 measurement=row['file'],sha256=row['sha256'])
    evidence[key+'/source.json']=(json.dumps(details,sort_keys=True,indent=2)+'\n').encode()
    return evidence


def assemble(a):
    with (a.site/'experiments.tsv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    ids=[int(r['id'][1:]) for r in rows]
    require(ids and ids==sorted(set(ids)),'Duplicate or unordered IDs')
    if a.through:
        require(ids==list(range(324,a.through+1)),'The requested set is incomplete')
    proof={}
    for row in rows:proof.update(provenance(a.data,row,a.logs))
    proof['experiments.tsv']=(a.site/'experiments.tsv').read_bytes()
    proof['README.txt']=(
        'Open the parent index.html for the guide. Each folder contains the CPU test and audit logs, '
        'their result and the tagged source hashes for that experiment. '
        'These logs were generated after the original runs. The commands include local staging paths. '
        'For reproduction on another machine follow the tagged report and supply the archived data. '
        'F372 is an expected failure of the setup check. Its digest covers setup.json. '
        'Other study digests cover verified.json. A passed audit can confirm a negative result.\n'
    ).encode()
    archive(a.site/'checks.zip',proof)
    (a.site/"index.html").write_text(home(a.site),encoding="utf-8")
    names=['index.html','checks.zip','experiments.tsv']+[k+'.html' for k,*_ in CARDS]
    files={f:(a.site/f).read_bytes() for f in names}
    require(all(files.values()),'Missing or empty file')
    manifest=''.join(f'{sha256(buf).hexdigest()}  {f}\n' for f,buf in sorted(files.items())).encode()
    files['SHA256SUMS']=manifest
    (a.site/'SHA256SUMS').write_bytes(manifest)
    archive(a.dest,files)
    print('Verified',len(rows),'experiments and',len(names)-2,'pages in',a.dest)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ['data','logs','site','dest']:arg.add_argument(name,type=Path)
    arg.add_argument('--through',type=int,help='Require every report from F324 through this ID')
    assemble(arg.parse_args())
