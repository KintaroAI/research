"""Check the extracted tree guide and the experiment sources using only the standard library."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile


def require(ok,message):
    if not ok:raise ValueError(message)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def manifest(read):
    lines=read('SHA256SUMS').decode('utf8').splitlines()
    entries={}
    for line in lines:
        expected,name=line.split('  ',1)
        require(name not in entries and not Path(name).is_absolute() and '..' not in Path(name).parts,name)
        require(digest(read(name))==expected,'Wrong hash for '+name)
        entries[name]=expected
    return entries


def verify(root):
    files=manifest(lambda k:(root/k).read_bytes())
    require({'checks.zip','sources.zip','index.html','experiments.tsv'}<=files.keys(),'Missing guide files')
    register=(root/'experiments.tsv').read_bytes()
    rows=list(csv.DictReader(io.StringIO(register.decode('utf8')),delimiter='\t'))
    numbers=[int(r['id'].removeprefix('F')) for r in rows]
    require(numbers and numbers==sorted(set(numbers)),'Empty or duplicate register')
    with ZipFile(root/'sources.zip') as src, ZipFile(root/'checks.zip') as audit:
        contents=manifest(src.read)
        require(len(contents)+1==len(src.namelist()) and audit.testzip() is None,'Invalid archive')
        require(src.read('experiments.tsv')==audit.read('experiments.tsv')==register,'Different registers')
        referenced=set()
        for row in rows:
            key=row['id']
            info=json.loads(audit.read(key+'/source.json'))
            for name in ('tag','commit','result','sha256'):
                require(info[name]==row[name],key+' '+name)
            require(info['measurement']==row['file'],key+' measurement')
            for kind in ('code','additional'):
                for path,pin in info[kind].items():
                    require(contents.get(path)==pin,key+' source mismatch '+path)
                    referenced.add(path)
            require(contents[info['plan']]==info['required'],key+' spec')
            plan=json.loads(src.read(info['plan']))
            require(plan['plan_sha256']==contents[plan['plan']],key+' plan')
            for name in ('Makefile','README.md'):
                path='llm-fundamentals/'+info['report']+'/'+name
                require(path in info['additional'],key+' '+name)
            status=json.loads(audit.read(key+'/check.json'))
            expected='blocked as expected' if key=='F372' else 'passed'
            require(status==dict(id=int(key[1:]),test='passed',audit=expected),key+' audit')
            for step in ('test','audit'):require(audit.read(key+'/'+step+'.log'),key+' empty log')
        require(referenced==contents.keys()-{'README.txt','experiments.tsv'},'Unreferenced source')
    print(len(rows),'studies,',sum(f.endswith('.py') for f in referenced),'Python files,',
          sum(f.endswith('.html') for f in files),'pages. Source pins, decisions and file checks passed.')


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
