"""Verify the source named in each archive and package the tested offline guide."""
import argparse
import ast
import re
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
def blob_bytes(blob):
    return git('cat-file','blob',blob)


def git_digest(blob):
    return sha256(blob_bytes(blob)).hexdigest()


@lru_cache(None)
def local_names(blob):
    names=set()
    for item in ast.walk(ast.parse(blob_bytes(blob))):
        if isinstance(item,ast.Import):
            names.update(mod.name for mod in item.names)
        if isinstance(item,ast.ImportFrom) and item.module:
            names.add(item.module)
    return {'llm-fundamentals/dev/'+name+'.py' for name in names}


def include_source(entries,pinned,folder,spec,source):
    # Independent recounts and some older utility imports are outside the
    # original run manifests. Follow each tagged Makefile and local imports.
    base='llm-fundamentals/'+folder+'/'
    make=base+'Makefile'
    scripts=set(re.findall(r'\.\./dev/([A-Za-z0-9_]+\.py)',blob_bytes(entries[make]).decode()))
    require(scripts,folder+' has no entry points')
    files={make,base+'README.md',spec,spec[:-5]+'.md'}
    pending=set(pinned)|{'llm-fundamentals/dev/'+file for file in scripts}
    while pending:
        path=pending.pop()
        if path in files:continue
        require(path in entries,'Missing tagged source '+path)
        files.add(path)
        pending.update(local_names(entries[path]).intersection(entries).difference(files))
    for name in files:
        data=blob_bytes(entries[name])
        require(source.setdefault(name,data)==data,'Conflicting source versions for '+name)
    return {name:git_digest(entries[name]) for name in sorted(files-set(pinned))}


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


def provenance(repo,row,logs,source):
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
    extra=include_source(entries,code,folder,spec,source)
    details=dict(tag=row['tag'],commit=rev,result=row['result'],report=folder,
                 plan=spec,required=config['spec_sha256'],code=code,additional=extra,
                 measurement=row['file'],sha256=row['sha256'])
    evidence[key+'/source.json']=(json.dumps(details,sort_keys=True,indent=2)+'\n').encode()
    return evidence


def link_examples(site):
    # Standalone examples normally sit beside raw arrays on the data drive.
    for key,n,extra in [('attachments',368,'inputs.npz'),('homographs',363,'panel.json')]:
        path=site/(key+'.html')
        text=path.read_text()
        import re
        for file,label in [('verified.json','Scores and report'),(extra,'Study plan and sources')]:
            text=re.sub(r'<a href="'+re.escape(file)+r'">[^<]+</a>',
                        f'<a href="reports.html#F{n}">{label}</a>',text)
        path.write_text(text)


def assemble(a):
    link_examples(a.site)
    with (a.site/'experiments.tsv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    ids=[int(r['id'][1:]) for r in rows]
    require(ids and ids==sorted(set(ids)),'Duplicate or unordered IDs')
    if a.through:
        require(ids==list(range(324,a.through+1)),'The requested set is incomplete')
    proof,source={},{}
    for row in rows:proof.update(provenance(a.data,row,a.logs,source))
    modules=sum(name.endswith('.py') for name in source)
    print('Checked',modules,'Python files against the tagged sources')
    source['experiments.tsv']=(a.site/'experiments.tsv').read_bytes()
    source['README.txt']=(
        'Tagged text experiments and local Python sources\n\n'
        'Find each README.md and Makefile under llm-fundamentals. Open the matching plan in tasks. '
        'The parent guide includes reports, checks.zip with per-study hashes and the register of commits. '
        'Files shared by several studies appear once after checking identical bytes. '
        'The code map in each source.json contains the original setup pins. The additional map '
        'includes the tagged plans, reports, Makefiles, later audit helpers and local imports.\n\n'
        'To run a unit test, change into an experiment folder and use make test PYTHON=/path/to/python. '
        'Use an environment with the dependencies listed in the original repository. For an audit, '
        'follow the tagged report and supply its archived inputs. Use a fresh output directory for a new run.\n\n'
        'From this source root, place or link the original TinyStories JSON shard directory at '
        'llm-fundamentals/dev/data/tinystories/TinyStories_all_data. Some audits check the JSON directly. '
        'The separate F146 byte cache can be rebuilt from that directory with '
        'python llm-fundamentals/dev/story_corpus.py /absolute/path/to/cache. '
        'Pass CACHE=/absolute/path/to/cache and DATA=/absolute/path/to/research/llm-fundamentals '
        'to make. Use OUT=/absolute/path/to/archived/measurement for a read-only audit.\n\n'
        'Model checkpoints, the corpus, full experiment data, shared libraries, the Python environment, '
        'the lab CLI and GPU drivers are separate. Use the complete repository for the surrounding research workflow.\n'
    ).encode()
    source['SHA256SUMS']=''.join(f'{sha256(v).hexdigest()}  {k}\n' for k,v in sorted(source.items())).encode()
    archive(a.site/'sources.zip',source)
    proof['experiments.tsv']=(a.site/'experiments.tsv').read_bytes()
    proof['README.txt']=(
        'Open the parent index.html for the guide. Each folder contains the CPU test and audit logs, '
        'their result and the tagged source hashes for that experiment. '
        'These logs were generated after the original runs. The commands include paths on the study machine. '
        'For reproduction on another machine follow the tagged report and supply the archived data. '
        'F372 is an expected failure of the setup check. Its digest covers setup.json. '
        'Other study digests cover verified.json. A passed audit can confirm a negative result.\n'
    ).encode()
    archive(a.site/'checks.zip',proof)
    (a.site/"index.html").write_text(home(a.site),encoding="utf-8")
    names=['index.html','checks.zip','sources.zip','experiments.tsv']+[k+'.html' for k,*_ in CARDS]
    (a.site/'check_release.py').write_bytes((HERE/'check_release.py').read_bytes())
    files={f:(a.site/f).read_bytes() for f in [*names,'check_release.py']}
    require(all(files.values()),'Missing or empty file')
    manifest=''.join(f'{sha256(buf).hexdigest()}  {f}\n' for f,buf in sorted(files.items())).encode()
    files['SHA256SUMS']=manifest
    (a.site/'SHA256SUMS').write_bytes(manifest)
    from check_release import verify
    verify(a.site)
    archive(a.dest,files)
    print('Verified',len(rows),'experiments and',len(names)-3,'pages in',a.dest)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ['data','logs','site','dest']:arg.add_argument(name,type=Path)
    arg.add_argument('--through',type=int,help='Require every report from F324 through this ID')
    assemble(arg.parse_args())
