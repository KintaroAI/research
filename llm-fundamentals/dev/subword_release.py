"""Assemble the offline summary-tree study with its tagged sources and evidence.

Build on the original lab machine after publishing the experiment tags.
The ZIP is a reading and inspection copy. Training corpora, checkpoints
and large arrays stay in the individual study directories.
"""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import posixpath
import sys
from subprocess import check_output
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from fold_release import tag_files

ROOT = Path(__file__).resolve().parents[2]
LABEL = '2026-12-30-subword'
TOPIC = 'llm-fundamentals'
FIRST = 257
OPEN = f"""Open {LABEL}/index.html after extracting the whole archive.
The demonstrations and saved measurements work offline. The original
study reports and code are under {TOPIC}. Metadata in
{LABEL}/experiments.tsv maps each report to the published Git tag
and data folder. The original absolute data links in Markdown refer to
the lab machine. The HTML examples already contain the displayed data.

SHA256SUMS covers this package. Check it from the extracted directory
with sha256sum -c SHA256SUMS on Linux. This reading copy omits the
large arrays, model weights, original corpora and the full Git history.
See the tagged Makefiles for experiments and their prerequisites.
"""


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def put(files,name,body):
    path = Path(name)
    require(name not in ('', '.') and not path.is_absolute() and '..' not in path.parts and '\\' not in name
            and path.as_posix()==name and '\n' not in name, f'unsafe path {name}')
    require(files.setdefault(name,body)==body,f'conflicting versions of {name}')


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()
        self.ids = set()

    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k=='id' and v:
                self.ids.add(v)
            if k in ('href','src') and v:
                self.links.add(v)


def validate(files):
    documents = {}
    for doc,body in files.items():
        if not doc.endswith('.html'):
            continue
        parser = Links()
        parser.feed(body.decode('utf-8'))
        documents[doc] = parser
    for doc,parser in documents.items():
        for url in parser.links:
            parts = urlsplit(url)
            if parts.scheme=='data' or url.startswith('#'):
                continue
            require(not parts.scheme and not parts.netloc and not parts.path.startswith('/'),
                    f'external link in {doc}: {url}')
            name = posixpath.normpath(posixpath.join(posixpath.dirname(doc),unquote(parts.path)))
            require(name in files,f'missing {name} linked by {doc}')
            if name in documents and parts.fragment:
                require(unquote(parts.fragment) in documents[name].ids,
                        f'missing fragment {url} linked by {doc}')


def study(root,n,files):
    tag = f'exp/{n:05d}'
    archive = root/TOPIC/f'exp_{n:05d}'
    checks = archive/f'checks-F{n}'
    manifest = checks/'source.sha256'
    remote = checks/'remote.log'
    commit = check_output(['git','rev-parse',tag],cwd=ROOT,text=True).strip()
    require(f'{commit}\trefs/tags/{tag}' in remote.read_text().splitlines(),f'wrong tag {tag}')
    report = None
    for name,body in tag_files(tag,manifest.read_text()):
        put(files,name,body)
        if name.startswith(f'{TOPIC}/{n:05d}-') and name.endswith('/README.md'):
            report = name
    require(report,f'missing report {tag}')
    folders = list(archive.glob('001_*')) if n!=267 else [archive/'replay']
    require(len(folders)==1,f'expected one evidence folder in {archive}')
    folder = folders[0]
    verified = folder/'verified.json'
    result = json.loads(verified.read_bytes())
    require(result==json.loads((folder/'scores.json').read_bytes()),f'failed replay {n}')
    for f in [manifest,remote,verified,folder/'scores.json',folder/'setup.json']:
        put(files,f.relative_to(root).as_posix(),f.read_bytes())
    return dict(id=n,tag=tag,commit=commit,report=report,path=folder.relative_to(root).as_posix(),
                digest=sha256(verified.read_bytes()).hexdigest(),result=result)


def collect(root,last):
    files = {}
    studies = {n:study(root,n,files) for n in range(FIRST,last+1)}
    fields = ['id','tag','commit','report','path','digest']
    rows = ['\t'.join(fields)]
    rows.extend('\t'.join(str(v[k]) for k in fields) for v in studies.values())
    put(files,f'{LABEL}/experiments.tsv',('\n'.join(rows)+'\n').encode())
    put(files,'OPEN.txt',OPEN.encode())
    return files,studies


def evidence(studies,files):
    """Confirm the archived scores refer to this setup and the exact bundled sources."""
    bound = 0
    for n,row in studies.items():
        result = row['result']
        body = files[row['path']+'/setup.json']
        expected = result['training']['setup'] if n==258 else result['setup']
        require(expected==sha256(body).hexdigest(),f'changed setup F{n}')
        for module,h in json.loads(body).get('code',{}).items():
            path = f'{TOPIC}/dev/{module}.py'
            require(path in files and sha256(files[path]).hexdigest()==h,
                    f'F{n} requires a different {module} source')
            bound += 1
    return bound


def package(files,dest):
    validate(files)
    manifest = ''.join(f'{sha256(body).hexdigest()}  {name}\n' for name,body in sorted(files.items()))
    put(files,'SHA256SUMS',manifest.encode())
    with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for name,body in sorted(files.items()):
            z.writestr(name,body)
    with ZipFile(dest) as z:
        require(set(z.namelist())==set(files),'incorrect archive listing')
        for name,body in files.items():
            require(z.read(name)==body,f'zip mismatch {name}')


def back(body):
    """Give the two originally standalone pages a way back to the collection."""
    link = b'<div style="width:92%;margin:18px auto 0"><a href="index.html" style="color:#00675e">\xe2\x86\x90 Study guide</a></div>'
    pos = body.find(b'<body')
    if pos<0:
        pos = body.index(b'<main')
        return body[:pos]+b'<body>'+link+body[pos:]
    pos = body.index(b'>',pos)+1
    return body[:pos]+link+body[pos:]


def pages(root,stage,files,studies):
    import subword_index
    put(files,f'{LABEL}/index.html',subword_index.layout(studies,files))
    put(files,f'{LABEL}/reports.html',subword_index.reports(studies,files))
    reopen = studies[294]
    html = (root/reopen['path']/'reopen-v1.html').read_bytes()
    require(sha256(html).hexdigest()==reopen['result']['raw']['reopen-v1.html'],'changed F294')
    put(files,f'{LABEL}/reopen.html',back(html))
    args = ['--readers','--through',str(max(studies))]
    for n,row in studies.items():
        args.extend(['--pin',f"{n}={row['digest']}",'--require',str(n)])
        if n>272:
            args.extend(['--extra',f'{n}='+subword_index.title(row,files)])
    tools = {'depth':args,'edit':['--repair','--main','index.html'],'meaning':['--complete'],
             'rate':['--dictionary-pin',studies[291]['digest']]}
    if 323 in studies:
        from subword_browser import subword_names_guide as names
        put(files,f'{LABEL}/findings.html',subword_index.findings((ROOT/'SUBWORD_STUDY.md').read_text()))
        put(files,f'{LABEL}/names.html',names.page(subword_index.start("Which name comes next?"),
                                                   names.collect(root,studies)))
    if 322 in studies:
        tools["archive"] = ["--pin",studies[322]["digest"]]
    if 314 in studies:
        tools['copy'] = ['--pin',studies[314]['digest']]
        if 320 in studies:
            tools['copy'].extend(['--dual-pin',studies[320]['digest']])
    if 310 in studies:
        tools['wide'] = ['--pin',studies[310]['digest']]
    if 305 in studies:
        tools['rewrite'] = ['--pin',studies[305]['digest']]
    if 307 in studies:
        tools['branch'] = ['--pin',studies[307]['digest']]
    for name,opts in tools.items():
        dest = stage/({'rate':'rates','branch':'branches'}.get(name,name)+'.html')
        builder = ROOT/TOPIC/'dev'/'subword_browser'/f'subword_{name}_guide.py'
        check_output([sys.executable,'-B',str(builder),'--data',str(root),*opts,'-o',str(dest)])
        view = dest.read_bytes()
        if name=='depth':
            view = back(view)
        put(files,f'{LABEL}/{dest.name}',view)
    put(files,'SUBWORD_STUDY.md',(ROOT/'SUBWORD_STUDY.md').read_bytes())
    dev = ROOT/TOPIC/'dev'
    for pattern in ('subword_release.py','test_subword_release.py','subword_index.py','fold_release.py','fold_guide.py',
                    'subword_browser/*.py','subword_browser/*.js','subword_browser/README.md'):
        for src in sorted(dev.glob(pattern)):
            put(files,src.relative_to(ROOT).as_posix(),src.read_bytes())


def release(root,last):
    root = root.resolve()
    files,studies = collect(root,last)
    print(evidence(studies,files),'source digests bound by archived setups')
    with TemporaryDirectory(prefix='.render-',dir=root) as tmp:
        stage = Path(tmp)
        pages(root,stage,files,studies)
        package(files,stage/(LABEL+'.zip'))
        dest = root/LABEL
        dest.mkdir(exist_ok=True)
        # Install the overview last so a failed render cannot advertise a partial set.
        for name,body in sorted(files.items(),key=lambda x:x[0].endswith('index.html')):
            if not name.startswith(LABEL+'/'):
                continue
            target = dest/Path(name).name
            staged = stage/target.name
            staged.write_bytes(body)
            staged.replace(target)
            require(target.read_bytes()==body,f'readback failed {target}')
        (stage/(LABEL+'.zip')).replace(root/(LABEL+'.zip'))
    print(len(studies),'studies',len(files),'files')
    print(dest/'index.html')
    print(root/(LABEL+'.zip'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path.home()/'data/research')
    parser.add_argument('--last',type=int,required=True,help='Last published study to include, F300 or later.')
    args = parser.parse_args()
    require(args.last>=300,'F300 required')
    release(args.data.expanduser(),args.last)
