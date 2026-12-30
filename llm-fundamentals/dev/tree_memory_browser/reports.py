"""Index the tagged reports, registration files and lab decisions in one HTML file."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote
from markdown_it import MarkdownIt
from site_core import HERE,checked,read,layout,require

ROOT=HERE.parents[2]
TOP=ROOT/'llm-fundamentals'
FAMILIES={
    'practicing-unpredictable-symbols':'Copying and storage',
    'finding-related-words-across-stories':'Words and prediction',
    'training-a-search-key-on-paired-text':'Learning a key',
    'searching-and-reopening-compact-records':'Searching records',
    'reading-compressed-history-for-prediction':'Long context',
}
STATUS=re.compile(r'^  subword-\S+ \[(success|negative|inconclusive|blocked|progress)\] (.*)$',re.M)


def git(*args):
    return subprocess.check_output(['git','-C',ROOT,*args]).decode().strip()


def render(source,folder,commit,published):
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    tree=md.parse(source)
    def links(tokens):
        for t in tokens:
            if t.type=='link_open':
                dest=t.attrGet('href')
                if dest.startswith(('https://','http://')):continue
                if dest.startswith(('/','#','~')) or ':' in dest:
                    t.attrSet('href','#')
                    t.attrSet('title',dest)
                    t.attrSet('class','location')
                    continue
                ref=(folder/dest.split('#')[0]).resolve()
                require(ref.is_relative_to(ROOT),'Unexpected path '+dest)
                m=re.fullmatch(r'(\d{5})-.*',ref.parent.name)
                number=int(m[1]) if m else None
                if number in published and ref.name=='README.md':
                    t.attrSet('href','#F'+str(number))
                else:
                    rev=published.get(number,commit)
                    url=f'https://github.com/KintaroAI/research/blob/{rev}/'+quote(str(ref.relative_to(ROOT)))
                    t.attrSet('href',url)
                    t.attrSet('target','_blank')
                    t.attrSet('rel','noopener')
            if t.children:links(t.children)
    links(tree)
    return md.renderer.render(tree,md.options,{})


def release(n):
    # F400 corrects a one-record overlap. F411 clarifies its preflight checks.
    return f'exp/{n:05d}' + ('-r1' if n in (400,411) else '')


def collect(data,numbers):
    topics={}
    methods=read(ROOT/'research_tools/methods.json')
    line=re.compile(r'^\* \[F(\d+)\]\(llm-fundamentals/.*?/README.md\) · (.+)$',re.M)
    recap={int(n):msg for n,msg in line.findall((ROOT/'TREE_MEMORY_STUDY.md').read_text())}
    for k,name in FAMILIES.items():
        for code in methods[k]['negative']:
            if code.startswith('F') and code[1:].isdigit():topics[int(code[1:])]=name
    published={n:git('rev-parse',f'refs/tags/{release(n)}^{{commit}}') for n in numbers}
    for n,rev in published.items():
        key=f'F{n}'
        folder,=TOP.glob(f'{n:05d}-subword-*')
        md=folder/'README.md'
        plan=TOP/'tasks'/f'{n-12:05d}-{folder.name[6:]}.md'
        spec=read(plan.with_suffix('.json'))
        checked(plan,spec['plan_sha256'])
        require(git('show',rev+':'+str(md.relative_to(ROOT)))==md.read_text().strip(),key+' report changed')
        require(git('show',rev+':'+str(plan.relative_to(ROOT)))==plan.read_text().strip(),key+' plan changed')
        q=data/'llm-fundamentals'/f'exp_{n:05d}'
        source,=q.glob('001_*/setup.json')
        score=source if n==372 else source.parent/'verified.json'
        digest=sha256(score.read_bytes()).hexdigest()
        if n==372:
            require((source.parent/'blocked.npz').exists() and not (source.parent/'scores.json').exists(),key)
        else:
            checked(source.parent/'scores.json',digest)
        ledger=q/('admit.log' if n==372 else 'finish.log')
        match=STATUS.search(ledger.read_text())
        require(match is not None,key+' missing lab status')
        state,verdict=match.groups()
        require((state=='blocked')==(n==372),'Unexpected blocked study '+key)
        title=md.read_text().splitlines()[0].removeprefix('# ').strip()
        url='https://github.com/KintaroAI/research/tree/'+rev+'/'+str(folder.relative_to(ROOT))
        yield dict(id=key,title=title,topic=topics[n],result=state,summary=recap[n],finding=verdict,
                   tag=release(n),commit=rev,file=str(score.relative_to(data)),sha256=digest,url=url,
                   report=render(md.read_text(),folder,rev,published),
                   plan=render(plan.read_text(),plan.parent,rev,published))


def generate(root,dest,numbers):
    pages=list(collect(root,numbers))
    fields=['id','topic','result','title','summary','tag','commit','file','sha256']
    with (dest/'experiments.tsv').open('w',newline='',encoding='utf-8') as f:
        tab=csv.DictWriter(f,fields,delimiter='\t',extrasaction='ignore')
        tab.writeheader()
        tab.writerows(pages)
    page=layout('Experiments and plans','Evidence',
        (HERE/'reports.html').read_text(),pages,(HERE/'reports.js').read_text())
    (dest/'reports.html').write_text(page,encoding='utf-8')
    print('Published',len(pages),'tagged reports',flush=True)


if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:3])
    numbers=sorted(set(map(int,sys.argv[3:])))
    require(bool(numbers),'No requested experiments')
    generate(root,dest,numbers)
