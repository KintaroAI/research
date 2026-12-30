"""Turn the study synthesis into a local reader with links to every cited experiment."""
import csv
from html import escape
from pathlib import Path
import re
import sys

from markdown_it import MarkdownIt
from site_core import HERE,layout,require

STUDY=HERE.parents[2]/'TREE_MEMORY_STUDY.md'
TOPICS=[
    ('order','Local ordering','scales','Compare the same task with and without a teacher'),
    ('learning','Continual learning','versions','Read an old record after either training phase'),
    ('prediction','Predicting words','storage','Inspect top choices with smaller search keys'),
    ('depth','Packing and retrieval','bank','Inspect search and read errors across 8,192 stories'),
    ('meaning','Word meaning','neighbors','See the nearest passages for a familiar noun'),
    ('next','Next test','reports','Open the complete experiment register'),
]
STYLE="""
h2{scroll-margin-top:1rem}
nav{display:flex;flex-wrap:wrap;gap:.55rem;margin:1rem 0 1.7rem}
nav a{display:inline-block;padding:.4em .7em;border:1px solid var(--line);border-radius:6px;background:white;text-decoration:none}
nav a:hover,.try:hover{background:var(--soft)}
article{max-width:90ch;margin:0 auto}
article p{max-width:none}
article section{border-top:1px solid var(--line);margin:1.75em 0}
article li{margin-bottom:1.15em}
article table{background:white}
article .scroll{margin:1em 0}
article th{min-width:7rem}
article tr:hover td{background:var(--soft)}
.try{background:white;border:1px solid var(--line);border-radius:8px;display:block;margin-top:1.2rem;padding:.7em 1em;text-decoration:none;color:var(--green);font-weight:600}
"""


def build(root,source):
    with (root/'experiments.tsv').open() as f:
        refs={row['id'] for row in csv.DictReader(f,delimiter='\t')}
    title='## What to build next'
    content=source.split(title+'\n',1)[1].split('\n## Experiments',1)[0]
    require('PLACEHOLDER' not in content,'Unfinished draft')
    intro,*parts=content.split('\n### ')
    nav=''.join(f'<a href="#{k}">{escape(n)}</a>' for k,n,_,_ in TOPICS)
    cited=set()
    def link(m):
        key='F'+str(int(m[2]))
        require(m[1]==key and key in refs,'Unknown report '+key)
        require((STUDY.parent/m[0].split('](')[1][:-1]).is_file(),'Missing '+key)
        cited.add(key)
        return f'[{key}](reports.html#{key})'
    def fmt(text):
        md=MarkdownIt('commonmark',{'html':False}).enable('table')
        text=re.sub(r'\[(F[0-9]+)\]\(llm-fundamentals/([0-9]+)-[a-z0-9-]+/README.md\)',link,text)
        require('llm-fundamentals/' not in text,'Unresolved local link')
        return md.render(text).replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    body='<article>'+fmt(intro)+'<nav aria-label="Sections">'+nav+'</nav>'
    for (k,_,page,caption),part in zip(TOPICS,parts,strict=True):
        heading,text=part.split('\n',1)
        require((root/(page+'.html')).is_file(),'Missing '+page)
        body+=f'<section><h2 id="{k}">{escape(heading)}</h2>{fmt(text)}'
        body+=f'<a class="try" href="{page}.html">{escape(caption)} →</a></section>'
    body+='</article>'
    return layout('What to build next','Findings',body,sorted(cited),css=STYLE)


if __name__=='__main__':
    target=Path(sys.argv[1])
    (target/'findings.html').write_text(build(target,STUDY.read_text()),encoding='utf8')
