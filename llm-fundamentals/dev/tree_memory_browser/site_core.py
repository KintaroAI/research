"""Common layout and integrity checks for the December 30 offline tree views."""
from hashlib import sha256
from html import escape
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def require(ok,reason):
    if not ok:raise ValueError(reason)


def checked(path,expected):
    with path.open('rb') as f:
        h=sha256()
        while block:=f.read(1048576):h.update(block)
    require(h.hexdigest()==expected,f'Digest mismatch at {path}')
    return path


def read(path):
    return json.loads(path.read_text())


def experiment(root,n,name,pin):
    folder=root/'llm-fundamentals'/f'exp_{n:05d}'/('001_'+name)
    r=read(checked(folder/'verified.json',pin))
    checked(folder/'scores.json',pin)
    setup=read(checked(folder/'setup.json',r['setup']))
    return folder,r,setup


def encode(data):
    return (json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':'))
            .replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026'))


def layout(title,slug,body,data,js='',css='',nav=True):
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>{escape(title)} · Tree memory</title>
<style>{(HERE/'style.css').read_text()}\n{css}</style></head>
<body><main>
<header><a href="index.html">Tree memory</a> <span> / </span> {escape(slug)}
<b>30 DEC 2026</b></header>
<h1>{escape(title)}</h1>
{body}
<footer>{'<a href="index.html">← Study overview</a> · ' if nav else ''}Open TinyStories · Saved measurements · Works offline</footer>
</main>
<script id="records" type="application/json">{encode(data)}</script>
<script>'use strict';
const D=JSON.parse(document.querySelector('#records').textContent);
const $=s=>document.querySelector(s);
const pct=x=>(x*100).toFixed(1)+'%';
const elt=(name,s,c)=>{{let x=document.createElement(name);if(s!=null)x.textContent=s;if(c)x.className=c;return x}};
{js}
</script></body></html>'''
