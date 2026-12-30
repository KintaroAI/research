"""F363. A self-contained local page, with the actual four passages in each comparison."""
from html import escape
import numpy as np
from sense_panel import CUES

KEYS=['Paired-Key-Natural','Paired-Key-Context','Paired-Key-Change','Bag-Natural']
LABELS={
    'bow':('Ribbon or knot','Weapon'),
    'wave':('Moving water','Gesture'),
    'match':('Contest','Fire starter'),
    'trunk':('Tree','Elephant'),
    'club':('Group','Hitting tool'),
    'line':('Queue','Drawn mark'),
    'crane':('Bird','Machine'),
    'ring':('Jewelry','Sound'),
    'ball':('Toy','Dance'),
    'spring':('Season','Mechanical part'),
    'star':('Celestial object','Performer'),
    'nail':('Finger or toe','Fastener'),
    'bark':('Tree','Dog'),
}
assert list(LABELS)==list(CUES)

STYLE="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F363 · Same spelling, two uses</title>
<style>
body{font:17px/1.5 system-ui,sans-serif;background:#f4f1e8;color:#222c28;max-width:70rem;margin:auto;padding:2rem 1rem}
details{border:1px solid #adae9d;background:#fffcf4;border-radius:10px;margin:1em 0;padding:1em}
summary{font-size:1.25rem;cursor:pointer;font-weight:bold}summary span{float:right;font-size:.95rem;color:#374153}
section{overflow:auto}table{width:100%;border-collapse:collapse;min-width:800px}th,td{padding:.6em;text-align:left}
thead{background:#243746;color:white}tbody tr{border-bottom:1px solid #dfe0d1}
td:nth-child(2){max-width:35em;font-family:Georgia,serif;font-size:1.1rem}
mark{background:#ffe099;font-weight:bold}.right{color:#075e4c;background:#e4f8eb}
.wrong{color:#8e342f;background:#ffeaea}.tie{color:#303841;background:#e7e9ee}
small{color:#4a5361}h2{padding-top:1rem;border-top:2px solid #374153}
a{color:#15486b}nav{position:sticky;top:0;background:#f4f1e8;padding:.7rem 0;z-index:2}
</style>
<h1>One spelling, two uses</h1>
<p>Each row is a question. Which of the two passages on the other side uses the same word in
the same way? A1 and B1 have one use, A2 and B2 the other. A check indicates agreement with
the assigned reading. A dash indicates a tie worth half a point. The visible labels enter scoring only.</p>
<p><b>Full</b> reads the passage. <b>Hidden</b> puts “turn” in place of the marked word.
<b>Change</b> subtracts that second search key from the first. <b>Bag</b> uses token presence alone.
The snippets end after 16 subwords, sometimes mid-sentence. These annotations reflect a single review.</p>
<nav><a href="#Sense">Two meanings of a noun</a> · <a href="#Role">Noun and verb</a> ·
<a href="verified.json">Scores</a> · <a href="panel.json">Source positions</a></nav>"""


def make_page(out,rows,results,replay):
    text=[STYLE]
    for p,(name,title) in enumerate((('Sense','Two meanings of a noun'),('Role','Noun and verb'))):
        scores=results[name]['views']
        arrays=[]
        for key in KEYS:
            with np.load(out/(name+'-'+key+'.npz')) as f:
                arrays.append(f['votes'])
        rate=scores[KEYS[0]]['rate']
        text.append(f'<h2 id="{name}">{title} · {rate:.1%} for Full</h2>')
        for i in range(8):
            chunk=rows[128*p+16*i:128*p+16*(i+1)]
            word=chunk[0]['word']
            labels=LABELS.get(word,('Noun','Verb'))
            s=scores[KEYS[0]]['terms'][i]
            tag=' open' if i==0 else ''
            text.append(f'<details{tag}><summary><span>Full {s:.1%}</span>{escape(word)}</summary><section>')
            for g in range(4):
                text.append(f'<h3>Set {g+1}</h3><table><thead><tr><th>From</th><th>Passage</th>'
                            '<th>Use</th><th>Full</th><th>Hidden</th><th>Change</th><th>Bag</th></tr></thead><tbody>')
                for j,item in enumerate(chunk[4*g:4*(g+1)]):
                    side,k=divmod(j,2)
                    line=item['text']
                    a=item['offset']+1
                    b=a+len(word)
                    assert line[a:b]==word
                    shown=escape(line[:a])+'<mark>'+escape(word)+'</mark>'+escape(line[b:])
                    text.append(f'<tr><th>{"AB"[side]}{k+1}</th><td>{shown}</td><td>{labels[k]}</td>')
                    for z in arrays:
                        v=z[i,g,side,k]
                        label='tie'
                        answer='–'
                        if v[k]!=.5:
                            label='right' if v[k] else 'wrong'
                            sign='✓' if v[k] else '×'
                            answer=f'{"BA"[side]}{int(np.argmax(v))+1} {sign}'
                        text.append(f'<td class="{label}">{answer}</td>')
                    text.append('</tr>')
                text.append('</tbody></table>')
            text.append('</section></details>')
    text.append('<small>F363 · TinyStories open passages · Offline report</small></html>')
    content='\n'.join(text)
    assert content.count('<mark>')==256
    path=out/'examples.html'
    if replay:
        assert path.read_text()==content
    else:
        with path.open('x') as f:
            f.write(content)
