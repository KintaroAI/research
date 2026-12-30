"""Build the landing page after the individual self-contained views."""
from pathlib import Path
from html import escape
import sys

from site_core import layout,require

CARDS=[
    ('findings','Start here · Six-hour study','What to build next',
     'Read the main results, the comparisons that failed and the proposed next test. Follow each claim to its original experiment.'),
    ('reports','All experiments · Evidence','Browse plans and results',
     'Filter the tagged studies by topic and outcome. Read their original plans, compare results and find source revisions.'),
    ('versions','F396, F403 and F411 · Continual learning','Can a new reader open old memories?',
     'Read the original bytes after one or two rounds of training. Inspect every damaged or repaired record, then try writing it afresh.'),
    ('storage','F408 and F414 · Storage','Where should we save bytes?',
     'Switch between 16-, 4- and 2-bit keys. See which passages won and how they affected predictions on all 3,840 stories.'),
    ('mixture','F386, F391 and F392 · Prediction','How much should memory count?',
     'Reveal each answer in turn. Watch the weight on an earlier passage change. Replace it with a random one and compare.'),
    ('admission','F376 and F380 · Selective memory','From a match to a better prediction',
     'Follow 3,840 searches from shortlist to prediction. Try different budgets and see what the reader declined.'),
    ('traverse','F381–F398 · Finding a quote','Follow one path to the next eight subwords',
     'Follow a quote to its answer. Compare shorter roots, longer roots and two ways of training a reader to repair the answer.'),
    ('bank','F405, F410 and F412 · Search budgets','How far can one quote take us?',
     'Search 8,192 stories. Let child keys vote, compare grouped and arrival order, and inspect the words that came back.'),
    ('attachments','F368 · Who did what?','Swap the actors',
     'Match two sentences to new descriptions. Both options contain the same words. What happens when we reverse the order?'),
    ('roles','F377 and F378 · Role reversal','Who gave what?',
     'Swap the people or reverse the verb. Compare exact readback, matching names and following a transfer through new wording.'),
    ('drift','F361 and F364 · Search keys','Same text, different search results',
     'Pick one of four pieces. Compare retrieving it from the original words, the reopened tree and two shortcuts.'),
    ('homographs','F363 · Ambiguous words','Which kind of bow?',
     'Choose the example with the same meaning. See what changes when we replace the ambiguous word in every passage.'),
    ('scales','F373 and F388 · Hidden prediction','What does prediction add to copying?',
     'Compare fresh readers, missing words and two levels of the tree. Find a story where a forecast helped or hurt the order.'),
    ('ordering','F359 and F369 · Shuffled text','Can you put a story back in order?',
     'Try four shuffled passages yourself. Compare the original, the tree and the dense reader when the pieces touch or have gaps.'),
    ('distances','F366, F379 and F384 · Choosing a reader','When do the pieces fit together?',
     'Vary the missing text, then move the threshold for trusting a local forecast on a second set of stories.'),
    ('recall','F342, F348 and F352 · Story recall','When should memory stay closed?',
     'Try the same story with its past available or missing. Inspect helpful and harmful openings one subword at a time.'),
    ('clusters','F350, F351 and F353 · Categories','Explore the word tree',
     'Follow a word through all its branches. Remove the noun or switch to simple counts and see whether the groups change.'),
    ('direction','F344, F345 and F354 · Prediction','Ask for the past or future',
     'Reverse the direction while the visible passage stays fixed. See which forecasts change and how often both answers are right.'),
    ('search','F339 · Search budget','Adjust the number of branches',
     'Compare grouping by similarity with reading order across five sizes. Inspect which passages the tree actually found and what they cost.'),
    ('deep','F324, F335, F343, F346, F357 and F367 · Packing and unpacking','Read the reconstructed stories',
     'Compare the same 256 subwords read from one root or several shallower messages. Compare training precision and see which words survive.'),
    ('neighbors','F331 · Emergent vocabulary','Explore related words',
     'Choose a noun and see which passages appear nearby when identical words are excluded. Compare learned distances with literal code matches.'),
]


def home(root):
    links=[]
    for name,kicker,title,detail in CARDS:
        page=root/(name+'.html')
        require(page.is_file() and page.stat().st_size>1000,'Missing '+name)
        links.append(f'''<a class="block" href="{name}.html"><small>{escape(kicker)}</small>
          <h2>{escape(title)} →</h2><p>{escape(detail)}</p></a>''')
    body='''<p class="lead">One tree merges short pieces of text into longer messages.
    A second tree helps a reader find old passages. How much should each one remember,
    and what happens when the writer keeps learning?</p>
    <div class="grid">'''+''.join(links)+'''</div>
    <h2>How to read these results</h2>
    <p><strong>Copying</strong> counts the original subwords recovered exactly.
    One incorrect subword makes a whole passage imperfect.</p>
    <p><strong>Finding</strong> measures agreement with a full search or with
    a human word group. <strong>Predicting</strong> measures how much the
    retrieved information helps with unseen text. Finding a related passage
    can still distract the language model.</p>
    <p class="sub">Open text only. The tokenizer has 10,000 entries. One subword
    can be a complete word, part of a word or punctuation. Each separate page
    contains its own examples. No model or web connection is required.</p>'''
    if (root/'checks.zip').is_file():
        body+='<p><a href="sources.zip" download>Experiment source files</a> · <a href="checks.zip" download>Source hashes and audit logs</a> · <a href="experiments.tsv" download>Experiment table</a> · <a href="SHA256SUMS">File checksums</a></p>'
    css='''.block{display:block;color:var(--ink);text-decoration:none}
    .block h2{color:var(--green);margin-top:.8rem}
    .block p{margin:0}.block:hover{border-color:var(--green)}
    .block:hover h2{text-decoration:underline;text-underline-offset:.2rem}'''
    return layout('What can a tree remember?','Open study',body,{},css=css,nav=False)


if __name__=='__main__':
    root=Path(sys.argv[1])
    (root/'index.html').write_text(home(root),encoding='utf-8')
