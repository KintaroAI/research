"""Optional offline chapters for subword_guide.py --followups.

Only saved messages, published metrics and archived decodes are inspected.
The only recalculated similarities are the frozen, registered F269 and F271
comparisons. Check them against their stored decisions before display.
"""
from hashlib import sha256
from itertools import combinations, product
import re

import numpy as np

import subword_guide as ui
from subword_guide import e, metric, require, select, table, section


TITLES = {
    265: 'Use a predicted return as a retrieval key',
    266: 'Reduce the precision of a saved root',
    267: 'Look up animals across different phrasings',
    268: 'Reserve natural animal examples',
    269: 'Find a related animal in a different story',
    270: 'Learn to reconstruct from binary roots',
    271: 'Change names, verbs and sentence structure',
    272: 'Recover child symbols from a discrete parent',
}
LATER = {
    273: 'Predict ordinary story continuations',
    274: 'Protect the original leaf',
    275: 'Reserve synopsis and passage pairs',
    276: 'Open recursive summaries for passage lookup',
    277: 'Compare neighboring story fragments',
    278: 'Expand the synopsis panel',
}
READINGS = {257:'method',258:'method',259:'sizes',260:'roles',261:'roles',262:'sizes',
            263:'tree',264:'sizes',265:'transfer',266:'compact',267:'animals',268:'animals',
            269:'animals',270:'compact',271:'transfer',272:'compact',273:'animals',274:'compact'}
PINS = {
    265: '52c7adb969d57800e54c33d445b89790e2cb5a372621e33eaa9623828b51fca3',
    266: '00921a299ed7f7ccaea11de1497bf2da42011268537ccd6f3d47463d2607b4d3',
    267: 'e160041d4b37472a32078a680cc72ae54f1c9cf46a102b2bf8f0206050fb22e2',
    268: '784863def2605595acfcc7643540f2cead8935b3f37f6eeb5cbc21ca520493d1',
    269: '78dd0c9eb888440327d6d3e7da33645bf71400f18891ffaa6cc028553eed1b40',
    271: '1a0a46455a4b52e6e82161709118104e82f31c9115def0b1c8778409b6dd7d83',
    272: 'ad3df4af1a447d69dd0e8ddb7390f1eebf2debfb4ce79583ff7ae79336c4dff6',
    273: '0108cfbee87706771b615e7c8c8a2a4241f371433b95dd14fd2d48a38c0f76ce',
    275: '2f4f9e9b9ee2e74ac11015c74e3727a1797973d1ea5b313adb52d17c3b66387e',
}
MODELS = ('Vector','Mean','Prior','Spread')
KEYS = ('Vector','Order','Consequence')
FAMILIES = ('cat','dog','rabbit','horse','kitten','puppy','bunny','pony')
ACTORS = {
    'Familiar':'Sara Billy Daisy Buddy Ollie Lila Jen Leo Jim Joe Bella Mark'.split(),
    'New':'Tommy Benny Teddy Sammy Fred Nemo Freddy Remy Peter Jerry Mimi Lisa'.split(),
}
FORMS = (
    'Then {a} gave the {o} to {b}.',
    'Then {b} got the {o} from {a}.',
    'Then {a} handed the {o} to {b}.',
    'Then {b} received the {o} from {a}.',
    'Then {a} sent the {o} to {b}.',
    'Then {b} took the {o} from {a}.',
    'Then {a} gave {b} the {o} again.',
    '{b} was given the {o} by {a}.',
)
OBJECTS = 'ball book cup box toy hat bag pen'.split()
PAIRS = [(q,r,d) for q,r,d in product(range(8),range(4),range(2)) if q//2 != r//2]
# Two same-order and two opposite-order cases, spaced across the F271 group list.
PICKS = ((0,0), (175,7), (350,10), (527,13))
SLICES = ('original','verbs','bare')


def archive(page, n, name, sha):
    """Bind every optional example to its archived bytes. No unverified fallback."""
    path = page['evidence'][n]['path']/name
    if ui.bound(path,sha):
        return path
    page['notices'].append(f'F{n} · {name} unavailable. Some illustrative text is omitted.')
    return None


def text(bank, row):
    require(row.shape == (8,) and row.dtype.kind in 'iu' and row.min()>=0 and row.max()<len(bank),
            'Invalid eight-token decode')
    return b''.join(bank[i] for i in row).decode('utf8', errors='replace')


def units(x):
    x = np.asarray(x,dtype='f8').reshape(len(x),-1)
    require(np.isfinite(x).all(), 'Nonfinite archived vectors')
    n = np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,n,out=np.zeros_like(x),where=n>0)


def role_sources(label, bank, expected):
    """Reconstruct the exact F271 byte-piece table and bind all rows to its recorded hash."""
    lex = {x:i for i,x in enumerate(bank)}
    strings = []
    for (a,b),obj in product(combinations(ACTORS[label],2),OBJECTS):
        for template in FORMS:
            for donor,recipient in ((a,b),(b,a)):
                s = ' '+template.format(a=donor,b=recipient,o=obj)
                keys = re.findall(rb' \w+|\.',s.encode())
                require(len(keys)==8 and b''.join(keys)==s.encode(),'Invalid transfer pattern')
                strings.append([lex[x] for x in keys])
    ids = np.asarray(strings,dtype='<i8').reshape(528,8,2,8)
    require(sha256(ids).hexdigest()==expected, f'F271 {label} source digest differs')
    return ids


def other_roles(paths, detail, source, bank):
    """Show F271 observed candidate rankings and their exact archive reads for fixed groups."""
    examples = {s:[] for s in SLICES}
    for kind in SLICES:
        for group, ref_id in PICKS:
            q,r,d = PAIRS[ref_id]
            q = {'original':q,'verbs':4+q%2,'bare':6+q%2}[kind]
            examples[kind].append(dict(group=group,comp=PAIRS.index((q,r,d)),
                query=text(bank,source[group,q,d]),decoded=text(bank,detail[group,q,d]),
                correct=text(bank,source[group,r,d]),reverse=text(bank,source[group,r,1-d]),
                order='same' if q%2 == r%2 else 'opposite',keys={}))
    for name,path in paths.items():
        with np.load(path,allow_pickle=False) as a:
            saved = {key:a[key] for key in ('keys','text','votes','address','opened','forecast')}
        keys, reference = saved['keys'], saved['text']
        require(keys.shape==(8448,1024) and reference.shape==(2048,1024) and
                keys.dtype == reference.dtype == np.uint8, 'Invalid F271 message shape')
        center = np.ascontiguousarray(reference).view('<f2').mean(axis=0,dtype='f8')
        for rows in examples.values():
            for ex in rows:
                g, j = ex['group'], ex['comp']
                q,r,d = PAIRS[j]
                loc = 16*g + 2*r
                positions = [16*g+2*q+d,loc,loc+1]
                v = units(keys[positions].view('<f2')-center)
                cos = v[1:] @ v[0]
                delta = cos[1]-cos[0]
                vote = 0 if abs(delta) <= 1e-9 or not v.any(axis=1).all() else int(np.sign(delta))
                require(saved['votes'][g,j] == vote and saved['address'][g,j] == loc+(vote>0),
                        'F271 selected address disagrees with its key')
                opened = saved['opened'][g,j]
                require(np.array_equal(opened,detail[g,r,int(vote>0)]), 'F271 opened text disagrees')
                ex['keys'][name] = dict(cos=[float(cos[d]),float(cos[1-d])],
                    forecast=text(bank,saved['forecast'][g,q,d]),opened=text(bank,opened),
                    choice='tie' if not vote else 'same' if (vote>0)==d else 'reversed')
    return examples


def transfers(page, sources, bank):
    result = {}
    if 265 in sources and 260 in sources and 'arms' in sources[265][0]:
        record = sources[265][0]
        sources_by_key = dict(Vector=sources[260][0]['arms']['Vector'], **record['arms'])
        rows = []
        for key in KEYS:
            forecasts, actual = None,None
            if bank is not None and key!='Vector':
                path = archive(page,265,key+'.npz',record['raw'][key])
                if path:
                    with np.load(path,allow_pickle=False) as a:
                        forecasts, actual = a['forecast'],a['opened']
            fixed = [ex for ex in sources_by_key[key]['examples'] if ex['kind']=='fixed']
            require(len(fixed)==4, 'Expected four matched F265 comparisons')
            for i,ex in enumerate(fixed):
                g,j = ex['group'],ex['comparison']
                q,r,d = PAIRS[j]
                line = dict(group=g, comp=j, query=ex['query']['input'],decoded=ex['query']['decoded'],
                            correct=ex['paraphrase']['input'],reverse=ex['reversed']['input'],
                            order='same' if q%2 == r%2 else 'opposite')
                if key=='Vector':
                    rows.append(dict(**line,keys={}))
                require(all(rows[i][k]==v for k,v in line.items()),'F265 example differs from F260')
                forecast = line['decoded'] if key=='Vector' else None
                choice = {'paraphrase':'same','reversed':'reversed','tie':'tie'}[ex['chosen']]
                target = ex['chosen'] if choice!='tie' else ('reversed' if d else 'paraphrase')
                opened = ex[target]['decoded']
                if forecasts is not None:
                    forecast = text(bank,forecasts[g,q,d])
                    require(text(bank,actual[g,j]) == opened, 'F265 selected text mismatch')
                rows[i]['keys'][key] = dict(cos=ex['similarity'],forecast=forecast,
                                            opened=opened,choice=choice)
        result['F265 · Original test'] = rows
    if 271 in sources and bank is not None:
        d,setup = sources[271]
        file = archive(page,271,'detail.npz',setup['detail'])
        if file:
            with np.load(file,allow_pickle=False) as raw:
                for label in ACTORS:
                    keys = {k:f'{label}_{k}.npz' for k in KEYS}
                    paths = {k:archive(page,271,fn,d['raw'][fn]) for k,fn in keys.items()}
                    if not all(paths.values()):
                        continue
                    ids = role_sources(label,bank,setup['data'][label]['ids']['source'])
                    data = other_roles(paths,raw[label+'_read'],ids,bank)
                    for kind,rows in data.items():
                        hint = {'original':'old verbs','verbs':'new verbs','bare':'new syntax'}[kind]
                        result[f'F271 · {label} names, {hint}'] = rows
    return result


def gallery_examples(arms, mode, readers=MODELS):
    """Use the fixed published windows verbatim when per-row features are unavailable."""
    examples = []
    for model in readers:
        rows = (arms[model]['examples'] if mode=='natural' else
                arms[model]['message'][mode]['examples'])
        require(len(rows)==4, 'Expected four controlled gallery examples')
        for i,x in enumerate(rows):
            base = {k:x[k] for k in ('query','correct','candidates')}
            if mode=='natural':
                base['line'],base['side'] = x['line'],x['side']
            if model==readers[0]:
                examples.append(dict(**base,methods={}))
            require(all(examples[i][k]==v for k,v in base.items()),'Different galleries across writers')
            scores = x['similarity' if mode=='natural' else 'cosine']
            require(len(scores)==len(x['candidates'])==len(x['decodes'])==4,
                    'Unexpected number of candidates')
            require([j for j,s in enumerate(scores) if s>=max(scores)-1e-9] == x['nearest'],
                    'Displayed ranking disagrees with archived answer')
            examples[i]['methods'][model] = dict(cos=scores, nearest=x['nearest'],decodes=x['decodes'],
                                    query=x['decoded_query' if mode=='natural' else 'query_decode'])
    return examples


def natural(page, sources, bank, fixed):
    """Recover all 512 intact F269 choices. Never use labels to select examples."""
    record,setup = sources[269]
    paths = {key:archive(page,269,key+'.npz',record['raw'][key]) for key in ('panel', *MODELS)}
    if not all(paths.values()) or 268 not in sources:
        return None
    natural_rows = sources[268][0]['report']
    words,docs = [], set()
    with np.load(paths['panel'],allow_pickle=False) as npz:
        ids = npz['ids']
        strict = npz['strict']
        require(np.array_equal(npz['intact'],np.arange(512).reshape(64,2,4)),'F269 panel order changed')
    require(np.array_equal(strict+3,setup['panel']['strict_lines']),'Incorrect F269 subset lines')
    require(len(natural_rows)==64 and len(strict)==40,'Unexpected natural panel size')
    for i,rows in enumerate(natural_rows):
        require(len(rows)==8,'Natural episodes need eight windows')
        group = []
        for j,row in enumerate(rows):
            require(row['marker']==FAMILIES[j] and row['ids']==ids[i*8+j].tolist() and
                    row['text']==text(bank,ids[i*8+j]), 'F268/F269 source mismatch')
            docs.add(row['doc'])
            group.append(row['text'])
        words.append(group)
    require(len(docs)==512,'Natural source repeated')
    result = dict(text=words, strict=(strict+3).tolist(), methods={}, families=FAMILIES)
    for model in MODELS:
        with np.load(paths[model],allow_pickle=False) as a:
            v = units(a['vectors'][:512].astype('f8')-a['center']).reshape(64,8,-1)
            y = a['decoded'][:512].reshape(64,8,8)
        decoded = [[text(bank,row) for row in group] for group in y]
        # One independent four-by-four table per episode. Its transpose gives the reverse task.
        scores = v[:,:4] @ v[:,4:].transpose(0,2,1)
        both = np.stack((scores,scores.transpose(0,2,1)),1)
        nearest = both >= both.max(axis=-1,keepdims=True)-1e-9
        vote = nearest/nearest.sum(axis=-1,keepdims=True)
        correct = vote.diagonal(axis1=2,axis2=3)
        for key,which in (('full',np.arange(64)),('strict',strict)):
            panel = record['arms'][model]['message'][key]['intact']
            require(np.allclose(correct[which].mean(axis=(1,2)),panel['episodes'],rtol=0,atol=1e-12)
                    and int((nearest[which].sum(axis=-1)>1).sum()) == panel['ties'],
                    f'F269 {model} example scores disagree with published episodes')
        for item in fixed:
            i,side,k = item['line']-3, int(item['side']=='B'),item['correct']
            start = 4*(1-side)
            arm = item['methods'][model]
            require(item['query']==words[i][side*4+k] and arm['query']==decoded[i][side*4+k]
                    and item['candidates']==words[i][start:start+4] and arm['decodes']==decoded[i][start:start+4]
                    and np.allclose(arm['cos'],both[i,side,k],rtol=0,atol=1e-12),
                    'F269 fixed example and recovered raw data differ')
        result['methods'][model] = dict(decoded=decoded, matrices=scores.tolist())
    return result


def galleries(page,sources,bank):
    available = {}
    if 269 in sources:
        fixed = gallery_examples(sources[269][0]['arms'],'natural')
        full = natural(page,sources,bank,fixed) if bank is not None else None
        available['F269 · Different stories'] = dict(full=full, fixed=fixed)
    if 267 in sources:
        for name,title in [('animal','Animals'),('action','Actions'),('theme','Themes')]:
            rows = gallery_examples(sources[267][0]['arms'],name)
            available['F267 · '+title] = dict(fixed=rows)
    if 273 in sources and 269 in sources:
        # The Raw arm is the unchanged F269 Vector record. Use only fixed examples common
        # to the archived Future and Shift maps to avoid estimating any new scores.
        arms = sources[273][0]['arms']
        vector = sources[269][0]['arms']['Vector']
        arms = dict(arms,Raw=vector)
        available['F273 · Predict next text'] = dict(fixed=gallery_examples(
            arms,'natural',('Raw','Future','Shift')))
    return available


def packet_rows(wire,d):
    """Read the actual saved 12-byte categorical messages, one row per selected block."""
    require(wire.shape==(2048*(8>>d),12) and wire.dtype==np.uint8,
            'Unexpected categorical packet layout')
    groups = wire.reshape(2048,8>>d,12)
    return [[ui.discrete(packet.tobytes()) for packet in groups[i]] for i in ui.BLOCKS]


def compressed(page,sources,bank):
    """Join the same preselected F263 blocks to verified decodes. No model calls."""
    if bank is None or not page['blocks']:
        return {}
    blocks = next(iter(page['blocks'].values()))
    selected = list(ui.BLOCKS)
    require([b['i'] for b in blocks]==selected,'F263 example rows changed')

    def sample(a):
        require(a.shape==(2048,64) and a.dtype.kind in 'iu','Expected a panel of 2,048 passages')
        return [ui.fragment(a[i].tolist(),bank) for i in selected]

    def predictions(path,width):
        with np.load(path,allow_pickle=False) as archive:
            require(archive['wire'].shape==(2048,width) and archive['wire'].dtype==np.uint8,
                    f'Root size mismatch in {path}')
            return sample(archive['pred'])

    def summary(ref,rows,amount,d,selected):
        baseline = sources[263][0]['arms'][ref.split(' ')[1]]['levels'][d]['clean']
        stats = [f'{ui.pct(a["acc"])} tokens · {ui.pct(a["exact"])} entire nodes'
                 for a in (baseline,selected)]
        return dict(rows=rows,bytes=amount,depth=d,stats=stats)

    models = {}
    if 266 in sources:
        study = sources[266][0]
        for model in ('Mean','Vector'):
            ref = 'F263 '+model
            if ref not in page['blocks']:
                continue
            current = {}
            for kind,amt in product(('root','descent','tree'),(4,2,1,8,16)):
                if amt==16 and kind!='root':
                    continue
                key = kind+str(amt)
                file = f'{model}-{key}.npz'
                scores = study['arms'][model][key]
                require(scores['bytes']==64*amt,'F266 wire size mismatch')
                path = archive(page,266,file,study['raw'][file])
                if path is None:
                    continue
                examples = predictions(path,64*amt)
                if amt==16:
                    for i,example in enumerate(page['blocks'][ref]):
                        require(example['answers'][3]['ids']==examples[i]['ids'],
                                'F266 full precision example differs from F263')
                    continue
                current[key] = summary(ref,examples,64*amt,3,scores)
            if current:
                models['F266 · '+model] = dict(ref=ref, options=current)
    if 270 in sources and 'F263 Mean' in page['blocks']:
        study = sources[270][0]
        for name in ('Sign','Ramp','Two'):
            width = 128 if name=='Two' else 64
            require(study['arms'][name]['bytes']==width, 'F270 unexpected root size')
            file = archive(page,270,name+'.npz',study['updates'][name]['raw'])
            if file:
                rows = predictions(file,width)
                models['F270 · '+name] = dict(ref='F263 Mean',options={
                    name:summary('F263 Mean',rows,width,3,study['arms'][name])})
    for n,name in ((272,'Categorical'),(274,'Protected')):
        if n not in sources or 'F263 Mean' not in page['blocks']:
            continue
        study = sources[n][0]
        file = archive(page,n,'results.npz',study['raw'])
        if file:
            with np.load(file,allow_pickle=False) as raw:
                require(raw['ids'][selected].tolist()==[b['source']['ids'] for b in blocks],
                        f'F{n} source rows differ from F263')
                pred = raw['pred']
                require(pred.shape==(4,2048,64),f'Unexpected F{n} prediction dimensions')
                choices = {}
                for d in (3,2,1,0):
                    key = str(8<<d)+' tokens'
                    item = summary('F263 Mean',sample(pred[d]),12,d,study['levels'][d])
                    item['symbols'] = packet_rows(raw[f'wire{d}'],d)
                    item['expanded'] = {j:packet_rows(raw[f'down{d}{j}'],j) for j in range(d)}
                    choices[key] = item
                models[f'F{n} · '+name] = dict(ref='F263 Mean',options=choices)
    return models


def prepare(page,sources,bank):
    return dict(transfers=transfers(page,sources,bank),
                galleries=galleries(page,sources,bank),
                compact=compressed(page,sources,bank))


def _interval(point):
    return ' – '.join(metric(x) for x in point['ci95'])


def transfer_chapter(page):
    studies = page['studies']
    sets = page['followups']['transfers']
    intro = ["""<p>Keep the original message for reading. Use a separate key to find it.
       If Sue receives a pen from Ben, the story rule says she will pass it back.
       Two descriptions of the transfer should predict that same return.</p>"""]
    if sets:
        intro.append(f"""<div class="controls live">
          {select('transfer-set','Names and sentence pattern',list(sets))}
          {select('transfer-row','Comparison',['1 · same order','2 · same order','3 · opposite order','4 · opposite order'],2)}
          </div>
          <div id="transfer-example" class="live" aria-live="polite"></div>
          <p class="note">A higher cosine means a closer match. Each card shows the search key
          read as text. The winning address opens the original saved message. Ties earn half
          credit and open the first stored address. We label the correct choice A for display.</p>""")
    else:
        intro.append(ui.pending(265,'No verified query pairs available in this snapshot.'))
    intro.append("""<details><summary>How the keys work</summary>
       <p><strong>Vector</strong> searches with the stored detail itself.
       <strong>Order</strong> predicts a handoff by the first person mentioned.
       <strong>Consequence</strong> predicts a handoff by the recipient.
       Order and Consequence train on the same collection of scripted futures with different assignments.
       No true future is supplied at lookup. A cached key adds 1,024 bytes to the 1,024-byte detail.</p>
       <p>Each sentence contains eight subwords. Compare two candidates with the same words, swapping only
       the people. The correct choice has the same giver and recipient as the query. The two names can
       appear in either order. Each example is one of four fixed comparisons per setting.</p></details>""")
    rows = []
    if 265 in studies and 260 in studies and 'arms' in studies[265]:
        arms = dict(Vector=studies[260]['arms']['Vector'], **studies[265]['arms'])
        for order in ('same','opposite'):
            rows.append([ui.ref(265)+' '+order.title(), *[
                metric(arms[k]['retrieval'][order+'_order']['half_credit']['estimate']) for k in KEYS]])
    if 271 in studies:
        for label in ACTORS:
            arms = studies[271]['panels'][label]['arms']
            for family,caption in zip(SLICES,('original','new verbs','new syntax'),strict=True):
                rows.append([ui.ref(271)+f' {label} · {caption}', *[
                    metric(arms[k]['cases'][family]['opposite']['half_credit']['estimate']) for k in KEYS]])
    if rows:
        intro.append('<h3>How well did each method find the original event?</h3>'+
          table('Choices with half credit for ties', ['Panel','Vector','Order','Consequence'],rows,'followtable')+
          '<p class="note">F265 shows both name orders. F271 shows the harder opposite-order cases. '
          'Familiar and New refer to the names seen while fitting the key. The text encoder may know them all. '
          'The new syntax changes word positions, voice and other cues together.</p>')
    if 271 in studies:
        rows = []
        test = studies[271]['panels']['New']['arms']['Consequence']['cases']['bare']['opposite']
        intro.append('<p class="callout"><strong>Look inside the average.</strong> With unfamiliar names, '
                     'new syntax and the opposite name order, Consequence scored '
                     f'{metric(test["half_credit"]["estimate"])} overall. It reached '
                     f'{metric(test["frames"]["7"])} on “B was given the object by A” and '
                     f'{metric(test["frames"]["6"])} on “A gave B the object again”. '
                     'The study required every sentence pattern to beat 50%.</p>')
        for label in ACTORS:
            arms = studies[271]['panels'][label]['arms']
            for i,caption in enumerate(('original','verbs','syntax')):
                case = arms['Consequence']['cases'][SLICES[i]]
                a = case['opposite']
                rows.append([f'{label} · {caption}', metric(case['same']['half_credit']['estimate']),
                             _interval(a['half_credit']),metric(a['opened_exact'])])
        intro.append('<details><summary>Both orders and exact reads for Consequence</summary>'+
                     table('F271 · 4,224 comparisons per order and row',
                     ['Names and wording','Same order','Opposite, 95% interval','Opposite, strict + exact'],rows,
                     'followtable')+'<p class="note">Strict + exact requires a strict win and an exact eight-token read of the desired candidate.</p></details>')
    else:
        intro.append(ui.pending(271,'No verified transfer to new names and syntax yet.'))
    earlier = '<details class="earlier"><summary>Earlier comparisons with language pretraining and three-byte writers</summary>'+ui.roles(page)+'</details>'
    return section('transfer','Search · F265 and F271','Can a predicted return guide a lookup?', ''.join(intro))+earlier


def animal_chapter(page):
    studies = page['studies']
    sets = page['followups']['galleries']
    if 269 in studies:
        vector = studies[269]['arms']['Vector']
        intro = [f'''<p>Vector read the animal family correctly in <strong>{metric(vector["direct"]["full"]["family"])}</strong>
            of the story fragments. Given four other fragments, it chose the matching family
            <strong>{metric(vector["message"]["full"]["intact"]["estimate"])}</strong> of the time.
            Guessing gives 25%. Try both directions of each pair.</p>''']
    else:
        intro = ['''<p>Give the reader a fragment about a cat. Can it find the kitten among four other
            fragments? The gallery tests a word family. A mention of a toy animal can still count.</p>''']
    if sets:
        intro.append(f"""<div class="controls live">
          {select('gallery-set','Gallery',list(sets))}{select('gallery-model','Reader',MODELS)}
          {ui.chooser('gallery-row',['Example 1'])}
          {select('gallery-target','Query word',FAMILIES)}</div>
          <div id="gallery-example" class="live" aria-live="polite"></div>
          <p class="note">Higher cosine means a closer message. The target is the paired label in this test.
          Ties split one vote. A readout is shown beneath a fragment whenever it differs from the source.</p>""")
    elif 268 in studies:
        intro.append('<p>The first eight held-out windows are shown below. This panel contains no model scores.</p>'+
                     table('F268 · First natural episode', ['Word','Eight tokens'],
                     [[e(row['marker']),e(row['text'])] for row in studies[268]['report'][0]],'followtable'))
    else:
        intro.append(ui.pending(269,'The gallery awaits verification.'))
    if 269 in studies or 267 in studies:
        rows = []
        for name in (*MODELS,'Dense'):
            cols = [name]
            if 267 in studies:
                arm = studies[267]['arms'][name]
                view = arm.get('message',arm['context'])
                cols.extend([metric(view[k]['primary']['estimate']) for k in ('animal','action','theme')])
            if 269 in studies:
                arm = studies[269]['arms'][name]
                view = arm.get('message',arm['controls']['context'])
                cols.extend([metric(view[k]['intact']['estimate']) for k in ('full','strict')])
            rows.append(cols)
        labels = ['Reader']
        if 267 in studies:
            labels.extend(['Animal','Action','Theme'])
        if 269 in studies:
            labels.extend(['Stories','Subset'])
        intro.append('<h3>Four-way retrieval across the full panels</h3>'+
                     table('Correct family · guessing gives 25%',labels,rows,'followtable') +
                     '<p class="note">Vector and Mean use F259. Prior starts from F261 language-pretrained Vector. '
                     'Spread uses F262’s three-byte message. Dense uses the F258 contextual baseline and has no separate decoder here.</p>')
    if 267 in studies:
        intro.append(f'<p>{ui.ref(267)} controls the wording. The animal comparison changes the person, action, animal word, voice and which half contains the target. The examples and scores use the checked replay.</p>')
    if 268 in studies:
        intro.append(f'<p>{ui.ref(268)} reserved 64 sets of eight independent story fragments. '
                     'Each set has cat, dog, rabbit and horse on one side and kitten, puppy, bunny and pony on the other. '
                     'The marker moves between positions four and seven. The 40-set subset excludes ambiguous cases '
                     'such as toy animals and overlaps the full panel. The labels test word families.</p>')
    if 269 in studies:
        rows = []
        for model in MODELS:
            arm = studies[269]['arms'][model]
            full = arm['message']['full']
            intact = full['intact']
            rows.append([model,_interval(intact),metric(arm['direct']['full']['family']),
                         metric(intact['joint']['rate']),metric(full['fixed']['estimate']),
                         metric(full['neutral']['estimate'])])
        intro.append('<details><summary>Natural text controls and uncertainty</summary>'+
                     table('F269 · 512 intact queries', ['Writer','95% interval','Read family','Found + read','Fixed context','Neutral'],rows,'followtable')+
                     '<p>Read family checks the decoded marker alone. Found + read requires the correct address and the correct family in the decoded text. '
                     'Fixed context offers four variants of each candidate with only the animal changed. '
                     'Neutral replaces the animal with “pet” on both sides. '
                     'The intervals describe these four word pairs. The primary Vector test required 40% retrieval plus directional, interval and decoded-gain checks.</p></details>')
    if 273 in studies:
        study = studies[273]
        rows = []
        for name in ('Raw','Shift','Future'):
            a = study['arms'][name]
            natural_read = a['natural']['full']['intact']
            rows.append([name,metric(study['temporal']['arms'][name]['accuracy']),
                         metric(natural_read['estimate']),_interval(natural_read),
                         metric(a['roles']['centered']['opposite_order']['half_credit'])])
        intro.append('<h3>Does predicting the next phrase change the search?</h3>'+
            f'<p>{ui.ref(273)} Raw keeps the original Vector key. Future learns to predict the next eight subwords '
            'as two slots. Shift trains against the same targets assigned to different rows. '
            'Their lookups always open the original saved detail.</p>'+
            table('F273 · same open panels', ['Key','Next phrase','Animals','Animal 95% interval','Role reversal'],
                  rows,'followtable')+
            '<p class="note">Next phrase asks which of four continuations really came next. Animals tests which '
            'of four other stories contains the related word. Role reversal offers two choices in opposite name order. '
            'The four archived F273 examples use the same controls whenever F269 is available.</p>')
    return section('animals','Word families · F267–F269','Does a cat find a kitten?', ''.join(intro))


def compact_chapter(page):
    studies = page['studies']
    models = page['followups']['compact']
    items = ['''<p>A 64-token passage occupies 128 bytes as saved IDs. The full two-slot
       root takes 1,024 bytes. Compare its actual readout with one made through a narrower channel.</p>''']
    if models:
        items.append(f"""<div class="controls live">
          {ui.chooser('compact-row',[f'Block {i:,}' for i in ui.BLOCKS])}
          {select('compact-method','Method',list(models))}
          {select('compact-policy','Where to round',['Root only','Also on descent','Every edge'])}
          {select('compact-bits','Bits per value',['1 bit · 64 B','2 bits · 128 B','4 bits · 256 B','8 bits · 512 B'],1)}
          {select('compact-level','Tokens per node',['64','32','16','8'])}</div>
          <div class="live" id="compact-example" aria-live="polite"></div>
          <p class="note">Each mark stands for a token. An orange mark and a lower bar indicate a mismatch.
          Positions are counted from one. The reader expands each supplied root without seeing the source.
          Panel scores cover all 2,048 blocks. A node is exact only when every token it spans matches.</p>""")
    else:
        items.append(ui.pending(266,'This snapshot has no matched root example archives.'))
    if 266 in studies:
        rows = []
        for model in ('Mean','Vector'):
            scores = studies[266]['arms'][model]
            for b in (16,8,4,2,1):
                def cell(kind):
                    x = scores[('root' if b==16 else kind)+str(b)]
                    return metric(x['acc'])+' / '+metric(x['exact'])
                rows.append([f'{model} · {64*b:,} B',cell('root'),cell('descent'),cell('tree')])
        items.append('<h3>What if rounding happens at every level?</h3>'+
            table('F266 · correct tokens / exact 64-token passages', ['Root','Root only','Also on descent','Every edge'],rows,'followtable')+
            '<p class="note">Root only rounds the stored vectors. Descent also rounds every reconstructed child. '
            'Every edge rounds the writer’s children as well. Only the root is kept. '
            'The same FP16 baseline appears in each column. All rows cover the same 2,048 passages.</p>')
    if 270 in studies:
        rows = []
        for name in ('Sign','Ramp','Two'):
            a = studies[270]['arms'][name]
            rows.append([name,f'{a["bytes"]} B',metric(a['acc']),metric(a['exact']),metric(a['uncut']),metric(a['shuffle'])])
        items.append('<h3>What if the model trains through the bottleneck?</h3>'+
            table('F270 · trained from F263 Mean', ['Reader','Root','Tokens','Whole passage','Unrounded','Replaced'],rows,'followtable')+
            '<p class="note">Sign starts with a hard one-bit root. Ramp blends in the hard sign over 10,000 updates. '
            'Two uses the ramp with two bits per component. Evaluation always uses hard choices. '
            'Unrounded and Replaced show token accuracy with the precision constraint removed or the root replaced.</p>')
    else:
        items.append(ui.pending(270,'Training through a rounded root awaits verification.'))
    layers = [n for n in (272,274) if n in studies]
    if layers:
        rows = []
        for n in layers:
            study = studies[n]
            for d,record in enumerate(study['levels']):
                child = record['expand'].get(str(d-1)) if d else None
                rows.append([ui.ref(n)+f' · {8<<d} tokens',metric(record['acc']),metric(record['exact']),
                             metric(record['donor']),metric(child['symbol']) if child else '—',
                             metric(child['both']) if child else '—'])
        items.append('<h3>Can twelve bytes restore another pair of summaries?</h3>'+
            table('Discrete choices at every level', ['Node size','Tokens','Whole node','Replaced','Child IDs','Both children'],rows,'followtable')+
            '<p class="note">Each node stores eight 12-bit choices. Each parent must predict sixteen choices for two children. '
            'The last two columns check the immediate expansion against the actual saved child IDs. '
            'These models start from F264 G4. F263 Mean is a visual reference with a different training history.</p>')
        for n in layers:
            study = studies[n]
            if 'initial' in study and 'training' in study:
                where = ('shares one Transformer across all levels' if n==272 else
                         'freezes the original leaf and uses a separate Transformer above it')
                items.append(f'<p>{ui.ref(n)} {where}. After {study["training"]["steps"]:,} updates '
                    f'the leaf reads {metric(study["levels"][0]["acc"])} of tokens correctly, '
                    f'compared with {metric(study["initial"][0]["acc"])} before training. '
                    f'There are {study["levels"][3]["unique"]:,} distinct root packets for the 2,048 passages.</p>')
    else:
        items.append(ui.pending(272,'The fully categorical tree awaits verification.'))
    return section('compact','Storage · Rounded and categorical messages','Can the root fit in fewer bytes?', ''.join(items))


def chapters(page,base):
    """Keep related questions together. Every link is also a usable no-script anchor."""
    extras = ui.additions(page)
    shortcut = '<p class="jump"><a href="#sizes">Bytes and accuracy ↓</a> <a href="#slots">Slot maps ↓</a></p>'
    reading = ui.examples(page).replace('</h2>','</h2>'+shortcut,1)
    rows = [
        ('read','Two slots',reading+ui.overview(page)+ui.slots(page)),
        ('transfer','Transfers',transfer_chapter(page)),
        ('animals','Animals',animal_chapter(page)),
        ('tree','Tree',ui.tree(page)),
        ('compact','Small roots',compact_chapter(page)),
        ('evidence','Evidence',ui.evidence(page,base,READINGS)+extras+ui.method(page)),
    ]
    menu = [(key,title) for key,title,_ in rows]
    main = ''.join(f'<div class="chapter" data-chapter="{key}">{content}</div>'
                   for key,_,content in rows)
    return menu,main


STYLE = r"""
html{scroll-padding-top:3.85rem}
nav.frame{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));padding:.55rem 0;
    gap:.2rem;position:sticky;top:0;z-index:2;background:var(--page)}
nav.frame a{text-align:center;border-radius:.35rem;line-height:1.3;padding:.75rem .15rem}
nav.frame a[aria-current]{background:var(--sea);color:white}
nav.frame a[aria-current]:focus-visible{outline-color:var(--blue)}
.hero{padding:clamp(1.4rem,4vw,3.2rem) 0 clamp(1.3rem,3vw,2.7rem)}
section{padding:clamp(1.65rem,4.1vw,3rem) 0}
.jump{display:flex;flex-wrap:wrap;gap:.4rem 1.35rem;font-size:.9rem;font-weight:620}
.bookmark{align-self:end;padding:.65rem .12rem;font-weight:630;font-size:.86rem}
.records li{scroll-margin-top:.45rem}
.earlier{padding:1rem 0}
.earlier section{padding:1rem 0}
.stimulus,.candidates>div,.retrieval,.answer,.comparison{padding:1rem 1.12rem;
   background:var(--paper);border:1px solid var(--line);border-radius:.65rem;overflow-wrap:anywhere}
.stimulus{background:var(--deep);color:#f9fcfa;border:none}
.stimulus .caption{color:#a1e5cc}
.caption{font-weight:700;font-size:.87rem;color:var(--sub)}
.phrase{font:1.36rem/1.4 var(--serif);margin:.3rem 0 .1rem;max-width:none;white-space:pre-wrap}
.stimulus .phrase{font-size:1.54rem;line-height:1.3}
.stimulus small{color:#daebef}
.candidates,.retrievals,.choices{display:grid;gap:.7rem;grid-template-columns:repeat(2,minmax(0,1fr));margin-top:.7rem}
.retrievals{grid-template-columns:repeat(3,minmax(0,1fr))}
.retrieval{padding:.95rem 1rem}
.retrieval h4,.answer h4,.comparison h4{font-size:1rem;margin:0;line-height:1.35;font-weight:700}
.retrieval h4,.answer h4,.comparison h4,.comparison .balance,.scorepair{display:flex;flex-wrap:wrap;
    justify-content:space-between;gap:.35rem .55rem;align-items:center}
.retrieval .phrase{font-size:1.19rem;margin-top:.2rem}
.retrieval .caption{display:block;margin-top:.7rem;font-size:.79rem}
.scorepair{padding-bottom:.6rem;margin:.5rem 0;border-bottom:1px solid var(--line);
    color:var(--sub);font:.91rem/1.5 var(--mono)}
.scorepair .high{font-weight:700;color:var(--ink);text-decoration:underline;text-underline-offset:.2em}
.status{font-size:.8rem;color:var(--sub);font-weight:700}
.hit{background:#e6f5ef;border-color:#74b9ab}
.hit .status,.truth .status,.correct{color:var(--sea)}
.miss{background:#ffefe5;border-color:#d99175}
.miss .status,.error{color:var(--rust)}
.answer .score{font:.91rem/1.4 var(--mono)}
.answer small,.comparison small{color:var(--sub)}
.answer.truth{border:2px solid var(--sea)}
.comparison{margin-top:.8rem}
.comparison .balance{font: .91rem/1.3 var(--mono)}
.ticks{display:grid;grid-template-columns:repeat(64,1fr);height:1.2rem;align-items:end;gap:2px;margin:.55rem 0 .8rem}
.ticks i{height:100%;background:var(--sea);border-radius:2px 2px 0 0}
.ticks i.err{height:37%;background:var(--rust)}
.ticks i:nth-child(8n+1){margin-left:.17rem}
.ticks i:first-child{margin-left:0}
.comparison .textline{font-size:1rem}
.comparison .balance{padding-top:.64rem;margin-top:.52rem;border-top:1px solid var(--line)}
.comparison small{display:block;margin-top:.37rem}
.replacements{display:grid;grid-template-columns:3.5rem repeat(3,minmax(0,1fr));gap:.3rem .55rem;
     font:.89rem/1.52 var(--mono)}
.replacements span{overflow-wrap:anywhere}
.replacements strong{font:650 .85rem var(--sans)}
.packets-row{display:grid;grid-template-columns:7rem repeat(8,minmax(0,1fr));gap:.35rem;margin:.25rem 0;
  align-items:center;font: .9rem/1.55 var(--mono)}
.packets-row code{font-size:inherit;text-align:center;color:var(--ink);padding:.22rem .2rem;
   border-radius:.28rem;background:var(--mist)}
.packets-row code:nth-of-type(n+5){background:var(--sky)}
.packets-row code.changed{background:var(--sand);color:var(--rust);text-decoration:underline}
.packets-row span{font-weight:600;font-size:.85rem}
.symbol-panel h4{margin:1rem 0 .55rem}
.symbol-panel h5{color:var(--sub);font-size:.85rem;margin:.7rem 0 .25rem}
.symbol-panel small{display:block;color:var(--sub);font-size:.82rem;margin-bottom:.7rem}
.comparison h4 .caption{font-weight:550}
.followtable td,.followtable th{padding:.76rem .7rem}
.followtable tr th:first-child{max-width:none}
@media(max-width:960px){
 .retrievals{grid-template-columns:minmax(0,1fr)}
 .retrieval .caption{margin-top:.45rem}
 .retrieval .scorepair{justify-content:flex-start;gap:1.6rem}
 .retrieval .description{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem}
}
@media(max-width:820px){
 .responsive table,.responsive tbody,.responsive caption{display:block;white-space:normal}
 .responsive thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 .responsive tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));padding:.8rem .95rem;
     gap:.55rem .9rem;text-align:left;border-bottom:1px solid var(--line)}
 .responsive tbody tr:last-child{border:none}
 .responsive tbody tr th:first-child{grid-column:1/-1;max-width:none;position:static;background:none}
 .responsive tbody tr td,.responsive tbody tr th{border:none;padding:0;overflow-wrap:anywhere}
 .responsive #packets td,.responsive.chart tbody tr td{width:auto;min-width:0}
 .responsive tbody td::before{content:attr(data-column);font-size:.77rem;font-weight:580;color:var(--sub);display:block}
 .responsive tbody tr.four{grid-template-columns:repeat(4,minmax(0,1fr))}
 .responsive tbody tr.two{grid-template-columns:repeat(2,minmax(0,1fr))}
 .ticks{gap:1px}
 .ticks i:nth-child(8n+1){margin-left:.08rem}
}
@media(max-width:710px){
 html{scroll-padding-top:5.6rem}
 nav.frame{grid-template-columns:repeat(3,minmax(0,1fr));padding:.3rem 0}
 nav.frame a{padding:.63rem .1rem;font-size:.87rem}
 .responsive tbody tr.four{grid-template-columns:repeat(2,minmax(0,1fr))}
 .packets-row{grid-template-columns:repeat(8,minmax(0,1fr));gap:.18rem}
 .packets-row span{grid-column:1/-1}
}
@media(max-width:560px){
 .choices,.candidates,.retrieval .description{grid-template-columns:1fr;gap:.45rem}
 .retrieval .description{gap:0}
 .retrievals{gap:.5rem}
 .responsive tbody tr,.responsive tbody tr.two,.responsive tbody tr.four{grid-template-columns:1fr;gap:.2rem}
 .responsive tbody td{display:flex;flex-wrap:wrap;gap:0 .65rem;justify-content:space-between;align-items:center}
 .responsive.chart .bar{display:block}
 .responsive.chart .bar i{display:none}
 .stimulus,.candidates>div,.retrieval,.answer,.comparison{padding:.85rem .78rem}
 .stimulus .phrase{font-size:1.32rem}
 .phrase{font-size:1.2rem}
 .comparison .textline{font-size:.93rem}
 .comparison h4{font-size:.94rem}
 .replacements{grid-template-columns:1.88rem repeat(3,minmax(0,1fr));gap:.3rem;font-size:.78rem}
 .replacements strong{font-size:.75rem}
 .packets-row{grid-template-columns:repeat(4,minmax(0,1fr))}
 .ticks{height:.95rem}
}
@media print{
 nav.frame{display:none}
 .chapter[hidden]{display:block!important}
 .controls,.live{display:none!important}
}
"""


SCRIPT = r"""
 // Stored sources and decodes are untrusted text. Insert them only as text nodes.
 const more = data.more;
 function describe(text, decoded, heading) {
   const n=el('div',undefined,'stimulus');
   n.append(el('div',heading,'caption'),el('p',text.trim(),'phrase'));
   if(decoded!=null && decoded!==text) n.append(el('small','Read as “'+decoded.trim()+'”'));
   return n;
 }
 function phrase(label,text) {
   const out=el('div');
   out.append(el('span',label,'caption'),el('p',text==null?'Not archived':text.trim(),'phrase'));
   return out;
 }
 const cos = n => n==null ? 'zero norm' : n.toFixed(5);
 function transferSample() {
   const row=Object.values(more.transfers)[active('transfer-set')][active('transfer-row')];
   const target=$('transfer-example');
   const candidates=el('div',undefined,'candidates'), readers=el('div',undefined,'retrievals');
   candidates.append(phrase('A · Same transfer',row.correct),phrase('B · Names reversed',row.reverse));
   target.replaceChildren(describe(row.query,row.decoded,'Query · '+row.order+' name order'),candidates,readers);
   for (const [name, key] of Object.entries(row.keys)) {
     const a=key.choice==='same', b=key.choice==='reversed';
     const card=el('div',undefined,'retrieval '+(a?'hit':b?'miss':''));
     const h=el('h4',name);
     h.append(el('span',a?'A · Correct':b?'B · Reversed':'Tie','status'));
     const numbers=el('div',undefined,'scorepair');
     numbers.append(el('span','A '+cos(key.cos[0]),a?'high':''),el('span','B '+cos(key.cos[1]),b?'high':''));
     const texts=el('div',undefined,'description');
     const forecast={Vector:'Original key',Order:'Predicted handoff',Consequence:'Predicted return'};
     texts.append(phrase(forecast[name],key.forecast),
                  phrase('Text at chosen address',key.opened));
     card.append(h,numbers,texts);
     readers.append(card);
   }
 }
 function loadGallery() {
   const panel=Object.values(more.galleries)[active('gallery-set')];
   const control=$('gallery-row');
   const method=$('gallery-model');
   const previous=method.options[active('gallery-model')]?.textContent;
   const labels=Object.keys(panel.fixed[0].methods);
   method.replaceChildren();
   labels.forEach((text,i)=>{
     const node=el('option',text);
     node.value=String(i);
     method.append(node);
   });
   method.options[Math.max(0,labels.indexOf(previous))].selected=true;
   const choices=panel.full?panel.full.text.map((_,i)=>'Line '+(i+3)):
       panel.fixed.map((x,i)=>x.line?'Line '+x.line+' · '+x.side:'Example '+(i+1));
   $('gallery-target').closest('label').hidden=!panel.full;
   control.replaceChildren();
   choices.forEach((text,i)=>{
     const node=el('option',text);
     node.value=String(i);
     control.append(node);
   });
   control.options[0].selected=true;
   gallerySample();
 }
 function gallerySample() {
   const panel=Object.values(more.galleries)[active('gallery-set')];
   const method=$('gallery-model').options[active('gallery-model')].textContent;
   const i=active('gallery-row'), k=active('gallery-target');
   let sample=panel.fixed[i], view, label='Query';
   if (panel.full) {
     const full=panel.full;
     const selected=full.methods[method], matrix=selected.matrices[i];
     const base=k<4?4:0;
     const candidates=full.text[i].slice(base,base+4);
     const score=k<4 ? matrix[k] : matrix.map(x=>x[k-4]);
     const nearest=score.map((x,j)=>x>=Math.max(...score)-1e-9?j:-1).filter(x=>x>=0);
     view={query:selected.decoded[i][k],cos:score,nearest,decodes:selected.decoded[i].slice(base,base+4)};
     sample={query:full.text[i][k],candidates,correct:k%4};
     label+=' · '+full.families[k]+' → '+full.families[base+k%4];
     label+=full.strict.includes(i+3)?' · In subset':' · Outside subset';
   } else {
     view=sample.methods[method];
     if(method==='Future'||method==='Shift'||method==='Raw') label+=' · '+method+' lookup · Original reader';
   }
   const target=$('gallery-example'), grid=el('div',undefined,'choices');
   target.replaceChildren(describe(sample.query,view.query,label),grid);
   sample.candidates.forEach((text,j)=>{
     const right=j===sample.correct, chosen=view.nearest.includes(j);
     const flags=[];
     if (chosen) flags.push(view.nearest.length>1?'Joint nearest':'Nearest');
     if (right) flags.push('Target');
     const card=el('div',undefined,'answer'+(right?' truth':'')+(chosen?(right?' hit':' miss'):''));
     const h=el('h4','ABCD'[j]+' ');
     if (flags.length) h.append(el('span',flags.join(' · '),'status'));
     h.append(el('span',cos(view.cos[j]),'score'));
     card.append(h,el('p',text.trim(),'phrase'));
     if (view.decodes[j]!==text) card.append(el('small','Read as “'+view.decodes[j].trim()+'”'));
     grid.append(card);
   });
 }
 function rootPanel(name, value, source, bytes, count, stats) {
   const card=el('div',undefined,'comparison');
   const h=el('h4',name);
   const amount=count>1?count+' × '+bytes+' B = '+(count*bytes).toLocaleString('en-US')+' B':
                          bytes.toLocaleString('en-US')+' B';
   h.append(el('span',amount,'caption'));
   const ticks=el('div',undefined,'ticks'), balance=el('div',undefined,'balance');
   ticks.setAttribute('aria-hidden','true');
   value.ids.forEach((token,i)=>{
     const same=token===source.ids[i];
     const node=el('i',undefined,same?'':'err');
     node.title='Position '+(i+1)+(same?' · correct':' · mismatch');
     ticks.append(node);
   });
   const n=matched(value,source);
   balance.append(el('span',n+' / 64 correct','correct'),
                  el('span',(64-n)+' errors',n===64?'correct':'error'));
   card.append(h,ticks,pieces(value,source,0),balance,el('small','Full panel · '+stats));
   return card;
 }
 function changes(source, base, trial) {
   const details=el('details'), rows=el('div',undefined,'replacements');
   for(const label of ['#','Source','Full','Small']) rows.append(el('strong',label));
   let count=0;
   source.ids.forEach((id,i)=>{
     if (base.ids[i]===id && trial.ids[i]===id) return;
     count++;
     rows.append(el('span',String(i+1)));
     for (const x of [source,base,trial]) {
       const node=el('span',labelPiece(x.pieces[i]),x.ids[i]===id?'':'error');
       node.title='Token ID '+x.ids[i];
       rows.append(node);
     }
   });
   details.append(el('summary','Compare all changed positions ('+count+')'));
   if (count) {
     details.append(el('p','A middle dot marks a space. Red text marks a changed subword.','note'),rows);
   }
   return details;
 }
 function symbols(start,models,i) {
   const box=el('details',undefined,'symbol-panel');
   box.append(el('summary','Inspect the 12-byte packets'),
     el('p','Each color group holds four 12-bit IDs for one slot. The reader only receives the starting packets. At lower levels, compare the writer’s stored IDs with those predicted from above. Underlines mark unequal IDs. Numerical distance between IDs carries no meaning.','note'));
   function packet(label,got,target) {
     const row=el('div',undefined,'packets-row');
     row.append(el('span',label));
     got.flat().forEach((symbol,j)=>{
       const code=el('code',String(symbol),target && symbol!==target.flat()[j]?'changed':'');
       code.title='Slot '+(1+Math.floor(j/4))+' · Group '+(1+j%4);
       row.append(code);
     });
     return row;
   }
   for (let d=start.depth;d>=0;d--) {
     const width=8<<d;
     const rows=models[width+' tokens'].symbols[i], supplied=d===start.depth;
     const group=supplied?box:el('details');
     group.append(el(supplied?'h4':'summary',supplied?'Starting packets':width+' tokens per child'));
     rows.forEach((ids,j)=>{
       group.append(el('h5','Positions '+(j*width+1)+'–'+((j+1)*width)),packet('Written',ids));
       if (!supplied) group.append(packet('Predicted',start.expanded[d][i][j],ids));
     });
     if(!supplied)box.append(group);
   }
   return box;
 }
 function compactSample() {
   const target=$('compact-example'), model=Object.keys(more.compact)[active('compact-method')];
   const rounded=model.startsWith('F266'), categorical=model.startsWith('F272')||model.startsWith('F274');
   for(const name of ['compact-bits','compact-policy']) $(name).closest('label').hidden=!rounded;
   $('compact-level').closest('label').hidden=!categorical;
   const i=active('compact-row'), settings=more.compact[model];
   const option=rounded?['root','descent','tree'][active('compact-policy')]+[1,2,4,8][active('compact-bits')]:
     categorical?[64,32,16,8][active('compact-level')]+' tokens':Object.keys(settings.options)[0];
   const choice=settings.options[option];
   if (!choice) {
     target.replaceChildren(el('p','This setting has no example archive in the current snapshot.','pending'));
     return;
   }
   const sample=data.blocks[settings.ref][i], value=choice.rows[i];
   const source=sample.source, full=sample.answers[choice.depth];
   const count=8>>choice.depth;
   const initial=el('div',undefined,'sheet');
   initial.append(line('Source',source,null,0,'128 B · 64 tokens'));
   const width=64/count;
   const condition=rounded?'One rounded root with the same weights.':
       categorical?'A different model trained to recover discrete messages at every level.':
         'A model trained from F263 Mean using a smaller root.';
   const explanation=(count===1?'One root':count+' independent roots')+' per read · '+width+' tokens each. '+condition;
   const opened=target.querySelector('details')?.open;
   const packetState=Array.from(target.querySelectorAll('.symbol-panel,.symbol-panel details'),item=>item.open);
   const details=changes(source,full,value);
   details.open=Boolean(opened);
   target.replaceChildren(initial,el('p',explanation,'note'),
       rootPanel('Full · '+settings.ref,full,source,1024,count,choice.stats[0]),
       rootPanel('Small · '+model,value,source,choice.bytes,count,choice.stats[1]),details);
   if (choice.symbols) {
     const box=symbols(choice,settings.options,i);
     [box,...box.querySelectorAll('details')].forEach((node,j)=>node.open=Boolean(packetState[j]));
     target.append(box);
   }
 }
 listen(['transfer-set','transfer-row'],transferSample);
 listen(['gallery-set'],loadGallery);
 listen(['gallery-model','gallery-row','gallery-target'],gallerySample);
 listen(['compact-row','compact-method','compact-policy','compact-bits','compact-level'],compactSample);

 // Narrow screens need explicit labels even when a table is wider than the display.
 document.querySelectorAll('.tablewrap:not(.matrix):not(.chart),#tree .chart').forEach(wrapper=>{
   const names=Array.from(wrapper.querySelectorAll('thead th'),x=>x.textContent);
   for (const row of wrapper.querySelectorAll('tbody tr')) {
     const cells=Array.from(row.querySelectorAll('td'));
     if (cells.length===2 || cells.length===4) row.className=cells.length===2?'two':'four';
     cells.forEach((cell,i)=>cell.dataset.column=names[i+1]);
   }
   wrapper.classList.add('responsive');
 });
 // Use visible option labels so a bookmark survives new models being added to a menu.
 const links=new Map();
 function bookmark(anchor,fields) {
   const controls=Object.entries(fields).map(([name,id])=>[name,$(id)]);
   if (!controls.every(([,node])=>node)) return;
   const link=el('a','Link to selection','bookmark');
   controls[0][1].closest('.controls').append(link);
   function update() {
     const params=new URLSearchParams();
     for(const [key,node] of controls) {
       if(node.closest('label').hidden) continue;
       const option=node.options[active(node.id)];
       if(option)params.set(key,option.textContent);
     }
     link.href='#'+anchor+'?'+params.toString();
     link.textContent='Link to selection';
   }
   controls.forEach(([,node])=>node.addEventListener('change',update));
   links.set(anchor,params=>{
     for(const [key,node] of controls) {
       if(!params.has(key))continue;
       const option=Array.from(node.options).find(x=>x.textContent===params.get(key));
       if(!option||node.closest('label').hidden) {
         link.textContent='Selection unavailable · Link to current view';
         return;
       }
       option.selected=true;
       node.dispatchEvent(new Event('change'));
     }
   });
   update();
 }
 bookmark('read',{row:'row',input:'condition',view:'display',writers:'filter'});
 bookmark('transfer',{set:'transfer-set',comparison:'transfer-row'});
 bookmark('animals',{set:'gallery-set',reader:'gallery-model',row:'gallery-row',word:'gallery-target'});
 bookmark('tree',{row:'block-row',writer:'block-model',width:'block-depth'});
 bookmark('compact',{row:'compact-row',method:'compact-method',round:'compact-policy',
                     bits:'compact-bits',tokens:'compact-level'});
 const pages=Array.from(document.querySelectorAll('.chapter'));
 function chapter() {
   const [anchor,query]=location.hash.slice(1).split('?'), dest=anchor?$(anchor):null;
   if(query && links.has(anchor))links.get(anchor)(new URLSearchParams(query));
   const current=dest?.closest('.chapter') || pages[0];
   pages.forEach(node=>node.hidden=node!==current);
   document.querySelectorAll('nav a').forEach(link=>{
     if(link.getAttribute('href')==='#'+current.dataset.chapter)link.setAttribute('aria-current','page');
     else link.removeAttribute('aria-current');
   });
   if(dest) {
     for(let ancestor=dest.parentElement;ancestor;ancestor=ancestor.parentElement)
       if(ancestor.tagName==='DETAILS')ancestor.open=true;
     dest.scrollIntoView({block:'start'});
   }
 }
 window.addEventListener('hashchange',chapter);
 chapter();
"""
