"""Optional Stories chapter for live-writer and reader-preservation comparisons.

Use the --readers option with subword_natural_guide.py or subword_depth_guide.py.
This module reads only digest-bound report data. No fitting or inference.
"""
from base64 import b64decode

import numpy as np

import subword_guide as ui
import subword_natural_guide as stories
from subword_followups import archive
from subword_guide import e, metric, ref, require, section, table, select, chooser


TITLES = {284:'Learn to search while updating the tree',289:'Keep reading older packets during search training'}
READINGS = {n:'retention' for n in TITLES}
PINS = {
    284:'960d398d9fc7e96e61b790d4f175d6e7acadfaf1bba39105c847cccc0764d330',
}
FITS = {284:('Synopsis','Next','Shift'),289:('Current','Both')}
PAIRS = ('oo','on','no','nn','donor_on','donor_nn')
TIMES = ('0','256','1024','2048','4096','8192')
SIGNALS = {
    'Synopsis':'Match each passage with its supplied synopsis.',
    'Next':'Match each passage with its continuation, then test with a synopsis.',
    'Shift':'Pair passages with reassigned synopses within each batch.',
    'Current':'Match supplied synopses and keep reconstructing from freshly written roots.',
    'Both':'Match supplied synopses and keep reconstructing from both original and freshly written roots.',
}


def methods(page):
    for n,names in FITS.items():
        if n in page['studies']:
            for name in names:
                yield n,name,f'F{n} · {name}'


def signed(page,n,tag):
    return archive(page,n,tag+'.npz',page['studies'][n]['raw'][tag])


def vectors(wire,size):
    require(wire.shape==(size,1024) and wire.dtype==np.uint8,'Expected two FP16 slots')
    x = np.ascontiguousarray(wire).view('<f2').astype('f8')
    norm = np.linalg.norm(x.reshape(-1,256),axis=1)
    require(np.isfinite(x).all() and np.abs(norm-1).max()<.001,'Unexpected adapted packet norm')
    return x


def cosine(raw,cal,n,part):
    """Check both the extra search projection and the cheaper unprojected packet."""
    def view(key,size):
        a = vectors(raw[key],n*4)-vectors(cal[key],size).mean(0)
        return (a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)).reshape(n,4,512)
    q,p = view('q'+part,1024),view('p'+part,256)
    return q @ p.transpose(0,2,1)


def joint_check(raw,panel,decoded,record):
    """Sum the tied-choice weights on the correct destination when every ID also matches."""
    n = panel['n']
    labels = np.array(panel['truth'])
    for mode in ('two','four') if panel['rival'][0][0]>=0 else ('four',):
        votes = raw[mode+'_votes']
        exact,available = [],[]
        for direction,field in enumerate(('passage','query')):
            shape = decoded[field].shape
            sources = np.frombuffer(b64decode(panel[field[0]]),dtype='<u2').reshape(shape)
            targets = labels.argsort(1) if direction else labels
            correct = np.take_along_axis(votes[:,direction],targets[:,:,None],axis=2)[:,:,0]
            possible = (decoded[field]==sources).all(2)[np.arange(n)[:,None],targets]
            exact.append(possible*correct)
            available.append(possible)
        for key,hits in [('joint',exact),('available',available)]:
            data = record[mode][key]
            require(np.allclose(np.mean(hits,axis=(1,2)),[data['forward'],data['backward']],atol=1e-12,rtol=0)
                    and abs(np.mean(hits)-data['estimate'])<=1e-12,'Joint search and detail recovery disagree')


def gallery(page,n,name,label):
    study = page['studies'][n]
    panels = page['natural']['gallery']
    if not panels:
        return
    val = signed(page,n,name+'-val')
    if val is None:
        return
    with np.load(val,allow_pickle=False) as data:
        cal = {k:data[k] for k in ('pwire','qwire','proot','qroot')}
    for split,panel in panels.items():
        path = signed(page,n,name+'-'+split)
        if path is None:
            continue
        size = panel['n']
        view = study['views'][split][name]
        with np.load(path,allow_pickle=False) as raw:
            sim = raw['sim']
            root = raw['root']
            for key,values in (('root',root),('wire',sim)):
                require(values.shape==(size,4,4) and np.allclose(values,cosine(raw,cal,size,key),atol=1e-12,rtol=0),
                        f'F{n} {name} {key} centering or ranking changed')
            read = dict(query=raw['qp'].reshape(size,4,16),passage=raw['pp'].reshape(size,4,64))
            stories.readout_check(raw,sim,panel,read)
            joint_check(raw,panel,read,view['detail'])
            panel['decodes'][label] = dict(q=stories.packet_ids(read['query'],(size,4,16)),
                                           p=stories.packet_ids(read['passage'],(size,4,64)))
            for method,values,summary,detail in (
                (label,sim,view['key'],'Search with a learned key.'),
                (label+' · root',root,study['roots'][split][name],'Search with the updated root alone.')):
                caption = SIGNALS[name]+' '+detail+' The same adapted tree reads the chosen root.'
                stories.add_view(panel,method,values,summary,caption,writer=label)
                panel['views'][method]['frozen'] = True


def checked_examples(data,source,study,name):
    require(np.array_equal(data['ids'],source),'Mismatched 64-token retention panel')
    vectors(data['old'],len(source))
    vectors(data['new'],len(source))
    original = data['oo']
    record = {}
    for pair in PAIRS:
        observed = data[pair]
        require(observed.shape==source.shape and observed.dtype.kind in 'ui' and
                observed.min()>=0 and observed.max()<10000,'Malformed readout')
        if pair.startswith('donor_'):
            expected = np.roll(data[pair[6:]],len(source)//2,axis=0)
            require(np.array_equal(observed,expected),'Donor message comes from another position')
        hit = observed==source
        row = study['recall'][name][pair]
        require(hit.mean()==row['token'] and hit.all(1).mean()==row['exact'] and
                hit.reshape(-1,8).all(1).mean()==row['leaf'] and
                np.array_equal(hit.mean(0),study['positions'][name][pair]),'Readout report mismatch')
        record[pair] = stories.packed(observed[list(ui.BLOCKS)],'<u2')
    return record,original


def prepare(page,bank):
    """Read only completed arms. A missing split or an older study may remain absent."""
    valid = list(methods(page))
    result = dict(keys=[label for _,_,label in valid],cases={})
    if not valid or bank is None:
        return result
    for n,name,label in valid:
        gallery(page,n,name,label)
    if 257 not in page['studies']:
        return result
    file = archive(page,257,'report.bin',page['studies'][257]['splits']['report']['sha'])
    if not file:
        return result
    truth = np.fromfile(file,dtype='<u2')[768*np.arange(2048)[:,None]+np.arange(64)]
    result['source'] = stories.packet_ids(truth[list(ui.BLOCKS)],(len(ui.BLOCKS),64))
    frozen = None
    if 263 in page['studies']:
        original = archive(page,263,'Mean.npz',page['studies'][263]['updates']['Mean']['raw'])
        if original:
            with np.load(original,allow_pickle=False) as data:
                require(np.array_equal(data['ids'],truth),'F263 retention order changed')
                frozen = (data['wire3'],data['pred'][3,0])
    for n,name,label in valid:
        study = page['studies'][n]
        path = signed(page,n,name+'-report')
        if path is None:
            continue
        with np.load(path,allow_pickle=False) as raw:
            samples,old = checked_examples(raw,truth,study,name)
            if frozen is None:
                frozen = (raw['old'],old)
            require(np.array_equal(frozen[0],raw['old']) and np.array_equal(frozen[1],old),
                    'Frozen packet or readout disagrees across readers')
            result['cases'][label] = samples
    return result



def paired(row):
    lo,hi = row['ci95']
    return f"{ui.change(row['estimate'])} ({100*lo:+.2f} to {100*hi:+.2f})"


def render(page):
    studies = page['studies']
    rows,curve,comparisons,cross = [],[],[],[]
    pieces = []
    if 284 in studies:
        main = studies[284]
        synopsis = main['views']['hard']['Synopsis']
        summary = main['recall']['Synopsis']
        pieces.append(f'''<p>{ref(284)} The search key can identify a passage even when the reader has lost its text.
            This time search training also changes the shared Transformer that writes and reads both slots.
            The model gets no practice opening packets during those 8,192 updates.</p>
            <p class="callout">The Synopsis key found the right record in <b>{metric(synopsis["key"]["two"]["estimate"])}</b>
            of hard pairs. Requiring an exact read as well gave <b>{metric(synopsis["detail"]["two"]["joint"]["estimate"])}</b>.
            On a separate 64-token test, the updated reader recovered <b>{metric(summary["on"]["token"])}</b> of tokens
            from old packets and <b>{metric(summary["nn"]["token"])}</b> from fresh ones.</p>''')
    else:
        pieces.append(ui.pending(284,'Training on search alone awaits verification.'))
    if 289 in studies:
        pieces.append(f'''<p>{ref(289)} Both follow-ups use synopsis supervision and practice reading during training.
            <strong>Current</strong> reads its own fresh packets. <strong>Both</strong> splits the same reconstruction
            weight across fresh packets and packets from a frozen copy of the original writer.
            Only the updated reader is needed afterward.</p>''')
    if not list(methods(page)):
        pieces.append(ui.pending(289,'The reconstruction comparison awaits verification.'))
        return section('retention','Search and detail','Can the updated tree still read?', ''.join(pieces))
    if 283 in studies and 263 in studies:
        ref_key = studies[283]['views']['hard']
        before = studies[263]['arms']['Mean']['levels'][3]['clean']['acc']
        rows.append(['Frozen · Synopsis',metric(ref_key['Raw']['key']['two']['estimate']),
                    metric(ref_key['Synopsis']['key']['two']['estimate']),
                    metric(ref_key['Synopsis']['detail']['two']['joint']['estimate']),
                    metric(before),metric(before)])
    for n,name,label in methods(page):
        d = studies[n]
        arm = d['views']['hard'][name]
        z = d['recall'][name]
        rows.append([e(label),metric(d['roots']['hard'][name]['two']['estimate']),
                     metric(arm['key']['two']['estimate']),metric(arm['detail']['two']['joint']['estimate']),
                     metric(z['on']['token']),metric(z['nn']['token'])])
        cross.append([e(label),*(metric(z[k]['token']) for k in PAIRS),metric(z['nn']['exact'])])
        h = d['training'][name]['history']
        curve.append([e(label)+' · fresh',*(ui.heat(h[k]['accuracy']['token']) for k in TIMES)])
        if all('old' in h[k] for k in TIMES):
            curve.append([e(label)+' · old',*(ui.heat(h[k]['old']['token']) for k in TIMES)])
        effects = d['paired']['hard'][name]
        comparisons.append([e(label),metric(d['views']['random'][name]['key']['four']['estimate']),
                            metric(arm['key']['four']['estimate']),metric(arm['key']['exact_two']['estimate']),
                            paired(effects['fixed']['two']),paired(effects['trigram']['two'])])
    pieces += [table('Find the right hard-pair record and read the original text',
                     ['Method','Root','Key','Key + exact','Old packets','Fresh packets'],rows),
               '''<p class="note">Root and Key score both directions over 128 hard episodes. Key + exact requires
               both the match and a perfect read. The last two columns count matching token IDs in 2,048 other
               passages of 64 tokens, using the reader after training. With a frozen tree the packets are identical.
               A root costs 1,024 bytes. Caching the key as well doubles that.</p>''']
    cases = page['readers']['cases']
    if cases:
        pieces.append('<h3>Change the writer, the reader or both</h3>'
                      '<div class="live controls">'+chooser('reader-row',[f'Row {i}' for i in ui.BLOCKS])
                      +select('reader-fit','Updated tree',cases)
                      +select('reader-source','Saved packet',['This passage','Another passage'])
                      +'</div><div class="live" id="reader-output" aria-live="polite"></div>'
                      '<p class="note live">Compare each output with the same original. Dashed marks indicate changed tokens. '
                      'The donor comes from 1,024 rows away. '
                      '<a href="#lookup" id="reader-match">Try this key in the search gallery ↑</a></p>')
    pieces += ['<details><summary>When did token recovery change?</summary>',
               table('Validation token accuracy by training step',['Reader · packet',*TIMES],curve),
               '<p class="note">These are checkpoints on a validation set. The final test above uses the last checkpoint only.</p></details>',
               '<details><summary>Which writer and reader work together?</summary>',
               table('64-token accuracy · writer → reader',
                     ['Method','Old → old','Old → new','New → old','New → new','Donor old → new',
                      'Donor new → new','All 64 fresh'],cross),
               '<p class="note">Donors supply the wrong passage. The final column requires all 64 tokens to be right with the updated writer and reader.</p></details>',
               '<details><summary>Search controls and paired intervals</summary>',
               table('Projected keys · record accuracy and paired differences',
                     ['Method','Random four','Hard four','Exact-word pair','vs frozen key','vs trigrams'],comparisons),
               '''<p class="note">Paired changes are percentage points on hard pairs, with 95% intervals over episodes.
               Frozen means the corresponding F283 key. Current and Both use the frozen Synopsis comparison.
               Exact-word pairs tie on content-word overlap. These are source matches on open development records.</p>''']
    def verdict(item):
        a = 'passed' if item['search'] else 'missed'
        b = 'passed' if item['retention'] else 'missed'
        return f'search {a}, retention {b}'
    if 284 in studies:
        pieces.append(f'''<p>{ref(284)} Synopsis · {verdict(studies[284])}. The registered search test required
            more than 60% in hard pairs, both directions above chance, varied keys and a positive lower bound
            over the fixed projection, shifted pairing and trigrams.</p>''')
    if 289 in studies:
        result = studies[289]
        for label in ('Both','Current'):
            gap = result['paired']['hard'][label]['unprotected']['two']
            pieces.append(f'<p>{ref(289)} {label} · {verdict(result["verdicts"][label])}. '
                          f'Hard-pair change from F284 Synopsis was {paired(gap)}.</p>')
        pieces.append('<p class="note">F289 uses Both as primary. It requires at least 60%, both directions above chance, '
                      'varied keys and a paired lower bound better than −5 points against F284 Synopsis.</p>')
    pieces.append('<p class="note">Retention requires at least 95% token recovery and at least 30 points over '
                  'the donor for both old and fresh packets.</p></details>')
    if 289 not in studies:
        pieces.append(ui.pending(289,'The reconstruction comparison awaits verification.'))
    return section('retention','Search and detail','Can the updated tree still read?', ''.join(pieces))


STYLE = r"""
.search-status a{display:inline-block;font-size:.86rem;font-weight:650;margin-top:.45rem}
#retention .reader-outputs{display:grid;gap:.72rem;grid-template-columns:repeat(2,minmax(0,1fr));margin-top:.72rem}
.reader-outputs article{background:var(--paper);border:1px solid var(--line);border-radius:.65rem;padding:.94rem 1.15rem}
.reader-outputs article.live-reader{border-left:4px solid var(--sea)}
#retention .natural-text{font-size:1.12rem}
#retention .controls{gap:.65rem .9rem}
#retention .lookup-label span:last-child{font-family:var(--mono)}
#retention .tablewrap th,#retention .tablewrap td{white-space:normal;overflow-wrap:anywhere}
#retention .tablewrap .heat{white-space:nowrap}
@media(min-width:821px) and (max-width:1100px){
 #retention .tablewrap th,#retention .tablewrap td{font-size:.86rem;line-height:1.34;padding:.62rem .46rem}
}
@media(max-width:710px) {
 #retention .reader-outputs{grid-template-columns:minmax(0,1fr)}
 #retention .controls{gap:.45rem}
 #retention .bookmark{padding:.3rem .1rem}
}
"""


SCRIPT = r"""
 function readerCase() {
   const row=active('reader-row'),select=$('reader-fit'),donor=active('reader-source');
   const name=select.selectedOptions[0].textContent;
   const decode=bytes=>{
     const buffer=stored(bytes);
     return Array.from({length:64},(_,i)=>buffer.getUint16((64*row+i)*2,true));
   };
   const source=decode(data.readers.source),ref=data.readers.cases[name];
   const top=el('div',undefined,'natural-query');
   top.append(el('div','Original · 64 tokens','lookup-label'),storyText(source));
   const records=el('div',undefined,'reader-outputs');
   for(const pair of donor?['donor_on','donor_nn']:['oo','on','no','nn']) {
     const read=decode(ref[pair]), k=pair.slice(-2);
     const equal=read.reduce((n,v,i)=>n+Number(source[i]===v),0);
     const writer=k[0]==='o'?'Old packet':'Fresh packet';
     const target=k[1]==='o'?'original reader':'updated reader';
     const field=el('article',undefined,k[1]==='o'?'':'live-reader');
     const line=el('div',undefined,'lookup-label');
     line.append(el('span',(donor?'Donor · ':'')+writer+' → '+target),el('span',equal+' / 64'));
     field.append(line,storyText(read,source));
     records.append(field);
   }
   $('reader-output').replaceChildren(top,records);
   const link=$('reader-match');
   const available=nat.gallery.hard?.views[name];
   link.hidden=!available;
   if(available)link.href='#lookup?'+new URLSearchParams({panel:'Hard pair',method:name});
 }
 listen(['reader-row','reader-fit','reader-source'],readerCase);
 bookmark('retention',{row:'reader-row',model:'reader-fit',packet:'reader-source'});
"""
