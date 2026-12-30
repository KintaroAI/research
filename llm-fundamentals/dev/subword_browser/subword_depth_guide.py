"""Storage chapter for the offline TinyStories guide.

    python -B subword_depth_guide.py --batch /tmp/subtree-1230 -o index.html

The parent guide binds the score and setup files. This module checks optional
examples against those scores, original IDs and signed packet archives. It
never loads a model. Keep this file next to the other three guide modules.
"""
from base64 import b64encode
import sys

import numpy as np

import subword_guide as ui
from subword_guide import e, metric, ref, require, section, table, select, chooser
from subword_followups import archive


TITLES = {
    279:'Open a 256-token passage at six depths',
    280:'Pack a 64-token root into 96 or 103 bytes',
    282:'Pay for exact corrections and file overhead',
    287:'Measure next-token prediction after unpacking',
}
PINS = {
    279:'1cc27743a60b0a74430352036c116bcc4f3c63831902406071c4b1b41065f3b7',
    280:'ca86310e3812189f5e137ef6a292a5b842516b105ac64c1720d6a7ec61bec189',
    282:'3c02e2e4ce56ca65d0e328f3b7f64f7f3b2d4875831773f908ae8800fd0397c3',
    287:'1e05eb381e633ea689d0d8bbc1745f5acffdc2794d2657fae0a8aa7c47e25785',
}
READINGS = {279:'storage',280:'rates',282:'repair',287:'context'}
SIZES = (8,16,32,64,128,256)
STATES = ('clean','shuffle','first','second')
LONG = (0,1,2,31,63,127,128,255,256,383,510,511)
N = 2048
# F282 assigns the one-based reader ID in this order. Frozen F280 controls are separate.
WIDTHS = dict(Mean16=1024,Mean8=512,Mean4=256,Mean2=128,Mean1=64,Sign=64,Ramp=64,Two=128,
              Trit=103,Hybrid=96)
KEY = 'Hybrid8tail'
CONTRASTS = ('Last8','Hybrid','Swapped8tail','Last64','Last62')


def pack(values,dtype='<u2'):
    return b64encode(np.ascontiguousarray(values,dtype=dtype).tobytes()).decode('ascii')


def check_ids(values,shape):
    require(values.shape==shape and values.dtype.kind in 'ui' and values.min()>=0 and values.max()<10_000,
            f'Expected a subword ID array of shape {shape}')


def close(x,y,label):
    require(np.allclose(x,y,atol=1e-8,rtol=0),f'{label} disagrees with verified scores')


def long_passages(page,stream):
    study = page['studies'][279]
    truth = stream[3072*np.arange(512)[:,None]+np.arange(256)]
    arms = {}
    for name in ('Trained','Copied'):
        path = archive(page,279,name+'.npz',study['raw'][name])
        if path is None:
            continue
        with np.load(path,allow_pickle=False) as data:
            require(np.array_equal(data['ids'],truth),'F279 report offsets do not match F257')
            pred = data['pred']
            check_ids(pred,(6,4,512,256))
            require(np.array_equal(pred[:,1],np.roll(pred[:,0],256,axis=1)),'F279 donor mismatch')
            for i,size in enumerate(SIZES):
                level = study['arms'][name]['levels'][i]
                wire = data[f'wire{i}']
                require(level['size']==size and level['packets']==256//size and wire.dtype==np.uint8 and
                        wire.shape==(truth.size//size,1024),'F279 packet length mismatch')
                for j,state in enumerate(STATES):
                    hits = pred[i,j]==truth
                    s = level[state]
                    close([hits.mean(),hits.reshape(-1,size).all(1).mean(),hits.reshape(-1,8).all(1).mean(),
                           hits.all(1).mean()],[s['acc'],s['exact'],s['leaves'],s['block']],f'F279 {name} {size}')
        arms[name] = pack(pred[:,:,list(LONG)])
    return dict(ids=pack(truth[list(LONG)]),arms=arms) if arms else {}


def packets(studies):
    """Yield verified study, file, digest and metrics for each stored 64-token root."""
    for name,width in WIDTHS.items():
        number = 266 if name.startswith('Mean') else 280 if name in ('Trit','Hybrid') else 270
        study = studies.get(number)
        if not study:
            continue
        if number==266:
            key = 'root'+name[4:]
            filename = 'Mean-'+key+'.npz'
            yield name,width,number,filename,study['raw'][filename],study['arms']['Mean'][key]
        else:
            yield name,width,number,name+'.npz',study['updates'][name]['raw'],study['arms'][name]
            if number==280:
                key = 'Frozen'+name
                yield key,width,number,key+'.npz',study['raw'][key],study['frozen'][name]


def id_bytes(ids):
    """The F282 packed correction stream is high bit first, padded on the right."""
    bits = (np.asarray(ids,dtype='i4')[:,None] >> np.arange(13,-1,-1)) & 1
    return np.packbits(bits,bitorder='big').tobytes()


def verify_file(data,name,policy,truth,pred,wire,score):
    """Check all record sizes and compare the displayed payloads byte for byte."""
    n,width = wire.shape
    flags = (n+7)//8 if policy=='Switch' else 0
    kind = 5 if flags else 4
    reader = list(WIDTHS).index(name)+1
    head = b'R282'+bytes([1,kind,reader,64])+n.to_bytes(4,'big')+width.to_bytes(4,'big')
    require(data[:16]==head and score['total']==len(data),'F282 header or total mismatch')
    mask = truth!=pred
    repair = width+8+(14*mask.sum(1)+7)//8
    direct = (repair>=112) if flags else np.zeros(n,bool)
    if flags:
        require(data[16:16+flags]==np.packbits(direct).tobytes(),'F282 mode flags mismatch')
    size = np.where(direct,112,repair)
    index_bytes = (n+1)*4
    require(data[16+flags:16+flags+index_bytes]==np.r_[0,size.cumsum()].astype('>u4').tobytes(),
            'F282 offsets mismatch')
    p = 16+flags+index_bytes
    require(p+size.sum()==len(data) and score['repaired']==int((~direct).sum()) and
            score['direct']==int(direct.sum()),'F282 record count mismatch')
    starts = p+np.r_[0,size.cumsum()]
    for i in ui.BLOCKS:
        if direct[i]:
            expected = id_bytes(truth[i])
        else:
            expected = wire[i].tobytes()+np.packbits(mask[i]).tobytes()+id_bytes(truth[i,mask[i]])
        require(data[starts[i]:starts[i+1]]==expected,'F282 correction or packet mismatch')


def short_passages(page,truth):
    studies = page['studies']
    records = {}
    readers = {}
    for key,width,number,filename,sha,score in packets(studies):
        path = archive(page,number,filename,sha)
        if path is None:
            continue
        with np.load(path,allow_pickle=False) as data:
            pred,wire = data['pred'],data['wire']
        check_ids(pred,(N,64))
        hits = pred==truth
        require(wire.shape==(N,width) and wire.dtype==np.uint8 and score['bytes']==width,
                f'{key} width mismatch')
        if key.endswith('Trit'):
            require(wire.max()<243 and wire[:,-1].max()<9,'Invalid F280 ternary digit or padding')
        close([hits.mean(),hits.all(1).mean()],[score['acc'],score['exact']],key)
        records[key] = dict(ids=pack(pred[list(ui.BLOCKS)]),width=width,acc=score['acc'],exact=score['exact'])
        if key not in WIDTHS:
            continue
        readers[key] = pred
        if 282 in studies:
            reader = studies[282]['readers'][key]
            hist = np.bincount((~hits).sum(1),minlength=65)
            require(np.array_equal(hist,reader['errors']) and reader['width']==width,'F282 recovery mismatch')
            for policy in ('Repair','Switch'):
                title = key+'-'+policy
                file = studies[282]['files'][title]
                path = archive(page,282,title+'.r282',file['sha'])
                if path is not None:
                    verify_file(path.read_bytes(),key,policy,truth,pred,wire,file)
                    records[key][policy] = file['bytes_per_block']
    return dict(ids=pack(truth[list(ui.BLOCKS)]),arms=records) if records else {},readers


def validated_scores(score,pred,cost,target,full):
    check_ids(pred,target.shape)
    require(cost.shape==target.shape and np.isfinite(cost).all() and cost.min()>=0,
            'F287 invalid conditional costs')
    close(score['positions'],cost.astype('f8').mean(0),'F287 per-position costs')
    for key,k in [('first',1),('mean',16)]:
        s = score[key]
        part = pred[:,:k]
        close([s['bits'],s['accuracy'],s['agreement']],
              [cost[:,:k].astype('f8').mean(),(part==target[:,:k]).mean(),(part==full[:,:k]).mean()],
              'F287 prediction statistics')


def context_cases(page,truth,target,readers):
    record = page['studies'][287]
    raw = {}
    for key in ('contexts','costs','predictions','tails'):
        path = archive(page,287,key+'.npz',record['raw'][key])
        if path is None:
            return {}
        with np.load(path,allow_pickle=False) as files:
            raw[key] = dict(files)
    contexts = raw['contexts']
    require(np.array_equal(contexts.pop('target'),target),'F287 continuation order mismatch')
    require(set(contexts)==set(raw['costs'])==set(raw['predictions'])==set(record['arms']),
            'F287 conditional input panels disagree')
    arms = {}
    picks = list(ui.BLOCKS)
    swapped = np.roll(truth,N//2,axis=0)
    for name,score in record['arms'].items():
        ids = contexts[name]
        width = score['width']
        expected_width = None
        if name.startswith('Last'):
            k = int(name[4:])
            require(1<=k<=64,'Unexpected F287 suffix length')
            expected = truth[:,-k:]
            expected_width = (14*k+7)//8
            bits = np.unpackbits(raw['tails'][name],axis=1)
            require(bits.shape==(N,8*expected_width) and not bits[:,14*k:].any(),'F287 suffix padding')
            unpacked = bits[:,:14*k].reshape(N,k,14) @ (1 << np.arange(13,-1,-1))
            require(np.array_equal(expected,unpacked),'F287 packed suffix mismatch')
        elif name in ('Other','Other8tail','Swapped8tail'):
            expected = np.roll(contexts['Hybrid'],N//2,axis=0) if name.startswith('Swapped') else swapped
            if name!='Other':
                expected = np.column_stack([expected[:,:56],truth[:,56:]])
        else:
            root = name.removesuffix('8tail')
            expected = readers.get(root,contexts[root])
            expected_width = WIDTHS[root]
            if root!=name:
                expected = np.column_stack([expected[:,:56],truth[:,56:]])
                expected_width += 14
        require(width==expected_width and np.array_equal(ids,expected),'F287 context history or width mismatch')
        check_ids(ids,(N,expected.shape[1]))
        pred = raw['predictions'][name]
        cost = raw['costs'][name]
        validated_scores(score,pred,cost,target,raw['predictions']['Last64'])
        for base,pair in score['against'].items():
            difference = cost.astype('f8')-raw['costs'][base]
            close([difference[:,0].mean(),difference.mean()],[pair['first']['delta'],pair['mean']['delta']],
                  'F287 paired changes')
        arms[name] = dict(ids=pack(ids[picks]),length=ids.shape[1],width=width,
                          pred=pack(pred[picks]),cost=pack(cost[picks],'<f8'),mean=score['mean']['bits'])
    return dict(arms=arms,target=pack(target[picks]))


def prepare(page,bank):
    """Keep score tables available even without large archived example files."""
    studies = page['studies']
    if bank is None or 257 not in studies or not TITLES.keys() & studies.keys():
        return {}
    path = archive(page,257,'report.bin',studies[257]['splits']['report']['sha'])
    if path is None:
        return {}
    stream = np.fromfile(path,dtype='<u2')
    check_ids(stream,(studies[257]['splits']['report']['tokens'],))
    fields = {}
    if 279 in studies:
        fields['long'] = long_passages(page,stream)
    if {280,282,287}&studies.keys():
        spans = stream[768*np.arange(N)[:,None]+np.arange(80)]
        fields['short'],readers = short_passages(page,spans[:,:64])
        if 287 in studies:
            fields['next'] = context_cases(page,spans[:,:64],spans[:,64:],readers)
    return fields



def example(key,rows):
    return chooser(key,[f'Row {i}' for i in rows])


def controls(label,pieces,body):
    return (f'<div class="storage-widget live" aria-label="{e(label)}">'
            f'<div class="controls">{"".join(pieces)}</div>{body}</div>')


def details(label,body):
    return f'<details><summary>{e(label)}</summary>{body}</details>'


def jump():
    return ('<p class="jump"><a href="#rates">Smaller packets ↓</a>'
            '<a href="#repair">Exact storage ↓</a><a href="#context">Next-token prediction ↓</a></p>')


def depth_panel(page):
    body = jump()
    study = page['studies'].get(279)
    if not study:
        return body+ui.pending(279,'Six-level examples need the verified 256-token results.')
    trained,copied = [study['arms'][k]['levels'] for k in ('Trained','Copied')]
    root = trained[-1]['clean']
    body += f"""
    <p>{ref(279)} Across 512 passages, two trained 128-token packets recover
    <b>{metric(trained[4]['clean']['acc'])}</b> of tokens. Merging them into one 256-token packet recovers
    <b>{metric(root['acc'])}</b> of tokens and <b>{metric(root['block'])}</b> of whole passages exactly.
    One packet still costs 1,024 bytes, twice the original 16-bit IDs.</p>"""
    samples = page['depth'].get('long')
    if samples:
        body += controls('Open one 256-token passage',[
            example('long-row',LONG),
            select('long-reader','Model',samples['arms']),
            select('long-state','Packet',['Intact','Both slots swapped','First slot swapped','Second slot swapped']),
            select('long-span','Tokens per packet',SIZES,5),
            select('long-window','Show text',['All 256','1–64','65–128','129–192','193–256'])],
            """<div class="span-header"><span>Packets × length</span><span>← 256 original positions →</span><span>Correct</span></div>
            <div id="span-rows" aria-label="Select a packet length"></div>
            <p class="note">Choose a row to read its output. Each segment is one packet. Pairs merge on the next row.
            Rust shows the share of errors in each group of eight tokens.
            All six rows start from the same passage, each at its own saved level.</p>
            <div id="long-status" class="storage-status" aria-live="polite"></div>
            <div id="long-text" class="storage-pair"></div>""")
    entries = []
    for before,after,size in zip(copied,trained,SIZES,strict=True):
        clean = after['clean']
        entries.append([f'{256//size} × {size}',f'{1024*(256//size):,}',metric(before['clean']['acc']),
                        metric(clean['acc']),metric(clean['exact']),metric(clean['block']),metric(after['shuffle']['acc'])])
    delta = study['paired']['256']
    point = ui.change(delta['estimate'])
    lo,hi = [100*x for x in delta['ci95']]
    simple = max(study['shortcuts'].values())
    stop = {'complete':'completed training','budget':'time limit','short_depths':'early stop on short passages',
            'root':'early stop on the root'}.get(study['training']['reason'],'see record')
    screen = {'success':'passed','negative':'missed at least one target','inconclusive':'was inconclusive'}[study['decision']]
    body += details('All 512 passages · training, controls and exact recovery',
        f"""<p>Copied adds two new levels to {ref(263)} Mean. Trained continues all the weights for
        {study['training']['steps']:,} updates ({stop}). The 256-token accuracy change was
        <strong>{e(point)}</strong>, with a paired 95% interval of {lo:+.2f} to {hi:+.2f} percentage points.
        The registered test {screen}.</p>"""
        +table('Same 256 tokens at six levels',
               ['Packets × tokens','Bytes','Copied','Trained','Exact packet','Exact 256','Donor'],entries)
        +f"""<p class="note">Copied and Trained show token accuracy. Both exact columns and the donor column
        use Trained. A donor swaps both slots with a passage 256 rows away. The best one-packet shortcut scored
        {metric(simple)} by keeping a single 64- or 128-token piece and repeating it or filling the rest with
        the most frequent token. The report uses 512 fixed, disjoint spans. They can cross story boundaries.
        Examples are twelve predetermined rows, numbered from zero.</p>""")
    return body


def human(name):
    if name.startswith('Frozen'):
        return name[6:]+' · frozen'
    if name.startswith('Last'):
        return 'Last '+name[4:]+' exact'
    if name=='Swapped8tail':
        return 'Donor Hybrid + 8'
    if name.startswith('Other'):
        return 'Donor text' + (' + 8' if name.endswith('8tail') else '')
    if name.endswith('8tail'):
        return human(name[:-5])+' + 8'
    if name.startswith('Mean'):
        return 'Mean · '+name[4:]+' bit'
    return name


def rates_panel(page):
    studies = page['studies']
    study = studies.get(280)
    if not study:
        return ui.pending(280,'The frozen and trained compact roots need verified readback.')
    body = f"""
    <p>{ref(280)} Here one packet describes <b>64</b> tokens. The IDs cost 112 bytes at 14 bits each.
    Hybrid alternates one and two bits per component. Trit packs five ternary values into a byte.
    Both use a 512-component root. The child packets are discarded.</p>"""
    rows = []
    for key in ('Hybrid','Trit'):
        point,before = study['arms'][key],study['frozen'][key]
        rows.append([e(key),f"{point['bytes']} B",metric(before['acc']),metric(point['acc']),
                     metric(point['exact']),metric(point['shuffle']),'Pass' if key in study['passed'] else 'Miss'])
    body += table('64-token roots · 2,048 open passages',
                  ['Format','Packet','Frozen','Trained','All 64','Donor','Target'],rows)
    body += (f'<p class="note">Frozen applies the format immediately. Trained uses 40,000 more updates. '
             f'The test requires under 112 bytes, at least 90% token accuracy, at most five points below '
             f'{ref(263)} Mean ({metric(study["reference"])}) and at least 30 points above the donor.</p>')
    sample = page['depth'].get('short')
    if sample:
        names = list(sample['arms'])
        default = names.index('Hybrid') if 'Hybrid' in names else 0
        body += controls('Compare a 64-token packet with exact IDs',[
            example('rate-row',ui.BLOCKS),
            select('rate-reader','Format',[human(n) for n in names],default)],
            """<div id="rate-status" class="storage-status" aria-live="polite"></div>
            <div class="storage-pair" id="rate-text"></div><div id="rate-price"></div>
            <p class="note">These eight fixed examples also appear under <a href="#compact">Small roots</a>.
            Mean applies the stated precision to the original model. Sign, Ramp and Two are
            earlier training schedules. Rust underlines flag differing tokens.</p>""")
    return body


def repair_panel(page):
    study = page['studies'].get(282)
    if not study:
        return ui.pending(282,'Waiting for verified lossless file sizes.')
    files = study['files']
    verdict = study['passed']
    labels = [(name,mode) for mode in ('Repair','Switch') for name in verdict[mode]]
    if labels and verdict['Repair']==verdict['Switch']:
        names = [e(human(name)) for name in verdict['Repair']]
        readers = ', '.join(names[:-1])+' and '+names[-1] if len(names)>1 else names[0]
        line = f'Both policies averaged below 112 bytes per block for <b>{readers}</b>.'
    elif labels:
        line = 'The files below 112 bytes per block that used a learned reader were '+', '.join(
               f'<b>{e(human(name))} {mode}</b>' for name,mode in labels)+'.'
    else:
        line = 'No file using a learned reader averaged under 112 bytes per block.'
    body = f"""
    <p>{ref(282)} Repair adds an eight-byte error map and stores the correct 14-bit ID at every miss.
    Switch writes the original IDs whenever the correction record would cost 112 bytes or more.
    {line}</p>"""
    def chart(names):
        entries = []
        for name in names:
            reader = study['readers'][name]
            a,b = (files[name+'-'+policy] for policy in ('Repair','Switch'))
            entries.append([e(human(name)),str(reader['width']),f"{a['bytes_per_block']:.2f}",
                            f"{b['bytes_per_block']:.2f}",f"{b['repaired']:,}",
                            f"{b['plus_reader']/2**20:,.2f}"])
        return table('Bytes per 64-token block · 2,048 blocks per file',
                     ['Reader','Root','Repair','Switch','Repaired by Switch','Switch + model (MiB)'],entries)
    featured = ('Hybrid','Trit','Sign','Ramp')
    body += chart(featured)
    baselines = []
    for key,desc in [('Direct','14-bit IDs'),('Radix','Base 10,000'),('Huffman','Huffman')]:
        f = files[key]
        baselines.append([desc,f"{f['bytes_per_block']:.2f}",f"{f['total']:,}",f"{f['bits_per_id']:.3f}"])
    body += (f"""<p>The exact alternatives cost <b>{files['Direct']['bytes_per_block']:.2f}</b> bytes per block
        with fixed IDs, <b>{files['Radix']['bytes_per_block']:.2f}</b> with base 10,000 and
        <b>{files['Huffman']['bytes_per_block']:.2f}</b> with Huffman coding.</p>
        <p class="note">File averages include headers, indexes, flags and any code table.
        The last column charges the complete checkpoint once if Switch uses the reader at least once.
        Repair depends on the same decoder producing identical guesses on replay.</p>""")
    body += details('Other readers and conventional storage',chart([k for k in WIDTHS if k not in featured])
                     +table('Exact controls',['Method','Bytes per block','Whole file (B)','Bits per token'],baselines))
    return body


def delta_text(point):
    a,b = point['ci95']
    return f"{point['delta']:+.4f}",f"{a:+.4f} to {b:+.4f}"


def context_panel(page):
    study = page['studies'].get(287)
    if not study:
        return ui.pending(287,'Next-token examples need the verified language model scores.')
    arms = study['arms']
    primary = arms[KEY]
    verdict = ('Both context and efficiency targets passed.' if study['efficient'] else
               'Only the context target passed.' if study['decision']=='success' else
               'Neither the context nor efficiency target passed.')
    body = f"""
    <p>{ref(287)} Give a separate language model a recovered past. Score the next 16 real tokens,
    revealing each true token after its prediction. A lower cost in bits means more probability on the
    true token. Every case has the same targets across inputs.</p>
    <p class="callout">The last eight exact tokens alone average <b>{arms['Last8']['mean']['bits']:.3f}</b>
    bits per prediction. Adding the Hybrid root brings this to <b>{primary['mean']['bits']:.3f}</b>
    for 110 bytes of history. Keeping 62 exact tokens costs 109 bytes and gives
    <b>{arms['Last62']['mean']['bits']:.3f}</b> bits per prediction. {verdict}</p>"""
    sample = page['depth'].get('next')
    if sample:
        names = list(sample['arms'])
        body += controls('Predict from an unpacked context',[
            example('next-row',ui.BLOCKS),
            select('next-reader','Saved past',[human(name) for name in names],names.index(KEY)),
            select('next-step','Position',range(1,17))],
            """<div id="next-history" class="storage-pair"></div>
            <div class="next-target"><div class="lookup-label">True continuation · choose a token</div>
            <div id="next-targets"></div></div>
            <div id="next-status" class="storage-status" aria-live="polite"></div>
            <div id="next-options"></div>
            <p class="note">These are independent next-token choices given the true earlier tokens.
            A dot shows a space. “+ 8” replaces the last eight IDs with real ones for 14 extra bytes.
            A donor takes older content from another case. The mean covers all 2,048 × 16 predictions.
            Costs exclude model and index overhead.</p>""")
    rows = []
    for key in (KEY,*CONTRASTS):
        arm = arms[key]
        diff = primary['against'].get(key)
        delta,interval = delta_text(diff['mean']) if diff else ('—','—')
        rows.append([e(human(key)),str(arm['width']) if arm['width'] is not None else 'Control',
                     f"{arm['first']['bits']:.4f}",f"{arm['mean']['bits']:.4f}",delta,interval])
    body += table('2,048 cases · Hybrid + 8 minus each alternative in bits per token',
                  ['Past','Bytes','First','Mean of 16','Difference','Paired 95% interval'],rows)
    body += """<p class="note">Negative differences favor Hybrid + 8. The context test requires upper bounds below
        zero against Last 8, Hybrid alone and the swapped root with the same ending, and below +0.05
        against all 64 tokens. Efficiency additionally requires an upper bound below zero against Last 62.
        Intervals resample whole cases. These short passages can straddle story boundaries.</p>"""
    extra = []
    for name in WIDTHS:
        for key in (name,name+'8tail'):
            a = arms[key]
            matched = 'Last'+str(min(64,a['width']*4//7))
            point = a['against'][matched]['mean']
            extra.append([e(human(key)),str(a['width']),metric(a['mean']['accuracy']),
                          metric(a['mean']['agreement']),matched[4:],*delta_text(point)])
    body += details('All roots against the exact suffix that fits their budget',
            table('16-position average · differences in bits per token',
                  ['Past','Bytes','Top choice','Agrees with full','Exact IDs','Difference','95% interval'],extra))
    return body


def render(page):
    return (section('storage','Memory · Depth','What fits in one packet?',depth_panel(page))+
            section('rates','Memory · Precision','Can we shrink the root?',rates_panel(page))+
            section('repair','Memory · Exact text','How much do corrections cost?',repair_panel(page))+
            section('context','Memory · Prediction','What can the model still predict?',context_panel(page)))


STYLE = r"""
.has-depth nav.frame{grid-template-columns:repeat(8,minmax(0,1fr))}
.storage-widget{margin-top:1rem}
.storage-widget .controls{gap:.65rem .8rem}
.storage-widget .bookmark{padding:.6rem 0}
.storage-widget select{font-size:.92rem}
.span-header,.span-button{display:grid;grid-template-columns:8rem minmax(0,1fr) 5.4rem;
    align-items:center;gap:1rem;padding:.45rem .9rem}
.span-header{font-size:.8rem;color:var(--sub);font-weight:600}
.span-header span:nth-child(2){text-align:center}
.span-header span:last-child,.span-button strong{text-align:right}
#span-rows{display:grid;gap:.25rem}
.span-button{width:100%;height:auto;min-height:2.95rem;text-align:left;
    border-color:var(--line);font-size:.92rem;letter-spacing:0}
.span-button[aria-pressed="true"]{border-color:var(--deep);background:var(--deep);color:white}
.span-button[aria-pressed="true"]>span:first-child::before{content:"› ";color:var(--lemon)}
.span-button:not([aria-pressed="true"]):hover{background:var(--mist)}
.span-button strong{font-family:var(--mono)}
.span-packets,.span-chunks{display:flex;gap:3px}
.span-chunks{border-radius:3px;overflow:hidden;gap:0;flex:1}
.span-leaf{flex:1;background:#229083;display:flex;height:1.45rem;align-items:end}
.span-leaf i{width:100%;background:#d45731}
.span-button[aria-pressed="true"] .span-leaf{background:#62c9b8}
.span-button[aria-pressed="true"] .span-leaf i{background:#ff966c}
.storage-status{display:flex;flex-wrap:wrap;gap:.32rem 1.2rem;margin:1.1rem 0 .65rem;
    font-size:.93rem;align-items:baseline}
.storage-status strong{font-size:1.1rem;color:var(--sea)}
.storage-pair{display:grid;gap:.7rem;grid-template-columns:repeat(2,minmax(0,1fr))}
.storage-card{background:var(--paper);border:1px solid var(--line);border-radius:.62rem;
    padding:1rem 1.16rem}
.storage-card:first-child{background:#eaf5ef;border-color:#bddece}
.storage-card .natural-text{font:1.13rem/1.53 var(--serif)}
.storage-card .lookup-label{font-size:.84rem}
#long-text .natural-text{font-size:1.07rem;line-height:1.53}
#rate-price{margin-top:.95rem}
.storage-price{border:1px solid var(--line);border-radius:.62rem;background:var(--paper);padding:1rem 1.15rem}
.storage-price p{margin:.55rem 0 0;max-width:none}
.storage-bar{display:grid;gap:.75rem;grid-template-columns:6rem minmax(0,1fr) 4.45rem;
    align-items:center;font-size:.88rem;margin:.4rem 0}
.storage-bar strong{text-align:right}
.storage-track{display:flex;background:#eff2f5;height:1.05rem;overflow:hidden;border-radius:.2rem}
.storage-track i,.storage-key i{display:inline-block;background:var(--sea)}
.storage-track .mask,.storage-key .mask{background:#d69431}
.storage-track .patch,.storage-key .patch{background:var(--rust)}
.storage-track .base,.storage-key .base{background:#7489a9}
.storage-key{display:flex;gap:.25rem 1rem;flex-wrap:wrap;margin:.75rem 0 .4rem;
    font-size:.83rem;font-weight:600;color:var(--sub)}
.storage-key i{width:.75rem;height:.75rem;border-radius:2px;margin-right:.33rem}
.next-target{margin-top:1.15rem}
#next-targets{display:flex;flex-wrap:wrap;gap:.21rem;margin-top:.52rem}
#next-targets button{padding:.42rem .52rem;font:600 .93rem/1.2 var(--mono);width:auto;min-width:2.25rem;
    height:auto;min-height:2.8rem;border-radius:.32rem;overflow-wrap:anywhere}
#next-targets button[aria-pressed=true]{background:var(--deep);color:white;border-color:var(--deep)}
#next-targets button.revealed{background:var(--mist);border-color:#91baa9}
#next-targets button small{font:580 .69rem/1.25 var(--mono);display:block;margin-bottom:.16rem}
#next-options{display:grid;gap:.3rem}
.next-option{display:grid;grid-template-columns:minmax(10.3rem,1fr) minmax(7rem,1fr) minmax(12rem,2fr) 6.7rem;
    align-items:center;gap:.65rem .9rem;background:var(--paper);padding:.68rem 1rem;
    font-size:.91rem;border-radius:.55rem;border:1px solid var(--line)}
.next-option:first-child{background:#eaf5ef;border-color:#bddece}
.next-option>span:first-child,.next-option>strong{display:grid;gap:.16rem}
.next-option small{font-size:.79rem;color:var(--sub);font-weight:500}
.next-option>span:nth-child(2){display:grid;gap:.16rem}
.next-option code{white-space:pre-wrap;overflow-wrap:anywhere;color:var(--sea);font-weight:680;font-size:.95rem}
.next-option .missed{color:var(--rust)}
.next-option .storage-track i{background:#527aab}
.next-option>strong{text-align:right}
@media(min-width:821px) and (max-width:1030px){
 [data-chapter="storage"] .tablewrap table{font-size:.86rem;white-space:normal}
 [data-chapter="storage"] .tablewrap th,[data-chapter="storage"] .tablewrap td{padding:.65rem .49rem}
 [data-chapter="storage"] .tablewrap thead th{line-height:1.32}
}
@media(max-width:900px){
 .has-depth nav.frame{grid-template-columns:repeat(4,minmax(0,1fr))}
 .storage-widget .controls{gap:.55rem .7rem}
 .span-header,.span-button{grid-template-columns:6.2rem minmax(0,1fr) 4rem;gap:.45rem;padding:.38rem .65rem}
 .storage-card{padding:.85rem .9rem}
 .storage-widget .bookmark{padding:.35rem 0}
 .storage-bar{grid-template-columns:5rem minmax(0,1fr) 3.75rem;gap:.45rem}
}
@media(max-width:710px){
 .storage-pair{grid-template-columns:minmax(0,1fr)}
 .storage-widget .controls{gap:.5rem}
 .storage-widget select{font-size:.88rem}
 .storage-price,.next-option{padding:.7rem .8rem}
 .next-option{grid-template-columns:minmax(0,1.25fr) minmax(0,1fr) auto;gap:.35rem .55rem;font-size:.84rem}
 .next-option code{font-size:.85rem}
 .next-option small{font-size:.74rem}
 .next-option .storage-track{grid-column:1/-1;grid-row:2;height:.34rem}
 .span-packets{gap:2px}
 .span-header,.span-button{grid-template-columns:4.95rem minmax(0,1fr) 3.85rem;gap:.35rem;
    padding:.35rem .55rem;font-size:.83rem}
 .span-header{font-size:.75rem;line-height:1.2}
 .span-button strong{font-size:.82rem}
 .span-chunks{border-radius:2px}
 #next-targets button{padding:.4rem .37rem}
}
@media(max-width:385px){
 .span-packets{gap:1px}
 .span-header,.span-button{grid-template-columns:4.38rem minmax(0,1fr) 3.32rem;padding:.32rem .4rem}
 .span-button,.span-button strong{font-size:.76rem}
 .span-button[aria-pressed="true"]>span:first-child::before{content:""}
 .storage-widget .bookmark{font-size:.81rem}
 .storage-price,.next-option{padding:.65rem .72rem}
 .storage-bar{font-size:.8rem}
 .next-option{grid-template-columns:minmax(0,1.45fr) minmax(0,1fr) auto;gap:.32rem .4rem}
 .next-option>strong,.next-option>span:first-child{font-size:.81rem;overflow-wrap:anywhere}
}
"""


SCRIPT = r"""
 const memory=data.depth;
 function tokenList(encoded,row,n) {
   const bytes=stored(encoded);
   return Array.from({length:n},(_,i)=>bytes.getUint16((row*n+i)*2,true));
 }
 function memoryStatus(id,lead,...more) {
   $(id).replaceChildren(el('strong',lead),...more.map(s=>el('span',s)));
 }
 function memoryCard(label,ids,expected) {
   const card=el('div',undefined,'storage-card');
   card.append(el('div',label,'lookup-label'),storyText(ids,expected));
   return card;
 }
 function textPair(id,a,b,src,pred) {
   $(id).replaceChildren(memoryCard(a,src),memoryCard(b,pred,src.slice(-pred.length)));
 }
 function chooseMemory(id,i) {
   $(id).selectedIndex=i;
   $(id).dispatchEvent(new Event('change'));
 }
 const hitCount=(pred,src)=>pred.reduce((a,v,i)=>a+(v===src[i]?1:0),0);
 function spanLines(ids,pred,d,index) {
   const width=8<<d, count=256/width, slots=el('span',undefined,'span-packets');
   slots.setAttribute('aria-hidden','true');
   for(let start=0;start<256;start+=width) {
     const part=el('span',undefined,'span-chunks');
     for(let k=start;k<start+width;k+=8) {
       const hits=hitCount(pred.slice(k,k+8),ids.slice(k,k+8));
       const leaf=el('span',undefined,'span-leaf'),miss=el('i');
       miss.style.height=(8-hits)*12.5+'%';
       leaf.title='Tokens '+(k+1)+'–'+(k+8)+' · '+hits+' / 8 correct';
       leaf.append(miss);
       part.append(leaf);
     }
     slots.append(part);
   }
   const row=el('button',undefined,'span-button');
   row.type='button';
   row.setAttribute('aria-pressed',String(d===index));
   const hits=hitCount(pred,ids);
   row.setAttribute('aria-label',count+' packets of '+width+' tokens, '+hits+' of 256 correct');
   row.append(el('span',count+' × '+width),slots,el('strong',hits+'/256'));
   row.addEventListener('click',()=>{
     chooseMemory('long-span',d);
     $('span-rows').children[d].focus({preventScroll:true});
   });
   return row;
 }
 function longCase() {
   const row=active('long-row'), which=active('long-state'), span=active('long-span');
   const key=Object.keys(memory.long.arms)[active('long-reader')];
   const src=tokenList(memory.long.ids,row,256), n=$('long-row').options.length;
   const decoded=Array.from({length:6},(_,i)=>tokenList(memory.long.arms[key],(i*4+which)*n+row,256));
   $('span-rows').replaceChildren(...decoded.map((s,i)=>spanLines(src,s,i,span)));
   const pred=decoded[span], hits=hitCount(pred,src), width=8<<span;
   const count=256/width;
   const good=Array.from({length:count},(_,i)=>
     hitCount(pred.slice(i*width,i*width+width),src.slice(i*width,i*width+width))===width).filter(Boolean).length;
   memoryStatus('long-status',hits+' of 256 correct',count===1?(good?'Whole passage exact':'Whole passage changed'):
     good+' of '+count+' packets exact',
     count+' × 1,024 B = '+(count*1024).toLocaleString('en-US')+' bytes');
   const quarter=active('long-window'),cut=ids=>quarter?ids.slice(64*(quarter-1),64*quarter):ids;
   const label=quarter?'tokens '+$('long-window').selectedOptions[0].textContent:'256 tokens';
   const partial=quarter?' · '+hitCount(cut(pred),cut(src))+' / 64 correct':'';
   textPair('long-text','Original · '+label,key+' · '+$('long-state').selectedOptions[0].textContent+partial,cut(src),cut(pred));
 }
 function costBar(title,parts,limit) {
   const line=el('div',undefined,'storage-bar'),bar=el('div',undefined,'storage-track');
   let price=0;
   for(const [name,value] of parts) {
     const fill=el('i',undefined,name);
     price+=value;
     fill.style.width=(value/limit)*100+'%';
     bar.append(fill);
   }
   line.append(el('span',title),bar,el('strong',price+' B'));
   return line;
 }
 function rateCase() {
   const row=active('rate-row'), key=Object.keys(memory.short.arms)[active('rate-reader')];
   const record=memory.short.arms[key], label=$('rate-reader').selectedOptions[0].textContent;
   const src=tokenList(memory.short.ids,row,64), pred=tokenList(record.ids,row,64), n=64-hitCount(pred,src);
   const percent=value=>(100*value).toFixed(2)+'%';
   memoryStatus('rate-status',(64-n)+' of 64 correct',record.width+' bytes',
      'All rows · '+percent(record.acc)+' tokens / '+percent(record.exact)+' exact blocks');
   textPair('rate-text','Original · 64 tokens',label+' · read from packet',src,pred);
   const area=$('rate-price');
   area.replaceChildren();
   if(record.Switch===undefined || record.Repair===undefined)return;
   const price=el('div',undefined,'storage-price'), legend=el('div',undefined,'storage-key');
   const patch=Math.ceil(n*14/8),full=record.width+8+patch,limit=Math.max(112,full);
   price.append(el('div','How to save this exact row · before file overhead','lookup-label'),
     costBar('Direct',[['base',112]],limit),
     costBar('Repair',[['packet-bit',record.width],['mask',8],['patch',patch]],limit));
   for(const [kind,text] of [['packet-bit',record.width+' B root'],['mask','8 B map'],
       ['patch',patch+' B to correct '+n+' tokens']]) {
     const s=el('span');s.append(el('i',undefined,kind),text);legend.append(s);
   }
   const decision=full<112?'the corrected root':'the original IDs';
   const message='Switch stores '+decision+' here. Including overhead across 2,048 rows, '+
     'Switch averages '+record.Switch.toFixed(2)+' B and Repair averages '+record.Repair.toFixed(2)+' B per block.';
   price.append(legend,el('p',message,'note'));
   area.append(price);
 }
 function conditional() {
   const row=active('next-row'),t=active('next-step'), arms=memory.next.arms;
   const key=Object.keys(arms)[active('next-reader')], record=arms[key];
   const label=k=>$('next-reader').options[Object.keys(arms).indexOf(k)].textContent;
   const history=k=>tokenList(arms[k].ids,row,arms[k].length);
   const src=history('Last64'), past=history(key), target=tokenList(memory.next.target,row,16);
   const width=record.width;
   textPair('next-history','Original · 64 tokens',label(key)+(width==null?' · control':' · '+width+' B'),src,past);
   const one=id=>labelPiece(decodeIDs([id]))||'∅';
   $('next-targets').replaceChildren(...target.map((v,i)=>{
     const b=el('button',undefined,i<t?'revealed':'');
     b.type='button';
     b.append(el('small',String(i+1)),one(v));
     b.title='Token '+(i+1)+' · ID '+v;
     b.setAttribute('aria-label','Token '+(i+1)+' · '+one(v));
     b.setAttribute('aria-pressed',String(t===i));
     b.addEventListener('click',()=>{
       chooseMemory('next-step',i);
       $('next-targets').children[i].focus({preventScroll:true});
     });
     return b;
   }));
   memoryStatus('next-status','Predict “'+one(target[t])+'”',t+' earlier true tokens revealed',
                'Shorter bars mean lower cost.');
   const compare=[key];
   if(width!=null)compare.push('Last'+Math.min(64,Math.floor(width*4/7)));
   if(key.endsWith('8tail'))compare.push('Last8',key.slice(0,-5));
   if(key==='Hybrid8tail')compare.push('Swapped8tail');
   const names=Array.from(new Set([...compare,'Last64','Last8'])).filter(k=>k in arms);
   const cost=k=>stored(arms[k].cost).getFloat64(8*(row*16+t),true);
   const limit=Math.max(.01,...names.map(cost));
   $('next-options').replaceChildren(...names.map(k=>{
      const arm=arms[k], bits=cost(k), best=tokenList(arm.pred,row,16)[t], correct=best===target[t];
      const box=el('div',undefined,'next-option'),title=el('span',label(k));
      title.append(el('small',arm.width==null?'Donor control':arm.width+' bytes'));
      const pick=el('span');
      pick.append(el('small','Top guess '),el('code',one(best)+(correct?' ✓':' ×'),correct?'':'missed'));
      pick.title='Predicted ID '+best+(correct?' · correct':' · incorrect');
      const graph=el('div',undefined,'storage-track'), fill=el('i');
      fill.style.width=100*bits/limit+'%';
      graph.append(fill);
      const score=el('strong',bits.toFixed(3)+' bits');
      score.append(el('small','Mean · '+arm.mean.toFixed(3)));
      score.title='Current token cost and the mean over all 2,048 × 16 predictions';
      box.append(title,pick,graph,score);
      return box;
   }));
 }
 listen(['long-row','long-reader','long-state','long-span','long-window'],longCase);
 listen(['rate-row','rate-reader'],rateCase);
 listen(['next-row','next-reader','next-step'],conditional);
 bookmark('storage',{row:'long-row',model:'long-reader',packet:'long-state',tokens:'long-span',window:'long-window'});
 bookmark('rates',{row:'rate-row',format:'rate-reader'});
 bookmark('context',{row:'next-row',past:'next-reader',token:'next-step'});
"""


if __name__=='__main__':
    from subword_natural_guide import main
    main(['--depth',*sys.argv[1:]])
