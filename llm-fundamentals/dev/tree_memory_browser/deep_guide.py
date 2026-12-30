"""Build the offline F324, F335, F343, F346, F357 and F367 guide from published numeric evidence.

python -B deep_guide.py --data ~/data/research -o deep.html

For a staged run --experiment replaces just the F324 evidence directory.
No models or web requests are used. All 512 selections work locally.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

PINS = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    279:'1cc27743a60b0a74430352036c116bcc4f3c63831902406071c4b1b41065f3b7',
    314:'db0775326205317ccf5e7adc855777a3341dd918228b6d8a07f746eee47a0908',
}
F324_SHA = '410ec3ead32d5b2c0e0b649317588652af2ec7f5a6505c2150654e6b18009eb2'
F335_SHA = '909b365bf1547357bb7fbde09b617f876be899fb75953feb3660a3ffe9a16131'
F343_SHA = '872d90373fd4d7a7ada44371fe612acb0eb21dd84f15adb7d71b400fc38a5844'
F346_SHA = '312fcfad7fc37d61395407851d41dcffe81adef9adf8ca6f88dff64d07715f72'
FOLDERS = {257:'corpus',279:'depth',314:'dose',324:'deepcopy'}
ROWS,WIDTH,VOCAB = 512,256,10000
SIZES = (8,16,32,64,128,256)
LIMIT = 6_000_000
MODELS = ('Plain','Random','F279','Start')


def require(value, label):
    if not value:
        raise ValueError(label)


def checked(path,pin):
    require(isinstance(pin,str) and re.fullmatch('[0-9a-fA-F]{64}',pin), 'Missing digest for '+str(path))
    with path.open('rb') as f:
        h = sha256()
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    require(h.hexdigest()==pin.lower(), 'File digest mismatch for '+str(path))
    return path


def read(folder,pin):
    contents = checked(folder/'verified.json',pin).read_bytes()
    require(contents==(folder/'scores.json').read_bytes(),'Unverified metrics in '+str(folder))
    stats = json.loads(contents)
    cfg = json.loads(checked(folder/'setup.json',stats['setup']).read_bytes())
    return stats,cfg


def b64(values,kind='<u2'):
    return b64encode(np.ascontiguousarray(values,dtype=kind).tobytes()).decode('ascii')


def edits(truth,choices):
    """Encode all differing positions with one bit per position and the predicted ID on misses."""
    require(truth.shape==choices.shape and truth.size%8==0, 'Unaligned token arrays')
    delta = choices!=truth
    return [b64(np.packbits(delta.ravel(),bitorder='little'),'u1'),b64(choices[delta])]


def ids(a,shape):
    require(a.shape==shape and a.dtype.kind in 'ui' and a.min()>=0 and a.max()<VOCAB,'Bad token array')
    return a


def compare(truth,pred,common,first,levels):
    """Recount from choices. Each span fits within a source row, including both 128-ID halves."""
    require(len(levels)==6, 'Expected six depths')
    stats,records = [],[]
    for d,size in enumerate(SIZES):
        hits = pred[d]==truth
        exact = hits.reshape(-1,size).all(1)
        item = levels[d]
        row = item['clean']
        require(item['size']==size and item['packets']==WIDTH//size, 'Wrong node width')
        for label,value in [('acc',hits.mean()),('exact',exact.mean()),('block',hits.all(1).mean()),
                            ('top100',hits[common].mean()),('tail',hits[~common].mean())]:
            require(value==row[label], f'Incorrect {label} at {size}')
        stats.append([int(x.sum()) for x in (hits,exact,hits[common],hits[~common],hits.ravel()[first],hits.all(1))])
        records.append(edits(truth,pred[d]))
    return dict(counts=stats,edits=records)


def results(study,stats,arm='Random'):
    n = ROWS*WIDTH
    for d,size in enumerate(SIZES):
        for field,label in enumerate(('token','exact')):
            delta = stats[arm]['counts'][d][field]-stats['Plain']['counts'][d][field]
            paired = study['paired'][label+str(size)]
            require(paired['estimate']==delta/(n if field==0 else n//size), 'Incorrect paired difference')
    pair = study['paired']['token256']
    expected = dict(gain=pair['estimate']>=.02,positive=pair['ci95'][0]>0,
                    retain=stats[arm]['counts'][3][0]/n>=.95,
                    isolation=all(q['clean']['acc']-q['shuffle']['acc']>=.30
                                  for q in study['arms'][arm]['levels']))
    require(study['checks']==expected, 'Incorrect decision conditions')
    training = study['training']
    fits = [training[k] for k in MODELS[:2]] if arm=='Random' else [training]
    require(all(t['steps']==60000 and t['reason']=='complete' for t in fits), 'Need complete fits')
    require(study['decision']==('success' if all(expected.values()) else 'negative'),
            'Inconsistent experiment decision')
    return dict(gain=pair['estimate'],interval=pair['ci95'],success=all(expected.values()))


def extra(folder,pin,control,cfg,truth,first,common,models):
    """Optional follow-up with the same report rows, starting weights and clean stream."""
    report,current = read(folder,pin)
    require(report['reference']==current['reference']=='Plain' and current['f324']==control,
            'Expected F324 Plain control')
    require(all(current[k]==cfg[k] for k in ('starts','rates','initial','draws','f257','device')),
            'Changed study conditions')
    require(current['share']==.5,'Wrong multistep weighting')
    path = checked(folder/'Multi.npz',report['raw'])
    with np.load(path,allow_pickle=False) as arrays:
        require(np.array_equal(arrays['ids'],truth),'Misaligned F335 passages')
        choices = ids(arrays['pred'],(6,4,ROWS,WIDTH))[:,0]
    models['Multi'] = compare(truth,choices,common,first,report['arms']['Multi']['levels'])
    for d,size in enumerate(SIZES):
        count = models['Multi']['counts'][d][5]-models['Plain']['counts'][d][5]
        require(report['paired']['whole'+str(size)]['estimate']==count/ROWS,'Whole passage difference')
    return report,results(report,models,'Multi')


def costs(base,control,stream):
    """Recount every F343 fixed-budget row from saved predictions on contiguous open text."""
    folder = base/'exp_00343/001_breadth'
    scores,settings = read(folder,F343_SHA)
    require(settings['f324']==control and settings['f257']==PINS[257],'F343 prior')
    require(scores['decision']==scores['extension']['decision']=='success','Wrong F343 study')
    values = {}
    for n,budget in [(256,1024),(512,2048),(512,1024)]:
        key = f'{n}x{budget}'
        values[key] = []
        truth = stream[np.arange(ROWS)[:,None]*3072+np.arange(n)]
        for span in (256,128,64,32,16):
            groups = n//span
            bits = budget//(groups*64)
            if not bits:
                continue
            name = f'{n}_{span}_{bits}'
            row = [groups,span,bits]
            for model in ('Plain','Random'):
                filename = model+'_'+name+'.npz'
                path = checked(folder/filename,scores['raw'][filename])
                with np.load(path,allow_pickle=False) as arr:
                    hits = ids(arr['pred'],truth.shape)==truth
                    serialized = arr['wire']
                    require(serialized.dtype==np.uint8 and serialized.shape==(ROWS,budget),'Byte cost')
                record = scores['arms'][model][name]
                require(hits.mean()==record['acc'] and hits.all(1).sum()==record['whole']==0,'F343 counts')
                require(record['bytes']==budget and record['slots']==groups*2,'F343 storage')
                row.append(float(hits.mean()))
            values[key].append(row)
    pair = scores['paired']['Plain']['256_128_8']
    require(values['256x1024'][1][3]-values['256x1024'][0][3]==pair['estimate'],'F343 gain')
    return dict(source=F343_SHA,values=values,**pair)


def practice(base,truth,first):
    """Verify current and archived F346 readouts against the same 512 source passages."""
    folder = base/'exp_00346/001_fourbits'
    scores,settings = read(folder,F346_SHA)
    require(settings['f324']==F324_SHA and settings['f343']==F343_SHA,'F346 mismatch')
    output = {}
    for name in ('PlainControl','PlainFour','RandomControl','RandomFour'):
        actual = scores['training'][name]
        require(actual['steps']==24000 and actual['reason']=='complete','Incomplete F346')
        path = checked(folder/(name+'.npz'),scores['raw'][name])
        arm = scores['arms'][name]
        with np.load(path,allow_pickle=False) as raw:
            require(raw['wire'].shape==(ROWS,1024) and raw['wire'].dtype==np.uint8,'F346 byte cost')
            for key in ('full','archived','pred'):
                hits = ids(raw[key],truth.shape)==truth
                item = arm if key=='pred' else arm[key]
                require(hits.mean()==item['acc'] and hits.all(1).sum()==item['whole'],'F346 readback')
            require(hits.ravel()[first].sum()==arm['first'],'F346 vocabulary')
        output[name] = dict(fresh=arm['acc'],old=arm['archived']['acc'],whole=arm['whole'],first=arm['first'],
                            at16=actual['history']['16000']['acc'],last=actual['history']['24000']['acc'])
    return dict(source=F346_SHA,rows=output)


F357_SHA = '9f98133bb25319d7cbb1b98e4b6a68e6732498313f7c6fca1544e1ddfed2f511'
FITS = {'Three':'3 bits','Control':'FP16','Four':'4 bits'}
POLICIES = {f'{k}{b}':f'Train {label} · read '+('FP16' if b==16 else f'{b} bits')
            for k,label in FITS.items() for b in (3,4,16)}
POLICIES.update(Hybrid='Hybrid · F280',Learned='Dictionary · F319')
F367_SHA = '51a486cf6ee6ae4128475c7e411995b04b658e16df8a615d9275416e66a7a5ec'
SHORT = {'Hybrid-Hybrid':'Hybrid · F367', 'Two-Two':'Two bits · F367',
         'Hybrid-Two':'Train Hybrid · read 2 bits · F367',
         'Two-Hybrid':'Train 2 bits · read Hybrid · F367', 'F270-Two':'Two bits · F270'}


def storage(base,truth,first):
    """Compare actual F357 file lengths and full predictions, including the four-root baselines."""
    folder = base/'exp_00357/001_bitdepth'
    scores,settings = read(folder,F357_SHA)
    require(settings['f324']==F324_SHA and settings['f343']==F343_SHA,'F357 writer mismatch')
    require(settings['f257']==PINS[257],'F357 corpus mismatch')
    phase = scores['training']
    require(set(phase)==set(FITS) and all(row['reason']=='complete' and row['steps']==30000
                                         for row in phase.values()),'Incomplete F357')
    totals = scores['literal']['bytes']
    frames = np.asarray(scores['literal']['sizes'])
    require(frames.shape==(ROWS,2) and scores['literal']['book']==VOCAB,'F357 codebook')
    require(totals['literal']==ROWS*448 and totals['deflate']==frames[:,1].sum()
            and totals['huffman']==frames[:,0].sum()+VOCAB,'F357 framing')
    for key,size in totals.items():
        file = key+'.bin'
        path = checked(folder/file,scores['raw'][file])
        require(path.stat().st_size==size,'F357 length')
    rows = readouts(folder,scores,POLICIES,'F357',truth,first)
    second = base/'exp_00367/001_shortbits'
    earlier,cfg = read(second,F367_SHA)
    require(cfg['f357']==F357_SHA and cfg['draws']==settings['draws'],'F367 provenance')
    require(earlier['decision']!='inconclusive','F367 stopped')
    require(earlier['training']['Hybrid']['steps']==earlier['training']['Two']['steps']==30000,'F367 fits')
    rows.update(readouts(second,earlier,SHORT,'F367',truth,first))
    effects = {}
    for new,old in [('Hybrid-Hybrid','Three3'),('Two-Two','Four4')]:
        require(rows[new]['size']==rows[old]['size'],'F367 byte mismatch')
        change = (rows[new]['correct']-rows[old]['correct'])/(ROWS*WIDTH)
        measured = earlier['paired'][new+'/'+old]
        require(change==measured['estimate'],'F367 difference')
        effects[new] = measured
    return dict(source=F357_SHA,short=F367_SHA,totals=totals,frames=frames.tolist(),rows=rows,effects=effects)


def readouts(folder,scores,group,label,truth,first):
    rows = {}
    require(set(scores['arms'])==set(group),label+' all readers')
    for key in group:
        stats = scores['arms'][key]
        path = checked(folder/(key+'.npz'),scores['raw'][key+'.npz'])
        wire = checked(folder/(key+'.bin'),scores['raw'][key+'.bin'])
        with np.load(path,allow_pickle=False) as data:
            require(data['wire'].tobytes()==wire.read_bytes(),label+' saved bytes')
            pred = ids(data['pred'].reshape(ROWS,WIDTH),truth.shape)
            hit = pred==truth
            require(hit.mean()==stats['acc'] and hit.ravel()[first].sum()==stats['first'],label+' readback')
            require(hit.all(1).sum()==stats['whole'],label+' exact')
            require(np.array_equal(np.roll(pred,256,axis=0),data['donor'].reshape(ROWS,WIDTH)),label+' donor')
            require(wire.stat().st_size==stats['bytes']*ROWS and
                    stats['total']==wire.stat().st_size+stats['weights'],label+' total size')
            rows[key] = dict(size=stats['bytes'],weights=stats['weights'],first=stats['first'],
                             correct=int(hit.sum()),whole=stats['whole'],edits=edits(truth,pred))
    return rows


def packed(stats):
    require(stats['source']==F357_SHA,'Unexpected F357 digest')
    require(stats['short']==F367_SHA,'Unexpected F367 digest')
    records = stats['rows']
    def percent(key):
        return f'{100*records[key]["correct"]/(WIDTH*ROWS):.2f}%'
    rows = []
    for name in ('Three','Four','Control'):
        cells = ''.join(f'<td>{percent(name+str(b))}</td>' for b in (3,4,16))
        rows.append(f'<tr><th scope="row">{FITS[name]}</th>{cells}</tr>')
    totals = stats['totals']
    huff = totals['huffman']/ROWS
    labels = [('Huffman',huff,'Exact'),('3 bits × 128',384,percent('Three3')),
              ('F367 Hybrid',384,percent('Hybrid-Hybrid')),('F280 Hybrid',384,percent('Hybrid')),
              ('F319 Dictionary',384,percent('Learned')),
              ('Deflate',totals['deflate']/ROWS,'Exact'),('Packed IDs',448,'Exact')]
    storage = []
    for label,cost,rate in labels:
        size = f'{cost:.1f}' if cost%1 else str(int(cost))
        bar = f'<i style="width:{cost/448*100:.3f}%"></i>'
        ink = 'lossless' if rate=='Exact' else 'lossy'
        storage.append(f'<li class="{ink}"><b>{label}</b><span>{bar}</span><b>{size} B</b><b>{rate}</b></li>')
    original = records['Three3']
    comparisons = []
    for a,b in [('Hybrid-Hybrid','Three3'),('Two-Two','Four4')]:
        change = stats['effects'][a]
        low,high = change['ci95']
        comparisons.append(f'<tr><th scope="row">{records[a]["size"]} B</th><td>{percent(b)}</td>'
                           f'<td>{percent(a)}</td><td>{signed(change["estimate"])}'
                           f'<small>{signed(low)} to {signed(high)}</small></td></tr>')
    options = ''.join('<option value="'+k+'">'+v+'</option>' for k,v in {**POLICIES,**SHORT}.items())
    return f"""<div id="packed">
      <div class="tag">F357 &nbsp; / &nbsp; Two roots of 128 subwords</div>
      <h3>What fits beneath 448 bytes?</h3>
      <p>The original 256 subwords take 448 bytes as packed IDs. Cutting the learned messages
      to 384 bytes recovered <b>{percent('Three3')}</b> and left <b>{original['whole']} of 512</b>
      passages intact. With a shared table of code lengths, a lossless Huffman code
      stored the same passages in <b>{huff:.1f} bytes each</b> on average.</p>
      <ul class="prices">{''.join(storage)}</ul>
      <p class="small">All entries cover 256 subwords. Three bits stores two roots of 128,
      Hybrid and Dictionary four roots of 64. The lossless methods include stream headers or
      shared tables and lengths as needed. These prices exclude model files. The three-bit
      writer and reader share a file of {original['weights']:,} bytes.</p>
      <details id="rounds"><summary>Change training precision or reading precision</summary>
        <p>Start all three fits from F324 Random. Continue with 30,000 matching batches including
        eight random replacements per 64 subwords. Read out new short messages at each precision.
        FP16 stores 2,048 bytes per passage, four bits 512 and three bits 384.</p>
        <table><thead><tr><th>Training</th><th>3-bit read</th><th>4-bit read</th><th>FP16 read</th></tr></thead>
        <tbody>{''.join(rows)}</tbody></table>
      </details>
      <div id="shorter">
        <div class="tag">F367 &nbsp; / &nbsp; Matching the byte budget</div>
        <h3>Keep four shorter messages or two longer ones?</h3>
        <p>Both designs saw the same batches in the same order. Splitting 256 subwords into
        four messages trades one fewer expansion step for twice as many saved vectors.
        To keep storage equal, each component now receives half the bits on average.</p>
        <table><thead><tr><th>Cost</th><th>2 × 128</th><th>4 × 64</th><th>Change</th></tr></thead>
        <tbody>{''.join(comparisons)}</tbody></table>
        <p class="small">Change shows percentage points with a paired 95% interval.
        At 384 bytes the shorter writer alternates one and two bits per component.
        At 512 bytes it uses two bits each. F280, F319 and F270 are earlier comparisons with
        different training. The menu below also lets you change readout precision.</p>
      </div>
      <div id="receipts" hidden>
        <div class="receipt-top"><h3>Read a stored passage</h3>
        <div><button id="packed-prev" type="button" aria-label="Previous saved passage">←</button>
        <span id="packed-index"></span>
        <button id="packed-next" type="button" aria-label="Next saved passage">→</button></div></div>
        <div class="receipt-options"><label>Writer and reader
          <select id="packed-choice">{options}</select></label>
          <label>64-subword excerpt<select id="packed-chunk"><option>1–64</option><option>65–128</option>
          <option>129–192</option><option>193–256</option></select></label>
        </div>
        <p id="packed-cost" aria-live="polite"></p>
        <div class="texts">
          <article><h3>Original<span id="packed-original"></span></h3><div class="text" id="packed-in"></div></article>
          <article><h3>Readback<span id="packed-errors"></span></h3><div class="text" id="packed-out"></div></article>
        </div>
        <p class="small">Underlines mark changed subwords. Hover for the original ID and the readout.
        Arrow buttons move through all 512 passages independently of the filters above.
        Per-passage Huffman lengths exclude the shared 10,000-byte codebook.</p>
      </div>
    </div>"""


def collect(data,pin,experiment=None,follow=None):
    base = Path(data).expanduser()
    if base.name!='llm-fundamentals' and not (base/'exp_00257').is_dir():
        base /= 'llm-fundamentals'
    paths = {n:base/f'exp_{n:05d}'/('001_'+folder) for n,folder in FOLDERS.items()}
    if experiment is not None:
        paths[324] = Path(experiment).expanduser()
    pins = dict(PINS)
    pins[324] = pin
    reports,settings = {},{}
    for n in paths:
        reports[n],settings[n] = read(paths[n],pins[n])
    for dep,digest in PINS.items():
        require(settings[324][f'f{dep}']==digest, f'Wrong F{dep} reference')
    for number in (279,314):
        require(settings[number]['f257']==PINS[257], 'Wrong source stream')
    require(settings[324]['starts']==settings[279]['starts'], 'Mismatched clean starts')
    stream = np.fromfile(checked(paths[257]/'report.bin',reports[257]['splits']['report']['sha']),dtype='<u2')
    ids(stream,(2029270,))
    truth = stream[np.arange(ROWS)[:,None]*3072+np.arange(WIDTH)]
    vocab = json.loads(checked(paths[257]/'pieces.json',settings[257]['artifacts']['pieces.json']).read_bytes())
    pieces = [bytes.fromhex(x) for x in vocab]
    require(len(set(pieces))==len(pieces)==VOCAB and all(pieces), 'Unexpected vocabulary')
    frequency = np.array(reports[257]['splits']['train']['frequencies'])
    require(frequency.shape==(VOCAB,) and frequency.min()>=0 and frequency.sum()==396669301, 'Training counts')
    common = np.isin(truth,np.argsort(-frequency,kind='stable')[:100])
    first = np.unique(truth,return_index=True)[1]
    require(common.sum()==85317 and len(first)==3930, 'Wrong report panel')
    models = {}
    for model in MODELS:
        number,name = (279,'Trained') if model=='F279' else (324,model)
        verified = reports[number]
        store = checked(paths[number]/(name+'.npz'),verified['raw'][name])
        with np.load(store,allow_pickle=False) as raw:
            require(np.array_equal(raw['ids'],truth), model+' misaligned report rows')
            pred = ids(raw['pred'],(6,4,ROWS,WIDTH))[:,0]
            if model=='Start':
                old = checked(paths[314]/'Eight.npz',reports[314]['updates']['Eight']['raw'])
                with np.load(old,allow_pickle=False) as source:
                    require(np.array_equal(source['ids'][::4],truth[:,:64]), 'Wrong F314 rows')
                    require(np.array_equal(source['wire3'][::4],raw['wire3'][::4]), 'Wrong F314 summaries')
                    require(np.array_equal(source['pred'][3,0,::4],pred[3,:,:64]), 'F314 readback mismatch')
        models[model] = compare(truth,pred,common,first,verified['arms'][name]['levels'])
    summary = results(reports[324],models)
    output = dict(source=pin.lower(),models=models,freq=frequency.tolist(),vocab=vocab,truth=b64(truth),
                  common=int(common.sum()),types=len(first),**summary)
    if follow is not False:
        folder = Path(follow).expanduser() if follow else base/'exp_00335/001_multistep'
        study,results335 = extra(folder,F335_SHA,output['source'],settings[324],truth,first,common,models)
        require(study['arms']['Plain']==reports[324]['arms']['Plain'],'Mismatched F335 control')
        leaf = [study['arms'][name]['descent']['50'] for name in ('Plain','Multi')]
        output['follow'] = dict(source=F335_SHA,leaf=leaf,**results335)
        output['budget'] = costs(base,output['source'],stream)
        output['practice'] = practice(base,truth,first)
        output['storage'] = storage(base,truth,first)
    return output


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Five merges, one memory · TinyStories __STUDY__</title>
<style>__CSS__</style>
</head>
<body>
<a class="skip" href="#lab">Skip to comparison</a>
<header>
  <div class="wrap top">
    <a class="brand" href="index.html"><i aria-hidden="true"></i> Memory trees</a>
    <nav aria-label="On this page"><a href="#lab">Results</a><a href="#inspect">Passages</a>__BUDGETLINK__<a href="#how">Method</a></nav>
  </div>
  <div class="wrap hero">
    <div>
      <div class="tag">TinyStories &nbsp; / &nbsp; __STUDY__ &nbsp; / &nbsp; 512 passages</div>
      <h1>Five merges,<br> one memory</h1>
      <p>Eight subwords go into a leaf. After five rounds of pairing, one message holds a passage of 256. How much text can the reader recover once we discard the children?</p>
    </div>
    <div class="diagram">
      __FORK__
      <div>Each dot holds two vectors of 256 values.</div>
    </div>
  </div>
</header>
<main class="wrap">
<section id="lab">
  <div class="tag">01 &nbsp; / &nbsp; All passages</div>
  <h2>Does harder practice help?</h2>
  <p>Both models start with the same 64-subword writer. <b>Plain</b> continues on clean stories.
    <b>Random</b> replaces eight subwords in each group of 64 and learns to copy the altered text exactly.
    Both read clean stories at test time.</p>
  <div class="headline">
    <div class="left"><span>Plain · one root</span><strong>__PLAIN__</strong></div>
    <div class="right"><span>Random · one root</span><strong>__RANDOM__</strong></div>
    <div class="conclusion"><b>__GAIN__ percentage points</b>
      <span>Correct subwords across 131,072 positions. The paired 95% interval spans __INTERVAL__ points.
        __VERDICT__</span></div>
  </div>
  __FOLLOW__
  <noscript><p>Enable JavaScript to explore story text and change metrics. The figures above and table below are available offline.</p>__FALLBACK__</noscript>
  <div class="live" hidden>
    <div class="settings">
      <label>Left reader<select id="left">__OPTIONS__</select></label>
      <label>Right reader<select id="right">__OPTIONS__</select></label>
      <label>Score<select id="metric">
        <option value="0">Correct subwords</option>
        <option value="1">Entire spans correct</option>
        <option value="2">Top 100 subwords</option>
        <option value="3">Outside the top 100</option>
        <option value="4">One vote per subword</option>
        <option value="5">Whole passages correct</option>
      </select></label>
      <button type="button" id="reset">Reset</button>
    </div>
    <p class="note" id="reference"></p>
    <div class="plot">
      <div class="cols"><span>Span</span><span>Saved</span><b class="left" id="left-name">Plain</b><b class="right" id="right-name">Random</b><span>Δ pp</span></div>
      <div id="depths" class="rows" role="group" aria-label="Choose how many subwords to store in each message"></div>
      <div class="readout" aria-live="polite" aria-atomic="true">
        <strong id="cost"></strong><div id="counts"></div>
      </div>
    </div>
    <div class="wins" role="group" aria-label="Jump to an example only one reader got right">
      <div><strong>Where did they differ?</strong><small id="balance"></small></div>
      <button id="win0" type="button" class="left"></button>
      <button id="win1" type="button" class="right"></button>
    </div>
    <p class="small" id="metric-note"></p>
    <p class="small">Choose a span to inspect below. Each row saves a different level of the <em>original</em> tree and
      reconstructs all lower levels. Eight subwords per message requires 32 messages. One message per
      passage uses 1,024 bytes. The original subword IDs take 448 bytes at 14 bits each.</p>
  </div>
</section>
<section id="inspect" class="live" hidden>
  <div class="tag">02 &nbsp; / &nbsp; Open a memory</div>
  <h2>Follow the same passage</h2>
  <p>Select part of the tree to see what came back. Each strip shows all 256 positions.
     Gaps mark separate saved messages. A strip lower down starts with more of the original messages.</p>
  <div class="controls">
    <label>Find original text<input type="search" id="search" placeholder="Try Sue or scarf" autocomplete="off" maxlength="120"></label>
    <label>Passage number<input id="number" type="number" min="1" max="512" value="1" inputmode="numeric"></label>
    <div class="arrows">
      <button id="prev" type="button" aria-label="Previous passage">←</button>
      <span id="counter" role="status"></span>
      <button id="next" type="button" aria-label="Next passage">→</button>
    </div>
  </div>
  <div id="workspace">
    <div class="tree-card">
      <div class="story-line"><b id="story"></b><span id="span-status"></span></div>
      <div class="legend">
        <span><i></i>Both correct</span><span><i class="a"></i><span id="a-only"></span></span>
        <span><i class="b"></i><span id="b-only"></span></span><span><i class="bad"></i>Both missed</span>
      </div>
      <div id="map" role="group" aria-label="Reconstruction at each storage depth"></div>
      <div class="move">
        <span>Inspect position <b id="position"></b> of 256</span>
        <div class="nav-pair">
          <button id="earlier" type="button" aria-label="Previous error">← Error</button>
          <button id="later" type="button" aria-label="Next error">Error →</button>
        </div>
      </div>
      <input id="seek" type="range" min="1" max="256" value="1" aria-label="Position in passage">
    </div>
    <div id="words" tabindex="-1">
      <div><b>Original</b><strong id="piece0"></strong><span id="id0"></span></div>
      <div class="left"><b id="piece-a">Plain</b><strong id="piece1"></strong><span id="id1"></span></div>
      <div class="right"><b id="piece-b">Random</b><strong id="piece2"></strong><span id="id2"></span></div>
    </div>
    <div class="scope">
      <span><b id="window"></b><span id="frequency"></span></span>
      <label><input id="wide" type="checkbox"> Show all 256</label>
    </div>
    <div class="texts">
      <article><h3>Original <span id="truth-count"></span></h3><div class="text" id="text0"></div></article>
      <article><h3 class="left"><span id="a-head"></span><span id="a-count"></span></h3><div class="text" id="text1"></div></article>
      <article><h3 class="right"><span id="b-head"></span><span id="b-count"></span></h3><div class="text" id="text2"></div></article>
    </div>
    <p class="small">Click any piece of text or move the slider. <mark>Yellow</mark> follows the same position.
      <span class="miss">Underlines</span> flag wrong IDs. In the three labels above, · stands for a space, ↵ for a line break
      and brackets enclose bytes without a printable character. Some passages cross story boundaries.</p>
  </div>
</section>
__BUDGET__
<section id="how">
  <div class="tag">__LAST__ &nbsp; / &nbsp; Reading the evidence</div>
  <h2>One budget, two continuations</h2>
  <div class="columns">
    <div>
      <h3>What controls the comparison?</h3>
      <p>Plain and Random copy the same sequence of 480,000 passages over 60,000 updates.
        Both use the F314 Eight checkpoint and the same additions for the two new depths.
        Random changes which symbols appear and how predictable the text is. This test cannot separate those effects.</p>
      <h3>Why show Start and F279?</h3>
      <p>Start is the initial checkpoint with untrained extra levels. F279 is a previous clean run with a different starting model and GPU.
        These two help interpret the results. Use Plain and Random to isolate continued substitution.</p>
    </div>
    <div>
      <h3>What counts as success?</h3>
      <p>At 256 subwords, Random needed a gain of at least two points over Plain, with the lower paired bound above zero.
        It also needed 95% token accuracy at 64 and a 30-point lead over unrelated messages at each depth.
        The interval resamples 512 complete passages 5,000 times. One training seed leaves uncertainty across runs.</p>
      <h3>What can this tell us?</h3>
      <p>Each message stores 512 half-precision values. The reader gets its saved messages and their depth.
        It must generate child vectors without looking at the original text.
        Exact copying tests detail. It leaves meaning, selective search and next-word prediction open.</p>
    </div>
  </div>
  <details><summary>Source data and scoring</summary>
    <p>F257 TinyStories tokenizer and open report. Row 1 begins at offset zero, then every 3,072 IDs.
      The original data remain available for scoring. Text and predictions are embedded in this page.
      Search and passage navigation use the original text. They never alter training or the aggregate comparisons.
      The closed exam stayed sealed.</p>
    <p>F324 verified result SHA-256</p><code>__PIN__</code>__PINTWO__
  </details>
</section>
</main>
<footer class="wrap"><a href="index.html">← Study overview</a><span>__STUDY__ · Open TinyStories data</span><a href="#lab">Back to results ↑</a></footer>
<script id="payload" type="application/json">__DATA__</script>
<script>__JS__</script>
</body>
</html>"""


CSS = """
:root{
 --page:#f8f8f3;--paper:#fffefa;--ink:#14283d;--muted:#485d70;--rule:#c8d4d5;
 --blue:#3756a7;--sea:#006e61;--blues:#476aba;--greens:#038572;--both:#d8e3e4;
 --miss:#ad4428;--mist:#eef4f1;--sun:#f7e978;
 --sans:"Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
 --serif:Charter,"Bitstream Charter",Georgia,serif;
 --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:1rem}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.55 var(--sans);font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
.wrap{width:min(100% - clamp(2rem,8vw,7rem),68rem);margin-inline:auto}
a{color:var(--sea);text-underline-offset:.24em}
a:hover{color:var(--miss)}
:focus-visible{outline:3px solid #6088d4;outline-offset:3px}
.skip{position:absolute;left:-1000px;top:1rem;padding:.4rem;background:white}
.skip:focus{left:1rem}
header{background:var(--ink);color:#fbfcfa}
header a{color:inherit}
header a:hover{color:var(--sun)}
.top,nav,.brand,.controls,.arrows,.story-line,.legend,.move,.scope,footer,.nav-pair,.scope label{
 display:flex;align-items:center;gap:.6rem 1rem;flex-wrap:wrap;justify-content:space-between}
.top{padding:1.05rem 0;border-bottom:1px solid #405366}
nav{font-size:.88rem;color:#dce9f1}
.brand{font-size:1.06rem;font-weight:760;text-decoration:none;gap:.7rem}
.brand i{width:1.4rem;height:1.3rem;transform:skewX(-12deg);border-left:.56rem solid #93e5c7;border-right:.56rem solid var(--sun)}
.hero,.columns{display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:clamp(1.3rem,5vw,4.6rem)}
.hero{padding:clamp(2rem,4vw,3.2rem) 0;grid-template-columns:1.15fr 1fr}
.tag{font-weight:750;text-transform:uppercase;letter-spacing:.1em;font-size:.77rem;color:var(--sea)}
.hero .tag{color:#95e6c8}
h1,h2{font-family:var(--serif);line-height:1.05;letter-spacing:-.034em;font-weight:500}
h1{font-size:clamp(2.7rem,6vw,4.8rem);margin:.6rem 0 1.0rem}
h2{font-size:clamp(1.95rem,4.5vw,3.1rem);margin:.55rem 0 .85rem}
h3{font-weight:740;font-size:1rem;line-height:1.35;margin:.9rem 0 .35rem}
p{max-width:78ch;margin:.6rem 0 1.15rem}
.hero p{color:#d7e3ef;font-size:clamp(1rem,1.8vw,1.16rem);max-width:47ch;margin:0}
.diagram{max-width:30rem;align-self:center;justify-self:stretch}
.diagram svg{display:block;width:100%;height:auto}
.diagram div{margin-top:.4em;color:#bdcadd;font-size:.8rem;text-align:center}
section{padding:clamp(2rem,5vw,3.5rem) 0;border-bottom:1px solid var(--rule)}
.headline{display:grid;grid-template-columns:1fr 1fr 1.85fr;gap:1.1rem;align-items:center;
 padding:1.2rem 1.4rem;border:1px solid var(--rule);border-radius:.75rem;background:var(--paper);margin:1.25rem 0 2rem}
.headline>div>span{display:block;font-size:.88rem}
.headline div:not(.conclusion) span{font-weight:740}
.headline strong{font:500 clamp(2.3rem,4.7vw,3.8rem)/1.15 var(--serif);letter-spacing:-.035em}
.conclusion{border-left:1px solid var(--rule);padding:0 .25rem 0 1.5rem}
.conclusion b{font-size:1.14rem;display:block;margin-bottom:.2rem}
.conclusion span{color:var(--muted)}
.left{color:var(--blue)}
.right{color:var(--sea)}
button,input,select{border:1px solid #95a9b6;border-radius:.44rem;padding:.5rem .77rem;
 background:var(--paper);color:var(--ink);font:inherit;font-size:.92rem;font-weight:650;max-width:100%;min-height:2.7rem}
input{font-weight:500}
button,select,summary,input[type=range],input[type=checkbox]{cursor:pointer}
button:hover:enabled,select:hover{background:var(--mist);border-color:var(--sea)}
button:disabled{opacity:.5;cursor:default}
label{font-size:.8rem;line-height:1.3;font-weight:680;color:var(--muted)}
select,input:not([type=checkbox]){display:block;width:100%;margin-top:.35rem}
.settings{display:grid;grid-template-columns:1fr 1fr 1.65fr auto;align-items:end;gap:.8rem}
.note,.small,footer{color:var(--muted);font-size:.89rem;max-width:95ch}
.note{margin:.65rem 0 1.25rem}
.plot,.tree-card,.texts article{background:var(--paper);border:1px solid var(--rule);border-radius:.7rem}
.plot{padding:1rem}
.cols,.rows button{display:grid;grid-template-columns:4.1rem 5rem 1fr 1fr 4.4rem;
 align-items:center;gap:1.2rem;text-align:right;padding:.5rem .85rem;width:100%}
.cols{font-size:.84rem;color:var(--muted);font-weight:640}
.rows button{margin:0;border-color:transparent;border-top:1px solid var(--rule);border-radius:0;min-height:3rem}
.rows button[aria-pressed=true],.rows button[aria-pressed=true]:hover,.level[aria-pressed=true],.level[aria-pressed=true]:hover{
 background:#f0f7f2;border:1px solid var(--sea);border-radius:.4rem;box-shadow:inset 3px 0 var(--sea)}
.rows .slot{font-weight:500;color:var(--muted)}
.bar{display:flex;align-items:center;justify-content:space-between;gap:.5rem}
.bar i{flex:1;display:block;height:.58rem;border-radius:.08rem;background:#e0e7eb}
.bar i em{display:block;height:100%;background:var(--blues);border-radius:.08rem}
.bar.right i em{background:var(--greens)}
.bar b{flex:0 0 4.1rem}
.readout{margin:.85rem 0 0;padding:.9rem 1rem;border-radius:.5rem;background:var(--ink);color:white;
 display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.25rem 1rem;font-size:.94rem}
.readout strong{color:#abecd7}
.follow{background:var(--mist);border:1px solid var(--rule);padding:1rem 1.2rem;margin:-.7rem 0 1.7rem;
 display:grid;grid-template-columns:auto 1fr;align-items:center;gap:.9rem 1.6rem;border-radius:.6rem}
.follow strong{display:block;color:var(--sea);font:500 clamp(2rem,4vw,2.7rem)/1.15 var(--serif)}
.follow p{margin:.45rem 0 0;font-size:.92rem;max-width:86ch}
.follow button{margin-top:.7rem}
@media(max-width:680px){.follow{grid-template-columns:1fr;gap:.5rem}}
.wins{margin:1rem 0;display:flex;align-items:center;gap:.55rem .75rem;flex-wrap:wrap}
.wins>div{flex:1 1 16rem}
.wins small{display:block;font-size:.86rem;color:var(--muted)}
.wins button{font-size:.89rem}
.wins button:disabled{opacity:1;color:var(--muted);border-color:var(--rule)}
.controls{margin:1.5rem 0 1rem;align-items:end}
.controls>label:first-child{flex:1 1 12rem}
.controls>label+label{flex:0 1 8rem}
.arrows{font-size:.86rem;gap:.5rem}
.arrows button{min-width:2.8rem;font-size:1.1rem}
#counter{width:6.7rem;text-align:center;font-weight:630}
.tree-card{padding:1.2rem}
.story-line{font-size:1rem;gap:.3rem 1.2rem}
.story-line span{font-size:.9rem;color:var(--muted)}
.legend{justify-content:flex-start;gap:.45rem 1rem;font-size:.82rem;margin:.8rem 0}
.legend i{display:inline-block;width:.77rem;height:.77rem;margin-right:.32rem;border-radius:.14rem;background:var(--both);vertical-align:-.03rem}
.legend .a{background:var(--blues)}
.legend .b{background:var(--greens)}
.legend .bad{background:var(--miss)}
.level{display:grid;grid-template-columns:2.8rem 1fr;align-items:center;gap:.75rem;padding:.3rem .6rem;
 width:100%;border:1px solid transparent;border-radius:.4rem;min-height:2.55rem;text-align:right}
.track{position:relative;display:block;height:1.28rem}
.track svg{width:100%;height:100%;display:block}
.track i{position:absolute;left:var(--x);top:-.16rem;height:calc(100% + .32rem);width:.4rem;
 background:var(--sun);border:1px solid var(--ink);transform:translateX(-50%);pointer-events:none}
.move{border-top:1px solid var(--rule);margin-top:.75rem;padding-top:.8rem;font-size:.91rem}
.nav-pair{gap:.4rem}
#seek{accent-color:var(--sea);min-height:1.75rem;padding:0;margin:.55rem 0 0}
#words,.texts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}
#words{gap:0;background:var(--paper);border:1px solid var(--rule);border-top:0;border-radius:0 0 .7rem .7rem;
 margin:0 .65rem .85rem;padding:.98rem 0;text-align:center}
#words>div{padding:0 .6rem}
#words>div+div{border-left:1px solid var(--rule)}
#words b,#words span{display:block;font-size:.84rem}
#words strong{font:600 clamp(1rem,2.7vw,1.53rem)/1.2 var(--mono);display:block;
 overflow-wrap:anywhere;margin:.4rem 0}
#words span{color:var(--muted)}
.scope{margin:1.25rem 0 .7rem;font-size:.91rem}
.scope label{font-size:.89rem;gap:.32rem}
.scope input{min-height:0;width:1rem;height:1rem;accent-color:var(--sea)}
#frequency{display:block;color:var(--muted);font-size:.86rem}
.texts article{padding:1.1rem}
.texts h3{display:flex;gap:.25rem;justify-content:space-between;align-items:baseline;flex-wrap:wrap;
 margin:0 0 .7rem;border-bottom:1px solid var(--rule);padding-bottom:.6rem}
.texts h3 span:last-child{color:var(--muted);font-size:.8rem;font-weight:540}
.text{white-space:pre-wrap;overflow-wrap:anywhere;font:1.12rem/1.65 var(--serif)}
.text span{cursor:pointer}
.text span:hover{background:#dbe9ec}
.miss{color:#962a12;text-decoration:underline;text-underline-offset:.17em;background:#feecdf}
.text .active,mark{background:var(--sun);box-shadow:0 0 0 2px var(--sun);color:var(--ink)}
.text .active.miss{text-decoration-color:var(--miss);text-decoration-thickness:2px}
.columns{align-items:start;gap:0 clamp(1.5rem,6vw,4rem)}
.columns p{font-size:.94rem;color:var(--muted);margin-top:.4rem}
details{border-top:1px solid var(--rule);padding:1rem 0 0;font-size:.91rem;color:var(--muted)}
summary{font-weight:740;color:var(--ink)}
code{overflow-wrap:anywhere}
footer.wrap{padding:1.8rem 0 2.3rem}
table{width:100%;border-collapse:collapse}
#budget table{margin:.5rem 0 1.3rem;background:var(--paper)}
#budget th{text-align:right}
#budget td{padding:.7rem .6rem}
#budget th,#budget td{font-size:.92rem}
#budget td:nth-last-child(-n+2){width:32%}
#budget .bar{gap:.5rem}
#budget .primary{background:#e7f1eb;font-weight:720}
#budget details{margin-top:.85rem}
#budget summary{padding:.22rem 0}
#packed{margin-top:2.25rem;padding-top:2rem;border-top:1px solid var(--rule)}
#shorter{border-top:1px solid var(--rule);padding-top:1.25rem;margin-top:1.8rem}
#shorter small{display:block;font-size:.85em;line-height:1.35;color:var(--muted)}
#packed>h3,#packed .receipt-top h3,#shorter h3{font-size:clamp(1.2rem,2.4vw,1.65rem);margin:.6rem 0}
#packed table{table-layout:fixed}
#packed tr>*:first-child{text-align:left}
#packed td:nth-last-child(-n+2){width:auto}
#packed select{display:block;margin-top:.35rem;width:100%;max-width:26rem}
#packed .prices{padding:1.1rem;list-style:none;background:var(--paper);border:1px solid var(--rule)}
#packed .prices li{display:grid;grid-template-columns:10rem 1fr 5.8rem 5.1rem;align-items:center;gap:.65rem;font-size:.95rem}
#packed .prices li+li{margin-top:.85rem}
#packed .prices span{display:block;background:#e8efed;border-right:1px solid #718879}
#packed .prices i{display:block;background:var(--blues);height:.8rem}
#packed .prices .lossless i{background:var(--greens)}
#packed .prices b{font-weight:540}
#packed .prices .lossless b:last-child{color:var(--sea)}
#packed .prices b:not(:first-child){text-align:right;font-family:var(--mono);font-size:.9rem}
#receipts{margin-top:1.4rem;padding-top:1.2rem;border-top:1px solid var(--rule)}
#packed .text span{cursor:help}
.receipt-top,.receipt-options,.receipt-top div{display:flex;justify-content:space-between;
 align-items:center;gap:.6rem;flex-wrap:wrap}
.receipt-options{justify-content:flex-start;gap:.85rem 1.8rem;margin-top:1.2rem}
#packed-index,#packed-cost{font-size:.89rem}
@media(max-width:640px){
 #packed .prices li{grid-template-columns:1fr 4.45rem 4.1rem;gap:.4rem;font-size:.8rem}
 #packed .prices span{grid-column:1 / -1;grid-row:2}
 #packed .prices b:not(:first-child){font-size:.77rem}
 #packed .prices{padding:.85rem}
 .receipt-options label{width:100%}
 #packed th,#packed td{padding:.5rem .1rem}
}
#practice{margin-top:2.25rem;padding-top:2rem;border-top:1px solid var(--rule)}
#practice h3{font-size:clamp(1.2rem,2.4vw,1.65rem)}
#practice td:nth-last-child(-n+2){width:auto}
#practice tr>*:first-child{text-align:left}
#practice tr>*:nth-child(3){display:table-cell}
#practice table{table-layout:fixed}
#practice tr>*:first-child{width:28%}
@media(max-width:460px){
 #practice th,#practice td{font-size:.71rem;padding:.5rem .1rem}
 #practice tr>*:first-child{width:26%}
}
@media(max-width:700px){
 #budget th,#budget td{padding:.55rem .28rem;font-size:.82rem}
 #budget td:nth-last-child(-n+2){width:23%}
}
@media(max-width:460px){
 #budget th,#budget td{font-size:.77rem;padding:.5rem .15rem}
 #budget>table th:nth-child(3),#budget>table td:nth-child(3),#long th:nth-child(3),#long td:nth-child(3){display:none}
}
td,th{text-align:right;padding:.4rem;border-bottom:1px solid var(--rule)}
@media(max-width:860px){
 .hero{gap:1.6rem}
 .headline{grid-template-columns:1fr 1fr;gap:1rem}
 .conclusion{grid-column:1/-1;border:none;border-top:1px solid var(--rule);padding:.9rem 0 0}
 .cols,.rows button{grid-template-columns:3.35rem 4.5rem 1fr 1fr 4.1rem;gap:.65rem;padding:.5rem}
 .texts{grid-template-columns:1fr}
 .text{font-size:1.08rem}
 .texts article{padding:.95rem}
}
@media(max-width:700px){
 .hero,.columns{grid-template-columns:1fr}
 .hero h1 br{display:none}
 .hero h1{font-size:clamp(2.2rem,7.5vw,3.4rem)}
 .diagram{justify-self:center;width:88%;max-width:20rem}
 .diagram div{margin-top:.2em}
 .hero{gap:1rem}
 .settings{grid-template-columns:1fr 1fr auto;gap:.8rem .6rem}
 .settings label:first-child{grid-column:1}
 .settings label:nth-child(2){grid-column:2/-1}
 .settings label:nth-child(3){grid-column:1/3}
 .controls{display:grid;grid-template-columns:1fr 7.8rem;gap:.7rem}
 .arrows{grid-column:1/-1;margin-inline:auto}
 .cols,.rows button{grid-template-columns:2.75rem 3.4rem 1fr 1fr 3.8rem;gap:.4rem;font-size:.84rem}
 .bar{justify-content:flex-end}
 .bar i{display:none}
 .bar b{flex:auto}
 .plot,.tree-card{padding:.7rem}
 .cols,.rows button{padding:.5rem .4rem}
}
@media(max-width:460px){
 .headline{padding:.86rem;gap:.8rem}
 .headline strong{font-size:clamp(1.8rem,8vw,2.4rem)}
 .headline>div>span{font-size:.81rem}
 .cols,.rows button{grid-template-columns:2.2rem 1fr 1fr 3.4rem;gap:.25rem;font-size:.79rem}
 .cols span:nth-child(2),.rows .slot{display:none}
 .plot,.tree-card{padding:.6rem}
 .readout{font-size:.86rem;padding:.7rem}
 .level{grid-template-columns:2.15rem 1fr;gap:.45rem;font-size:.81rem;padding:.28rem .5rem}
 .legend{gap:.3rem .65rem;font-size:.76rem}
 #words{margin-inline:0}
 #words>div{padding:0 .25rem}
 #words b,#words span{font-size:.75rem}
 .nav-pair{justify-content:space-between;width:100%}
 .controls{grid-template-columns:1fr 6.4rem}
 .controls label{font-size:.75rem}
 .controls input{padding:.5rem}
 .settings select{padding-inline:.35rem;font-size:.84rem}
}
"""


JS = r"""
'use strict';
const source=JSON.parse(document.getElementById('payload').textContent);
const $=id=>document.getElementById(id);
const set=(id,value)=>$(id).textContent=value;
const group=number=>number.toLocaleString('en-US');
const label=model=>model;
const bytes=base64=>Uint8Array.from(atob(base64),x=>x.charCodeAt(0));
function words(base64){
  const data=bytes(base64), out=new Uint16Array(data.length/2);
  for(let i=0;i<out.length;i++) out[i]=data[2*i]|(data[2*i+1]<<8);
  return out;
}
const truth=words(source.truth);
if(truth.length!==512*256) throw Error('Missing source passages');
function unpack([flags,edits]){
  const cover=bytes(flags), values=words(edits), ids=truth.slice();
  if(cover.length!==truth.length/8) throw Error('Invalid position count');
  let j=0;
  for(let i=0;i<ids.length;i++){
    if(cover[i>>3]&(1<<(i%8))){
      if(values[j]===ids[i]||!(values[j]<10000)) throw Error('Invalid edit');
      ids[i]=values[j++];
    }
  }
  if(j!==values.length) throw Error('Extra predictions');
  return ids;
}
const reads=Object.fromEntries(Object.entries(source.models).map(([k,v])=>[k,v.edits.map(unpack)]));
const utf=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
function symbol(h){
  const raw=Uint8Array.from(h.match(/../g),p=>parseInt(p,16));
  let text;
  try{text=utf.decode(raw);}catch{return '['+h+']';}
  return /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/.test(text)?'['+h+']':text;
}
const pieces=source.vocab.map(symbol);
const nameOf=id=>pieces[id].replaceAll(' ','·').replaceAll('\n','↵').replaceAll('\t','⇥').replaceAll('\r','␍');
const examples=Array.from({length:512},(_,row)=>Array.from(truth.slice(256*row,256*(row+1)),id=>pieces[id]).join('').toLowerCase());
const state={a:'Plain',b:'Random',d:5,row:0,pos:0,metric:0};
const order=[5,4,3,2,1,0];
let selected=[...examples.keys()];
const span=()=>8<<state.d;
const offset=()=>state.row*256;
function denominator(d,m){
  return [truth.length,truth.length/(8<<d),source.common,truth.length-source.common,source.types,512][m];
}
const notes=[
  'Every subword occurrence counts once.',
  'A span counts only if every predicted ID matches. A 128-subword read gives two spans per passage.',
  'Every occurrence of the 100 most frequent training IDs counts once.',
  'Count every occurrence of the other 9,900 vocabulary IDs. These can include familiar words.',
  'Take the first occurrence of each distinct subword in these 512 passages. This descriptive check is separate from the primary result.',
  'Count a passage only when all 256 subwords match across all saved messages.'
];
const meanings={
  Plain:'Plain kept the training text intact.',
  Random:'Random practiced copying eight replacements per 64 subwords.',
  F279:'F279 used a different 64-subword start and GPU.',
  Start:'Start had two new levels with no deep training yet.',
  Multi:'Multi also learned to recover child messages several steps down.'
};
function rate(model,d){
  return 100*source.models[model].counts[d][state.metric]/denominator(d,state.metric);
}
function signed(x){
  const sign=x>0?'+':x<0?'−':'';
  return sign+Math.abs(x).toFixed(2);
}
function bar(value,cls){
  return '<span class="bar '+cls+'"><i aria-hidden="true"><em style="width:'+value+'%"></em></i><b>'+value.toFixed(2)+'%</b></span>';
}
function init(){
  for(const d of order){
    const button=document.createElement('button');
    button.type='button';
    button.id='depth-'+d;
    button.addEventListener('click',()=>setDepth(d));
    $('depths').append(button);
    const level=document.createElement('button');
    level.className='level';
    level.id='level-'+d;
    level.type='button';
    const track=document.createElement('span');
    track.className='track';
    track.setAttribute('aria-hidden','true');
    level.append(String(8<<d),track);
    level.addEventListener('click',e=>{
      const rect=track.getBoundingClientRect();
      if(e.detail>0 && e.clientX>=rect.left && e.clientX<=rect.right){
        state.pos=Math.max(0,Math.min(255,Math.floor(256*(e.clientX-rect.left)/rect.width)));
      }
      setDepth(d);
    });
    $('map').append(level);
  }
}
const high=new Set(source.freq.map((_,i)=>i).sort((a,b)=>source.freq[b]-source.freq[a]||a-b).slice(0,100));
const first=new Set();
const sample=truth.map(id=>{
  const flag=(high.has(id)?1:2)+(first.has(id)?0:4);
  first.add(id);
  return flag;
});
function drawWins(){
  const {a,b,d,metric}=state;
  const exact=metric===1||metric===5, width=metric===5?256:exact?span():1, hits=[[],[]];
  const left=reads[a][d], right=reads[b][d];
  for(let i=0;i<truth.length;i+=width){
    if(!exact && metric>=2 && !(sample[i]&(1<<(metric-2)))) continue;
    let l=-1,r=-1;
    for(let j=i;j<i+width;j++){
      if(l<0 && left[j]!==truth[j]) l=j;
      if(r<0 && right[j]!==truth[j]) r=j;
      if(l>=0 && r>=0) break;
    }
    if(l<0 && r>=0) hits[0].push(r);
    else if(r<0 && l>=0) hits[1].push(l);
  }
  const both=source.models[a].counts[d][metric]-hits[0].length;
  if(both!==source.models[b].counts[d][metric]-hits[1].length) throw Error('Reader comparison failed');
  const neither=denominator(d,metric)-both-hits[0].length-hits[1].length;
  set('balance',group(both)+' both correct · '+group(neither)+' both missed');
  hits.forEach((list,i)=>{
    const reader=i?b:a;
    const button=$('win'+i);
    button.textContent=reader+' only · '+group(list.length)+(list.length?' ↘':'');
    button.disabled=!list.length;
    button.setAttribute('aria-label',reader+' alone got '+list.length+' right. '+(list.length?'Show next example.':''));
    button.onclick=()=>{
      const index=list.find(j=>j>offset()+state.pos)??list[0];
      $('search').value='';
      selected=[...examples.keys()];
      $('wide').checked=exact && width>64;
      selectRow(index>>8,index%256);
      $('words').focus({preventScroll:true});
      $('words').scrollIntoView({block:'center'});
    };
  });
}
function drawTable(){
  const {a,b,metric,d}=state;
  $('left').value=a;
  $('right').value=b;
  $('metric').value=String(metric);
  set('reference',meanings[a]+' '+meanings[b]+
      ((a==='F279'||b==='F279'||a==='Start'||b==='Start')?' Treat these readers as references.':' The headline keeps the original comparison.'));
  set('left-name',label(a));
  set('right-name',label(b));
  for(const k of order){
    const x=rate(a,k), y=rate(b,k), w=8<<k;
    const button=$('depth-'+k);
    button.innerHTML='<b>'+w+'</b><span class="slot">'+256/w+' KiB</span>'+bar(x,'left')+bar(y,'right')+'<b>'+signed(y-x)+'</b>';
    button.setAttribute('aria-label',w+' subwords per span. '+a+' '+x.toFixed(2)+'%. '+b+' '+y.toFixed(2)+'%.');
    button.setAttribute('aria-pressed',String(k===d));
  }
  const count=256/span();
  set('cost',count+' saved message'+(count===1?'':'s')+' × '+span()+' subwords · '+group(count*1024)+' bytes');
  set('counts',a+' '+group(source.models[a].counts[d][metric])+' · '+b+' '+group(source.models[b].counts[d][metric])+' · out of '+group(denominator(d,metric)));
  drawWins();
  set('metric-note',notes[metric]+' Δ pp is the right reader minus the left in percentage points. '+
      'Select a count marked ↘ to see where only that reader was correct.'+
      (metric===1||metric===5?' Yellow marks the first error in the other reader’s span.':''));
}
const palette=['var(--both)','var(--blues)','var(--greens)','var(--miss)'];
function errors(d){
  const a=reads[state.a][d],b=reads[state.b][d],base=offset();
  return Array.from({length:256},(_,j)=>Number(truth[base+j]!==b[base+j])+2*Number(truth[base+j]!==a[base+j]));
}
function drawMap(){
  const {a,b,row,d}=state;
  set('story','Passage '+(row+1));
  set('span-status',span()+' subwords per message · '+256/span()+' saved');
  set('a-only',a+' only');
  set('b-only',b+' only');
  for(const k of order){
    const stats=errors(k);
    const button=$('level-'+k);
    const cells=[];
    const width=8<<k;
    for(let i=0;i<256;i+=width){
      for(let f=i;f<i+width;){
        let last=f+1;
        while(last<i+width && stats[f]===stats[last]) last++;
        cells.push('<rect x="'+(f*4)+'" width="'+((last-f)*4)+'" height="20" fill="'+palette[stats[f]]+'"/>');
        f=last;
      }
      if(i) cells.push('<rect x="'+(i*4-1.6)+'" width="3.2" height="20" fill="var(--paper)"/>');
    }
    button.querySelector('.track').innerHTML='<svg viewBox="0 0 1024 20" preserveAspectRatio="none">'+cells.join('')+'</svg><i></i>';
    button.setAttribute('aria-label',width+' subwords per message. '+a+' '+stats.filter(x=>x<2).length+' correct. '+b+' '+stats.filter(x=>!(x&1)).length+' correct.');
    button.setAttribute('aria-pressed',String(k===d));
  }
}
function drawPiece(id,column,first,count,orig){
  const i=offset()+state.pos, chosen=id[i];
  set('piece'+column,nameOf(chosen));
  set('id'+column,'#'+chosen+(column?' · '+(chosen===orig?'correct':'miss'):''));
  const dest=$('text'+column);
  const list=document.createDocumentFragment();
  let good=0;
  for(let j=first;j<first+count;j++){
    const k=offset()+j, token=document.createElement('span');
    if(id[k]!==truth[k]) token.classList.add('miss');
    else good++;
    if(j===state.pos) token.classList.add('active');
    token.dataset.pos=String(j);
    token.textContent=pieces[id[k]];
    token.title='Position '+(j+1)+' · '+nameOf(id[k])+' · ID '+id[k];
    list.append(token);
  }
  dest.replaceChildren(list);
  if(column) set(column===1?'a-count':'b-count',good+' / '+count+' correct');
  else set('truth-count',count+' subwords');
}
function detail(){
  const {a,b,row,d,pos}=state;
  $('seek').value=String(pos+1);
  set('position',pos+1);
  const size=$('wide').checked?256:64;
  const first=Math.floor(pos/size)*size;
  set('window','Positions '+(first+1)+'–'+(first+size)+' in passage '+(row+1));
  const id=truth[offset()+pos];
  set('frequency','Original ID appeared '+group(source.freq[id])+' times in training.');
  set('a-head',a); set('b-head',b);
  set('piece-a',a); set('piece-b',b);
  const x=reads[a][d], y=reads[b][d];
  [truth,x,y].forEach((read,i)=>drawPiece(read,i,first,size,id));
  $('map').style.setProperty('--x',((pos+.5)/256*100)+'%');
  const clean=errors(d).every(value=>!value);
  $('earlier').disabled=$('later').disabled=clean;
}
function moveError(direction){
  const list=errors(state.d);
  for(let step=1;step<=256;step++){
    const pos=(state.pos+step*direction+256)%256;
    if(list[pos]){
      state.pos=pos;
      detail();
      break;
    }
  }
}
function setDepth(d){
  state.d=d;
  drawTable();
  drawMap();
  detail();
}
function selectRow(row,position=null){
  state.row=row;
  state.pos=position??Math.max(0,errors(state.d).findIndex(Boolean));
  $('number').value=String(row+1);
  $('prev').disabled=$('next').disabled=selected.length<=1;
  set('counter',(selected.indexOf(row)+1)+' of '+selected.length);
  $('workspace').hidden=false;
  drawMap();
  detail();
}
function filter(){
  const query=$('search').value.toLowerCase().trim();
  selected=examples.map((s,i)=>s.includes(query)?i:-1).filter(i=>i>=0);
  if(!selected.length){
    $('workspace').hidden=true;
    $('prev').disabled=$('next').disabled=true;
    set('counter','No matches');
    return;
  }
  const row=selected.includes(state.row)?state.row:selected[0];
  selectRow(row,match(row));
}
function match(row){
  const query=$('search').value.toLowerCase().trim();
  if(!query) return null;
  const index=examples[row].indexOf(query);
  let length=0;
  for(let i=0;i<256;i++){
    length+=pieces[truth[row*256+i]].toLowerCase().length;
    if(length>index) return i;
  }
  return 0;
}
function move(direction){
  if(!selected.length) return;
  const row=selected[(selected.indexOf(state.row)+direction+selected.length)%selected.length];
  selectRow(row,match(row));
}
function choose(side,other,value){
  if(state[other]===value) state[other]=state[side];
  state[side]=value;
  setDepth(state.d);
}
if($('multi')){
  $('multi').onclick=()=>{
    state.a='Plain';
    state.b='Multi';
    state.metric=0;
    setDepth(5);
    $('depth-5').focus({preventScroll:true});
    $('depth-5').scrollIntoView({block:'center'});
  };
}
$('left').onchange=e=>choose('a','b',e.target.value);
$('right').onchange=e=>choose('b','a',e.target.value);
$('metric').onchange=e=>{state.metric=Number(e.target.value);drawTable()};
$('reset').onclick=()=>{
  Object.assign(state,{a:'Plain',b:'Random',row:0,metric:0,d:5,pos:0});
  $('wide').checked=false;
  $('search').value='';
  drawTable();
  filter();
};
$('search').oninput=filter;
$('number').onchange=e=>{
  const n=Number(e.target.value);
  if(!Number.isInteger(n)||n<1||n>512){e.target.value=String(state.row+1);return}
  $('search').value='';
  selected=[...examples.keys()];
  selectRow(n-1);
};
$('number').onkeydown=e=>{if(e.key==='Enter'){e.target.onchange(e);e.target.blur()}};
$('prev').onclick=()=>move(-1);
$('next').onclick=()=>move(1);
$('earlier').onclick=()=>moveError(-1);
$('later').onclick=()=>moveError(1);
$('seek').oninput=e=>{state.pos=Number(e.target.value)-1;detail()};
$('wide').onchange=detail;
$('workspace').addEventListener('click',e=>{
  const word=e.target.closest('[data-pos]');
  if(word){state.pos=Number(word.dataset.pos);detail()}
});
function prices(){
  if(!$('receipts')) return;
  const stored=source.storage, menu=$('packed-choice'), chunk=$('packed-chunk');
  const cache={};
  let current=0;
  function display(){
    const key=menu.value, item=stored.rows[key], here=current*256;
    if(!cache[key]) cache[key]=unpack(item.edits);
    const found=cache[key];
    const first=here+chunk.selectedIndex*64;
    const inline=$('packed-in'), output=$('packed-out');
    inline.replaceChildren();
    output.replaceChildren();
    let missed=0,total=0;
    for(let i=here;i<here+256;i++){
      const known=truth[i], read=found[i];
      total+=Number(known!==read);
      if(i<first||i>=first+64) continue;
      const changed=known!==read;
      missed+=Number(changed);
      for(const [id,node] of [[known,inline],[read,output]]){
        const token=document.createElement('span');
        token.textContent=pieces[id];
        token.title='Position '+(i-here+1)+' · '+nameOf(known)+' ('+known+') → '+nameOf(read)+' ('+read+')';
        if(changed) token.className='miss';
        node.append(token);
      }
    }
    const [huffman,deflate]=stored.frames[current];
    set('packed-cost',item.size.toLocaleString('en-US')+' bytes for all 256 subwords · '+(256-total)+
      ' correct · Huffman '+huffman+' bytes · Deflate '+deflate+' bytes');
    set('packed-index',(current+1)+' of 512');
    set('packed-original','64 subwords');
    set('packed-errors',missed===1?'1 change':missed+' changes');
  }
  menu.onchange=chunk.onchange=display;
  $('packed-prev').onclick=()=>{current=(current+511)%512;display()};
  $('packed-next').onclick=()=>{current=(current+1)%512;display()};
  display();
  $('receipts').hidden=false;
}
prices();
init();
drawTable();
selectRow(0);
document.querySelectorAll('.live').forEach(node=>node.hidden=false);
"""


def diagram():
    """One 256-ID root, five descents, 32 messages at leaf level."""
    lines,dots,labels = [],[],[]
    for d in range(6):
        n = 2**d
        y = 14+36*d
        for i in range(n):
            x = 6+352*(i+.5)/n
            if d:
                previous = 6+352*((i//2)+.5)/(n//2)
                lines.append(f'M{previous},{y-36} C{previous},{y-18} {x},{y-18} {x},{y}')
            dots.append(f'<circle cx="{x}" cy="{y}" r="{8-d*.9}" fill="'+
                        ('#f7e978' if d==0 else '#93e5c7')+'"/>')
        labels.append(f'<text x="432" y="{y+4}">{n} × {256//n}</text>')
    return ('<svg viewBox="0 0 440 208" role="img" aria-label="One 256-subword root branches five times '
            'to represent thirty-two groups of eight subwords"><path d="'+' '.join(lines)+
            '" stroke="#648f98" fill="none" stroke-width="1.7"/>'+''.join(dots)+
            '<g text-anchor="end" fill="#e1f2f4" font-size="13" font-family="monospace">'+
            ''.join(labels)+'</g></svg>')


def signed(x):
    return f'{100*x:+.2f}'.replace('-','−')


def learned(stats):
    require(stats['source']==F346_SHA,'Unexpected F346 digest')
    rows = []
    val = []
    for name,a in stats['rows'].items():
        method = '4 bits' if name.endswith('Four') else 'FP16'
        start = 'Plain' if name.startswith('Plain') else 'Random'
        label = f'<th scope="row">{start} · {method}</th>'
        rows.append(f'<tr>{label}<td>{100*a["fresh"]:.2f}%</td><td>{a["whole"]}</td>'
                    f'<td>{a["first"]:,}</td><td>{100*a["old"]:.2f}%</td></tr>')
        val.append(f'<tr>{label}<td>{100*a["at16"]:.2f}%</td><td>{100*a["last"]:.2f}%</td></tr>')
    return f"""<div id="practice">
      <div class="tag">F346 &nbsp; / &nbsp; Another 24,000 updates</div>
      <h3>Can the tree learn to use four bits?</h3>
      <p>Each F324 reader continues with its own data recipe. One copy practices opening a rounded root.
      Its matched control keeps full FP16 precision in training. At test time both open four
      64-subword messages at four bits per component, totaling 1,024 bytes.</p>
      <table><thead><tr><th>Training</th><th>Fresh</th><th>Whole</th><th>Types</th><th>Old</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table>
      <p class="small">Fresh measures correct subwords in new recordings. Whole counts intact passages
      out of 512. Types counts the first occurrence of each distinct subword out of 3,930.
      Old measures correct subwords when the reader opens the earlier F343 four-bit recordings.</p>
      <details id="trajectory"><summary>How sensitive was validation to training length?</summary>
        <table><thead><tr><th>Training</th><th>16k steps</th><th>24k steps</th></tr></thead>
        <tbody>{''.join(val)}</tbody></table>
        <p class="small">Validation uses 64 separate 256-subword passages. The final report always
        uses the 24k checkpoint, even when an earlier score was higher.</p>
      </details>
    </div>"""


def comparison(stats):
    require(stats['source']==F343_SHA,'Unexpected F343 digest')
    def band(rate,css):
        return (f'<td class="{css}"><div class="bar {css}"><i aria-hidden="true"><em style="width:{rate*100}%">'
                f'</em></i><b>{rate*100:.2f}%</b></div></td>')
    def table(key):
        rows = []
        for count,span,bits,plain,random in stats['values'][key]:
            label = ' class="primary"' if bits==8 else ''
            rows.append(f'<tr{label}><td>{count} × {span}</td><td>{bits}</td><td>{2*count}</td>'+
                        band(plain,'left')+band(random,'right')+'</tr>')
        return ('<table><thead><tr><th>Saved</th><th>Bits</th><th>Slots</th><th class="left">Plain</th>'
                '<th class="right">Random</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>')
    lower,upper = map(signed,stats['ci95'])
    return f"""<section id="budget">
      <div class="tag">03 &nbsp; / &nbsp; F343 &nbsp; / &nbsp; Equal storage</div>
      <h2>How far do 1,024 bytes go?</h2>
      <p>Save more messages using fewer bits per value. Two half passages at eight bits gave Plain
      <b>{signed(stats['estimate'])} points</b> over one full passage at 16 bits.
      The paired 95% interval spans {lower} to {upper} points.</p>
      <h3>256 subwords · 1,024 bytes</h3>
      {table('256x1024')}
      <p class="small">Correct subwords on the same 512 passages. Each saved message has two vector slots.
      Fewer bits let us keep more slots at the same byte cost. The reader still has to open each message.
      Only the saved level is rounded. These two readers are frozen. The tables below keep Plain and Random even if you change the readers above.</p>
      <details id="long"><summary>What if the passage doubles to 512 subwords?</summary>
      <p>Keep each start and include the next 256 subwords. Adjacent messages open independently.
      The first half overlaps the original measurement.</p>
      <h3>512 subwords · 1,024 bytes</h3>{table('512x1024')}
      <h3>512 subwords · 2,048 bytes</h3>{table('512x2048')}
      </details>
      <p><b>No passage came back intact</b> at any of these settings.
      Storing the original IDs directly takes 448 bytes per 256 or 896 per 512.</p>
    </section>"""


def html(data):
    follow = data.get('follow')
    models = MODELS+('Multi',) if follow else MODELS
    require(tuple(data['models'])==models and re.fullmatch(r'[a-f0-9]{64}',data['source']), 'Expected F324')
    def score(name,d):
        return f"{100*data['models'][name]['counts'][d][0]/(WIDTH*ROWS):.2f}%"
    followup,pin2 = '',''
    study = 'F324'
    shown = ['Plain','Random']
    if follow:
        shown.append('Multi')
        study += ' + F335'
        require(follow['source']==F335_SHA, 'Unexpected F335 digest')
        pin2 = '<p>F335 verified result SHA-256</p><code>'+escape(follow['source'])+'</code>'
        verdict = 'met' if follow['success'] else 'missed'
        lower,upper = map(signed,follow['interval'])
        followup = f"""<div class="follow">
          <div><div class="tag">F335 · Multi</div><strong>{score('Multi',5)}</strong></div>
          <div><b>Can the reader learn from errors along the way?</b>
          <p>Multi repeats Plain’s training and spends half the child loss on messages predicted two to five
          steps down. It kept the same root size and {verdict} the study target.
          The change at 256 was <b>{signed(follow['gain'])} points</b> against Plain.
          The paired 95% interval spans {lower} to {upper} points.</p>
          <p>Cosine similarity to the correct leaf rose from {follow['leaf'][0]['cosine']:.3f}
          to {follow['leaf'][1]['cosine']:.3f}. Similarity to its wrong sibling also rose,
          from {follow['leaf'][0]['swapped']:.3f} to {follow['leaf'][1]['swapped']:.3f}.</p>
          <button type="button" class="live" id="multi" hidden>Compare Plain and Multi ↓</button>
          </div></div>"""
    budget,link,last = '','','03'
    if 'budget' in data:
        study += ' + F343'
        budget = comparison(data['budget'])
        if 'practice' in data:
            budget = budget.replace('</section>',learned(data['practice'])+'</section>')
            pin2 += '<p>F346 verified result SHA-256</p><code>'+escape(data['practice']['source'])+'</code>'
        if 'storage' in data:
            budget = budget.replace('</section>',packed(data['storage'])+'</section>')
            study += ' + F346 + F357 + F367'
            pin2 += '<p>F357 verified result SHA-256</p><code>'+escape(data['storage']['source'])+'</code>'
            pin2 += '<p>F367 verified result SHA-256</p><code>'+escape(data['storage']['short'])+'</code>'
        link = '<a href="#budget">Storage</a>'
        last = '04'
        pin2 += '<p>F343 verified result SHA-256</p><code>'+escape(data['budget']['source'])+'</code>'
    fallback = ('<table><thead><tr><th>Span</th>'+''.join(f'<th>{m}</th>' for m in shown)+'</tr></thead><tbody>'+
                ''.join(f'<tr><td>{SIZES[d]}</td>'+''.join('<td>'+score(m,d)+'</td>' for m in shown)+'</tr>'
                        for d in reversed(range(6)))+'</tbody></table>')
    values = dict(CSS=CSS,JS=JS,FORK=diagram(),OPTIONS=''.join('<option>'+m+'</option>' for m in models),
                  STUDY=study,FOLLOW=followup,PINTWO=pin2,BUDGET=budget,BUDGETLINK=link,LAST=last,
                  PLAIN=score('Plain',5),RANDOM=score('Random',5),GAIN=signed(data['gain']),
                  INTERVAL=' to '.join(map(signed,data['interval'])),
                  VERDICT=('Random met all four criteria.' if data['success']
                           else 'Random missed at least one of the four criteria.'),
                  FALLBACK=fallback,PIN=escape(data['source']),
                  DATA=json.dumps(data,separators=(',',':'),allow_nan=False,ensure_ascii=True).replace('<',r'\u003c'))
    page = re.sub(r'__([A-Z_]+)__',lambda m:values[m[1]],PAGE)
    require(len(page.encode())<=LIMIT, 'Page larger than six megabytes')
    return page


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True,help='Research data folder or its llm-fundamentals subdirectory')
    parser.add_argument('--experiment',type=Path,help='Staged F324 folder containing verified.json')
    parser.add_argument('--pin',default=F324_SHA,help='F324 verified.json SHA-256')
    extra_args = parser.add_mutually_exclusive_group()
    extra_args.add_argument('--base-only',action='store_const',const=False,dest='follow',
                            help='Build the earlier four-reader page using F324 alone')
    extra_args.add_argument('--follow',type=Path,help='Staged F335 folder containing verified.json')
    parser.add_argument('-o','--output',type=Path,required=True)
    args = parser.parse_args(argv)
    path = args.output
    if path.suffix.lower()!='.html' or path.name.lower() in ('index.html','reports.html') or path.is_symlink():
        parser.error('Use a separate HTML output file')
    try:
        data = collect(args.data,args.pin,args.experiment,args.follow)
        text = html(data).encode('utf-8')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(text)
        print(f'{path} · {len(text):,} bytes · SHA-256 {sha256(text).hexdigest()}')
    except (ValueError,KeyError,TypeError,IndexError,EOFError,OSError,BadZipFile) as err:
        parser.error(str(err))


if __name__=='__main__':
    main()
