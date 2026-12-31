"""F567. Consecutive, lossless source sections, with no synthetic edits."""
import numpy as np
from tokenizers import Tokenizer
from subword_common import HERE,digest,load,fingerprint
from subword_recheck import corpus_matches

SIZES={'Stories':2048,'Plays':704}
SHA='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
START=32768


def streams(root,match):
    base=root/'exp_00257/001_corpus'
    summary=load(base/'verified.json')
    assert summary==load(base/'scores.json') and summary['setup']==digest(base/'setup.json')
    tok=Tokenizer.from_file(str(base/'tokenizer.json'))
    path=HERE/'data/tinyshakespeare/input.txt'
    assert digest(path)==SHA
    text=path.read_bytes()
    assert len(text)==1115394
    x=np.array(tok.encode(text.decode('utf8'),add_special_tokens=False).ids,dtype='<u2')
    assert len(x)==415137 and tok.decode(x.tolist()).encode('utf8')==text
    report=np.fromfile(base/'report.bin',dtype='<u2')
    assert digest(base/'report.bin')==summary['splits']['report']['sha']
    info=dict(f257=digest(base/'verified.json'),plays=SHA,bpe=digest(base/'tokenizer.json'),
              targets={},bytes={},source={})
    pieces=load(base/'pieces.json')
    data={'Stories':report,'Plays':x}
    for tag,a in data.items():
        y=a[START:START+SIZES[tag]*512]
        assert len(y)==512*SIZES[tag] and a.max()<10000
        info['source'][tag]=fingerprint(a)
        info['targets'][tag]=fingerprint(y)
        info['bytes'][tag]=int(np.bincount(y,minlength=10000)@np.array([len(bytes.fromhex(s)) for s in pieces]))
    if match:
        train=np.memmap(base/'train.bin',mode='r',dtype='<u2')
        assert digest(base/'train.bin')==summary['splits']['train']['sha']
        queries={tag:x[START:START+512*SIZES[tag]].reshape(-1,128) for tag,x in data.items()}
        counts=corpus_matches(train,queries,np.array(summary['splits']['train']['frequencies']))
        info['training_repeats']={k:int(v.sum()) for k,v in counts.items()}
    return data,info


def windows(x,n,offset=START):
    i=np.arange(n)[:,None]*512+offset+np.arange(-15873,512)
    out=x[i]
    np.testing.assert_array_equal(out[:,-512:].ravel(),x[offset:offset+512*n])
    return out
