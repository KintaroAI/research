"""F565. A single CPU thread over FP16 keys, summaries and capped postings."""
from ctypes import CDLL,c_int,c_uint,c_void_p
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import recsa_fastpost_index as native
import recsa_blendlist_index as old
from prekey_index import unit

CPP=Path(__file__).with_name('recsa_mixcost.cpp')
FLAGS=native.FLAGS+['-mavx2','-mf16c','-ffp-contract=off']
SIZES={29:(584,87),64:(1150,192)}


def compile_module():
    flags=Path('/proc/cpuinfo').read_text().split('flags',1)[1].splitlines()[0].split()
    assert 'avx2' in flags and 'f16c' in flags
    command=os.environ.get('CXX') or 'g++'
    with TemporaryDirectory(prefix='mixcost-') as tmp:
        binary=Path(tmp)/'index.so'
        subprocess.run([command,*FLAGS,str(CPP),'-o',str(binary)],check=True)
        lib=CDLL(str(binary))
    def arr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
    fp16,fp64,i4,u1,u2,u8=map(arr,('f2','f8','i4','u1','u2','u8'))
    lib.fp_create.argtypes,lib.fp_create.restype=[],c_void_p
    lib.fp_destroy.argtypes,lib.fp_destroy.restype=[c_void_p],None
    lib.fp_counts.argtypes,lib.fp_counts.restype=[c_void_p,u8],None
    lib.fp_insert.argtypes,lib.fp_insert.restype=[c_void_p,u2,c_uint,u1,fp64],c_int
    lib.mc_tree.argtypes=[fp16,fp16,i4,fp64,c_uint,c_uint,i4,i4,i4]
    lib.mc_tree.restype=c_int
    lib.mc_lex.argtypes=[c_void_p,u2,u1,u2,c_uint,c_uint,i4,i4]
    lib.mc_lex.restype=c_int
    return lib,dict(version=subprocess.check_output([command,'--version'],text=True).splitlines()[0],
                    flags=FLAGS)


class Tree:
    def __init__(self,lib,state):
        self.lib=lib
        self.nodes=np.vstack(state.layers[::-1])
        # Use views into the same packed representation for the NumPy path.
        state.layers=[self.nodes[len(k)-1:2*len(k)-1] for k in state.layers]
        self.reference=state
        assert self.nodes.shape==(32767,128) and self.nodes.dtype==np.float16
        assert state.key.shape==(49152,128) and state.key.dtype==np.float16
        assert state.ids.shape==(16384,3)
        assert (np.isfinite(self.nodes).all() and np.isfinite(state.key).all()
                and np.array_equal(np.sort(state.ids.ravel()),np.arange(49152)))

    def query(self,v,width,numpy=False):
        assert v.shape==(len(v),128) and width in SIZES and 0<len(v)<=3072
        if numpy:
            z=old.beam(self.reference,v,width)
            return z['Tree'],z['visited'],np.tile(np.array(SIZES[width],'i4'),(len(v),1))
        seen=np.empty((len(v),width*3),'i4')
        ids=np.empty((len(v),16),'i4')
        work=np.empty((len(v),2),'i4')
        state=self.reference
        if self.lib.mc_tree(state.key,self.nodes,state.ids,np.ascontiguousarray(unit(v)),
                            len(v),width,seen,ids,work):
            raise RuntimeError('Tree search failed')
        return ids,seen,work


class Lexical(native.Native):
    def query(self,q,clues):
        q=np.ascontiguousarray(q,dtype='u2')
        assert q.shape==(len(q),96) and 0<len(q)<=3072 and q.max()<10000
        assert self.n==49152 and clues in (8,16)
        ids=np.empty((len(q),16),'i4')
        work=np.empty((len(q),7),'i4')
        if self.lib.mc_lex(self.ptr,self.text,self.letters,q,len(q),clues,ids,work):
            raise RuntimeError('Posting search failed')
        return ids,work


def make_tree(lib,x,key):
    state,ledger=old.index.folded(x,key)
    return Tree(lib,state),ledger


def make_lex(lib,x,flags):
    obj=Lexical(lib,x,flags)
    obj.grow(len(x))
    return obj
