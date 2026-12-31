"""F562. F550 unchanged plus matched native eager and query-time weight evaluation."""
from ctypes import CDLL,c_void_p,c_uint,c_int
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import recsa_fastpost_index as fixed

CPP=Path(__file__).with_name('recsa_livepost.cpp')
MODES=('Original','Eager','Query')


def compile_modules():
    old,info=fixed.compile_module()
    command=os.environ.get('CXX') or 'g++'
    with TemporaryDirectory(prefix='livepost-') as tmp:
        binary=Path(tmp)/'index.so'
        subprocess.run([command,*fixed.FLAGS,str(CPP),'-o',str(binary)],check=True)
        lib=CDLL(str(binary))
    # Reuse the same native object, destructor, snapshot and accounting.
    for name in ('fp_counts','fp_destroy','fp_snapshot'):
        function=getattr(lib,name)
        prior=getattr(old,name)
        function.argtypes,function.restype=prior.argtypes,prior.restype
    lib.fp_create=lib.lp_create
    lib.fp_create.argtypes,lib.fp_create.restype=[],c_void_p
    lib.lp_insert.argtypes=old.fp_insert.argtypes[:-1]+[c_uint]
    lib.lp_insert.restype=c_int
    calls=np.ctypeslib.ndpointer(dtype='u4',flags=('C_CONTIGUOUS','ALIGNED'))
    lib.lp_query.argtypes=old.fp_query.argtypes+[calls,c_uint]
    lib.lp_query.restype=c_int
    return (old,lib),info


class Incremental(fixed.Native):
    """One writer or one reader at a time, with mutable frequency scratch."""
    def __init__(self,lib,x,letters,eager=False):
        super().__init__(lib,x,letters)
        self.eager=eager

    def grow(self,n):
        assert self.n<n<=len(self.text)
        block=self.text[self.n:n]
        assert block.max()<10000
        calls=self.lib.lp_insert(self.ptr,block,len(block),self.letters,self.eager)
        if calls<0:
            raise RuntimeError('Native insert failed',calls)
        self.n=n
        return calls

    def query(self,q):
        q=np.ascontiguousarray(q,dtype='u2')
        n=len(q)
        assert q.shape==(n,96) and 0<n<=fixed.MAX and q.max()<10000 and self.n>=16
        pool=np.full((n,256),-1,'i4')
        scores=np.zeros((n,256),'f8')
        work=np.empty((n,7),'i4')
        calls=np.empty(n,'u4')
        if self.lib.lp_query(self.ptr,self.text,self.letters,q,n,pool,scores,work,calls,self.eager):
            raise RuntimeError('Native query failed')
        return dict(pool=pool,scores=scores,work=work,calls=calls)


def new(libs,mode,x,letters):
    assert mode in MODES
    if mode=='Original':
        return fixed.Native(libs[0],x,letters)
    return Incremental(libs[1],x,letters,eager=mode=='Eager')
