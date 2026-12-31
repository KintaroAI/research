"""F550. Native posting bridge and accounting against the unmodified Python path."""
from ctypes import CDLL,c_void_p,c_uint,c_int
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from lexbank_index import Posting
from rare_index import events

CPP = Path(__file__).with_name('recsa_fastpost.cpp')
FLAGS = ['-O3','-std=c++17','-shared','-fPIC','-fno-fast-math']
MAX = 49152
eq = np.testing.assert_array_equal


def compile_module():
    command = os.environ.get('CXX') or 'g++'
    with TemporaryDirectory(prefix='fastpost-') as folder:
        path = Path(folder)/'index.so'
        subprocess.run([command,*FLAGS,str(CPP),'-o',str(path)],check=True)
        lib = CDLL(str(path))
    def arr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
    u2,u1,u4,u8,f8,i4 = map(arr,('u2','u1','u4','u8','f8','i4'))
    lib.fp_create.argtypes,lib.fp_create.restype = [],c_void_p
    lib.fp_destroy.argtypes,lib.fp_destroy.restype = [c_void_p],None
    lib.fp_counts.argtypes,lib.fp_counts.restype = [c_void_p,u8],None
    lib.fp_snapshot.argtypes,lib.fp_snapshot.restype = [c_void_p,c_uint,u4],c_int
    lib.fp_insert.argtypes,lib.fp_insert.restype = [c_void_p,u2,c_uint,u1,f8],c_int
    lib.fp_query.argtypes = [c_void_p,u2,u1,u2,c_uint,i4,f8,i4]
    lib.fp_query.restype = c_int
    return lib,dict(version=subprocess.check_output([command,'--version'],text=True).splitlines()[0],
                    flags=FLAGS)


class Native:
    def __init__(self,lib,text,letters):
        self.lib = lib
        self.ptr = None
        self.text = np.ascontiguousarray(text,dtype='u2')
        self.letters = np.ascontiguousarray(letters,dtype='u1')
        assert self.letters.shape == (10000,) and self.text.shape == (len(text),128)
        assert len(text)<=MAX
        self.n = 0
        self.ptr = lib.fp_create()
        if not self.ptr:
            raise MemoryError

    def __del__(self):
        if self.ptr:
            self.lib.fp_destroy(self.ptr)

    def grow(self,n):
        assert self.n<n<=len(self.text)
        block = self.text[self.n:n]
        assert block.max()<10000
        lut = np.array([0.,*(math.log2((n+1)/(i+1)) for i in range(1,n+1))])
        status = self.lib.fp_insert(self.ptr,block,len(block),self.letters,lut)
        if status:
            raise RuntimeError('Native insert failed',status)
        self.n = n

    def query(self,q):
        q = np.ascontiguousarray(q,dtype='u2')
        n = len(q)
        assert q.shape==(n,96) and 0<n<=MAX and q.max()<10000 and self.n>=16
        pool = np.full((n,256),-1,'i4')
        scores = np.zeros((n,256),'f8')
        work = np.empty((n,7),'i4')
        if self.lib.fp_query(self.ptr,self.text,self.letters,q,n,pool,scores,work):
            raise RuntimeError('Native query failed')
        return dict(pool=pool,scores=scores,work=work)

    def space(self):
        counts = np.empty(7,'u8')
        self.lib.fp_counts(self.ptr,counts)
        n,k,links,obj,table,post,weights = counts.tolist()
        assert self.n == n
        wrapper = sys.getsizeof(self)+sys.getsizeof(vars(self))+sys.getsizeof(self.ptr)+sys.getsizeof(self.n)
        flags = sys.getsizeof(self.letters) + (0 if self.letters.flags.owndata else self.letters.nbytes)
        return dict(rows=n,keys=k,links=links,obj=obj,table=table,post=post,weights=weights,
                    wrapper=wrapper,flags=flags,storage=obj+table+post+weights+wrapper+flags)

    def snapshot(self):
        x = np.full((self.space()['keys'],18),0xffffffff,'u4')
        if self.lib.fp_snapshot(self.ptr,len(x),x):
            raise RuntimeError('Snapshot failed')
        return x


def python_space(index):
    # Dict and list sizes include their backing allocations. Count all integer
    # objects once by identity even if both maps and many lists share them.
    held = {id(z):z for k,v in index.df.items() for z in (k,v)}
    lists = integer = 0
    for k,values in index.posting.items():
        held[id(k)] = k
        lists += sys.getsizeof(values)
        for address in values:
            held[id(address)] = address
    integer = sum(map(sys.getsizeof,held.values()))
    maps = sys.getsizeof(index.df)+sys.getsizeof(index.posting)
    flags = sys.getsizeof(index.letters) + (0 if index.letters.flags.owndata else index.letters.nbytes)
    wrapper = sys.getsizeof(index)+sys.getsizeof(vars(index))
    return dict(rows=len(index.text),keys=len(index.df),links=sum(map(len,index.posting.values())),
                maps=maps,lists=lists,ints=integer,flags=flags,wrapper=wrapper,
                storage=maps+lists+integer+flags+wrapper)


def growing(index,x,stop):
    # Same loop as lexbank_index.Posting, retaining both dictionaries.
    for i in range(len(index.text),stop):
        for term in events(x[i],index.letters):
            previous = index.df.get(term,0)
            index.df[term] = previous+1
            if not previous:
                index.posting[term] = [i]
            elif previous<16:
                index.posting[term].append(i)
    index.text = x[:stop]


def snapshot(index):
    x = np.full((len(index.df),18),0xffffffff,'u4')
    for i,(key,count) in enumerate(index.df.items()):
        row = index.posting[key]
        assert len(row)==min(count,16)
        x[i,0] = key
        x[i,1] = count
        x[i,2:2+len(row)] = row
    return x


def equivalent(native,python):
    x = native.snapshot()
    y = snapshot(python)
    eq(x[np.argsort(x[:,0])],y[np.argsort(y[:,0])])
    return y


def check(a,b):
    for key in ('pool','scores','work'):
        eq(a[key],b[key],strict=True,err_msg=key)


def timed(fn,*args):
    start = perf_counter()
    result = fn(*args)
    return result,perf_counter()-start


def build(lib,bank,letters,n):
    index = Native(lib,bank,letters)
    index.grow(n)
    return index
