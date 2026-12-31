"""F583. Native selection for two 98,304-record banks, excluding all validation inputs."""
from ctypes import CDLL,c_int,c_uint
from itertools import chain
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from prekey_index import unit
from posting_budget import tag
from recsa_doublebank_search import Index,tree
from recsa_spread_search import ready
from recsa_mixcost_index import FLAGS
from recsa_pairstop_index import make

CPP = Path(__file__).with_name('recsa_paircost.cpp')
LEX = ('Half','Original','Sample','Mix','Wide')
TYPES = {k:(64 if k=='Wide' else 29) for k in LEX}
eq = np.testing.assert_array_equal


def compile_module():
    cc = os.environ.get('CXX') or 'g++'
    with TemporaryDirectory(prefix='paircost-') as folder:
        path = Path(folder)/'live.so'
        subprocess.run([cc,*FLAGS,str(CPP),'-o',str(path)],check=True)
        lib = CDLL(str(path))
    def ptr(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
    f2,f8,i4,u4,u2,u1 = map(ptr,('f2','f8','i4','u4','u2','u1'))
    lib.pc_tree.argtypes = [f2,f2,i4,f8,c_uint,c_uint,i4,i4,i4]
    lib.pc_tree.restype = None
    lib.pc_map.argtypes = [u4,u4,c_uint]
    lib.pc_map.restype = None
    lib.pc_lex.argtypes = [u4,u4,f8,u2,u1,u2,c_uint,c_uint,u4,f8,u4,u2,u4,u1,i4,i4,i4,u4]
    lib.pc_lex.restype = c_int
    return lib,dict(version=subprocess.check_output([cc,'--version'],text=True).splitlines()[0],
                    flags=FLAGS)


def lexical(lib,x,letters,b):
    lex = Index(x,letters,b)
    ready(lex)
    ids = list(lex.df)
    assert len(ids)<(1<<19)
    sizes = np.array(list(lex.df.values()),dtype='u4')
    start = np.cumsum(np.r_[0,np.minimum(16,sizes[:-1])])
    keys = np.ascontiguousarray(np.column_stack((ids,sizes,start)),dtype='u4')
    table = np.full((1<<20,3),2**32-1,'u4')
    lib.pc_map(table,keys,len(keys))
    entries = []
    for name in ('Sample','Lex'):
        groups = lex.store[name]
        links = np.fromiter(chain.from_iterable(groups[k] for k in ids),dtype='u4')
        assert links.size==lex.profile['links'] and links.max()<len(x)
        entries.append(links)
    weight = np.array([math.log2((len(x)+1)/(i+1)) for i in range(len(x)+1)])
    eq(np.ldexp(np.ldexp(weight,72).round(),-72),weight)
    return table,entries,weight,lex.profile


class Bank:
    def __init__(self,lib,text,key,order,left,right,df,letters,b):
        self.lib,self.text,self.key = lib,text,key
        assert text.shape==(98304,128) and key.shape==text.shape and text.max()<10000
        self.df,self.letters = np.ascontiguousarray(df,'u4'),np.ascontiguousarray(letters,'u1')
        a = perf_counter()
        self.rarity = np.log(65537/(1+df.astype('f8')))
        self.order = np.ascontiguousarray(order,'i4')
        self.nodes = tree(key,left,right)
        assert self.nodes.shape==(65535,128) and self.order.shape==(32768,3)
        assert np.isfinite(self.nodes).all() and np.isfinite(key).all()
        eq(np.sort(order.ravel()),np.arange(len(text)))
        b0 = perf_counter()
        self.table,self.links,self.weight,profile = lexical(lib,text,letters,b)
        b1 = perf_counter()
        self.pair,space = make(tag(text,df,letters))
        end = perf_counter()
        self.build = dict(seconds=[b0-a,b1-b0,end-b1],profile=profile,pair=space,
                storage={k:getattr(self,k).nbytes for k in
                    ('text','key','nodes','order','table','weight','letters','df','rarity')})
        self.build['storage']['links'] = self.links[0].nbytes

    def beam(self,v,name):
        n,width = len(v),TYPES[name]
        visited = np.empty((n,width*3),'i4')
        choices,work = np.empty((n,16),'i4'),np.empty((n,2),'i4')
        assert v.shape==(n,128)
        self.lib.pc_tree(self.key,self.nodes,self.order,np.ascontiguousarray(unit(v)),
                         n,width,visited,choices,work)
        return choices,visited,work

    def posts(self,q,name):
        n = len(q)
        assert q.shape==(n,96) and q.max()<10000
        mode = LEX.index(name)
        table = self.pair[int(mode==0)]
        choices,work = np.empty((n,16),'i4'),np.empty((n,7),'i4')
        bridge,bill = np.empty((n,128),'i4'),np.empty((n,8),'u4')
        status = self.lib.pc_lex(self.table,self.links[int(mode>=3)],self.weight,self.text,
            self.letters,np.ascontiguousarray(q,'u2'),n,mode,self.df,self.rarity,
            table['rows'],table['col'],table.get('ptr',table['rows']),
            table['slots'].view('u1'),choices,work,bridge,bill)
        if status:
            raise RuntimeError('Invalid posting query',status)
        result = dict(literal=choices,work=work)
        if mode<2:
            result.update(post=bridge,bill=bill)
        return result
