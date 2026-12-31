"""F578. Native lookup over F481 rows and repeated second tags in fixed subrows."""
from ctypes import CDLL,c_int
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from pairpost_index import build

CPP = Path(__file__).with_name('recsa_pairstop.cpp')
FLAGS = ['-std=c++17','-Wall','-Wextra','-Werror','-O3','-ffp-contract=off','-shared','-fPIC']
NAMES = ('Original','Stop','Compact','Both')
COLUMNS = ('sorted','requests','matches','bounds','probes','pointers','visits','offered')


def compile_module():
    compiler = os.environ.get('CXX') or 'g++'
    with TemporaryDirectory(prefix='pairstop-') as folder:
        path = Path(folder)/'lookup.so'
        subprocess.run([compiler,*FLAGS,str(CPP),'-o',str(path)],check=True)
        lib = CDLL(str(path))
    def pointer(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
    u32,u16,u8,i32,f64 = map(pointer,('u4','u2','u1','i4','f8'))
    lib.lookup.argtypes = [c_int,c_int,u32,u16,u32,u8,u16,u32,f64,i32,u32]
    lib.lookup.restype = c_int
    meta = dict(flags=FLAGS,version=subprocess.check_output([compiler,'--version'],text=True).splitlines()[0])
    return lib,meta


def compact(index):
    assert np.little_endian and len(index['slots'])<2**32
    assert not len(index['slots']) or index['slots'].max()<2**24
    size = np.diff(index['ptr']).astype('i8')
    first = np.repeat(np.arange(10000),np.diff(index['rows']).astype('i8'))
    bucket = first*16+index['col']//625
    offsets = np.zeros(160001,'u4')
    np.add.at(offsets,bucket+1,size)
    offsets.cumsum(out=offsets)
    columns = np.repeat(index['col'],size)
    addresses = index['slots'].view('u1').reshape(-1,4)[:,:3].copy().ravel()
    return dict(rows=offsets,col=columns,slots=addresses)


def make(tags):
    full = build(tags)
    reduced = compact(full)
    space = [{k:v.nbytes for k,v in table.items()} for table in (full,reduced)]
    return (full,reduced),space


def arguments(lib,index,method,tags,budget,weights):
    mode = NAMES.index(method)
    n = len(budget)
    ids = np.ascontiguousarray(tags,dtype='u2')
    assert ids.shape==(n,16) and (ids[:,1:]>ids[:,:-1]).all() and ids.max()<10000
    assert weights.dtype==np.float64 and weights.shape==(10000,)
    assert budget.shape==(n,) and budget.min()>=0 and budget.max()<=64
    cap = np.ascontiguousarray(budget,dtype='u4')
    address = np.empty((n,64),'i4')
    work = np.empty((n,8),'u4')
    table = index[mode//2]
    # The compact variant never dereferences the pointer array.
    args = (mode,n,table['rows'],table['col'],table.get('ptr',table['rows']),
            table['slots'].view('u1'),ids,cap,weights,address,work)
    def issued():
        result = lib.lookup(*args)
        assert result==0
        return address,work
    return issued
