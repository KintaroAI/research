"""F569. CPU rolling index and online Bayesian calibration."""
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np

CODE=Path(__file__).with_name('recsa_echo.cpp')


def compile_cpp():
    with TemporaryDirectory() as folder:
        output=Path(folder)/'echo.so'
        subprocess.run(['g++','-std=c++17','-O3','-fno-fast-math','-Wall','-Werror','-fPIC',
                        '-shared',str(CODE),'-o',str(output)],check=True)
        lib=ct.CDLL(str(output))
    u=np.ctypeslib.ndpointer(dtype=np.uint16,flags='C_CONTIGUOUS')
    f=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.recall.argtypes=[u,ct.c_int,ct.c_int,ct.c_int,u]
    lib.combine.argtypes=[ct.c_int,f,u,ct.c_int,f,f,f]
    lib.combine.restype=lib.recall.restype=None
    return lib


def recall(lib,x,start,n,h):
    assert 0<h<65536 and start>=h+17 and start+n<=len(x)<2**31 and x.ndim==1
    stats=np.zeros((n,8),np.uint16)
    lib.recall(x,start,n,h,stats)
    assert np.all(stats[:,2:4]<=stats[:,1,None]) and stats[:,4].max()<=16
    return stats


def estimate(lib,price,events,broken=False):
    base=np.ascontiguousarray(price,dtype='f8').reshape(-1)
    assert events.shape==(len(base),8) and np.all((base>=0)&(base<500))
    p=np.empty((4,6))
    loss,weights=np.empty((2,len(base)))
    lib.combine(len(base),base,events,int(broken),loss,weights,p)
    assert np.isfinite(loss).all() and (loss-base).max()<=1+1.e-10
    assert np.cumsum(loss-base).max()<=-4*np.log2(.95)+1.e-7
    np.testing.assert_allclose(p.sum(1),1.,atol=1.e-12)
    return loss,weights,p


def apply(lib,x,start,prices):
    base=prices['Local512'].ravel()
    data={k:recall(lib,x,start,len(base),h) for k,h in [('LongEvents',16384),('NearEvents',512)]}
    for name,b in [('Long','Local512'),('Near','Local512'),('Broken','Local512'),
                   ('PlusLocal','Local'),('PlusHistory','History')]:
        event=data['NearEvents' if name=='Near' else 'LongEvents']
        loss,weight,p=estimate(lib,prices[b],event,name=='Broken')
        data.update({name:loss,name+'Weight':weight,name+'Final':p})
    e=data['LongEvents']
    q=e[:,2]/np.maximum(1,e[:,1])
    data['OnePercent']=np.where(e[:,1]>0,-np.log2(.99*np.exp2(-base)+.01*q),base)
    return data
