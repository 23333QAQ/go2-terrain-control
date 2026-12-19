import numpy as np, ctypes as ct, os, time
from pathlib import Path
R=Path(os.environ['R'])
lib=ct.CDLL(os.environ.get("SIM_LIB",str(R/'sim.so')))
I=ct.c_int
P=ct.c_void_p
lib.init.argtypes=[ct.c_char_p,I,I,I]
lib.reset.argtypes=[I,I,I,I,P]
lib.advance.argtypes=[I,I,I,I,P,P,P,P]
lib.init.restype=lib.advance.restype=lib.reset.restype=None
def init(n,threads=8,seed=20261219):
    lib.init(os.environ.get("SIM_MAPS",str(R/'data')).encode(),n,threads,seed)

class Batch:
    def __init__(self,n,offset=0,test=False):
        self.n,self.offset,self.test=n,offset,int(test)
        self.obs=np.empty((n,80),np.float32)
        self.info=np.empty((n,10),np.float32)
        self.q=np.empty((n,19),np.float64)
    def reset(self,level):
        lib.reset(self.offset,self.n,level,self.test,self.obs.ctypes.data)
        return self.obs
    def step(self,a,level):
        assert a.shape==(self.n,12) and a.dtype==np.float32 and a.flags.c_contiguous
        lib.advance(self.offset,self.n,level,self.test,a.ctypes.data,self.obs.ctypes.data,
                    self.info.ctypes.data,self.q.ctypes.data if self.test else None)
        return self.obs,self.info
