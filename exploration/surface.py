"""Static terrain sensor cache. Controllers get only local samples, not this grid."""
import numpy as np
from .world import WIDTH, HEIGHT


class Surface:
    """2 cm vertical ray/box intersections on the low rubble layer."""
    def __init__(self, m, d):
        self.z = np.zeros((int(HEIGHT*50), int(WIDTH*50)),np.float32)
        for g in np.flatnonzero(m.geom_group == 5):
            p, a = d.geom_xpos[g], d.geom_xmat[g].reshape(3,3)
            size = m.geom_size[g]
            half = np.abs(a) @ size
            ix,iy = np.maximum(0,np.floor((p-half)[:2]*50).astype(int))
            jx,jy = np.minimum(self.z.shape[::-1],np.ceil((p+half)[:2]*50).astype(int))
            x = (np.arange(ix,jx)+.5)*.02-p[0]
            y = (np.arange(iy,jy)[:,None]+.5)*.02-p[1]
            lower,upper = -np.inf,np.inf
            for k in range(3):
                dist = x*a[0,k]+y*a[1,k]
                if abs(a[2,k])<1e-10:
                    upper = np.where(abs(dist)<=size[k]+1e-12,upper,-np.inf)
                else:
                    centre = -dist/a[2,k]
                    span = size[k]/abs(a[2,k])
                    upper = np.minimum(upper,centre+span)
                    lower = np.maximum(lower,centre-span)
            z = self.z[iy:jy,ix:jx]
            np.maximum(z, np.where(upper>=lower, p[2]+upper, 0),out=z)
        self.centres = self.z[2::5,2::5]

    def __call__(self,x,y):
        return self.z[np.clip((y*50).astype(int),0,self.z.shape[0]-1),
                      np.clip((x*50).astype(int),0,self.z.shape[1]-1)]

    def observed(self, grid):
        """Idealized height sensor with the same line-of-sight mask as the laser."""
        return np.where(grid==1,self.centres,np.nan)

    def relief(self, grid):
        """Range of the 25 vertical samples inside each *measured* 10 cm cell."""
        if not hasattr(self, '_span'):
            rows, cols = self.centres.shape
            self._span = np.ptp(self.z.reshape(rows, 5, cols, 5), axis=(1,3))
        return np.where(grid==1, self._span, np.nan)
