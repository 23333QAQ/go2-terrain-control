"""Frontier search on the online height map, plus a fixed survey circuit."""
import math

import numpy as np

from ..planner import counts, field, steer, simplify
from .scene import START, RES

# The operator assigns the stair traverse. Only the fixed inspection route
# knows any downstream waypoints. The other modes use measured maps thereafter.
CIRCUIT = [(11.95,2.2), (11.95,4.84), (13.18,5.38), (13.13,7.83),
           (10.50,8.51), (7.65,8.61), (2.36,8.63), (2.37,6.97),
           (2.38,4.24), START[:2]]


def ascend(pose):
    err = math.remainder(-pose[2]-math.atan(1.4*(pose[1]-START[1])),2*math.pi)
    return .42*max(0.,math.cos(err))**3, float(np.clip(2.1*err,-.65,.65))


class Pilot:
    def __init__(self, mode):
        self.mode = mode
        self.stairs = True
        self.goals = []
        self.recent = []
        self.target = None
        self.path = []
        self.home = np.array(START[:2])
        self.done = ''
        self.returning = False
        self.check = 0

    def command(self,t,pose,height,wall):
        xy = pose[:2]
        if self.stairs:
            if pose[0]<7.30:
                return ascend(pose)
            self.stairs = False
            if self.mode == 'patrol':
                self.path = [np.array(p) for p in CIRCUIT]
        while self.path and np.linalg.norm(xy-self.path[0])<.25:
            self.path.pop(0)
        if self.mode == 'patrol':
            if not self.path:
                self.done = 'returned'
                return 0.,0.
        else:
            self.explore(t,xy,pose[2],height,wall)
            if not self.path:
                return 0.,0.
        return steer(pose,self.path[0])

    def explore(self,t,xy,heading,height,wall,clearance=5):
        """Prefer high information gain while penalizing travel and tight turns."""
        if self.returning and np.linalg.norm(xy-self.home)<.25:
            self.done='returned'
            self.path=[]
            return
        if self.path and t<self.check:
            return
        self.check=t+.60
        known=np.isfinite(height)
        # Navigation may bridge small sampling holes. The displayed map and
        # coverage still use only measured cells. Avoid descending stair edges.
        edges=np.zeros_like(wall)
        for axis in (0,1):
            jump=np.abs(np.diff(height,axis=axis))>.052
            edges |= np.pad(jump,[(0,int(i==axis)) for i in (0,1)])
            edges |= np.pad(jump,[(int(i==axis),0) for i in (0,1)])
        safe=(counts(known,2)>=11)&(counts(wall,clearance)==0)&(counts(edges,3)==0)
        safe[:5]=safe[-5:]=False
        safe[:,:5]=safe[:,-5:]=False
        yy,xx=np.indices(known.shape)
        dx=(xx+.5)*RES-xy[0]
        dy=(yy+.5)*RES-xy[1]
        # The observed stable stance neighbourhood can connect to the grid
        # even if the clearance margin overlaps a newly detected obstacle.
        safe |= ((dx*dx+dy*dy)<.30**2)&(counts(wall,2)==0)
        if self.path:
            v=np.linspace(xy,self.path[0],50)
            i,j=(v/RES).astype(int).T
            if safe[j,i].all() or ((counts(wall,4)[j,i]==0)&(counts(known,2)[j,i]>6)&
                                   (counts(edges,2)[j,i]==0)).all():
                return
            self.path=[]
        if self.target is not None and np.linalg.norm(xy-self.target)<.45:
            self.recent.append(self.target)
        self.target=None
        dist,route=field(safe[::2,::2],xy)
        if dist is None:
            self.done='disconnected'
            return
        unexplored=~known & ~wall & (counts(known,2)<6)
        # Exclude isolated gaps in the returns and views behind solid walls.
        frontier=(counts(unexplored,6)>=7)&(counts(known,4)>=17)
        candidates=frontier[::2,::2] & (dist>=4)
        for p in self.recent:
            candidates &= ((xx[::2,::2]*RES+.05-p[0])**2+(yy[::2,::2]*RES+.05-p[1])**2)>.9**2
        y,x=np.nonzero(candidates)
        best=None
        utility=-np.inf
        visited=set()
        for idx in np.argsort(dist[y,x],kind='stable'):
            i,j=int(y[idx]),int(x[idx])
            key=(i//3,j//3)
            if key in visited:
                continue
            visited.add(key)
            aim=2*j,2*i
            a=np.clip(aim[0]+DX,0,known.shape[1]-1)
            b=np.clip(aim[1]+DY,0,known.shape[0]-1)
            visible=np.logical_and.accumulate(~wall[b,a],axis=1)
            gain=(visible*unexplored[b,a]*RADII).sum()*(2*math.pi*RES**2/len(DX))
            if gain<.34:
                continue
            travel=dist[i,j]*2*RES
            angle=math.atan2(dy[2*i,2*j],dx[2*i,2*j])
            turn=1-math.cos(angle-heading)
            score=-travel if self.mode=='nearest' else gain/(travel+1.7+1.75*turn)
            if score>utility:
                utility=score
                best=i,j
        if best is not None and not self.returning:
            i,j=best
            self.target=np.array([2*j+.5,2*i+.5])*RES
        else:
            yy2,xx2=np.nonzero(dist>=0)
            off=(xx2*.2+.05-self.home[0])**2+(yy2*.2+.05-self.home[1])**2
            idx=off.argmin()
            i,j=yy2[idx],xx2[idx]
            if off[idx]>.38**2:
                # A one-cell gap can disappear on the 20 cm search grid.
                # Try the same 40 cm margin used to verify the next segment
                # before declaring both the home and all new views unreachable.
                if clearance==5:
                    return self.explore(t,xy,heading,height,wall,clearance=4)
                self.done='no_return_path'
                return
            self.returning=True
        path=route(i,j)
        self.path=simplify(xy,path,safe)
        if self.returning and np.linalg.norm(self.path[-1]-self.home)<.12:
            self.path[-1]=self.home
        if len(self.path)==1 and np.linalg.norm(self.path[0]-xy)<.23:
            self.done='returned' if self.returning and np.linalg.norm(xy-self.home)<.40 else 'stalled'
            self.path=[]
            return
        self.goals.append((t,*self.path[-1],int(self.returning)))


RADII=np.arange(1,38)[None,:]
THETA=np.arange(72)[:,None]*2*math.pi/72
DX=np.rint(RADII*np.cos(THETA)).astype(int)
DY=np.rint(RADII*np.sin(THETA)).astype(int)
