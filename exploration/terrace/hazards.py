"""Confined obstacle course: ETH geometry inserts and a crossing load carrier."""
import math
import xml.etree.ElementTree as ET

import numpy as np

from .scene import RES, vec, STEPS


def cart_at(t,riser):
    """One smooth crossing, independent of the robot's state or policy."""
    u = min(1.,max(0.,(t-11.8)/7.6))
    return np.array([8.71, .59+1.52*(1-math.cos(math.pi*u)), STEPS*riser+.325])


def decorate(body,box,top):
    from .eth_parts import add_rock, add_hanging, add_steps
    # Flank the flight with split stairs and protruding rock. The treads of
    # the main flight remain separate physical contacts.
    for i,(x,y,w,h,z,dh) in enumerate([
            (2.0,.28,1.73,1.23,0.,.38), (2.91,3.06,1.06,1.45,0.,.32),
            (7.03,3.95,1.3,1.,top,.29), (11.0,1.9,1.80,1.28,top,.028),
            (7.61,7.38,1.49,1.45,top,.034), (1.1,6.60,1.14,1.,0.,.027)]):
        add_rock(body,f'rock_{i}',x,y,w,h,z,dh,index=i)
    for i,(x,y,w,h,z,dh) in enumerate([
            (3.91,2.96,2.60,1.02,0.,top+.53),
            (6.55,.24,1.69,1.01,top,.58),
            (9.40,.40,1.18,1.37,top,.74),
            (10.87,3.09,.70,1.05,top,.69),
            (12.63,8.87,1.12,1.35,top,.61),
            (6.54,9.18,1.08,1.33,top,.83),
            (.22,6.64,.81,1.12,0.,.67),
            (3.19,4.32,1.39,.87,0.,.86)]):
        add_steps(body,f'split_{i}',x,y,w,h,z,dh,index=i)
    # Projections are offset from one another to create occlusion and turns.
    box('baffle_NE',10.70,9.17,.71,1.43,0,top+1.01)
    box('baffle_E',13.49,5.84,.71,.81,0,top+.78)
    box('baffle_N',7.12,6.31,.74,1.02,0,top+.73)
    box('baffle_W',.20,3.40,1.12,.62,0,.88)
    box('baffle_NW',2.89,9.45,.56,1.15,0,.84)
    for i,(x,y,w,h,low) in enumerate([
            (3.96,2.65,2.54,1.28,top+.85),
            (6.68,1.47,1.55,1.97,top+.70),
            (9.51,1.43,1.55,1.95,top+.60),
            (11.52,3.22,1.51,1.25,top+.348),
            (12.58,6.10,1.44,1.33,top+.63),
            (10.14,7.73,1.63,1.77,top+.73),
            (7.19,7.02,1.12,1.17,top+.77),
            (4.62,7.55,1.66,1.83,top+.54),
            (1.32,4.97,2.23,1.37,.64),
            (1.51,8.80,1.57,1.58,.71)]):
        add_hanging(body,f'overhang_{i}',x,y,w,h,low,index=i)
    cart=ET.SubElement(body,'body',name='carrier',mocap='true',pos=vec(*cart_at(0,top/STEPS)))
    for name,p,half,color in [
        ('chassis',(0,0,-.15),(.275,.31,.065),'.22 .23 .27 1'),
        ('load',(0,0,.065),(.261,.30,.15),'.90 .20 .11 1'),
        ('lid',(0,0,.232),(.268,.30,.018),'.99 .44 .17 1'),
        ('stripe',(0,0,.105),(.265,.302,.031),'1 .84 .45 1')]:
        ET.SubElement(cart,'geom',type='box',name=name,group='4',pos=vec(*p),size=vec(*half),rgba=color)
    for i in (-1,1):
        for j in (-1,1):
            ET.SubElement(cart,'geom',type='cylinder',group='4',size='.104 .041',
                          pos=vec(i*.215,j*.20,-.220),quat='.70710678 0 .70710678 0',
                          rgba='.15 .18 .21 1')


class Yield:
    """Pause on a moving return inside the forward swept strip; resume when clear."""
    def __init__(self,guarded=False):
        self.guarded=guarded
        self.slow_until=-1.
        self.hold_until = -1.
        self.last_motion = -1.
        self.centre = None

    def update(self,t,pose,traffic):
        rows,cols=np.nonzero(traffic)
        if not len(rows):
            self.centre=None
            return
        centre=np.array([cols.mean(),rows.mean()])*RES
        previous=self.centre
        if self.centre is None or np.linalg.norm(centre-self.centre)>.055:
            self.last_motion=t
        self.centre=centre
        x,y,theta=pose
        dx,dy=(cols+.5)*RES-x,(rows+.5)*RES-y
        c,s=math.cos(theta),math.sin(theta)
        along,side=c*dx+s*dy,c*dy-s*dx
        if t-self.last_motion<.6:
            # Allow for lateral travel during one scan interval and braking.
            # Compare both hit centroids in the current body frame so a turn
            # alone cannot make a clear vehicle appear to be cutting in.
            closing=False
            if self.guarded and previous is not None:
                cross=np.array([-s,c])
                closing=abs((previous-pose[:2])@cross)-abs((centre-pose[:2])@cross)>.04
            if closing and np.any((along>0.)&(along<1.6)&(np.abs(side)<1.32)):
                self.slow_until=t+.45
            width=1.18 if closing else .91
            if np.any((along>0.)&(along<1.5)&(np.abs(side)<width)):
                self.hold_until = t+.45

    def active(self,t):
        return t<self.hold_until
