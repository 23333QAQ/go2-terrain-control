"""Two connected levels of a damaged building, in metres. All obstacles collide."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from ..world import model_root
from ..fig3.physics import footprint

WIDTH, HEIGHT = 14.4, 10.8
START = (1.45, 2.2, 0.)
RISER = .075
HARD_RISER = .09
TREAD = .42
STEPS = 6
EDGE = 4.
LANDING = EDGE + STEPS*TREAD
RES = .1
SHAPE = (108,144)
WALL = (.58,.65,.72)
BROKEN = (.44,.52,.59)
DECK = (.80,.79,.74)
LINTEL = (.85,.50,.25)


def vec(*v):
    return ' '.join(f'{x:.10g}' for x in v)


def build(visual=False, *, riser=None, seed=41, xml=False, hard=False):
    if riser is None:
        riser=HARD_RISER if hard else RISER
    root = model_root(visual)
    body = root.find('worldbody')
    floor = body.find("geom[@name='floor']")
    floor.attrib.update(group='5', size='7.2 5.4 .1', pos='7.2 5.4 0', rgba='.82 .83 .82 1')
    if visual:
        root.find('statistic').attrib.update(center='7.2 5.4 .36',extent='15')
        root.find('visual/map').set('znear','.0005')
    else:
        root.find('compiler').attrib.pop('meshdir',None)
    top = riser*STEPS
    if not .02 <= riser <= .20:
        raise ValueError('Riser outside 2–20 cm range')
    def box(name,x,y,dx,dy,z0,z1,group=0,color=WALL,quat=None):
        geom=ET.SubElement(body,'geom',type='box',name=name,group=str(group),
                           pos=vec(x+dx/2,y+dy/2,(z0+z1)/2),size=vec(dx/2,dy/2,(z1-z0)/2),
                           rgba=vec(*color,1))
        if quat is not None:
            geom.set('quat',vec(*quat))
        return geom

    box('upper',LANDING,.2,14.2-LANDING,10.4,0,top,5,DECK)
    for i in range(STEPS):
        # Separate horizontal contact surfaces. No ramp beneath this flight.
        box(f'tread_{i+1}', EDGE+i*TREAD,1.,TREAD,2.4,0,(i+1)*riser,5,
            (.80-.036*(i%2),.79-.036*(i%2),.76-.036*(i%2)))
    # Return route on the opposite side. Top ends flush with both landings.
    length,thick = LANDING-3.2,.07
    angle = math.atan2(top,length)
    span = math.hypot(top,length)
    cx = (LANDING+3.2)/2 + thick*math.sin(angle)
    cz = top/2 - thick*math.cos(angle)
    box('north_ramp',cx-span/2,7.5,span,2.4,cz-thick,cz+thick,5,DECK,
        (math.cos(angle/2),0,-math.sin(angle/2),0))

    # Broken retaining wall between floors and a small western alcove.
    for name,x,y,w,h,z in [
        ('south',0,0,WIDTH,.2,top+.84), ('north',0,10.6,WIDTH,.2,top+1.05),
        ('west',0,.2,.2,10.4,1.12), ('east',14.2,.2,.2,10.4,top+1.1),
        ('south_return',4.,.2,LANDING-4.,.8,top+.26),
        ('retaining',5.,3.4,LANDING-5.,4.1,top+.67),
        ('bay_south',4.,3.4,1.,1.27,top+.39),
        ('bay_north',3.2,6.9,1.8,.6,top+.32),
        ('north_return',3.2,9.9,LANDING-3.2,.7,top+.23),
        ('gate_left',.2,5.2,1.15,.87,1.01), ('gate_right',3.52,5.2,1.48,.87,1.20),
        ('island',9.6,3.6,1.32,3.26,top+.85),
        ('alcove',8.12,4.94,1.48,.52,top+.60),
        ('east_wing',10.92,6.0,1.29,.86,top+.52),
        ('east_nook',12.97,3.72,1.23,.55,top+.72),
        ('north_pier',9.04,9.18,.76,1.42,top+.81),
        ('south_pier',9.98,.2,.8,1.08,top+.58),
        ('east_pier',13.42,8.78,.78,.77,top+.85),
        ('west_pier',.2,7.77,.69,.60,.91),
    ]:
        box(name,x,y,w,h,0,z)

    # A short, genuinely low underpass between the western rooms.
    box('west_lintel',1.35,5.2,2.17,.87,.354,.574,1,LINTEL)
    box('west_offset',1.15,5.36,1.18,.48,.574,1.06,1,BROKEN)
    box('east_lintel',10.92,3.75,2.05,.48,top+.73,top+.93,1,WALL)
    box('north_beam',6.52,6.58,1.36,.64,top+.68,top+1.02,1,BROKEN)
    # Fractured coping, wall fragments and islands of small broken paving.
    rng = np.random.default_rng(seed)
    for i,(x,y,dx,dy,z) in enumerate([
            (5.12,3.6,1.24,.83,top+.67),(5.15,4.46,.64,1.21,top+.67),
            (5.8,5.9,.69,1.5,top+.67),(9.63,3.73,.67,1.24,top+.85),
            (10.2,5.15,.66,.88,top+.85),(10.94,6.06,.65,.74,top+.52)]):
        box(f'break_{i}',x,y,dx,dy,z,z+rng.uniform(.18,.62),0,BROKEN)
    for k,(x,y,base) in enumerate([(1.,.8,0.),(4.4,6.53,0.),(1.2,9.88,0.),
                                   (7.53,4.65,top),(11.44,7.4,top),(12.64,1.,top),
                                   (8.0,9.76,top),(13.71,4.57,top)]):
        for j in range(5):
            cx,cy = (x,y)+rng.uniform(-.28,.28,2)
            dx,dy,h = rng.uniform([.14,.15,.10],[.46,.43,.39])
            a = rng.uniform(-.5,.5)
            box(f'debris_{k}_{j}',cx-dx/2,cy-dy/2,dx,dy,base,base+h,0,
                (0.53,0.55,0.55),(math.cos(a),0,0,math.sin(a)))
    for k,(x,y,base) in enumerate([(2.38,3.3,0.),(1.3,7.,0.),
                                   (8.04,2.54,top),(11.68,4.68,top),(9.78,8.24,top)]):
        for j in range(8):
            a,b = (x,y)+rng.uniform(-.5,.5,2)
            box(f'chip_{k}_{j}',a,b,.21,.18,base,base+rng.uniform(.009,.029),5,(.72,.70,.68))
    if hard:
        from .hazards import decorate
        decorate(body,box,top)
    text = ET.tostring(root,encoding='unicode')
    return text if xml else mj.MjModel.from_xml_string(text)


class Surfaces:
    """Ideal local probes for the frozen gait network. Never used for map fusion."""
    def __init__(self, m):
        self.bottom=np.zeros((540,720),np.float32)
        self.lid=np.full_like(self.bottom,100.)
        wall=np.full_like(self.bottom,100.)
        for i in np.flatnonzero(m.geom_bodyid==0):
            if m.geom_type[i]!=mj.mjtGeom.mjGEOM_BOX:
                continue
            group=m.geom_group[i]
            layer={5:self.bottom,1:self.lid,0:wall}.get(group)
            if layer is not None:
                row=np.r_[m.geom_pos[i],m.geom_size[i],m.geom_quat[i]]
                footprint(layer,row,group==5)
        self.reference=self.bottom[2::5,2::5]
        self.walkable=wall[2::5,2::5]>90
        self.lintels=self.lid[2::5,2::5]<90

    def ground(self,x,y):
        return self.bottom[np.clip(np.floor(np.asarray(y)*50).astype(int),0,539),
                           np.clip(np.floor(np.asarray(x)*50).astype(int),0,719)]

    def roof(self,x,y):
        return self.lid[np.clip(np.floor(np.asarray(y)*50).astype(int),0,539),
                        np.clip(np.floor(np.asarray(x)*50).astype(int),0,719)]
