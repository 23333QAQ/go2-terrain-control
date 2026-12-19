"""Produce smaller, wall-free crops for stage-three command tracking."""
from pathlib import Path
import os
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from ..world import build
from ..surface import Surface


def main():
    folder = Path(os.environ["R"]) / "data"
    folder.mkdir(exist_ok=True, parents=True)
    for i, seed in enumerate([310,311,312,313,314,315,316,317,399]):
        # Remove tall structures during low-level training. They are restored
        # in every end-to-end evaluation. #8 is only used for validation.
        root = build(seed, rough=1., xml=True)
        scene = root.find('worldbody')
        x, y = (i % 4)*8, (i//4)*8
        for g in scene.findall('geom'):
            if g.get('group') == '0':
                scene.remove(g)
            elif g.get('group') == '5':
                p = np.fromstring(g.get('pos'), sep=' ') - [x, y, 0.]
                if np.any((p[:2]<0)|(p[:2]>14)):
                    scene.remove(g)
                else:
                    g.set('pos',' '.join(map(str,p)))
        path = folder / f'{i}.xml'
        ET.ElementTree(root).write(path, encoding='utf-8')
        m = mj.MjModel.from_xml_path(str(path))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        z = Surface(m, d).z[:700, :700]
        z.tofile(path.with_suffix('.bin'))
        print(seed, m.ngeom, np.mean(z>0), z.max())


if __name__ == '__main__':
    main()
