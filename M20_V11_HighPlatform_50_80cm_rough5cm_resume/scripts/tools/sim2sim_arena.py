"""One MuJoCo world containing all M20 test terrains and named reset stations."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from sim2sim_m20 import build_scene, DEFAULT_MODEL

PLATFORM_HEIGHT_CM = tuple(range(25, 76, 5))


def build_arena(c, *, height=.08, depth=.30, steps=6, slope_degrees=10., seed=42):
    if not 10 <= slope_degrees <= 30:
        raise ValueError('Slope must be in [10,30] degrees')
    _, xml, _ = build_scene(DEFAULT_MODEL,c,'flat',height,depth,steps,seed)
    root=ET.fromstring(xml);world=root.find('worldbody');asset=root.find('asset')
    floor=world.find("geom[@name='floor']")
    floor.set('pos','0 0 -.08')
    visual=root.find('visual')
    if visual is None:visual=ET.SubElement(root,'visual')
    global_cfg=visual.find('global')
    if global_cfg is None:global_cfg=ET.SubElement(visual,'global')
    global_cfg.attrib.update(offwidth='1920',offheight='1080')
    rng=np.random.default_rng(seed)
    common=dict(contype='2',conaffinity='1',group='0',friction='1 .01 .001')
    stations=[]
    lane_x=0.

    def box(name,x,y,top,sx,sy,color,bottom=-.1):
        if top <= bottom:raise ValueError('Box top below bottom')
        return ET.SubElement(world,'geom',name=name,type='box',
            pos=f'{x+lane_x} {y} {(top+bottom)/2}',size=f'{sx} {sy} {(top-bottom)/2}',rgba=color,**common)

    def wedge(name,x,y,length,rise,descending,color):
        # Closed convex triangular prism. No tilted rectangular back edge or gaps.
        z0,z1=(rise,0.) if descending else (0.,rise)
        vertices=np.array([[0,-1.4,-.06],[length,-1.4,-.06],[length,1.4,-.06],[0,1.4,-.06],
                           [0,-1.4,z0],[length,-1.4,z1],[length,1.4,z1],[0,1.4,z0]])
        faces=[0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7]
        ET.SubElement(asset,'mesh',name=name,vertex=' '.join(map(str,vertices.flatten())),face=' '.join(map(str,faces)))
        ET.SubElement(world,'geom',name=name,type='mesh',mesh=name,pos=f'{x+lane_x} {y} 0',rgba=color,**common)

    layouts=[('flat','平地', '.30 .45 .52 1'),('rough','块状起伏 ±2.5 cm','.40 .48 .36 1'),
             ('gravel','固定碎石 ≤5 cm','.54 .48 .38 1'),('slope-up',f'上坡 {slope_degrees:g}°','.55 .45 .30 1'),
             ('slope-down',f'下坡 {slope_degrees:g}°','.55 .45 .30 1'),
             ('stairs-up',f'上楼 {height*100:g} cm / 踏深 {depth*100:g} cm','.40 .52 .65 1'),
             ('stairs-down',f'下楼 {height*100:g} cm / 踏深 {depth*100:g} cm','.40 .52 .65 1'),
             ('platform50','50 cm 高台','.58 .40 .42 1'),('platform80','80 cm 高台','.53 .36 .54 1')]
    layouts=layouts[:-2]+[
        (f'platform{level}',f'{level} cm 高台',
         '.58 .40 .42 1' if level<=60 else '.53 .36 .54 1')
        for level in PLATFORM_HEIGHT_CM
    ]
    start=1.2;slope_length=3.;rise=np.tan(np.deg2rad(slope_degrees))*slope_length
    for index,(kind,title,color) in enumerate(layouts):
        lane_x=(index%3)*12.;y=(1-index//3)*5.;spawn=0.;end=6.2
        if kind=='flat':box(f'lane_{index}',3,y,0,5,1.4,color)
        elif kind=='rough':
            box(f'pad_{index}',-.4,y,0,.4+start,1.4,color)
            for ix in range(20):
                for iy in range(10):
                    box(f'block_{ix}_{iy}',start+(ix+.5)*.25,y-1.4+(iy+.5)*.28,
                        float(rng.uniform(-.025,.025)),.125,.14,color)
            box(f'exit_{index}',7.1,y,0,.9,1.4,color)
        elif kind=='gravel':
            box(f'lane_{index}',3,y,0,5,1.4,color)
            for ix in range(24):
                for iy in range(12):
                    if rng.random()<.15:continue
                    h=float(rng.uniform(.008,.05))
                    ET.SubElement(world,'geom',name=f'stone_{ix}_{iy}',type='ellipsoid',
                        pos=f'{lane_x+start+(ix+.5)*.2+rng.uniform(-.025,.025)} {y-1.3+(iy+.5)*.21} 0',
                        size=f'{rng.uniform(.05,.10)} {rng.uniform(.045,.085)} {h}',
                        euler=f'0 0 {rng.uniform(-np.pi,np.pi)}',rgba='.43 .42 .40 1',**common)
        elif kind.startswith('slope'):
            down=kind=='slope-down';spawn=rise if down else 0.;end=start+slope_length
            box(f'pad_{index}',-.4,y,spawn,1.6,1.4,color)
            wedge(f'ramp_{index}',start,y,slope_length,rise,down,color)
            box(f'exit_{index}',(end+8)/2,y,0. if down else rise,(8-end)/2,1.4,color)
        elif kind.startswith('stairs'):
            down=kind=='stairs-down';spawn=steps*height if down else 0.;end=start+steps*depth
            box(f'pad_{index}',-.4,y,spawn,1.6,1.4,color)
            for i in range(steps):
                top=(steps-i-1)*height if down else (i+1)*height
                box(f'stair_{index}_{i}',start+(i+.5)*depth,y,top,depth/2,1.4,color)
            box(f'exit_{index}',(end+8)/2,y,0. if down else steps*height,(8-end)/2,1.4,color)
        else:
            ph=int(kind.removeprefix('platform'))/100.;end=5.
            box(f'pad_{index}',-.4,y,0.,1.6,1.4,color)
            box(f'high_{index}',(start+5)/2,y,ph,(5-start)/2,1.4,color)
            box(f'exit_{index}',6.5,y,0.,1.5,1.4,color)
        # Markers are visible but excluded from physics and height-map rays.
        ET.SubElement(world,'site',name=f'{index+1}_{kind}',type='box',pos=f'{lane_x-.9} {y} {spawn+.015}',
                      size='.025 1.25 .015',rgba='.95 .80 .25 1',group='3')
        stations.append(dict(id=index+1,title=title,terrain=kind,start=start+lane_x,end=end+lane_x,spawn_height=spawn,
                             spawn_x=lane_x,spawn_y=y,spawn_yaw=0.,height=height,depth=depth,steps=steps,
                             platform_height=ph if kind.startswith('platform') else None))
    xml=ET.tostring(root,encoding='unicode')
    return mujoco.MjModel.from_xml_string(xml),xml,stations
