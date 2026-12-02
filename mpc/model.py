"""Build a floating-base MuJoCo scene directly from the official M20 URDF."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco

ROOT = Path(__file__).resolve().parent
URDF = ROOT.parent / 'rl_training/deep_robotics_model/M20/urdf/M20.urdf'
LEGS = ('fl', 'fr', 'hl', 'hr')


def numbers(text):
    return np.fromstring(text, sep=' ')


def build_model():
    if not URDF.exists():
        raise FileNotFoundError(f'Initialize the official model submodule first: {URDF}')
    source = ET.parse(URDF).getroot()
    scene = ET.Element('mujoco', model='M20_URDF_standing_MPC')
    ET.SubElement(scene, 'compiler', angle='radian', autolimits='true')
    ET.SubElement(scene, 'option', timestep='0.002', gravity='0 0 -9.81', integrator='implicitfast', iterations='80')
    assets = ET.SubElement(scene, 'asset')
    world = ET.SubElement(scene, 'worldbody')
    ET.SubElement(world, 'light', pos='0 -2 4', dir='0 0 -1', directional='true')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='5 5 .1',
                  rgba='.22 .28 .32 1', contype='1', conaffinity='2', friction='.8 .01 .001')
    actuators = ET.SubElement(scene, 'actuator')
    links = {link.get('name'): link for link in source.findall('link')}
    children = {}
    for joint in source.findall('joint'):
        children.setdefault(joint.find('parent').get('link'), []).append(joint)

    def add_link(name, parent, joint=None):
        attrs = {'name': name}
        if joint is not None:
            origin = joint.find('origin')
            if origin is not None:
                attrs.update(pos=origin.get('xyz', '0 0 0'), euler=origin.get('rpy', '0 0 0'))
        body = ET.SubElement(parent, 'body', **attrs)
        link = links[name]
        inertial = link.find('inertial')
        if inertial is not None:
            origin, inertia = inertial.find('origin'), inertial.find('inertia')
            vals = {k: float(v) for k, v in inertia.attrib.items()}
            mat = np.array([[vals['ixx'],vals['ixy'],vals['ixz']],
                            [vals['ixy'],vals['iyy'],vals['iyz']],
                            [vals['ixz'],vals['iyz'],vals['izz']]])
            r = Rotation.from_euler('xyz', numbers(origin.get('rpy','0 0 0'))).as_matrix()
            mat = r @ mat @ r.T
            full = mat[[0,1,2,0,0,1],[0,1,2,1,2,2]]
            ET.SubElement(body, 'inertial', mass=inertial.find('mass').get('value'),
                          pos=origin.get('xyz','0 0 0'), fullinertia=' '.join(map(str,full)))
        if joint is None:
            ET.SubElement(body, 'freejoint', name='floating_base')
        elif joint.get('type') != 'fixed':
            jname = joint.get('name')
            limit = joint.find('limit')
            effort = float(limit.get('effort'))
            ja = dict(name=jname, type='hinge', axis=joint.find('axis').get('xyz'),
                      damping='.15', armature='.01')
            if joint.get('type') == 'revolute':
                ja['range'] = f"{limit.get('lower')} {limit.get('upper')}"
            ET.SubElement(body, 'joint', **ja)
            ET.SubElement(actuators, 'motor', name=jname, joint=jname,
                          ctrllimited='true', ctrlrange=f'{-effort} {effort}')
        for idx, collision in enumerate(link.findall('collision')):
            origin = collision.find('origin')
            attrs = dict(name=f'{name}_collision_{idx}', contype='2', conaffinity='1',
                         friction='.8 .01 .001', condim='3', solref='.008 1',
                         rgba='.16 .43 .65 1', group='1')
            if origin is not None:
                attrs.update(pos=origin.get('xyz','0 0 0'), euler=origin.get('rpy','0 0 0'))
            shape = list(collision.find('geometry'))[0]
            attrs['type'] = shape.tag
            if shape.tag == 'box':
                attrs['size'] = ' '.join(map(str, numbers(shape.get('size'))/2))
            elif shape.tag == 'cylinder':
                attrs['size'] = f"{shape.get('radius')} {float(shape.get('length'))/2}"
            elif shape.tag == 'sphere':
                attrs['size'] = shape.get('radius')
            else:
                raise ValueError(f'Unsupported collision geometry: {shape.tag}')
            ET.SubElement(body, 'geom', **attrs)
        for idx, visual in enumerate(link.findall('visual')):
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                continue
            path = (URDF.parent / mesh.get('filename')).resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            meshname = f'{name}_mesh_{idx}'
            ET.SubElement(assets,'mesh',name=meshname,file=str(path))
            va = dict(type='mesh',mesh=meshname,contype='0',conaffinity='0',group='2',rgba='.65 .68 .72 1')
            origin = visual.find('origin')
            if origin is not None:
                va.update(pos=origin.get('xyz','0 0 0'),euler=origin.get('rpy','0 0 0'))
            ET.SubElement(body,'geom',**va)
        for child in children.get(name, []):
            add_link(child.find('child').get('link'), body, child)
    add_link('base_link', world)
    xml = ET.tostring(scene, encoding='unicode')
    (ROOT / 'generated_scene.xml').write_text(xml, encoding='utf-8')
    return mujoco.MjModel.from_xml_string(xml)
