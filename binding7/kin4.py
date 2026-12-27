"""RoboTwin Aloha-AgileX front arms, fixed stock footprint. SI units.

Frozen geometry from assets/embodiments/aloha-agilex (SHA256 below).
URDF joint tuples contain origin xyz, extrinsic xyz RPY, local axis.
Sphere tuples contain link-local xyz and radius, no padding. Only fl_* and
left_camera from collision_aloha_left.yml (also contains right entries);
fr_* and right_camera from collision_aloha_right.yml. No chassis/rear arms.
The stock public endpose equals link6 on recorded states. Do not apply a
second frame flip from robot.py: the simulator uses a JOINT pose there.
"""
import numpy as np
from scipy.spatial.transform import Rotation

# urdf/arx5_description_isaac.urdf 097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a
# config.yml a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57
# collision_aloha_left.yml 19e21fbba8b6657ffc6d405ac53b277902ce118821b818aa77aad2e0b0d7f83d
# collision_aloha_right.yml d22850769a5c28fec35434e12ffb597837853cb4dd916b74969e6e615faf5cdd
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import hashlib
import yaml

ASSETS=Path(os.environ.get('JSRUA_ALOHA',Path(__file__).resolve().parents[3]/
    'repro_pyrua_official/assets/rt/assets/embodiments/aloha-agilex')).resolve()
PINS={'urdf/arx5_description_isaac.urdf': '097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a', 'config.yml': 'a4f043d2d4b44cca5ec47fb498a3194da3f87ff9530dcbfdcee1539a44423d57', 'collision_aloha_left.yml': '19e21fbba8b6657ffc6d405ac53b277902ce118821b818aa77aad2e0b0d7f83d', 'collision_aloha_right.yml': 'd22850769a5c28fec35434e12ffb597837853cb4dd916b74969e6e615faf5cdd'}
def _read(name):
    raw=(ASSETS/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError('Wrong robot revision for '+name+'; check JSRUA_ALOHA')
    return raw

def _calibration():
    cfg=yaml.safe_load(_read('config.yml'))
    robot=ET.fromstring(_read('urdf/arx5_description_isaac.urdf'))
    children={j.find('child').get('link'):j for j in robot.findall('joint')}
    def joint(link):
        j=children[link]
        def triple(key,attr):
            v=j.find(key)
            return tuple(map(float,v.get(attr,'0 0 0').split())) if v is not None else (0.,0.,0.)
        return triple('origin','xyz'),triple('origin','rpy'),triple('axis','xyz')
    base={}
    spheres={}
    for arm,prefix in [('left','fl_'),('right','fr_')]:
        base[arm]=joint(prefix+'base_link')
        by_link=yaml.safe_load(_read('collision_aloha_'+arm+'.yml'))['collision_spheres']
        for name,balls in by_link.items():
            if name.startswith(prefix) or name==arm+'_camera':
                spheres[name]=tuple((*b['center'],b['radius']) for b in balls)
    return (tuple(cfg['robot_pose'][0]),tuple(cfg['gripper_scale']),cfg['gripper_bias'],
            joint('left_camera'),base,tuple(joint('fl_link'+str(i)) for i in range(1,9)),spheres)

_POSE,_GRIP,_BIAS,_CAMERA,_BASE,_CHAIN,_SPHERES=_calibration()

def _fixed(spec):
    xyz, rpy, axis = spec
    return np.array(xyz), Rotation.from_euler("xyz", rpy).as_matrix(), np.array(axis)


_ROOT = Rotation.from_quat(np.array(_POSE)[[4, 5, 6, 3]]).as_matrix()
_BASES = {k: _fixed(v) for k, v in _BASE.items()}
_JOINTS = tuple(map(_fixed, _CHAIN))
_CAM = _fixed(_CAMERA)
_CLOUDS = {name: np.array(rows) for name, rows in _SPHERES.items()}


def sample(arm, q, grip):
    """Batched FK. q[N,6] is actual native arm position in radians.

    grip is one normalized command (0 closed, 1 open) for this batch.
    Finger extension is commanded, NOT measured under contact. Sphere
    groups are coarse geometry, not a clearance or collision guarantee.
    rot maps TCP-local vectors to world coordinates; names repeat per sphere.
    """
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or not np.isfinite(q).all():
        raise ValueError("q must be a finite array of shape (N,6)")
    if np.ndim(grip) or not 0 <= float(grip) <= 1:
        raise ValueError("grip must be a scalar in [0,1]")
    finger = _GRIP[0] + float(grip) * (_GRIP[1] - _GRIP[0])
    prefix = "fl_" if arm == "left" else "fr_"
    n = len(q)
    off, rot, _ = _BASES[arm]
    pos = np.broadcast_to(_POSE[:3] + _ROOT @ off, (n, 3))
    rot = np.broadcast_to(_ROOT @ rot, (n, 3, 3))
    clouds, radii, names = [], [], []

    def add(name, p, r):
        cloud = _CLOUDS[name]
        clouds.append(p[:, None, :] + cloud[:, :3] @ r.transpose(0, 2, 1))
        radii.append(cloud[:, 3])
        names.extend([name] * len(cloud))

    add(prefix + "base_link", pos, rot)
    for i, (xyz, orient, axis) in enumerate(_JOINTS[:6]):
        pos = pos + rot @ xyz
        if n:
            rot = rot @ orient @ Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
        add(prefix + "link" + str(i + 1), pos, rot)
    # Both prismatic finger joints and the wrist camera branch from link6.
    for i, (xyz, orient, axis) in enumerate(_JOINTS[6:], 7):
        add(prefix + "link" + str(i), pos + rot @ (xyz + orient @ (axis * finger)), rot @ orient)
    add(arm + "_camera", pos + rot @ _CAM[0], rot @ _CAM[1])
    return dict(eef=pos, tcp=pos + _BIAS * rot[:, :, 0], rot=rot,
                centers=np.concatenate(clouds, axis=1),
                radii=np.concatenate(radii), names=names)
