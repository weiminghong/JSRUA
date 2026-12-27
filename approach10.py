"""Geometry-based proposals only. No privileged joint state or forced orientation."""
import numpy as np
from scipy.spatial.transform import Rotation

def select(hand, row, origin, goal, *, explicit=None, approach='auto',
           eligible=False, touching=False, already=False):
    if approach not in ('auto','keep','top'):
        raise ValueError('approach must be auto, keep or top')
    if explicit is not None:
        q=np.asarray(explicit,float)
        if q.shape!=(4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q),1.,atol=.001):
            raise ValueError('expected unit [w,x,y,z]')
        if approach!='auto':raise ValueError('use either approach or quat')
        return q.tolist(), 'explicit'
    if approach=='keep':return None,'requested_keep'
    if not eligible or not row or touching or hand.gripper<.5 or already:
        if approach=='top':raise ValueError('orient only at an open, visible, unloaded pregrasp')
        return None,'preserve'
    # Select a vertical approach only for a waypoint directly ABOVE a visible
    # patch, above its uncertainty band. Lateral staging and contact keep pose.
    size=np.asarray(row['size'],float)
    delta=goal-origin
    cover=np.abs(goal[:2]-np.asarray(row['center'])[:2])
    above=(delta[2]>np.linalg.norm(delta[:2]) and
          goal[2]>row['center'][2]+size[2]/2+2*row['sigma'] and
          np.all(cover<=size[:2]/2+row['sigma']))
    if not above:
        if approach=='top':raise ValueError('place pregrasp above measured bounds first')
        return None,'no_vertical_evidence'
    cur=Rotation.from_quat(np.roll(hand.tcp_quat,-1)).as_matrix()
    if cur[2,0]<-1+1.e-3:return None,'already_down'
    # +X is TCP approach, +/-Y the opposing jaw axes. Pick the narrower
    # axis only if the separation of the spans exceeds measurement noise.
    # Near ties use the smallest wrist rotation. No IK/clearance claim.
    down=np.array([0.,0.,-1.])
    choices=[]
    for k in (1,0):
        if size[k]>min(size[:2])+2*row['sigma']:continue
        for sign in (1.,-1.):
            jaw=np.eye(3)[k]*sign
            basis=np.column_stack((down,jaw,np.cross(down,jaw)))
            angle=Rotation.from_matrix(cur.T@basis).magnitude()
            choices.append((angle,basis,k))
    _,basis,k=min(choices,key=lambda item:item[0])
    target=Rotation.from_matrix(basis).as_quat()
    if target[3]<0:target=-target
    return np.roll(target,1).tolist(),'overhead_close_'+'xy'[k]

