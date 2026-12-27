"""Bounded CPU endpoint ranking for the fixed Aloha adapter.

Adapted idea: WorldRUA d22db31 rsr/primitives/grasps.py checks both pre
and grasp poses. Here only public TCP poses, never the internal joint state,
enter the ranking. No path, contact, self-collision or execution guarantee.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from binding7 import kin4 as kin

MAX_CANDIDATES=16
POS=.003
ANGLE=np.deg2rad(3.)
# metres per radian, corresponding to the public tool offset
L=kin._BIAS
# kin4 embeds the fixed URDF chain and frames. URDF 097c59fb... has all
# twelve revolute limits [-10,10]. Keeping principal angles is sufficient
# for existence of endpoint solutions, not for certifying continuity.
_T=np.array([x[0] for x in kin._JOINTS[:6]])
_R=np.array([x[1] for x in kin._JOINTS[:6]])
_A=np.array([x[2] for x in kin._JOINTS[:6]])
_C=np.cross(_A[:,None,:],np.eye(3)).transpose(0,2,1)
_D=_C@_C


def _fk(arm,q):
    """Batch FK and world-frame spatial Jacobian of hypothetical poses."""
    t,R,_=kin._BASES[arm]
    p=kin._ROOT@t+kin._POSE[:3]
    R=kin._ROOT@R
    angles=q[...,None,None]
    joints=_R@(np.eye(3)+_C*np.sin(angles)+_D*(1.-np.cos(angles)))
    centers=np.empty((len(q),6,3))
    axes=np.empty_like(centers)
    for i in range(6):
        p=p+R@_T[i]
        centers[:,i]=p
        R=R@joints[:,i]
        axes[:,i]=R@_A[i]
    tcp=p+L*R[:,:,0]
    dp=np.cross(axes,tcp[:,None]-centers)
    return tcp,R,np.concatenate((dp,axes*L),axis=2).transpose(0,2,1)


def _solve(arm,q,goal,rot,steps):
    """Track each seed separately, keeping its best finite iterate."""
    q=q.copy()
    best=q.copy()
    loss=np.full(len(q),np.inf)
    err=np.full((len(q),2),np.inf)
    for step in range(steps+1):
        xyz,basis,J=_fk(arm,q)
        d=goal-xyz
        w=Rotation.from_matrix(rot@basis.transpose(0,2,1)).as_rotvec()
        pos=np.linalg.norm(d,axis=1)
        angle=np.linalg.norm(w,axis=1)
        error=np.stack((pos,angle),axis=1)
        val=np.maximum(pos/POS,angle/ANGLE)
        wins=val<loss
        loss[wins],best[wins],err[wins]=val[wins],q[wins],error[wins]
        if step==steps:break
        # Damped least squares, with a bounded step near singularities.
        v=np.concatenate((d,L*w),axis=1)
        JT=J.transpose(0,2,1)
        delta=np.linalg.solve(JT@J+np.eye(6)*.009**2,JT@v[:,:,None])[...,0]
        q+=delta/np.maximum(1.,np.max(np.abs(delta),axis=1,keepdims=True)/.55)
        q=(q+np.pi)%(2*np.pi)-np.pi
    return best,err


def _array(value,shape):
    a=np.asarray(value,dtype=float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError('invalid TCP pose')
    return a


def _rotation(data):
    if not np.all(np.abs(np.linalg.norm(data,axis=1)-1.)<.001):
        raise ValueError('expected unit quaternions [w,x,y,z]')
    return Rotation.from_quat(data[:,[1,2,3,0]]).as_matrix()


def _seeds(arm,hover,R):
    # Synthetic joint guesses only. Aim the shoulder at the desired wrist,
    # then initialize roll from the tool's requested transverse axis.
    t,B,_=kin._BASES[arm]
    B=kin._ROOT@B
    local=(hover-L*R[:,:,0]-kin._ROOT@t-kin._POSE[:3])@B
    yaw=np.arctan2(local[:,1],local[:,0])
    starts=np.array([[0.,2.,1.2,-.7,0.,0.],[0.,2.7,2.3,-.9,0.,0.],
                     [0.,-.9,-1.2,-.9,0.,0.],[0.,.3,.3,0.,0.,0.]])
    q=np.tile(starts,(len(R),1,1))
    q[:,:,0]=yaw[:,None]
    q=q.reshape(-1,6)
    _,base,_=_fk(arm,q)
    goal=(base.transpose(0,2,1)@R.repeat(len(starts),axis=0))
    q[:,5]=np.arctan2(goal[:,2,1],goal[:,1,1])
    return q


def rank(arm,hand,hover,site,quats):
    """Return rows in input order; larger score prefers an endpoint pair.

    Distances are TCP positions in world metres. fit compares the two
    endpoint residuals to engineering tolerances (3 mm, 3 degrees). A low
    score can be a local IK miss; keep native planning as the final arbiter.
    """
    if arm not in kin._BASES:raise ValueError('arm')
    n=len(quats)
    if n==0:return []
    if n>MAX_CANDIDATES:raise ValueError('too many orientations')
    pos=_array(hand.tcp_pos,(3,))
    cur=_rotation(_array(hand.tcp_quat,(4,))[None])[0]
    hover=_array(hover,(3,))
    site=_array(site,(3,))
    rot=_rotation(_array(quats,(n,4)))
    q=_seeds(arm,hover,rot)
    count=len(q)//n
    R=rot.repeat(count,axis=0)
    # Seed the second endpoint with the first estimate to discourage
    # switching branches. This does not prove a continuous motion exists.
    h,eh=_solve(arm,q,hover,R,18)
    s,es=_solve(arm,h,site,R,11)
    a=np.maximum(eh[:,1],es[:,1])
    residual=np.maximum(np.maximum(eh[:,0],es[:,0])/POS,a/ANGLE)
    turn=np.linalg.norm(Rotation.from_matrix(R@cur.T).as_rotvec(),axis=1)
    motion=np.linalg.norm((s-h+np.pi)%(2*np.pi)-np.pi,axis=1)
    travel=np.linalg.norm(hover-pos)
    fit=residual<=1.
    score=(1.+fit)/(2.+residual+turn/np.pi+motion/(np.pi*np.sqrt(6))+travel/L*.05)
    # Keep every fit ahead of local misses, then break ties by motion cost.
    score=np.where(fit,.5+.5*score,.5*score)
    indices=score.reshape(n,count).argmax(axis=1)+count*np.arange(n)
    return [dict(index=i,score=float(score[j]),fit=bool(fit[j]),
                 hover_mm=float(1000*eh[j,0]),site_mm=float(1000*es[j,0]),
                 angle_deg=float(np.rad2deg(a[j]))) for i,j in enumerate(indices)]


def stroke(arm,hand,hover,site,quat,snapshot):
    """Check an IK hypothesis. No joint plan is exported or executed.
    Does not check the trip to hover, other links of the second robot or
    self-collision. Native planning and dispatch remain mandatory.
    """
    import jsrua.planning.path as path9
    top=_array(hover,(3,))
    bottom=_array(site,(3,))
    rot=_rotation(_array(quat,(4,))[None])
    grip=float(hand.gripper)
    def stop(reason,**kw):
        return dict(status='unknown',reason=reason,**kw)
    if (snapshot['arm']!=arm or len(snapshot['touch'])!=1 or snapshot.get('coupled') is not None
            or snapshot.get('held') is not None or not .5<=grip<=1.):
        return stop('invalid scope')
    label=snapshot['touch'][0]
    items=[o for o in snapshot['obstacles'] if o['name']==label]
    if len(items)!=1 or not path9._fresh(items[0],snapshot):return stop('need fresh surface')
    guesses=_seeds(arm,top,rot)
    R=rot.repeat(len(guesses),axis=0)
    h,eh=_solve(arm,guesses,top,R,18)
    s,es=_solve(arm,h,bottom,R,11)
    residual=np.maximum(eh,es)/[POS,ANGLE]
    trials=[]
    for i in np.argsort(residual.max(axis=1)):
        if residual[i].max()>1:continue
        start=h[i]
        goal=start+(s[i]-start+np.pi)%(2*np.pi)-np.pi
        n=max(2,int(np.ceil(np.linalg.norm(top-bottom)/path9.CLEARANCE)))
        if n>256:return stop('proposal outside sampling range')
        plan=np.linspace(start,goal,n+1)[1:]
        scene=dict(snapshot,method='move_to',grip_start=grip,grip_end=grip,contact_mode='grasp')
        for phase,origin,path,snap in (
            ('hover',start,start[None],dict(scene,touch=[],contact_mode=None)),
            ('approach',start,plan,scene),
            ('closure',goal,np.repeat(goal[None],n,axis=0),dict(scene,method='set_gripper',grip_end=0.))):
            test=path9.check_path(arm,origin,path,grip,snap)
            if test['issues']:
                trials.append(dict(phase=phase,reason=test['verdict'],issue=test['issues'][0]))
                break
            if phase=='closure':
                pads={x['body'][-5:] for x in test['exceptions'] if x['name']==label and x['mode']=='jaw_close'}
                if pads!={'link7','link8'}:
                    trials.append(dict(phase=phase,reason='missing pad reach'))
                    break
        else:
            return dict(status='sampled',reason='hypothetical endpoints and descent only',
                        hover_mm=float(eh[i,0]*1000),site_mm=float(es[i,0]*1000),
                        max_angle_deg=float(np.rad2deg(max(eh[i,1],es[i,1]))),nodes=n,
                        closure_sha=test['sha'],branch=int(i))
    return stop('no supported branch' if trials else 'unresolved IK',first=trials[0] if trials else None)

