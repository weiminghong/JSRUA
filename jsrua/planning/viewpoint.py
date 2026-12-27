"""A camera goal is not a grip. Public mount, inferred IK, no native action.

Adapt the active-view idea from WorldRUA rsr/primitives/observe.py, d22db31.
Only the existing prepare branch may use these optional proposals. No
privileged joints, collision exemptions, trial moves or implied descent.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import jsrua.planning.reach as ik
import jsrua.perception.visibility as v
import jsrua.planning.path as path9
from binding7 import kin4 as kin

def mount(scene,arm):
    """Confirm the observed wrist extrinsics against the installed robot."""
    hand=scene.st.arm(arm)
    try:
        _,_,E=v._frame(scene.frames[arm+'_wrist'])
        R=v._basis(hand.tcp_quat)
        eye=v._eye(E)
        offset=(eye-v._array(hand.tcp_pos,(3,)))@R
        B=E[:,:3]@R
    except (KeyError,TypeError,AttributeError,ValueError):
        return None
    # Link camera uses forward-left-up, images use right-down-forward.
    cv=np.array([[0,-1,0],[0,0,-1],[1,0,0]])
    reference=cv@kin._CAM[1].T
    if (np.linalg.norm(offset-(kin._CAM[0]-[kin._BIAS,0.,0.]))>path9.NOISE or
            np.linalg.norm(B-reference)*kin._BIAS>path9.NOISE):
        return None
    return eye,offset,B

def _poses(point,start,minimum,offset,B,nominal):
    # First try changing the wrist at the same raised TCP. An oblique
    # line of sight can also resolve a site beyond overhead reach.
    raised=np.r_[point[:2],minimum]
    for q in nominal:
        M=v._basis(q)
        for axis in (0,1):
            for tilt in (0.,np.pi/24,-np.pi/24,np.pi/12,-np.pi/12):
                if axis and tilt==0.:continue
                yield raised,Rotation.from_rotvec(np.eye(3)[axis]*tilt).as_matrix()@M,'same_xy'
    toward=point[:2]-start[:2]
    yaw=np.arctan2(toward[1],toward[0])
    for angle in yaw+np.arange(8)*np.pi/4:
        u=np.array([-np.sin(angle),np.cos(angle),0.])
        for elevation in (np.pi/6,np.pi/4,np.pi/3,np.pi*.42):
            d=np.array([u[1]*np.cos(elevation),-u[0]*np.cos(elevation),-np.sin(elevation)])
            C=np.column_stack((u,np.cross(d,u),d))
            for roll in (0.,np.pi/2,np.pi,1.5*np.pi):
                M=C@Rotation.from_euler('z',roll).as_matrix()@B
                if M[2,0]>=0:continue
                for distance in (.205,.25,.30):
                    goal=point-d*distance-M@offset
                    if goal[2]>=minimum:yield goal,M,'aim_camera'

def _opposite(scene,arm):
    # Actual dispatch independently tests both complete arms along the path.
    side='right' if arm=='left' else 'left'
    other=scene.st.arm(side)
    try:
        grip=float(other.gripper)
        if not 0<=grip<=1:return None
        R=v._basis(other.tcp_quat)
        tcp=v._array(other.tcp_pos,(3,))
    except (KeyError,TypeError,AttributeError,ValueError):
        return None
    proxy=kin.sample(side,np.zeros((1,6)),grip)
    keep=np.array([k.endswith(('link6','link7','link8','_camera')) for k in proxy['names']])
    local=(proxy['centers'][0,keep]-proxy['tcp'][0])@proxy['rot'][0]
    return tcp+local@R.T,proxy['radii'][keep]


def separate(scene,arm,goal,quat):
    # Prevent reserving the same endpoint for both hands, before the
    # native path-level checks. Do not infer joint positions from the TCP.
    other=_opposite(scene,arm)
    if other is None:return False
    centers,radii=other
    h=scene.st.arm(arm)
    base=kin.sample(arm,np.zeros((1,6)),h.gripper)
    keep=np.array([k.endswith(('link6','link7','link8','_camera')) for k in base['names']])
    local=(base['centers'][0,keep]-base['tcp'][0])@base['rot'][0]
    points=np.asarray(goal)+local@v._basis(quat).T
    gap=np.linalg.norm(points[:,None]-centers[None],axis=-1)-base['radii'][keep,None]-radii
    return bool(np.all(gap>=path9.CLEARANCE))


def _clear(model,i,obstacles,eye,anchor,sigma,opposite):
    # Evaluate the stationary endpoint explicitly. check_path can exempt
    # initial overlaps on withdrawal. That exception is inappropriate here.
    centers=model['centers'][i]
    radii=model['radii']
    other,r=opposite
    gap=np.linalg.norm(centers[:,None]-other[None],axis=-1)-radii[:,None]-r
    if np.any(gap<path9.CLEARANCE):return False
    for item in obstacles:
        ctr,ext=path9._box(item)
        if np.any(path9._signed(centers[None],ctr,ext,radii)<path9.CLEARANCE):
            return False
    # The wrist's own camera proxy contains the optical centre.
    d=anchor-eye
    t=(centers-eye)@d/np.dot(d,d)
    use=(t>0.)&(t<1.)&np.array([not k.endswith('_camera') for k in model['names']])
    gap=np.linalg.norm(centers[use]-eye-t[use,None]*d,axis=1)-radii[use]
    u=np.clip((other-eye)@d/np.dot(d,d),0.,1.)
    gap_other=np.linalg.norm(other-eye-u[:,None]*d,axis=1)-r
    return bool(np.all(gap>sigma) and np.all(gap_other>sigma))

def _again(scene,arm,row):
    old=getattr(scene,'_survey',{}).get((arm,row['id']))
    if old is None:return False
    # Resolve the same site only once per stable target. No counter reset
    # from a repeated alias, camera roll or version tick.
    eps=max(row['sigma'],old['sigma'])
    return all(np.linalg.norm(np.subtract(old[k],row[k]))<=eps
               for k in ('anchor','center','size'))

def remember(scene,arm,row):
    scene.__dict__.setdefault('_survey',{})[(arm,row['id'])]=dict(
        sigma=row['sigma'],**{k:list(row[k]) for k in ('anchor','center','size')})

def alternative(scene,arm,source,c,*,initial_only=False,rank_view=None):
    """Preview an open wrist pose. An unbound initial preview is never a motion."""
    row=scene.get(source)
    if initial_only:
        if (scene.st.step!=0 or scene.labels or scene.features or scene.intent
            or not row or source!=row['id'] or getattr(scene,'_program',0)):
            return None
    elif not row or row['id']!=scene.labels.get(source):return None
    st=scene.st
    hand=st.arm(arm)
    site=c.get('site_evidence')
    if (c.get('status')!='candidate' or not c.get('pairs') or c['feature']!='anchor'
        or c.get('touch') or c.get('load') or c.get('seat')
        or not site or not site['views']
        or row['id']!=c['id'] or c['step']!=st.step or not scene.bindarm(source,arm)
        or row.get('step')!=st.step or row.get('last_seen')!=st.step or row['state']!='visible'
        or row.get('status') not in ('unverified','corroborated') or row.get('branch')=='rebind'
        or not .5<=hand.gripper<=1. or scene.mem.held(arm) or scene.lines.get(arm)
        or st.terminated or st.truncated or _again(scene,arm,row)
        or v.unresolved(scene,arm,row)):return None
    camera=mount(scene,arm)
    opposite=_opposite(scene,arm)
    if camera is None or opposite is None:return None
    before,offset,B=camera
    anchor=np.array(row['anchor'],float)
    sig=row['sigma']
    if not 0<sig<np.inf or not np.array_equal(anchor,c['origin']):return None
    start=np.array(hand.tcp_pos)
    limit=max(start[2],c['end'][2],row['center'][2]+row['size'][2]/2+2*sig)
    snap=scene.snapshot(st,arm)
    if snap['held'] or snap['coupled'] or snap['touch'] or snap['contact_mode']:return None
    poses=list(_poses(anchor,start,limit,offset,B,[p['quat'] for p in c['pairs']]))
    if rank_view is not None and hasattr(rank_view,'aim'):
        # Add rays centred on the unresolved contact, not the object
        # centroid. Reuse all checks below, including endpoint and IK.
        point,side=rank_view.aim
        # The mounting yaw is free; sample around the exposed half-space.
        for offset_angle in (0.,np.pi/8,-np.pi/8):
            toward=Rotation.from_rotvec([0.,0.,offset_angle]).apply(side)
            u=np.cross([0.,0.,1.],toward)
            for elevation in (np.arctan(1.2),np.pi/3,np.pi*.42):
                d=-toward*np.cos(elevation)-[0.,0.,np.sin(elevation)]
                C=np.column_stack((u,np.cross(d,u),d))
                for roll in np.arange(8)*(np.pi/4):
                    M=C@Rotation.from_euler('z',roll).as_matrix()@B
                    if M[2,0]>=0:continue
                    distance=(limit-point[2]+(M@offset)[2])/(-d[2])
                    for length in (max(distance,.205),max(distance,.205)+.05):
                        g=point-d*length-M@offset
                        if g[2]>=limit:poses.append((g,M,'contact_side'))
    goals,R,kinds=zip(*poses)
    G=np.stack(goals);R=np.stack(R)
    seeds=ik._seeds(arm,G,R)
    n=len(seeds)//len(G)
    q,error=ik._solve(arm,seeds,G.repeat(n,axis=0),R.repeat(n,axis=0),18)
    residual=np.max(error/[ik.POS,ik.ANGLE],axis=1)
    ix=np.flatnonzero(residual<=1.)
    if not len(ix):return None
    model=kin.sample(arm,q[ix],hand.gripper)
    scores=[]
    visited=set()
    for i in np.argsort(residual[ix]):
        j=ix[i]//n
        if j in visited:continue
        g=G[j]
        M=Rotation.from_matrix(R[j])
        quat=np.roll(M.as_quat(),1).tolist()
        eye=g+M.as_matrix()@offset
        if not _clear(model,i,snap['obstacles'],eye,anchor,sig,opposite):continue
        visited.add(j)
        if v.failed(scene,v.failed_key(scene,arm,row,g,quat)):continue
        if any(v._same_ray(anchor,eye,v._eye(scene.frames[k][3]),sig) for k in site['views']):continue
        f=v.framing(scene,arm,row,g,quat,evidence=site)
        if (not f or not f['distinct_ray'] or not f['in_frame'] or f['coverage']<.5
            or f['occluder_views'] or (f.get('facing') or {}).get('side')=='back'):continue
        dl=np.linalg.norm(g-start)
        turn=Rotation.from_matrix(M.as_matrix()@v._basis(hand.tcp_quat).T).magnitude()
        cost=dl+ik.L*turn
        key=(kinds[j]!='same_xy',(f.get('facing') or {}).get('side')!='front',
             -round(f['coverage'],2),-round(f['parallax_sin'],1),cost)
        scores.append((key,j,quat,f,int(ix[i])))
    # Geometric fit and separation are prerequisites, never part of a
    # weighted trade against the expected information in a side view.
    if rank_view is not None:
        if initial_only:return None
        ix_to_i={int(k):i for i,k in enumerate(ix)}
        scores=[((-rank,*key),j,quat,f,k) for key,j,quat,f,k in scores
                if (rank:=rank_view(f,G[j],quat,(model['centers'][ix_to_i[k]],model['radii']))) is not None]
    for key,j,quat,f,k in sorted(scores,key=lambda x:x[0]):
        delta=G[j]-anchor
        plan=scene.plan(arm,source,delta,quat=quat)
        if (plan['status']!='candidate' or plan['id']!=c['id']
                or plan['judgment']['status']=='infeasible'):continue
        proposal=dict(reason='inspection_only',kind=kinds[j],inspect=True,predicted_only=True,
           contact_authorized=False,descent_authorized=False,requires_new_observation=True,
           hover=plan['end'],eye_before=before.tolist(),eye_goal=f['eye'],camera=arm+'_wrist',
           anchor_views=site['views'],coverage=f['coverage'],parallax_sin=f['parallax_sin'],
           endpoint_mm=float(error[k,0]*1000),endpoint_degrees=float(np.rad2deg(error[k,1])),
           candidates=len(poses),ranked=len(scores),transit='requires native planning')
        if initial_only:
            # Do not expose a plan, tool args, offer token or end pose on this path.
            return dict(camera=proposal['camera'],scope='inspect_only',
                        coverage=round(float(proposal['coverage']),3),step=st.step,
                        id=source,ranked=proposal['ranked'],contact_authorized=False)
        if rank_view is not None:proposal['direction_score']=-key[0]
        plan.update(inspection=proposal,pose_fit=True,pose_score=1./(1.+key[-1]),framing=f,
                    site_evidence=site,orientation='observe_only')
        return plan
    return None

