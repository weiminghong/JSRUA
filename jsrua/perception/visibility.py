"""Predict framing for an optional open-hand inspection, without moving.

Use public RGB-D calibration and the measured TCP-to-camera transform.
Projection predicts image bounds, never occlusion, tracking, IK, or clearance.
Only automatic pregrasp proposals may adopt a recommendation. Explicit motion
requests, contact, and load transport remain the caller's responsibility.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from binding7.clip import CLIP, visible

_LIMIT=4096


def _array(x,shape):
    x=np.asarray(x,float)
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError('bad shape or values')
    return x


def _basis(q):
    q=_array(q,(4,))
    if abs(np.linalg.norm(q)-1.)>.001:
        raise ValueError('unit wxyz required')
    return Rotation.from_quat(np.roll(q,-1)).as_matrix()


def _project(x,K,E):
    v=x@E[:,:3].T+E[:,3]
    d=v[:,2]
    uv=v@K.T
    return uv[:,:2]/np.where(d[:,None]>0,d[:,None],1.),d


def _inside(uv,depth,shape):
    """The optical-axis distance, not range or TCP height, sets the clip.

    Keep every ray strictly inside the camera limits. This tests potential
    framing only, without treating surface uncertainty as additional clipping.
    """
    h,w=shape[:2]
    return (visible(depth,0.)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h))


def _sees(anchor,xyz,K,E):
    return bool(_inside(*_project(np.asarray(anchor)[None],K,E),xyz.shape)[0])


def _frame(frame):
    xyz,_,K,E=frame
    K=_array(K,(3,3))
    E=_array(E,(3,4))
    R=E[:,:3]
    if (xyz.ndim!=3 or xyz.shape[2]!=3 or min(xyz.shape[:2])<2
            or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0.,0.,1.])
            or not np.allclose(R@R.T,np.eye(3),atol=1.e-4)
            or np.linalg.det(R)<0):
        raise ValueError('invalid view')
    # Reject stale or swapped camera matrices. Use distributed observed rays
    # rather than the guessed target (which can be completely out of view).
    # This is an intrinsic/extrinsic check only. Every measurement and
    # predicted frame separately applies the actual near/far planes.
    r,c=np.indices((7,7)).reshape(2,-1)
    r=r*(xyz.shape[0]-1)//6
    c=c*(xyz.shape[1]-1)//6
    pts=xyz[r,c]
    keep=np.isfinite(pts).all(1)&np.any(pts!=0.,axis=1)
    if keep.sum()<4:
        raise ValueError('insufficient rays')
    uv,z=_project(pts[keep],K,E)
    if np.any(z<=0) or np.median(abs(uv-np.c_[c[keep],r[keep]]).max(1))>1.5:
        raise ValueError('reprojection disagreement')
    return xyz,K,E


def _points(frame,center,size,anchor,sigma):
    """Raw surface samples within the currently observed extent, not a mask."""
    xyz,K,E=frame
    # Bound work to the projection of the extent. No full-image point cloud.
    signs=np.indices((2,2,2)).reshape(3,-1).T*2.-1.
    uv,d=_project(center+.5*size*signs,K,E)
    if max(d)<=CLIP[0] or min(d)>=CLIP[1]:return None
    if min(d)<=0:
        # A box that crosses the sensor plane has no finite projected
        # rectangle; keep its measured portion, still capped by _LIMIT.
        u0=v0=0
        v1,u1=xyz.shape[:2]
    else:
        u0,v0=np.clip(np.floor(uv.min(0))-2,0,xyz.shape[1::-1]).astype(int)
        u1,v1=np.clip(np.ceil(uv.max(0))+3,0,xyz.shape[1::-1]).astype(int)
    patch=xyz[v0:v1,u0:u1]
    keep=np.isfinite(patch).all(2)&np.any(patch!=0.,axis=2)
    keep&=(np.abs(patch-center)<=size/2+1.e-7).all(2)
    keep&=visible(patch@E[2,:3]+E[2,3],0.)
    r,c=np.where(keep)
    if len(r)<4:return None
    if len(r)>_LIMIT:
        idx=np.linspace(0,len(r)-1,_LIMIT,dtype=int)
        r,c=r[idx],c[idx]
    pts=patch[r,c]
    uv,z=_project(pts,K,E)
    pts=pts[visible(z,0.)&(abs(uv-np.c_[c+u0,r+v0]).max(1)<=1.5)]
    if len(pts)<4:return None
    # The selected site must itself be supported by current depth. A
    # foreground occluder or an empty footprint is not an observation.
    uv,d=_project(anchor[None],K,E)
    if not visible(d[0],0.):return None
    u,v=np.rint(uv[0]).astype(int)
    if not (0<=v<xyz.shape[0] and 0<=u<xyz.shape[1]):return None
    local=xyz[max(0,v-1):v+2,max(0,u-1):u+2].reshape(-1,3)
    ok=np.isfinite(local).all(1)&np.any(local!=0.,axis=1)
    ok&=visible(local@E[2,:3]+E[2,3],0.)
    if not np.any(np.linalg.norm(local[ok]-anchor,axis=1)<=sigma+1.5*d[0]/min(K[0,0],K[1,1])):
        return None
    return pts


def preview(scene,arm,row,hover,quat,*,evidence=None):
    """Return a JSON proposal. inspect=False grants no permission to descend.

    coverage is point fraction inside the recommended wrist image bounds
    (at the candidate height even when rejected); original_coverage uses the
    same proposed orientation at the requested height. Both ignore occlusion.
    """
    if arm not in ('left','right'):raise ValueError('unknown arm')
    goal=_array(hover,(3,))
    camera=arm+'_wrist'
    out=dict(hover=goal.tolist(),camera=camera,inspect=False,limited=True,
             reason='insufficient_evidence',points=0,coverage=None,
             original_coverage=None,occlusion_checked=False)
    def stop(reason):
        return dict(out,reason=reason)
    st=scene.st
    if st.terminated or st.truncated:return stop('terminal')
    if (not row or row.get('state')!='visible' or row.get('last_seen')!=st.step
            or row.get('step',st.step)!=st.step or row.get('branch')=='rebind'
            or row.get('status') not in ('corroborated','unverified')):
        return stop('need_current_surface')
    if evidence is None:
        from jsrua.planning.views import site_evidence
        evidence=site_evidence(scene,row)
    views=set(evidence['views'])
    out['anchor_views']=sorted(views)
    if row['status']=='corroborated' and evidence['stereo']:
        return dict(out,reason='multiple_current_views',limited=False)
    if not views:return stop('missing_source_view')
    hand=st.arm(arm)
    if (not .5<=float(hand.gripper)<=1. or
            (hasattr(scene,'mem') and scene.mem.held(arm) is not None)):
        return stop('requires_open_free_hand')
    try:
        position=_array(hand.tcp_pos,(3,))
        cur=_basis(hand.tcp_quat)
        rot=cur if quat is None else _basis(quat)
        center=_array(row['center'],(3,))
        anchor=_array(row['anchor'],(3,))
        size=_array(row['size'],(3,))
        sigma=float(row['sigma'])
        if (size<=0).any() or not np.isfinite(sigma) or sigma<=0:
            return stop('invalid_surface')
    except (KeyError,TypeError,ValueError):
        return stop('invalid_pose_or_surface')
    # This is an overhead observation option only, never a conversion of
    # horizontal approaches, deliberate offsets, or low contacts.
    if (rot[2,0]>=-1.+1.e-3 or (abs(goal[:2]-center[:2])>size[:2]/2+sigma).any()
            or goal[2]<=center[2]+size[2]/2+2*sigma):
        return stop('not_overhead_pregrasp')
    try:
        xyz,K,E=_frame(scene.frames[camera])
        source=min(views,key=lambda x:(x!=row.get('camera'),x))
        observed=_frame(scene.frames[source])
    except (KeyError,TypeError,ValueError,AttributeError):
        return stop('missing_or_inconsistent_calibration')
    pts=_points(observed,center,size,anchor,sigma)
    if pts is None:return stop('missing_current_points')
    out.update(source=source,points=int(len(pts)))
    candidate=goal.copy()
    candidate[2]=max(goal[2],position[2])
    # E is world -> CV. The mount inferred at this step is kept rigid.
    W=E[:,:3]@cur@rot.T
    b=E[:,:3]@position+E[:,3]
    def project(t):
        P=np.column_stack((W,b-W@t))
        uv,d=_project(np.vstack((anchor,pts)),K,P)
        inside=_inside(uv,d,xyz.shape)
        return float(inside[1:].mean()),bool(inside[0]),uv[0],-W.T@P[:,3]
    original,_,_,_=project(goal)
    coverage,inside,uv,eye=project(candidate)
    # A clipped or off-screen anchor is not an earlier sightline.
    can_see=_sees(anchor,xyz,K,E)
    out.update(eye_before=_eye(E).tolist() if can_see else None,eye_goal=eye.tolist(),
               coverage=coverage,original_coverage=original,
               candidate_height=float(candidate[2]),anchor_in_frame=inside)
    if not inside or coverage<.5:return stop('insufficient_framing')
    # The proposed view needs parallax relative to the evidence, not just a
    # new program or a changed target timestamp. Units match patch uncertainty.
    src=observed[2]
    ray=anchor+src[:,:3].T@src[:,3]
    if np.linalg.norm(ray)<=sigma:return stop('source_too_close')
    baseline=float(np.linalg.norm(np.cross(ray/np.linalg.norm(ray),eye-anchor)))
    out.update(parallax_m=baseline,projected_rc=[float(uv[1]),float(uv[0])])
    if baseline<=2*sigma:return stop('insufficient_parallax')
    side=facing(scene.frames[source],anchor,eye,sigma)
    if side and side['side']=='back':return stop('reverse_of_selected_surface')
    if (np.linalg.norm(candidate-position)<=sigma and
            np.linalg.norm(cur-rot)<=1.e-3):
        return stop('already_at_view')
    if can_see and _same_ray(anchor,eye,_eye(E),sigma):
        return stop('same_current_sightline')
    history=getattr(scene,'_observed_views',{})
    if history and any(_same_ray(anchor,eye,x,sigma) for x in
                       history.get(_history_key(scene,arm,row),[])):
        return stop('already_observed_sightline')
    if coverage<original and candidate[2]>goal[2]:
        return stop('framing_would_degrade')
    out.update(inspect=True,hover=candidate.tolist(),reason='inspect_then_remeasure')
    return out

def _eye(E):
    return -E[:,:3].T@E[:,3]


def _context(scene,arm,row,*,physical=False):
    # Evidence, not request ordinals, alias names, RGB jitter or row versions.
    def gesture(side):
        hand=scene.st.arm(side)
        data=np.r_[hand.tcp_pos,_basis(hand.tcp_quat).ravel(),hand.gripper]
        if physical:return tuple(np.round(data,5))
        return tuple(np.r_[data[:-1],getattr(hand,'eef_pos',hand.tcp_pos),data[-1]])
    seen=[]
    for uid,q in sorted((scene.world() if hasattr(scene,'world') else {}).items()):
        if uid==row['id'] and not physical:continue
        if q.get('state') not in ('visible','held','occluded'):continue
        seen.append((uid,q.get('state'),q.get('arm'),tuple(np.round(np.r_[q['center'],q['size']],4))))
    which=('left','right') if physical else (('left',) if arm=='right' else ('right',))
    return (tuple(gesture(a) for a in which),
            tuple(seen),row['id'],tuple(np.round(row['anchor'],4)),
            tuple(np.round(np.r_[row['center'],row['size']],4)),
            (row['status'],tuple(sorted(row.get('views',())))) if physical else None)


def _history_key(scene,arm,row):
    """Match against the ORIGINAL recorded pose of a failed look.

    Very small idle-arm motion is not a new occluder. The permitted apparent
    displacement is at most one local depth sample and at most the measured
    motion deadband. Every comparison is to the saved pose, never the last
    query. Exact context and depth checks for failed motion are independent.
    """
    current=_context(scene,arm,row)
    pose=np.asarray(current[0][0])
    scale=min(float(row['sigma'])/3,.0005)
    for side,prior in getattr(scene,'_observed_views',{}):
        if side!=arm or current[1:]!=prior[1:]:continue
        orig=np.asarray(prior[0][0])
        if pose[-1]!=orig[-1]:continue
        distance=max(np.linalg.norm(pose[:3]-orig[:3]),np.linalg.norm(pose[12:15]-orig[12:15]))
        # Frobenius distance / sqrt(2) is the chord for a unit lever arm.
        angle=np.linalg.norm(pose[3:12]-orig[3:12])/np.sqrt(2.)
        lever=max(.12,np.linalg.norm(np.asarray(row['anchor'])-orig[:3]))
        if distance+angle*lever<=scale:return (side,prior)
    return (arm,current)


def _same_ray(anchor,eye,prior,sigma):
    line=anchor-np.asarray(prior)
    if np.linalg.norm(line)<=sigma:return True
    direction=line/np.linalg.norm(line)
    return (np.dot(anchor-eye,direction)>0 and
            np.linalg.norm(np.cross(direction,anchor-eye))<=2*sigma)


def unresolved(scene,arm,row):
    history=getattr(scene,'_observed_views',{})
    # A failed attempt can have zero in-range rays. Still avoid an
    # unchanged automatic attempt, without vetoing a newly visible view.
    return bool(history and _history_key(scene,arm,row) in history)


def remember(scene,arm,row,prev_eye=None,*,review=None):
    """Save only measured eye centres after an unproductive inspection."""
    if not row or row.get('state')!='visible' or row.get('step')!=scene.st.step:return
    if row.get('last_seen')!=scene.st.step:return
    # A wrist can see the edge but miss the actual contact point.
    if review is not None:
        if review.get('measurement')!='inspect':return
    elif arm+'_wrist' in row.get('views',()):return
    try:
        xyz,K,E=_frame(scene.frames[arm+'_wrist'])
    except (ValueError,KeyError,TypeError,AttributeError):return
    key=_history_key(scene,arm,row)
    history=scene.__dict__.setdefault('_observed_views',{})
    # Records are scoped to this Store/episode. Never export as observation.
    rays=history.setdefault(key,[])
    current_eye=_eye(E) if _sees(row['anchor'],xyz,K,E) else None
    for p in (prev_eye,current_eye):
        if p is not None and not any(np.linalg.norm(np.subtract(p,x))<=row['sigma'] for x in rays):
            rays.append(np.array(p,float).copy())
    scene._write(dict(op='wrist_unresolved',step=scene.st.step,arm=arm,uid=row['id'],
                      eye=_eye(E).tolist(),count=len(rays)))


def path_depth(scene,arm,row,goal):
    # Sample the measured site and the straight TCP corridor. Used only
    # to remember a failed proposal. The planner checks each actual action.
    from binding7 import carry6 as rgbd
    start=np.asarray(scene.st.arm(arm).tcp_pos,float)
    scale=max(.001,float(row['sigma']))
    radius=np.linalg.norm(row['size'])*.5
    axes=np.vstack((np.zeros(3),np.eye(3),-np.eye(3)))*radius
    pts=(np.linspace(start,goal,9)[:,None]+axes).reshape(-1,3)
    pts=np.vstack((pts,row['anchor'],row['center']))
    state=[]
    for cam,frame in sorted(getattr(scene,'frames',{}).items()):
        x,rgb,K,E=frame
        eye=_eye(E)
        uv,z,unit=rgbd._project(pts,frame)
        uv=np.rint(uv)
        ok=visible(z,0.)&np.isfinite(uv).all(1)
        ok&=(uv[:,0]>=1)&(uv[:,0]<x.shape[1]-1)&(uv[:,1]>=1)&(uv[:,1]<x.shape[0]-1)
        idx=np.flatnonzero(ok)
        u,v=np.rint(uv[idx]).astype(int).T
        pix=x[v[:,None]+np.repeat([-1,0,1],3),u[:,None]+np.tile([-1,0,1],3)]
        valid=np.isfinite(pix).all(2)&np.any(pix!=0,axis=2)
        depth=pix@E[2,:3]+E[2,3]
        med=np.median(np.where(valid&visible(depth,0.),depth,np.inf),axis=1)
        levels=np.rint(np.where(np.isfinite(med),med/scale,-1.)).astype(int)
        state.append((cam,tuple(np.rint(eye/scale).astype(int)),tuple(idx),tuple(levels)))
    return tuple(state)


def failed_key(scene,arm,row,goal,quat):
    if row is None or quat is None:return None
    return (arm,_context(scene,arm,row,physical=True),path_depth(scene,arm,row,goal),
            tuple(np.round(np.r_[goal,_basis(quat).ravel()],6)))


def failed(scene,key):
    return key is not None and key in getattr(scene,'_zero_motion',set())


def note_failure(scene,arm,key,report,used):
    if key is None or used!=0 or report.get('executed')!=0:return
    if report.get('reason') not in ('planner_failed','scene_blocked'):return
    scene.__dict__.setdefault('_zero_motion',set()).add(key)
    scene._write(dict(op='remember_zero_motion',arm=arm,step=scene.st.step,
                      reason=report['reason'],target=key[1][2]))

def framing(scene,arm,row,goal,quat,*,evidence=None):
    """Score competing wrists at the *actual* requested TCP, never a higher one.

    As in WorldRUA rsr/primitives/observe.py, use visible returns near
    the sightline as a ranking cost. No known occluder is not free space.
    No IK, motion or contact permission follows from this estimate.
    """
    if (not row or row.get('state')!='visible' or row.get('last_seen')!=scene.st.step
            or row.get('step',scene.st.step)!=scene.st.step or not row.get('views')):return None
    try:
        camera=arm+'_wrist'
        xyz,K,E=_frame(scene.frames[camera])
        hand=scene.st.arm(arm)
        anchor=_array(row['anchor'],(3,))
        goal=_array(goal,(3,))
        sigma=float(row['sigma'])
        if not 0<sigma<np.inf:return None
        if evidence is None:
            from jsrua.planning.views import site_evidence
            evidence=site_evidence(scene,row)
        src=min(evidence['views'],key=lambda x:(x!=row.get('camera'),x))
        observed=_frame(scene.frames[src])
        pts=_points(observed,_array(row['center'],(3,)),_array(row['size'],(3,)),anchor,sigma)
        if pts is None:return None
        cur=_basis(hand.tcp_quat)
        rot=_basis(quat)
        position=_array(hand.tcp_pos,(3,))
    except (KeyError,TypeError,ValueError,AttributeError):return None
    W=E[:,:3]@cur@rot.T
    P=np.column_stack((W,E[:,:3]@position+E[:,3]-W@goal))
    eye=_eye(P)
    uv,z=_project(np.vstack((anchor,pts)),K,P)
    inside=_inside(uv,z,xyz.shape)
    coverage=float(inside[1:].mean())
    ray=eye-anchor
    length=np.linalg.norm(ray)
    if length<=2*sigma:return None
    ray/=length
    prior=[_eye(scene.frames[k][3]) for k in sorted(evidence['views'])]
    separation=min([float(np.linalg.norm(np.cross(ray,anchor-x))/max(np.linalg.norm(anchor-x),sigma))
                    for x in prior])
    in_current=_sees(anchor,xyz,K,E)
    repeated=(in_current and _same_ray(anchor,eye,_eye(E),sigma))
    history=getattr(scene,'_observed_views',{})
    if history and any(_same_ray(anchor,eye,x,sigma) for x in history.get(_history_key(scene,arm,row),[])):
        repeated=True
    # A measured surface between the new eye and the site could block
    # the view. Test actual returns in a tube, not an object's entire box.
    # Moving geometry can change; treat this only as a soft preference.
    side=facing(scene.frames[src],anchor,eye,sigma)
    blocker=[]
    ambiguous=[]
    for name,f in scene.frames.items():
        raw=f[0].reshape(-1,3)
        lo=np.minimum(anchor,eye)-sigma
        hi=np.maximum(anchor,eye)+sigma
        mask=np.logical_and(raw[:,0]>=lo[0],raw[:,0]<=hi[0])
        for k in (1,2):mask&=(raw[:,k]>=lo[k])&(raw[:,k]<=hi[k])
        use=raw[mask]
        # Validate the return against the camera that measured it.
        # Clipping in a *future* camera does not erase a physical blocker.
        depth=use@f[3][2,:3]+f[3][2,3]
        use=use[np.any(use!=0.,axis=1)&visible(depth,0.)]
        if len(use)<3:continue
        x=use-anchor
        along=x@ray
        near=(along>2*sigma)&(along<length-2*sigma)
        gap=x[near]-along[near,None]*ray
        hit=(gap*gap).sum(1)<sigma**2
        if hit.sum()<3:continue
        # Near the local tangent plane the target itself may account
        # for all returns. Never label those as a separate obstacle.
        if not side:
            ambiguous.append(name)
            continue
        observed=x[near][hit]
        away=np.abs(observed@np.asarray(side['normal']))>sigma+side['band']*np.linalg.norm(observed,axis=1)
        if away.sum()>=3:blocker.append(name)
        if (~away).sum()>=3:ambiguous.append(name)
    return dict(eye=eye.tolist(),tcp=goal.tolist(),anchor_views=sorted(evidence['views']),coverage=coverage,in_frame=bool(inside[0]),
                distinct_ray=not bool(repeated),parallax_sin=round(separation,5),
                occluder_views=sorted(blocker),surface_or_unknown=sorted(ambiguous),
                facing=side,predicted_only=True)


def preference(frame):
    side=frame and frame.get('facing')
    if not side:return (1,0.,0.,0.)
    if side['side']=='back':return (3,0.,0.,0.)
    useful=frame['in_frame'] and frame['coverage']>=.5 and frame['distinct_ray']
    if not useful:return (2,0.,0.,0.)
    return (int(bool(frame['occluder_views'])),int(side['side']!='front'),
            -round(frame['coverage'],2),-frame['parallax_sin'])

def facing(frame,anchor,eye,sigma):
    """Is the candidate on the measured side of a local surface?

    Orient both fits by the source eye. Use angular disagreement, lack
    of spread and surface residual as reasons to abstain at a crease.
    The returned band is a heuristic for ranking, not a confidence interval.
    """
    from binding7 import carry6 as rgbd
    if not visible(frame[3][2,:3]@anchor+frame[3][2,3],0.):return None
    src=_eye(frame[3])-anchor
    ray=eye-anchor
    if min(np.linalg.norm(src),np.linalg.norm(ray))<=2*sigma:return None
    src/=np.linalg.norm(src)
    ray/=np.linalg.norm(ray)
    normals=[]
    ratios=[]
    for multiple in (2.,3.):
        site=rgbd._crop(anchor,frame,multiple*sigma)
        if not site:return None
        unit,pts,colors=site
        if len(pts)<6 or not rgbd._span(pts,unit):return None
        _,sv,axes=np.linalg.svd(pts-pts.mean(axis=0),full_matrices=False)
        n=axes[2]*np.sign(axes[2]@src)
        slope=sv[2]/max(sv[1],1.e-12)
        if (slope>=.25 or src@n<=slope or
                np.abs((anchor-pts.mean(axis=0))@n)>sigma):return None
        normals.append(n)
        ratios.append(slope)
    err=float(max(ratios)+np.linalg.norm(normals[0]-normals[1]))
    if err>=.3 or min(src@n for n in normals)<=err:return None
    score=float(ray@normals[0])
    return dict(side='back' if score<-err else 'front' if score>err else 'edge',
                normal=normals[0].tolist(),cosine=round(score,5),band=round(err,5))
