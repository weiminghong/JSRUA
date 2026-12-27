"""Observed front sections for open staging and strict pinch proposals.

WorldRUA d22db312 rsr/primitives/{grasp,grasps}.py inspired the local
corridor, approach/roll search and explicit unknown extent. Independent
implementation. Never infer free shadow, narrow a jaw, or dispatch a motion.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from jsrua.planning.path import CLEARANCE
import jsrua.perception.visibility as view


def _sections(points,anchor,sigma,pad,gap,part):
    """Keep returns in one contiguous front layer, not the bounding box.

    Positions and axes only generate hypotheses. A narrower visible area on
    a curved or occluded object is not evidence of a physical outer wall.
    """
    if len(points)<6 or gap<=2*CLEARANCE:return
    pts=np.unique(points,axis=0)
    if len(pts)<6:return
    if len(pts)>4096:pts=pts[np.linspace(0,len(pts)-1,4096).astype(int)]
    _,d,v=np.linalg.svd(pts[:,:2]-pts[:,:2].mean(0),full_matrices=False)
    if d[1]<min(sigma,CLEARANCE):return
    major=v[0]
    if major[np.argmax(abs(major))]<0:major=-major
    # The local approach is vertical before optional roll/tilt. Search
    # along and across the measured patch and its angular bisectors.
    angle=np.arctan2(major[1],major[0])
    for yaw in angle+np.arange(4)*np.pi/4:
        y=np.array([np.cos(yaw),np.sin(yaw),0.])
        z=np.array([y[1],-y[0],0.])
        t=(pts-anchor)@z
        a=(pts-anchor)@y
        mids=[0.] if part else [float(np.median(t)),0.]
        for j,mid in enumerate(mids):
            if j and abs(mid-mids[0])<pad:continue
            ids=np.flatnonzero(np.abs(t-mid)<=pad)
            if len(ids)<6:continue
            # Split on depth before fitting the span, so a lower support
            # or a background behind a raised part cannot widen the pair.
            order=ids[np.argsort(-pts[ids,2])]
            top=pts[order[0],2]
            cuts=np.flatnonzero(-np.diff(pts[order,2])>max(sigma,CLEARANCE))
            front=order[:cuts[0]+1] if len(cuts) else order
            front=front[pts[front,2]>=top-2*pad]
            if len(front)<6:continue
            order=front[np.argsort(a[front])]
            # Multiple disjoint ridges in the lane give separate proposals.
            for ii in np.split(order,np.flatnonzero(np.diff(a[order])>pad)+1):
                if len(ii)<6:continue
                if part and np.min(np.linalg.norm(pts[ii]-anchor,axis=1))>sigma:continue
                ends=pts[ii[[0,-1]]]
                span=float((ends[1]-ends[0])@y)
                if not 2*min(sigma,CLEARANCE)<span<gap:continue
                peak=float(pts[ii,2].max())
                centre=anchor+z*mid+y*np.mean(a[ii[[0,-1]]])
                centre[2]=peak
                yield dict(centre=centre,jaw=y,ends=ends,count=len(ii),width=span,
                           layer=float(peak-pts[ii,2].min()))


def _geometry(opened,radii):
    # Use the actual asymmetric distal geometry. The slope that moves a
    # point by a pad radius across the exposed finger length sets the tilt.
    pad=float(min(radii[:4]))
    gap=float(min(opened[:2,1]-radii[:2])-max(opened[2:4,1]+radii[2:4])-2*CLEARANCE)
    tilt=np.arctan2(pad,np.ptp(opened[:,0]))
    return pad,gap,tilt


def _orient(y,tilt):
    for roll in (1,-1):
        jaw=roll*y
        down=np.array([0.,0.,-1.])
        base=np.column_stack((down,jaw,np.cross(down,jaw)))
        for beta in (0.,tilt,-tilt):
            yield Rotation.from_rotvec(jaw*beta).as_matrix()@base


def strict_seeds(pts,anchor,sigma,opened,radii,part):
    """Extra seeds only. grasp10.candidates still checks the complete sweep."""
    pad,gap,tilt=_geometry(opened,radii)
    # Place the pad row, rather than the TCP, above the fitted section.
    # Both distal rows stay subject to all existing descent and jaw tests.
    for lane in _sections(pts,anchor,sigma,pad,gap,part):
        for R in _orient(lane['jaw'],tilt):
            for pair in ([0,2],[1,3]):
                contact=opened[pair].mean(0)
                for inset in (0.,min(lane['layer'],pad)):
                    site=lane['centre']-R@contact+inset*R[:,0]
                    yield 'front_section',site,R
                    if not lane['layer']:break


def _source(point,frames):
    """Exact current pixel only. A nearby return cannot attest an endpoint."""
    for cam,f in sorted(frames.items()):
        xyz,_,K,E=f
        uv,z=view._project(point[None],K,E)
        if not view._inside(uv,z,xyz.shape)[0]:continue
        u,v=np.rint(uv[0]).astype(int)
        if v>=len(xyz) or u>=xyz.shape[1]:continue
        if np.array_equal(xyz[v,u],point):
            return dict(camera=cam,rc=[int(v),int(u)],point=point.tolist())


def _forecast(frame,hand,R,goal,ends,anchor,eyes):
    """Potential wrist framing only. Returns never prove a new observation."""
    xyz,K,E=frame
    W=E[:,:3]@view._basis(hand.tcp_quat)@R.T
    P=np.column_stack((W,E[:,:3]@hand.tcp_pos+E[:,3]-W@goal))
    targets=np.vstack((anchor,ends))
    uv,z=view._project(targets,K,P)
    if not view._inside(uv,z,xyz.shape).all():return
    eye=view._eye(P)
    ray=eye-anchor
    parallax=min(np.linalg.norm(np.cross(ray,p-anchor))/
                 max(np.linalg.norm(ray)*np.linalg.norm(p-anchor),1.e-12) for p in eyes)
    sep=np.linalg.norm(uv[1]-uv[2])
    return dict(projected_span_px=float(sep),parallax_sin=float(parallax))


def stages(m,name,arm,height=.08,*,raised=False,stats=None):
    """Open waypoint proposals only. Caller must apply all scene/IK/path gates."""
    import jsrua.planning.views as decision10
    import jsrua.planning.front_layer as grasp10
    import jsrua.memory.observations as memory9
    if stats is None:stats={}
    stats.clear()
    def stop(why):
        stats['reason']=why
        return []
    if (arm not in ('left','right') or not 0<height<np.inf or m.st.terminated or m.st.truncated
            or m.mem._step!=m.st.step or name in m.failures
            or m.intent.get(name,{}).get('role') not in ('object','part')
            or m.mem.held(arm) or m._bad_receipt(arm) or decision10._pending(m,arm)
            or any(arm in getattr(m,k,{}) for k in ('lines','commitments','touching','_pinch',
                          '_await_touch','_close_issues','_unconfirmed_loads'))):
        return stop('ineligible')
    try:
        from binding7.carry6 import _frame
        for value in m.frames.values():_frame(value)
        frame=view._frame(m.frames[arm+'_wrist'])
    except (KeyError,ValueError,TypeError,AttributeError):return stop('uncalibrated observation')
    q=decision10._current(m,name,arm)
    if not q or q['status'] not in ('unverified','corroborated'):return stop('stale surface')
    uid=q['id']
    track=m.mem._tracks.get(uid)
    if (not track or track.row['version']!=q['version'] or track.ambiguous or track.contact
            or any(o.get('id')==uid for o in m.lines.values())):return stop('conflicting surface')
    hand=m.st.arm(arm)
    if not .5<=hand.gripper<=1.:return stop('hand not open')
    site=decision10.site_evidence(m,q,m.features.get(name))
    if not site['views']:return stop('anchor not seen')
    anchor=np.asarray(q['anchor'],float)
    opened,_,radii,_=grasp10._fingers(arm,hand.gripper)
    pad,gap,tilt=_geometry(opened,radii)
    sigma=decision10._contact_radius(m,name,q)
    part=decision10._selected_part(m,name)
    survey=m.mem.survey_samples(uid,m.frames,m.st.step)
    if not part:
        import jsrua.perception.surfaces as surfaces
        survey=surfaces.inspection_points(m,uid,survey)
    stereo=m.mem.surface(uid,m.frames,m.st.step)
    lanes=list(_sections(survey,anchor,sigma,pad,gap,part))
    stats.update(survey=len(survey),stereo=len(stereo),sections=len(lanes))
    if not lanes:return stop('no supported front section')
    eyes=[view._eye(m.frames[cam][3]) for cam in site['views']]
    top=max(float(survey[:,2].max()),q['center'][2]+q['size'][2]/2,anchor[2])
    z=max(top+height+2*q['sigma'],hand.tcp_pos[2] if raised else top)
    tree=cKDTree(decision10._usable_cloud(m))
    rows=[]
    cache={}
    for lane in lanes:
        ends=lane['ends']
        sources=[]
        for pt in ends:
            key=tuple(pt)
            if key not in cache:
                source=_source(pt,m.frames)
                if source:
                    info=memory9.return_evidence(m.st,m.frames,track,pt)
                    if any(s['visual'] for s in info['sources']):source=None
                cache[key]=source
            if cache[key]:sources.append(cache[key])
        if len(sources)!=2:continue
        # Report proximity to independent samples separately. It cannot
        # promote a survey point into a contact patch or widen its tolerance.
        stereo_hits=[bool(len(stereo) and np.any(np.all(stereo==pt,axis=1))) for pt in ends]
        for R in _orient(lane['jaw'],tilt):
            target=anchor if part else lane['centre']
            goal=target.copy()
            if not part:goal[:2]-=R[:2,0]*(z-target[2])/(-R[2,0])
            goal[2]=z
            pred=_forecast(frame,hand,R,goal,ends,anchor,eyes)
            if pred is None:continue
            d=tree.query(goal+opened@R.T)[0]-radii
            if np.min(d)<CLEARANCE:continue
            quat=np.roll(Rotation.from_matrix(R).as_quat(),1).tolist()
            leverage=float(np.linalg.norm(target[:2]-np.asarray(q['center'])[:2]))
            # Prefer a distinct view of both measured ends; large support
            # and small offset are geometry preferences, not contact proof.
            score=(pred['parallax_sin']+pred['projected_span_px']/max(frame[0].shape[:2])
                   +lane['count']/len(survey)-leverage/gap)
            measured=dict(survey=len(survey),stereo=len(stereo),anchor_views=sorted(site['views']),
                points=sources,exact_stereo_samples=stereo_hits,support=lane['count'],
                span_mm=1000*lane['width'],layer_mm=1000*lane['layer'])
            pred.update(approach=R[:,0].tolist(),jaw=R[:,1].tolist(),width_known=False)
            evidence=dict(step=m.st.step,uid=uid,version=q['version'],observed=measured,
                          hypothesis=pred,contact_authorized=False,descent_authorized=False)
            rows.append(dict(tcp=goal.tolist(),offset=(goal-anchor).tolist(),quat=quat,
                score=float(score),kind='open_stage',origin='front_section',evidence=evidence,
                contact=False,next='remeasure'))
    # Keep distinct centre/roll hypotheses. No descent endpoint is exported.
    out=[]
    for row in sorted(rows,key=lambda x:-x['score']):
        if any(np.linalg.norm(np.subtract(row['tcp'],p['tcp']))<pad and
               abs(np.dot(row['quat'],p['quat']))>np.cos(tilt/2) for p in out):continue
        out.append(row)
        if len(out)==12:break
    stats.update(projected=len(rows),shortlist=len(out))
    if not out:return stop('no jointly framed stage')
    return out


def disputed(m,arm,q,review):
    """Current first hits not identified as the target. Keep exact public
    pixels for the camera question; never add these to surface() or a mask."""
    import jsrua.memory.observations as memory9
    r=review.get('resolve_returns') or {}
    if (not r or review.get('uid')!=q['id'] or review.get('version')!=q['version']
            or review.get('step')!=m.st.step or review.get('sampled')
            or r.get('gate') not in ('target_first','swept_unknown')):return []
    out=[]
    for pt in r['points']:
        xyz=np.asarray(pt,float)
        evidence=memory9.return_evidence(m.st,m.frames,m.mem._tracks[q['id']],xyz)
        if any(v['visual'] for v in evidence['sources']):continue
        src=_source(xyz,m.frames)
        if not src:continue
        out.append(dict(**src,ownership='unknown',cause=r['gate']))
    return out


def rank_views(m,arm,q,rows,points):
    """Choose among open poses only. Predict which missing contact rays
    a wrist could see, accounting for foreground and its own open fingers."""
    if not points or not rows:return rows
    import jsrua.planning.front_layer as grasp10
    import jsrua.perception.sight as sight10
    hand=m.st.arm(arm)
    fingers=grasp10._fingers(arm,hand.gripper)
    xyz=np.asarray([v['point'] for v in points])
    for row in rows:
        _,clear,_=sight10._projector(m.frames[arm+'_wrist'],hand,
                    np.asarray(row['tcp']),view._basis(row['quat']),fingers,m,q['sigma'])
        possible=clear(xyz)[0]
        row['evidence']['hypothesis']['review_pixels']=[
             [v['camera'],*v['rc']] for v,yes in zip(points,possible) if yes]
    return sorted(rows,key=lambda r:(r['proxy']!='feasible',
                    -len(r['evidence']['hypothesis']['review_pixels'])))
