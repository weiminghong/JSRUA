"""Read-only endpoint review. A fresh measurement, never a motion or touch.

HERON 99e5953 motivates checking the actual endpoint and revising a working
pose. Here PyRUA supplies only public TCP/command and calibrated image rays.
"""
import numpy as np
import jsrua.planning.views as decision10
import jsrua.planning.front_layer as grasp10
import jsrua.memory.observations as memory9
from jsrua.perception.visibility import _basis
import jsrua.memory.evidence as evidence13

def compatible(s,name,arm,f):
    m=s._m
    if not f:return True
    q=m.get(name) or {}
    check=f.get('approach_check')
    if check is not None and (not isinstance(check,dict) or check.get('id')!=q.get('id')
            or check.get('target')!=name or check.get('step')!=m.st.step
            or check.get('observed') is False or check.get('requires_review')):return False
    return not f.get('receipt_error') and all(k not in f or f[k]==v for k,v in
        [('arm',arm),('step',m.st.step),('target',name),('uid',q.get('id')),('version',q.get('version'))])

def reserved_for_other(m,name,arm,q):
    for k in ('lines','_pinch','_await_touch'):
        row=getattr(m,k,{}).get(arm)
        if row is None:continue
        if not isinstance(row,dict) or row.get('id')!=q['id']:return True
        if k=='_await_touch':
            if row.get('target')!=name:return True
        elif (row.get('name'),row.get('version'),row.get('step'))!=(name,q['version'],m.st.step):
            return True
    return False


def _unknown(why,arm):
    return dict(arm=arm,status='unknown',reason=why,delta_m=None,next='reobserve before revising',
                contact_authorized=False,motion_authorized=False)


def _current(s,name,arm):
    from jsrua.planning.decisions import peer_conflict
    m=s._m
    if (arm not in decision10.ARMS or not isinstance(name,str) or s._draft or s._stale(name)
            or s._live.get(name,{}).get('role') not in ('object','part')
            or m.st.terminated or m.st.truncated or m.mem._step!=m.st.step
            or getattr(m,'_measurement_step',m.st.step)!=m.st.step
            or m._bad_receipt(arm) or decision10._pending(m,arm) or m.mem.held(arm)
            or peer_conflict(m,name,arm) or not .5<=m.st.arm(arm).gripper<=1.
            or any(arm in getattr(m,k,{}) for k in ('_unconfirmed_loads','commitments',
                           'touching','_close_issues'))):
        return
    q=decision10._current(m,name,arm)
    if not q or q.get('status') not in ('corroborated','unverified'):return
    if not evidence13.identity(m,name,q) or reserved_for_other(m,name,arm,q):return
    f=getattr(m,'_feedback',None) or {}
    if f.get('step')==m.st.step and f.get('arm')==arm and not compatible(s,name,arm,f):return
    if m.mem._tracks[q['id']].contact or q.get('arm') or m.where(name).get('xyz') is None:return
    ev=evidence13.rays(m,q,m.features.get(name))
    if ev['views']:
        _,gate=decision10._site_resolution(m,q,m.features.get(name))
        pts=np.asarray([m.frames[v['camera']][0][tuple(v['rc'])] for v in ev['sites']])
        if (np.linalg.norm(pts[:,None]-pts[None],axis=2).max()<=gate and
                np.all(np.linalg.norm(pts-q['anchor'],axis=1)<=gate)):return q,ev


def align(scene_interface,name,arm,*,pixels,working_tcp,step,version):
    """Measured site minus a caller's working point, both in world metres.

    Only exact pixels for the current registered site qualify. Alternate
    features require a new binding. No extrapolation behind a visible face.
    """
    s=scene_interface
    m=s._m
    if type(step)!=int or step!=m.st.step:return _unknown('stale step',arm)
    current=_current(s,name,arm)
    if not current:return _unknown('no current free-hand site',arm)
    q,ev=current
    if type(version)!=int or version!=q['version']:return _unknown('stale version',arm)
    if (not isinstance(pixels,dict) or not 2<=len(pixels)<=len(m.frames)
            or not any(set(pair)<=pixels.keys() for pair in ev['pairs'])):
        return _unknown('need independent views of this site',arm)
    expected={v['camera']:v['rc'] for v in ev['sites']}
    unit,tol=decision10._site_resolution(m,q,m.features.get(name))
    pts=[]
    for cam,rc in pixels.items():
        if (cam not in expected or not isinstance(rc,(list,tuple)) or len(rc)!=2
                or any(type(x)!=int for x in rc) or list(rc)!=expected[cam]):
            return _unknown('pixel does not identify this site',arm)
        frame=m.frames[cam]
        if memory9._visual_hit(m.st,frame,rc,unit,True):return _unknown('possible robot return',arm)
        pts.append(np.asarray(frame[0][tuple(rc)],float))
    try:p=np.asarray(working_tcp)
    except (ValueError,TypeError,OverflowError):return _unknown('invalid working point',arm)
    if p.shape!=(3,) or p.dtype.kind not in 'fiu' or not np.isfinite(p).all():
        return _unknown('invalid working point',arm)
    pts=np.asarray(pts)
    spread=float(np.max(np.linalg.norm(pts[:,None]-pts[None],axis=2)))
    if not spread<=tol or not np.all(np.linalg.norm(pts-q['anchor'],axis=1)<=tol):
        return _unknown('inconsistent measurements',arm)
    site=pts.mean(axis=0)
    delta=site-p
    return dict(arm=arm,status='measured',uid=q['id'],step=step,version=version,
        measured_m=site.tolist(),tcp_m=list(m.st.arm(arm).tcp_pos),working_tcp_m=p.tolist(),
        delta_m=delta.tolist(),spread_mm=round(1000*spread,3),resolution_gate_mm=round(1000*tol,3),
        below_resolution=bool(np.linalg.norm(delta)<=tol),
        next='preserve intended standoff and recheck the revised path',
        contact_authorized=False,motion_authorized=False)


def assess(scene_interface,name,arm,arrival):
    """Express current site in actual TCP axes, without treating it as a centre."""
    s=scene_interface
    m=s._m
    current=_current(s,name,arm)
    if not current:return _unknown('no current free-hand site',arm)
    q,ev=current
    if arrival is not None and (not isinstance(arrival,dict) or not compatible(s,name,arm,arrival)
            or any(k in arrival and arrival[k]!=v for k,v in
                   (('arm',arm),('step',m.st.step),('uid',q['id']),('version',q['version'])))):
        return _unknown('arrival does not match the current measurement',arm)
    hand=m.st.arm(arm)
    tcp=np.asarray(hand.tcp_pos,float)
    R=_basis(hand.tcp_quat)
    v=np.asarray(q['anchor'])-tcp
    a,b,r,_=grasp10._fingers(arm,hand.gripper)
    # The first four distal spheres approximate two pads. Use the physical
    # zero stop rather than extrapolating into negative jaw displacement.
    lo,hi=grasp10.kin4._GRIP
    closed=a+(b-a)*(1.+lo/((hi-lo)*hand.gripper))
    limits=np.vstack([a[:4],closed[:4]])
    radius=np.tile(r[:4],2)
    low=(limits-radius[:,None]).min(0)
    high=(limits+radius[:,None]).max(0)
    local=v@R
    _,tol=decision10._site_resolution(m,q,m.features.get(name))
    outside=(local<low-tol)|(local>high+tol)
    separation=abs(float(R[2,1]*(a[0,1]-a[2,1])))
    issues=dict(position=bool(outside[1:].any()),orientation=bool(separation>2*tol),
                depth='short' if local[0]>high[0]+tol else
                      'past' if local[0]<low[0]-tol else 'within_band')
    pixels={v['camera']:v['rc'] for v in ev['sites']}
    if not ev['stereo']:advice='confirm the same point in another camera'
    elif issues['orientation']:advice='review jaw tilt and both sides from open space'
    elif issues['position']:advice='remeasure lateral offset before approaching'
    elif issues['depth']!='within_band':advice='recheck working depth and clearance'
    else:advice='verify both contact patches separately'
    return dict(arm=arm,status='measured' if ev['stereo'] else 'single_view',uid=q['id'],revision=s._revision,
        step=m.st.step,version=q['version'],pixels=pixels,tcp_m=tcp.tolist(),
        tcp_minus_anchor_mm=np.round(-1000*v,2).tolist(),site_in_tcp_mm=np.round(1000*local,2).tolist(),
        jaw_height_skew_mm=round(separation*1000,2),issues=issues,next=advice,
        contact_authorized=False,motion_authorized=False)
