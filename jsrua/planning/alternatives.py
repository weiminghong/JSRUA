"""Proposals for open-hand staging. No contact/transfer authority.

WorldRUA d22db31 rsr/primitives/grasps.py: compare approach hypotheses
before moving. HERON 99e5953 worldrua/base/controller/reach.py: search
orientation alternatives with a fixed target. No code or extra perception
backend imported. Recompute from public frames at every decision boundary.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from copy import deepcopy
import jsrua.planning.reach as reach10
import jsrua.perception.visibility as visibility10
import jsrua.planning.viewpoint as viewpoint10
import jsrua.planning.views as decision10
import jsrua.agent.workflow as workflow

def permitted(s,arm,name):
    m=s._m
    if (s._draft or s._stale(name) or m.st.terminated or m.st.truncated
            or getattr(m,'_paused_program',None)==getattr(m,'_program',-1)
            or getattr(getattr(m,'pipe',None),'blocked',None)==getattr(m,'_program',-1)
            or m._bad_receipt(arm) or decision10._pending(m,arm)
            or m.mem.held(arm) or m.st.arm(arm).gripper<.5
            or any(arm in getattr(m,k,{}) for k in ('lines','commitments','_pinch',
                     '_await_touch','_close_issues','_unconfirmed_loads'))):
        return False
    if s._live.get(name,{}).get('role') not in ('part','object'):return False
    q=decision10._current(m,name,arm)
    if not q or q['status'] not in ('unverified','corroborated'):return False
    if any(ln.get('id')==q['id'] for ln in m.lines.values()):return False
    return bool(s.where(name).get('xyz') is not None and not getattr(m.mem._tracks[q['id']],'ambiguous',False))

def _axes(q,points,spec):
    # The *observed* span and an optional verified primitive suggest
    # closing axes. A hidden face never becomes a measured contact.
    basis=np.eye(2)
    source='anchor'
    if len(points)>=3:
        cov=np.cov(points[:,:2].T)
        if np.isfinite(cov).all():
            _,axes=np.linalg.eigh(cov)
            basis=axes.T
            source='surface'
    shape=spec.get('geometry_hypothesis')
    if shape and shape['shape']=='box':
        local=Rotation.from_quat(shape['rotation']).as_matrix()
        order=np.argsort(shape['size'])
        dirs=[local[:2,i] for i in order if np.linalg.norm(local[:2,i])>.5]
        if dirs:
            y=dirs[0]/np.linalg.norm(dirs[0])
            basis=[y,[-y[1],y[0]]]
            source='checked_shape'
    for v in basis:
        for sign in (-1,1):
            jaw=sign*np.r_[v,0.]
            down=np.array([0.,0.,-1.])
            axis=np.cross(down,jaw)
            for angle in (0.,np.pi/12,-np.pi/12):
                # Tilt in the plane orthogonal to the jaw axis.
                rot=Rotation.from_rotvec(angle*jaw)*Rotation.from_matrix(np.stack([down,jaw,axis],axis=1))
                yield source,np.roll(rot.as_quat(),1).tolist()

def limits(m,arm,name,preview):
    report=preview.get('pinch_review',{}).get(arm,{})
    survey=report.get('survey') or {}
    blocked={'measured_shaft','open_jaws','descent','swept_unknown','proxy_shaft'}
    row=m.get(name)
    missing=bool(row and visibility10.unresolved(m,arm,row) and not
        decision10.wrist_confirmed(arm,row,decision10.site_evidence(m,row,m.features.get(name))))
    return dict(reserved=bool(report.get('reserved_contacts') or report.get('reservation')),
        raised=missing or report.get('gate') in blocked or survey.get('blocked_at') in blocked,
        new_ray=missing,planned_look=bool(preview.get('inspection') and preview.get('hover') is not None))

def allow_view(bounds,current,goal,frame):
    if bounds['raised'] and goal[2]<current[2]-1.e-9:return False
    if bounds['new_ray']:
        if (not frame or not frame.get('in_frame') or not frame.get('distinct_ray')
                or frame.get('coverage',0)<.5 or frame.get('occluder_views')
                or (frame.get('facing') or {}).get('side')=='back'):return False
    return not bounds['reserved']

def _rows(s,arm,name,height,preview=None,*,allow_other=False):
    import jsrua.agent.store as agent9
    if not permitted(s,arm,name):return []
    m=s._m
    q=m.get(name)
    if preview is None:
        preview=workflow.rehearse(s,arm,name,dict(destination=None,height=height),trace=False)
    bounds=limits(m,arm,name,preview)
    if bounds['reserved'] or (bounds['planned_look'] and not allow_other):return []
    h=m.st.arm(arm)
    pos=np.asarray(h.tcp_pos)
    anchor=np.asarray(q['anchor'])
    pts=np.asarray(m.mem.surface(q['id'],m.frames,m.st.step),float).reshape(-1,3)
    spec=s.where(name)
    shape=spec.get('geometry_hypothesis')
    high=q['center'][2]+q['size'][2]/2
    if len(pts):high=max(high,pts[:,2].max())
    if shape:high=max(high,shape['position'][2]+np.linalg.norm(shape['size'])/2)
    # Stage over the selected evidence. Only use the fitted centre for a
    # whole object. Keep the original part site for every explicit part.
    goal=anchor.copy()
    goal[2]=max(high,anchor[2])+height+2*q['sigma']
    if shape and spec['role']=='object':
        goal[:2]=shape['position'][:2]
    if bounds['raised']:goal[2]=max(goal[2],pos[2])
    rows=[]
    directions=list(_axes(q,pts,spec))
    # Fit the *open waypoint* independently of the as-yet unknown touch.
    score=reach10.rank(arm,h,goal,goal,[v for _,v in directions])
    for (source,quat),fit in zip(directions,score,strict=True):
        if not fit['fit']:continue
        if not viewpoint10.separate(m,arm,goal,quat):continue
        key=visibility10.failed_key(m,arm,q,goal,quat)
        if visibility10.failed(m,key):continue
        same=np.linalg.norm(pos-goal)<=reach10.POS
        if same and abs(np.dot(h.tcp_quat,quat))>=np.cos(reach10.ANGLE/2):continue
        if same and not (visibility10.framing(m,arm,q,goal,quat) or {}).get('distinct_ray',False):continue
        c=m.plan(arm,name,(goal-anchor).tolist(),quat=quat)
        if (c.get('status')!='candidate' or c['mode']!='measured' or c['id']!=q['id']
            or c['touch'] or c['load'] or c['judgment']['status']=='infeasible'
            or not np.allclose(c['end'],goal,atol=1e-8,rtol=0)):continue
        frame=visibility10.framing(m,arm,q,goal,quat)
        if not allow_view(bounds,pos,goal,frame):continue
        if bounds['planned_look'] and not (frame and frame['in_frame'] and frame['distinct_ray']
                and not frame.get('occluder_views') and frame['coverage']>=.5):continue
        rows.append(dict(name=name,arm=arm,uid=q['id'],version=q['version'],step=m.st.step,
            revision=s._revision,origin=source,kind='open_stage',contact=False,
            height=height,offset=(goal-anchor).tolist(),tcp=goal.tolist(),eef=c['eef'],
            quat=quat,fit=fit['score'],view=visibility10.preference(frame),
            proxy=c['judgment']['status'],anchor=anchor.tolist()))
    return rows

def dispatch(s,row,steps,fresh):
    """Internal dispatcher for an already revalidated open prefix."""
    m=s._m
    arm,name=row['arm'],row['name']
    m._write(dict(op='action_options',step=m.st.step,name=name,arm=arm,
        options=deepcopy(fresh),chosen=None,origin=row['origin']))
    key=visibility10.failed_key(m,arm,m.get(name),row['tcp'],row['quat'])
    m._write(dict(op='recovery_proposed',step=m.st.step,arm=arm,name=name,chosen=row,
                  index=fresh.index(row),origin=row['origin'],steps=steps))
    # The previous camera centre only counts if the site projected into
    # a calibrated wrist. Never register a simulated endpoint as observed.
    before=None
    try:
        xyz,K,E=visibility10._frame(m.frames[arm+'_wrist'])
        if visibility10._sees(row['anchor'],xyz,K,E):
            before=visibility10._eye(E).copy()
    except (TypeError,ValueError,KeyError,AttributeError):
        pass
    result=s.move(arm,name,row['offset'],quat=row['quat'],steps=steps,exact=True)
    if (result.get('completed') and workflow._arrived(m,arm,row['step'])
            and m._feedback.get('executed_steps')==result.get('actions_used')):
        target=m.get(name)
        review=decision10.current_view(m,arm,target,row['uid'],name=name)
        if review['measurement']=='inspect':
            visibility10.remember(m,arm,target,before,review=review)
        # Missing wrist support is advice for open positioning, not a
        # contact grant or a stop for unrelated native actions.
        result['observation']=deepcopy(review)
        m._write(dict(op='stage_observation',arm=arm,step=m.st.step,source_id=row['uid'],
                      name=name,result=review))
    if result.get('primitive_requests') and result.get('actions_used')==0:
        visibility10.note_failure(m,arm,key,m.pipe.report(arm) or {},0)
    m._write(dict(op='recovery_choice',arm=arm,name=name,origin=row['origin'],
        step=row['step'],chosen=row,outcome=result.get('reason'),executed=result.get('actions_used')))
    return result


def section_views(s,arm,name,h,preview,stats):
    """Open viewpoints tied to the missing side of a candidate grasp.

    Reuse the execution planner, never the geometry generator, as arbiter.
    Nothing here enables approach(), close(), or an obstacle exemption.
    """
    import jsrua.planning.candidates as grasp13
    if not permitted(s,arm,name):return []
    m=s._m
    q=m.get(name)
    hand=m.st.arm(arm)
    bounds=limits(m,arm,name,preview)
    if bounds['reserved']:return []
    if viewpoint10.mount(m,arm) is None:
        stats['reason']='unverified wrist mount'
        return []
    proposals=grasp13.stages(m,name,arm,h,raised=bounds['raised'],stats=stats)
    disputed=grasp13.disputed(m,arm,q,preview.get('pinch_review',{}).get(arm,{}))
    if disputed:
        stats['unassigned_pixels']=[[r['camera'],*r['rc']] for r in disputed]
        stats['ownership']='unknown'
    viable=[]
    def reject(key):stats[key]=stats.get(key,0)+1
    for p in proposals:
        goal,quat=p['tcp'],p['quat']
        if (visibility10.failed(m,visibility10.failed_key(m,arm,q,goal,quat))
                or not viewpoint10.separate(m,arm,goal,quat)):
            reject('prior_or_peer');continue
        if np.linalg.norm(np.subtract(hand.tcp_pos,goal))<=reach10.POS and abs(np.dot(hand.tcp_quat,quat))>=np.cos(reach10.ANGLE/2):
            reject('same_pose');continue
        frame=visibility10.framing(m,arm,q,goal,quat)
        if (not allow_view(bounds,hand.tcp_pos,goal,frame) or not frame or
                not frame.get('in_frame') or not frame.get('distinct_ray') or
                frame.get('occluder_views') or frame.get('coverage',0)<.5 or
                (frame.get('facing') or {}).get('side')=='back'):
            reject('view');continue
        fit,=reach10.rank(arm,hand,goal,goal,[quat])
        if not fit['fit']:
            reject('ik');continue
        c=m.plan(arm,name,p['offset'],quat=quat)
        if (c.get('status')!='candidate' or c['mode']!='measured' or c['id']!=q['id']
            or c['touch'] or c['load'] or c['judgment']['status']=='infeasible'
            or not np.allclose(c['end'],goal,atol=1.e-8,rtol=0)):
            reject('path');continue
        viable.append(dict(p,name=name,arm=arm,uid=q['id'],version=q['version'],
            step=m.st.step,revision=s._revision,height=h,anchor=q['anchor'],eef=c['eef'],
            camera=arm+'_wrist',proxy=c['judgment']['status'],fit=fit['score'],
            reason='view two ends of a measured section; opposing contacts still unknown',
            next='recheck both ends in the new view before descent'))
        if len(viable)==(4 if disputed else 2):break
    if disputed and viable:
        first=viable[0]
        viable=grasp13.rank_views(m,arm,q,viable,disputed)[:2]
        stats['view_changed']=viable[0] is not first
        for v in viable:
            if v['evidence']['hypothesis']['review_pixels']:
                v.update(reason='inspect unassigned returns in the proposed jaw sweep',
                         next='compare current wrist depth with target and adjacent surfaces; remeasure before any contact')
    stats['viable']=len(viable)
    return viable
