"""Observation and control share entity ids. No action can inherit contact from a survey."""
from copy import deepcopy
import numpy as np

def surface(s,name):
    import jsrua.perception.surfaces as surfaces
    m=s._m
    if (not name or s._draft or name not in s._live or not m.labels.get(name) or
            m.st.terminated or m.st.truncated):
        return dict(support='uncertain',contact_authorized=False)
    rec=deepcopy(surfaces.describe(m,name))
    if rec.get('uid')!=m.labels[name]:
        return dict(support='uncertain',contact_authorized=False)
    rec['binding']='review' if s._stale(name) else 'registered'
    rec['motion_authorized']=False
    rec['contact_authorized']=False
    rec['current_measurement']=getattr(m,'_measurement_step',m.st.step)==m.st.step
    return rec

def reanchor(s,name,*,uid,step,version,camera,rc):
    """Change only the inspection reference on a verified free body; never transfer a contact."""
    import jsrua.memory.observations as memory9
    import jsrua.memory.evidence as evidence13
    import jsrua.planning.views as decision10
    import jsrua.agent.workflow as workflow
    from binding7 import carry6
    m=s._m
    def reject(reason):
        return dict(ok=False,reason=reason,contact_authorized=False)
    spec=s._live.get(name,{})
    if (not uid or m.labels.get(name)!=uid or spec.get('role')!='object' or spec.get('parent')
        or s._draft or s._stale(name) or name in m.failures or type(step)!=int or type(version)!=int
        or step!=m.st.step or m.st.terminated or m.st.truncated or m.mem._step!=step
        or getattr(m,'_measurement_step',step)!=step or getattr(m,'_paused_program',None)==getattr(m,'_program',-1)):
        return reject('check live free object and current frame')
    t=m.mem._tracks.get(uid)
    if (not t or t.contact or t.ambiguous or t.row.get('state')!='visible'
        or t.row.get('version')!=version or t.row.get('last_seen')!=step
        or any(getattr(m,k,{}) for k in ('lines','_pinch','_await_touch','_close_issues',
                              'touching','commitments','_unconfirmed_loads'))
        or any(m.mem.held(a) or m._bad_receipt(a) or decision10._pending(m,a)
               or m.st.arm(a).gripper<.5 for a in ('left','right'))):
        return reject('stale, ambiguous or reserved')
    if s.where(name).get('xyz') is not None:return reject('site still usable')
    record=surface(s,name)
    if (record.get('support')!='supported' or not record.get('point_paired')
        or not isinstance(camera,str) or camera not in m.frames or type(rc)!=list
        or len(rc)!=2 or not all(type(x)==int for x in rc)
        or record.get('surface_rc',{}).get(camera)!=rc):
        return reject('need an independent current pair on this object')
    frame=m.frames[camera]
    p=frame[0][tuple(rc)].astype(float)
    _,z,u=carry6._project(p,frame)
    unit=min(float(u),float(t.row['sigma'])/3.)
    if (not np.isfinite(unit) or unit<=0 or not carry6.visible(z,0.)
        or memory9._visual_hit(m.st,frame,rc,unit,True)):
        return reject('invalid ray')
    # This edit is staged. A failed optical check leaves identity, geometry and permissions unchanged.
    v=dict(anchor=p.tolist(),color=frame[1][tuple(rc)].astype(float).tolist(),
           camera=camera,rc=list(rc),scale=unit,origin_pitch=float(u),sigma=3*unit,id=uid,status='corroborated')
    c=workflow.shadow(s)
    c._m.features[name]=deepcopy(v)
    q=c._m.get(name)
    rays=evidence13.rays(c._m,q,v)
    if not rays['pairs'] or camera not in rays['views'] or c.where(name).get('xyz') is None:
        return reject('new location did not pass site checks')
    m.features[name]=v
    s._revision+=1
    spec.pop('checked',None)
    spec['revision']=s._revision
    spec['views']={x['camera']:x['rc'] for x in rays['sites']}
    spec['step']=step
    result=dict(ok=True,uid=uid,version=version,step=step,revision=s._revision,
                camera=camera,rc=list(rc),contact_authorized=False,reason='fresh survey site; replan')
    m._write(dict(op='site_reanchored',name=name,**deepcopy(result)))
    return result

def compact(record):
    return {k:record[k] for k in ('uid','step','version','state','support','views','samples',
        'stereo_samples','point_paired','center_m','span_m','point_m','surface_rc',
        'binding','current_measurement','missing','carried','contact_authorized') if k in record}

def feedback(m,arm,method,label,previous):
    """Keep the earliest failing dependency. Pose, possession and visibility are different facts."""
    f=getattr(m,'_feedback',None) or {}
    if f.get('step')!=m.st.step or f.get('arm')!=arm or f.get('method')!=method:return
    uid=m.labels.get(label) if label else None
    row=m.mem.get(uid) if uid else None
    state=(row or {}).get('state')
    action,affects='continue',[]
    if f.get('receipt_error') or f.get('action')=='stop':
        action,affects='stop',['execution']
    elif method in ('move_to','rotate_wrist') and (f.get('executed_steps')==0 or f.get('pose_ok') is False):
        action,affects='revise_path_or_pose',['trajectory']
    elif state=='contradicted':
        action,affects='relocalize',['site','grasp','path_to_site']
    elif method=='release':
        action,affects='check_release',['attachment','placement']
    elif method=='set_gripper' and m.st.arm(arm).gripper<.5 and not m.mem.held(arm):
        action,affects='verify_possession',['contact','carry']
    elif state in ('unknown','occluded'):
        action,affects='inspect_missing_side',['site']
    elif f.get('action') not in (None,'continue'):
        action,affects='inspect_receipt',['execution']
    change=dict(step=m.st.step,arm=arm,method=method,name=label,uid=uid,
                target_source='explicit' if uid else 'native_unattributed',
                previous_version=previous,version=(row or {}).get('version'),
                next=action,review=affects,measured_motion=f.get('executed_steps'),
                reason=f.get('reason'),contact_authorized=False)
    # Retain the requested pose separately from the measured surface.
    # A miss is local to this observation. It never marks the object unreachable.
    if (action=='revise_path_or_pose' and method=='move_to' and uid and row
        and f.get('fresh') is True and f.get('held') is False and not f.get('jaw_change')
        and f.get('pose_ok') is False and type(f.get('executed_steps')) is int
        and f['executed_steps']>0 and f.get('goal_tcp') is not None and f.get('goal_quat') is not None):
        change['missed_pose']=dict(tcp=deepcopy(f['goal_tcp']),quat=deepcopy(f['goal_quat']),
                                   revision=m.interface._revision)
    m._decision_receipt=change
    m._write(dict(op='dependency_review',**deepcopy(change)))

def repeats_miss(s,candidate):
    """Only exclude the same open pose for this arm and tracked object."""
    m=s._m
    last=getattr(m,'_decision_receipt',None) or {}
    pose=last.get('missed_pose')
    if (not pose or candidate.get('contact') is not False or not last.get('uid')
        or pose['revision']!=s._revision or last['step']!=m.st.step
        or any(candidate.get(k)!=last[k] for k in ('step','arm','uid','version'))):
        return False
    # Match the existing path key precision. Quaternion sign is immaterial.
    from jsrua.perception.visibility import _basis
    def key(v):
        return np.round(np.r_[v['tcp'],_basis(v['quat']).ravel()],6)
    return np.array_equal(key(candidate),key(pose))

def lateral(s,name,arm,*,camera,rc,working_tcp,normal,uid,step,version):
    """One-view measured displacement tangent to a caller's plane. Advisory only."""
    m=s._m
    def unknown(reason):
        return dict(status='unknown',reason=reason,arm=arm,motion_authorized=False,contact_authorized=False)
    if arm not in ('left','right') or camera!=arm+'_wrist':return unknown('wrong wrist')
    record=surface(s,name)
    if (not uid or record.get('uid')!=uid or not record.get('current_measurement')
        or type(version)!=int or record.get('version')!=version or type(step)!=int or step!=m.st.step
        or record.get('binding')!='registered' or record.get('support')!='supported'
        or not isinstance(rc,list) or len(rc)!=2 or any(type(x)!=int for x in rc)
        or record.get('surface_rc',{}).get(camera)!=rc):
        return unknown('verify current survey sample, identity and camera')
    from binding7 import carry6
    import jsrua.memory.observations as memory9
    frame=m.frames[camera]
    p=frame[0][tuple(rc)].astype(float)
    _,depth,unit=carry6._project(p,frame)
    if (not carry6.visible(depth,0.) or not np.isfinite(unit) or unit<=0
        or memory9._visual_hit(m.st,frame,rc,unit,True)):
        return unknown('invalid depth or robot')
    w,n=map(np.asarray,(working_tcp,normal))
    if any(x.shape!=(3,) or x.dtype.kind not in 'fiu' or not np.isfinite(x).all() for x in (w,n)) or np.linalg.norm(n)<1.e-8:
        return unknown('invalid work point or plane')
    n=n/np.linalg.norm(n)
    diff=p-w
    return dict(status='estimate',arm=arm,point_m=p.tolist(),plane_normal_hypothesis=n.tolist(),
                tangent_delta_m=(diff-n*(diff@n)).tolist(),pixel_pitch_m=float(unit),
                source=[camera,*rc],step=step,version=version,uid=uid,
                next='verify feature in RGB and preview a new free-space approach; no depth correction',
                motion_authorized=False,contact_authorized=False)
