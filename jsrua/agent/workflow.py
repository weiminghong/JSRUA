"""Operation rehearsal for PyRUA. Inspired by WorldRUA d22db31
rsr/runtime/program.py and primitives/grasps.py. No speculative robot calls.
Only the next observed-state prefix may commit. Later steps are forecasts.
"""
from copy import copy,deepcopy
import numpy as np

def shadow(s):
    """Private planning state. Never run arbitrary policy code twice."""
    from types import SimpleNamespace
    a=s._m
    b=copy(a)
    skip={'_r','pipe','robot_motion','replan','last_plan','_write','interface','_log','_late'}
    # Images are shared read-only, geometry and controller caches are private.
    memo={id(a):b}
    def readonly(x):
        if isinstance(x,np.ndarray):
            view=x.view()
            view.flags.writeable=False
            memo[id(x)]=view
        elif isinstance(x,(tuple,list,dict)):
            for v in (x.values() if isinstance(x,dict) else x):readonly(v)
    readonly(a.frames)
    b.__dict__=deepcopy({k:v for k,v in vars(a).items() if k not in skip},memo)
    c=copy(s)
    c.__dict__=deepcopy({k:v for k,v in vars(s).items() if k!='_m'},memo)
    c._m=b
    b.interface=c
    def forbidden(*args,**kw):raise RuntimeError('motion in rehearsal')
    b._write=lambda event:None
    b._r=SimpleNamespace(move_to=forbidden,set_gripper=forbidden,release=forbidden)
    b.robot_motion=b.replan=forbidden
    b.pipe=SimpleNamespace(blocked=getattr(getattr(a,'pipe',None),'blocked',None))
    return c

def rank_shape(scene,name,row,options):
    # Evidence has priority. Only order existing proposals after the
    # measured two-pad, reach and path tests. Never add a contact.
    s=getattr(scene,'interface',None)
    spec=getattr(s,'_live',{}).get(name,{})
    if (not options or not spec.get('checked') or spec['shape']=='surface'
        or s._draft or tuple(spec['checked'])!=(row['id'],row['version'],scene.st.step)
        or scene.labels.get(name)!=row['id'] or row.get('last_seen')!=scene.st.step):
        return options
    from scipy.spatial.transform import Rotation
    R=Rotation.from_quat(spec['rotation']).inv()
    half=np.asarray(spec['size'])/2
    ranked=[]
    for o in options:
        x=R.apply(np.asarray([v['point'] for v in o['first_contact'].values()])-spec['position'])
        if spec['shape']=='box':d=np.max(abs(x)-half,axis=1)
        elif spec['shape']=='sphere':d=np.linalg.norm(x,axis=1)-half[0]
        else:d=np.maximum(np.linalg.norm(x[:,:2],axis=1)-half[0],abs(x[:,2])-half[2])
        # Preserve the original score inside one measurement tolerance;
        # rank uncorroborated shape agreement below supported alternatives.
        ranked.append((float(np.max(abs(d))),o))
    supported=[o for d,o in ranked if d<=row['sigma']]
    rest=[o for d,o in ranked if d>row['sigma']]
    new=supported+rest
    scene._write(dict(op='workflow_shape',step=scene.st.step,uid=row['id'],name=name,
        evidence=spec['checked'],shape=spec['shape'],supported=len(supported),total=len(options),
        changed=new[0] is not options[0],residuals=[d for d,_ in ranked]))
    return new

def mark(s,arm,name):
    m=s._m
    q=m.get(name)
    return (m.st.step,s._revision,arm,name,q['id'],q['version']) if q else None

def signature(plan):
    p=plan.get('pinch')
    return dict(uid=plan.get('source_id'),arm=plan.get('arm'),hover=plan.get('hover'),
        quat=plan.get('quat'),site=plan.get('site'),contacts=p and p['first_contact'],
        inspection=bool(plan.get('inspection')))

def rehearse(s,arm,name,options,*,trace=False):
    c=shadow(s)
    if trace:
        def log(e):
            if e.get('op')=='pinch_candidates':
                s._m._write(dict(deepcopy(e),rehearsal_only=True))
        c._m._write=log
    return c._m.prepare(name,arm=arm,**dict(options,commit=False))

def _arrived(m,arm,before):
    f=m._feedback or {}
    return bool(m.st.step==before+1 and f.get('step')==m.st.step and f.get('arm')==arm and
        f.get('method')=='move_to' and f.get('action')=='continue' and f.get('fresh') and
        f.get('pose_ok') and not f.get('receipt_error') and (f.get('executed_steps') or 0)>0
        and not m.st.terminated and not m.st.truncated)

def ready(s,arm,name):
    m=s._m
    rec=getattr(m,'_pinch',{}).get(arm)
    return bool(rec and rec['name']==name and rec['step']==m.st.step and
        mark(s,arm,name)==(rec['step'],s._revision,arm,name,rec['id'],rec['version'])
        and s.checkpoint(arm)['action']=='continue' and not s._draft)

def pregrasp(s,arm,name,options,*,adaptive):
    m=s._m
    history=[]
    total=actions=0
    def finish(result,ok=False):
        nonlocal total,actions
        p=deepcopy(result)
        if m.st.terminated or m.st.truncated:
            ok=False
            p['next']='stop'
        if not ok and not p.get('reason'):
            cp=s.checkpoint(arm)
            p['reason']=((cp.get('reason') if cp.get('action')!='continue' else None)
                         or p.get('recheck',{}).get('reason')
                         or p.get('pinch_review',{}).get(arm,{}).get('reason')
                         or 'require fresh evidence')
        if not ok and p.get('next') in ('approach','review_close','carry','prepare',None):
            p['next']='inspect'
        p.update(completed=ok,pregrasp_ready=ok,hold_confirmed=False,adaptive=adaptive,
                 primitive_requests=total,actions_used=actions,workflow=history)
        m._write(dict(op='workflow_result',arm=arm,name=name,step=m.st.step,ready=ok,
                      next=p['next'],requests=total,history=history))
        return p
    # One look for the missing contact side, then solve anew on its receipt.
    # Never continue with a pose computed before inspection.
    for after_look in (False,True):
        stamp=mark(s,arm,name)
        if not stamp or s._draft or m.st.terminated or m.st.truncated:
            return finish(dict(reason='expired world'))
        preview=rehearse(s,arm,name,options)
        if not preview.get('pinch') and preview.get('hover') is not None:
            import jsrua.planning.alternatives as alternatives
            bounds=alternatives.limits(m,arm,name,preview)
            q=m.get(name)
            frame=None
            if bounds['new_ray'] and q and preview.get('quat') is not None:
                import jsrua.perception.visibility as visibility10
                frame=visibility10.framing(m,arm,q,preview['hover'],preview['quat'])
            if not alternatives.allow_view(bounds,m.st.arm(arm).tcp_pos,preview['hover'],frame):
                m._write(dict(op='workflow_deferred',arm=arm,name=name,step=m.st.step,
                              reason='unresolved view or path',limits=bounds))
                return finish(dict(reason='need a different unobstructed view',planning_miss=True))
        selected=getattr(m,'_selected_pregrasp',None)
        if selected is not None:
            import jsrua.planning.decisions as decisions
            cur,_=decisions._direct(s,name,arm,options['height'],preview)
            import jsrua.agent.store as agent9
            if not decisions._same(agent9.clean(cur),selected):
                return finish(dict(reason='selected pregrasp expired',planning_miss=True))
        pose=signature(preview)
        kind='hover' if preview.get('pinch') else 'look' if preview.get('inspection') else 'stage'
        item=dict(stamp=stamp,kind=kind,forecast=['approach','audit_close'] if kind=='hover' else ['remeasure'],
                  motion_completed=False,after_look=after_look)
        history.append(item)
        m._write(dict(op='workflow_preview',step=stamp[0],name=name,arm=arm,kind=kind,
                      pose=pose,forecast=item['forecast'],after_look=after_look))
        if stamp!=mark(s,arm,name) or s._draft:
            return finish(dict(reason='scene changed after rehearsal'))
        if after_look and (kind!='hover' or s.checkpoint(arm)['action']!='continue'):
            return finish(dict(reason='no checked hover on fresh data',recheck=recheck))
        # A plan without a feasible prefix produces no command.
        if pose['hover'] is None:
            m._write(dict(op='workflow_deferred',step=m.st.step,name=name,arm=arm,
                          reason=preview.get('reason')))
            return finish(dict(preview,planning_miss=True))
        if preview.get('reason')=='already_at_hover':
            return finish(dict(preview,planning_miss=True),preview.get('next')=='approach' and ready(s,arm,name))
        m._expected_prefix=deepcopy(pose)
        try:
            result=m.prepare(name,arm=arm,**dict(options,commit=True))
        finally:
            del m._expected_prefix
        total+=result.get('primitive_requests') or 0
        used=result.get('actions_used',0 if not result.get('primitive_requests') else None)
        actions=None if actions is None or used is None else actions+used
        item['motion_completed']=bool(result.get('completed'))
        if after_look:result['recheck']=recheck
        if not item['motion_completed'] or not _arrived(m,arm,stamp[0]):
            return finish(result)
        if kind=='hover':
            return finish(result,result.get('next')=='approach' and ready(s,arm,name))
        survey=result.get('pinch_review',{}).get(arm,{}).get('survey') or {}
        if after_look or result.get('next')!='inspect' or survey.get('movement')!='camera':
            return finish(result)
        s._after_view(result,arm,name,options.get('destination'),options['height'],stamp[0])
        recheck=result['recheck']
        if recheck['next']!='prepare':return finish(result)
        if not mark(s,arm,name) or mark(s,arm,name)[4:]!=(stamp[4],recheck['version']):
            return finish(dict(reason='recheck expired'))
    raise AssertionError('invalid workflow')

def pick(s,arm,name,destination,steps,close_steps,commit):
    """Only an explicit pick can request descent and closure. A held item
    still requires an independent observation before transport."""
    m=s._m
    # No automatic closure from a hypothesis. Compare open endpoints
    # even when strict contact generation has no usable pair.
    import jsrua.planning.alternatives as alternatives
    if type(commit)!=bool or type(steps)!=int or steps<=0 or arm not in alternatives.decision10.ARMS:
        raise ValueError('arm, steps or commit')
    from jsrua.planning.decisions import peer_conflict
    if m.st.terminated or m.st.truncated:
        return dict(completed=False,next='stop',hold_confirmed=False,primitive_requests=0)
    if reason:=peer_conflict(m,name,arm):
        return dict(completed=False,next='inspect',reason=reason,planning_miss=True,forecast=['review'],
                    primitive_requests=0,hold_confirmed=False)
    if destination is None and alternatives.permitted(s,arm,name):
        preview=rehearse(s,arm,name,dict(destination=None,height=.08,steps=steps),trace=True)
        import jsrua.planning.decisions as decisions
        rows,why=decisions.candidates(s,name,arm,.08,preview)
        m._write(dict(op='action_options',step=m.st.step,name=name,arm=arm,
                     options=deepcopy(rows),chosen=None,origin='selection'))
        choice=rows[0] if rows and rows[0]['kind'] in ('inspect','open_stage') else None
        if choice and (preview.get('pinch') or (preview.get('inspection') and
                        choice['origin']!='inspect')):
            # A refused primary proposal is not authorization to substitute
            # a different operation. Return the alternatives for selection.
            return dict(completed=False,next='inspect',reason='choose a new checked prefix',
                        forecast=['review'],options=rows,primitive_requests=0,
                        hold_confirmed=False,planning_miss=True,preview=preview)
        m._write(dict(op='option_comparison',step=m.st.step,name=name,arm=arm,
            default=signature(preview),selected=choice,commit=commit,
            reason=choice['kind'] if choice else why or 'pregrasp'))
        if choice:
            if not commit:
                return dict(completed=False,forecast=[choice['kind'],'measure'],option=choice,
                            preview=preview,primitive_requests=0,hold_confirmed=False)
            before=m.st.step
            moved=s.execute(choice,steps=steps)
            arrived=bool(moved.get('completed') and _arrived(m,arm,before))
            live=(arrived and alternatives.permitted(s,arm,name) and m.get(name)['id']==choice['uid']
                  and s.checkpoint(arm)['action']=='continue')
            code='stop' if m.st.terminated or m.st.truncated else ('measure' if live else moved.get('next','inspect'))
            item=dict(completed=False,next=code,hold_confirmed=False,staged=arrived,
                      primitive_requests=moved.get('primitive_requests',0),
                      actions_used=moved.get('actions_used'),stages=[moved],
                      reason='open endpoint only; remeasure before contact' if live else
                             moved.get('reason','recheck current view and binding'))
            if live:
                # Replan from the receipt, never dispatch a pre-view touch.
                fresh=rehearse(s,arm,name,dict(destination=None,height=.08,steps=steps))
                item.update(anchor=s.where(name).get('xyz'),grasp_proposed=bool(fresh.get('pinch')),
                     evidence=fresh.get('pinch_review',{}).get(arm,{}).get('reason'),
                     next='prepare' if fresh.get('pinch') else 'measure')
            m._write(dict(op='workflow_pick',name=name,arm=arm,step=m.st.step,
                          next=item['next'],requests=item['primitive_requests'],origin=choice['kind']))
            return item
        if not rows and (preview.get('pinch') or preview.get('inspection')):
            return dict(completed=False,next='inspect',forecast=['review'],reason=why,
                        preview=preview,primitive_requests=0,planning_miss=True,hold_confirmed=False)
    p=s.prepare(arm,name,destination,steps=steps,commit=commit)
    if not commit:
        forecast=(['approach','audit_close'] if p.get('pinch') else
                  ['inspect','remeasure'] if p.get('inspection') and p.get('hover') is not None else
                  ['open_stage','remeasure'] if p.get('hover') is not None else ['review'])
        return dict(completed=False,forecast=forecast,
                    preview=p,primitive_requests=0,hold_confirmed=False)
    trace=[p]
    def end(reason):
        item=dict(completed=False,next=reason,hold_confirmed=False,
            primitive_requests=sum(x.get('primitive_requests') or 0 for x in trace),
            actions_used=(None if any(x.get('actions_used',0 if not x.get('primitive_requests') else None) is None
                                      for x in trace) else sum(x.get('actions_used',0) for x in trace)),
            stages=trace,step=m.st.step)
        if m.st.terminated or m.st.truncated:item['next']='stop'
        m._write(dict(op='workflow_pick',name=name,arm=arm,step=m.st.step,
                      next=item['next'],requests=item['primitive_requests']))
        if len(trace)==1 and p.get('retryable') and not item['primitive_requests']:
            item['retryable']=True
        return item
    if not p.get('pregrasp_ready') or not ready(s,arm,name):return end('inspect')
    before=m.st.step
    d=s.approach(arm,name,steps=steps)
    trace.append(d)
    if (not d.get('completed') or d.get('next')!='review_close' or
        not _arrived(m,arm,before) or s.checkpoint(arm)['action']!='continue'):
        return end('inspect')
    target=mark(s,arm,name)
    review=m._jaw_review(arm,name,close_steps)
    trace.append(dict(review=review))
    if (review.get('action')!='review_close' or not target or target!=mark(s,arm,name)
            or (review.get('uid'),review.get('version'))!=target[4:]):
        return end('inspect')
    out=s._request(arm,name,dict(close=name,steps=close_steps))
    trace.append(out)
    return end('verify_load' if out.get('completed') else 'inspect')
