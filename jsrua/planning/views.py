"""A single state -> options -> choose -> measure loop for native program mode.

All inputs are publicly observable. The pose scores are proposals for the
native planner, not collision certificates. No labels from the simulator.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
import jsrua.planning.reach as reach10
import jsrua.perception.visibility as visibility10
import jsrua.planning.viewpoint as viewpoint10
import jsrua.perception.sight as sight10
import jsrua.perception.sections as sections10
from binding7 import clip
from binding7.routine import ARMS, CAMERAS

def views(scene,xyz):
    """Where could a new measurement come from? Never call projection a sighting."""
    results=[]
    for cam in CAMERAS:
        if cam not in scene.frames:continue
        xyzmap,_,K,E=scene.frames[cam]
        v=E[:,:3]@np.asarray(xyz,float)+E[:,3]
        if not clip.visible(v[2],0.):continue
        u=K@v
        c,r=map(int,np.rint(u[:2]/u[2]))
        if not (0<=r<xyzmap.shape[0] and 0<=c<xyzmap.shape[1]):continue
        observed=xyzmap[r,c]
        if not np.isfinite(observed).all() or not observed.any():continue
        z=float(E[2,:3]@observed+E[2,3])
        if not clip.visible(z,0.):continue
        results.append(dict(camera=cam,rc=[r,c],predicted_only=True,depth_gap_mm=round(1000*(z-v[2]),1)))
    return sorted(results,key=lambda x:abs(x['depth_gap_mm']))

def axes(quat):
    """Parallel jaws have symmetric pregrasp poses around local +X."""
    rot=Rotation.from_quat(np.roll(quat,-1)).as_matrix()
    return [np.roll(Rotation.from_matrix(rot@np.diag([1,s,s])).as_quat(),1).tolist()
            for s in (1.,-1.)]

def proposals(hand,arm,quat,hover,site,destination=None):
    qs=axes(quat)
    picks=reach10.rank(arm,hand,hover,site,qs)
    places=None
    if destination is not None:
        # Only a nominal transfer estimate. Fit again with measured payload.
        places=reach10.rank(arm,hand,destination+(np.asarray(hover)-site),destination,qs)
    return [dict(quat=q,source=p,destination=g,
            fit=p['fit'] and (g is None or g['fit']),
            score=min(p['score'],g['score']) if g else p['score']) for q,p,g in
            zip(qs,picks,places or [None]*len(qs),strict=True)]

def orient(scene,c,arm,q,orientation,dst=None):
    if orientation=='already_down':
        c['quat']=list(scene.st.arm(arm).tcp_quat)
    elif not orientation.startswith('overhead_'):return
    site=np.asarray(c['origin'])
    pairs=proposals(scene.st.arm(arm),arm,c['quat'],c['end'],site,dst)
    pairs.sort(key=lambda x:(x['fit'],x['score']),reverse=True)
    c['pairs']=pairs
    set_pose(scene,c,arm,0)

def set_pose(scene,c,arm,index):
    from jsrua.agent.store import eef
    candidate=c['pairs'][index]
    if 'view' in candidate:c['view']=candidate['view']
    if 'framing' in candidate:c['framing']=candidate['framing']
    c.update(quat=candidate['quat'],eef=eef(scene.st.arm(arm),c['end'],candidate['quat']),
             variant=index,pose_fit=candidate['fit'],pose_score=candidate['score'])

def priority(c):
    # Only rank choices the policy has explicitly admitted.
    return (c['judgment']['status']=='infeasible',c.get('pose_fit') is not True,
            c['judgment']['status']!='feasible',visibility10.preference(c.get('framing')),
            -c.get('pose_score',0.))


def route_view(scene,arm,name,options,default):
    """Only refine a free roll in an already authorised overhead waypoint.

    Caller-specified TCP, object, arm, time and approach axis stay fixed.
    Compare two nominally feasible rolls after priority, never recommend a
    route by adding a waypoint or inheriting someone else's permissions.
    """
    if default is None or len(options)!=2 or default not in (0,1) or not scene.frames:
        return default,None
    order=(default,1-default)
    x,y=(options[i] for i in order)
    st=scene.st
    if (st.terminated or st.truncated or name=='tcp' or name not in scene.labels
        or name in scene.features or _pending(scene,arm)
        or scene.intent.get(name,{}).get('role','object')!='object'
        or scene.lines.get(arm) or scene.mem.held(arm) or st.arm(arm).gripper<.5
        or getattr(scene,'_close_issues',{}).get(arm)):
        return default,None
    row=_current(scene,name,arm)
    if not row or viewpoint10.mount(scene,arm) is None:return default,None
    if (x.get('feature') not in ('center','anchor','upper') or
        any(v.get('status')!='candidate' or not v.get('pose_fit') or not v.get('pairs')
            or v.get('mode')!='measured' or v.get('step')!=st.step
            or v.get('name')!=name or v.get('id')!=row['id']
            or v.get('delta')!=x.get('delta') or v.get('feature')!=x.get('feature')
            or v.get('end')!=x.get('end') or v.get('origin')!=x.get('origin')
            or v.get('load') or v.get('touch') or v.get('seat') or v.get('destination_id')
            or v.get('judgment',{}).get('status')!='feasible' or not v.get('framing')
            or not str(v.get('orientation','')).startswith('overhead_')
            or not viewpoint10.separate(scene,arm,v['end'],v['quat']) for v in (x,y))):
        return default,None
    # A visually useful alternative must not lose a well supported measured
    # target contour, even if a nearby surface appears better resolved.
    ranked=sight10.compare(scene,arm,row,x['end'],[x['quat'],y['quat']],
                           frames=[x['framing'],y['framing']])
    candidate=ranked.get('preferred')==1 and bool(ranked.get('gain'))
    review=dict(primary=default,subject=row['id'],step=st.step,
                predicted=True,local_view=ranked,selection='keep')
    if candidate:
        edge=edge_probe(scene,name,arm)
        if edge:
            guard=sight10.preserve_section(scene,arm,x['end'],[x['quat'],y['quat']],edge)
            review['edge']=guard
            if not guard['preserved']:return default,review
        review['selection']='same_tcp_local_view'
        return order[1],review
    return default,review

def _pending(scene,arm):
    # A transport error can occur after submission. Allow a fresh observation
    # to clear ambiguity, never retry automatically on the old measurement.
    return arm in getattr(scene,'_unanswered_hover',{}) or arm in getattr(scene,'_submitting_hover',set())


def edge_probe(scene,name,arm):
    if (not scene.frames or name in getattr(scene,'failures',{}) or
            scene.intent.get(name,{}).get('role','object') not in ('object','part') or
            not scene.bindarm(name,arm) or scene.st.arm(arm).gripper<.5 or scene.mem.held(arm)):
        return
    q=scene.get(name)
    if not q:return
    return sections10.watch(scene,q,arm,part=scene.features.get(name))



def _inspect_section(scene,source,arm,c):
    """Additional observation roll/aim only. No change to the selected TCP."""
    inspect=c.get('inspection')
    row=_current(scene,source,arm)
    if (not row or not inspect or not inspect.get('inspect') or not scene.frames
        or scene.st.step!=0 or c.get('orientation')=='observe_only'
        or not c.get('pose_fit') or c.get('touch') or c.get('load') or c.get('seat')
        or c.get('destination_id') or c.get('feature')!='anchor' or c['id']!=row['id']
        or c['end'][2]<scene.st.arm(arm).tcp_pos[2]-1.e-9
        or c.get('judgment',{}).get('status')=='infeasible'):
        return c
    record=edge_probe(scene,source,arm)
    if not record:return c
    delta=sections10.refine(scene,arm,row,record,c)
    if not delta:return c
    q=delta['orientation']
    goal=c['end']
    original=c['quat']
    proof=deepcopy(delta['evidence'])
    if (proof['arm']!=arm or proof['step']!=scene.st.step or proof['uid']!=row['id']
        or proof['version']!=row['version'] or not proof['inspect_only'] or not proof['predicted_only']
        or not proof['requires_new_observation'] or proof['contact_authorized'] or proof['descent_authorized']
        or proof['ownership']!='unknown' or proof['new_pixels']<=0
        or visibility10.failed(scene,visibility10.failed_key(scene,arm,row,goal,q))
        or not viewpoint10.separate(scene,arm,goal,q)):return c
    rechecked=scene.plan(arm,source,np.subtract(goal,c['origin']).tolist(),
                         feature='anchor',quat=q)
    if (rechecked['status']!='candidate' or rechecked['mode']!='measured'
        or rechecked.get('id')!=c['id'] or rechecked.get('step')!=scene.st.step
        or rechecked.get('touch') or rechecked.get('load')
        or rechecked['judgment']['status']=='infeasible'
        or not np.allclose(rechecked['end'],goal,rtol=0,atol=1.e-9)):return c
    frame=visibility10.framing(scene,arm,row,goal,q,evidence=c['site_evidence'])
    if (not frame or not frame['in_frame'] or not frame['distinct_ray']
        or frame['occluder_views'] or frame['coverage']<.5
        or (frame.get('facing') or {}).get('side')=='back'):return c
    # Do not inherit old projected pixels, old roll-specific gains or grip IK.
    info=dict(inspect=True,reason='section_view',predicted_only=True,
              contact_authorized=False,descent_authorized=False,requires_new_observation=True,
              eye_goal=frame['eye'],eye_before=inspect.get('eye_before'),hover=goal,
              anchor_in_frame=frame['in_frame'],coverage=frame['coverage'],
              previous_quat=original,section_refinement=proof)
    rechecked.update(orientation='section_view',framing=frame,inspection=info,
                     site_evidence=c['site_evidence'],end=goal)
    return rechecked

def _offer(scene,name,answer):
    """A detached short proposal receipt. A digest is not motion authority."""
    import hashlib,json
    from jsrua.agent.store import clean
    camera=answer.get('inspection')
    if not camera or not camera.get('inspect') or answer.get('reason')=='already_at_hover':return None
    arm=answer['arm']
    q=_current(scene,name,arm)
    if q is None or q['id']!=answer['source_id']:return None
    local=camera.get('local_view',{})
    role=scene.intent.get(name,{})
    if role.get('role','object') not in ('object','part'):return None
    trace=dict(step=scene.st.step,label=name,role=role,arm=arm,id=q['id'],version=q['version'],
               anchor=q['anchor'],eye=camera,pose=[answer['hover'],answer['quat']],edge=answer.get('edge_check'),
               current=visibility10._context(scene,arm,q,physical=True))
    key=hashlib.sha256(json.dumps(clean(trace),sort_keys=True,allow_nan=False).encode()).hexdigest()
    if key in getattr(scene,'_used_camera_offers',set()) or _pending(scene,arm):return None
    return dict(reason=camera['reason'],arm=arm,id=q['id'],version=q['version'],step=scene.st.step,
                hover=np.round(answer['hover'],5).tolist(),check=local.get('gain',[]),
                clearance='requires path check',on_arrival='remeasure',proposal=key,
                **({'edge_check':answer['edge_check']} if 'edge_check' in answer else {}))


def camera_advice(scene,name,arm):
    if not scene.frames or name not in scene.labels or not _current(scene,name,arm):return None
    if (scene.st.arm(arm).gripper<.5 or scene.lines.get(arm) or scene.mem.held(arm) or
            scene.intent.get(name,{}).get('role','object') not in ('object','part')):return None
    return _offer(scene,name,prepare(scene,name,arm=arm,commit=False))


def prepare(scene,source,destination=None,*,arm=None,feature='anchor',height=.08,commit=False,steps=25,proposal=None):
    """Authorizes at most an open pregrasp hover. No grasp or release."""
    if type(commit)!=bool:raise ValueError('commit must be bool')
    if commit:
        steps=int(steps)
        if steps<=0:raise ValueError('positive step count required')
    if arm is not None and arm not in ARMS:raise ValueError('arm')
    if not np.isfinite(height) or height<=0:raise ValueError('positive height required')
    if scene.st.terminated or scene.st.truncated:return dict(completed=False,next='stop',reason='terminal')
    if proposal is not None:
        stale=dict(completed=False,reason='review current camera proposal',next='inspect',
                   primitive_requests=0,completed_stages=0,actions_used=0)
        if (type(proposal)!=str or not proposal or arm is None or feature!='anchor'
            or destination is not None or height!=.08):return stale
    rows=[]
    initial={}
    review={}
    for a in (ARMS if arm is None else (arm,)):
        if _pending(scene,a):
            why='unconfirmed previous hover, require fresh observation'
            initial[a]=dict(status='inspect',reason=why)
            rows.append(dict(arm=a,option=initial[a],pick=None))
            review[a]=dict(status='inspect',step=scene.st.step,reason=why)
            continue
        c=scene.plan(a,source,[0.,0.,height],feature=feature,approach='top',destination=destination)
        initial[a]=c
        # Whole objects can offer a measured two-pad grip independently of
        # their representative pixel. A selected part must be seen itself.
        pick=None
        if (feature=='anchor' and c['status']=='candidate' and 'pairs' in c and scene.frames and
                ((c.get('verified') and (source not in scene.features or c['site_evidence']['stereo']))
                 or _body_support(scene,source,c))):
            pick=_potential(scene,source,a,c,destination,height,review)
        if a not in review:
            reason=(c.get('reason') or ('check selected part in two current views' if
                    _selected_part(scene,source) else 'check current surface, reach and open hand'))
            review[a]=dict(step=scene.st.step,status='not_tested',reason=reason,sampled=0)
            if c.get('anchor_review'):review[a]['anchor_review']=deepcopy(c['anchor_review'])
        if not pick and review[a].get('reserved_contacts'):
            # A measured clash with the other arm is not missing camera
            # evidence. No automatic view motion to the disputed grasp.
            why='other arm reserves a contact, review the selected parts'
            initial[a]=dict(status='inspect',reason=why)
            rows.append(dict(arm=a,option=initial[a],pick=None))
            continue
        if not pick:c=_arm_view(scene,a,c,source,feature,destination,height)
        if not pick and c.get('pairs') and not c.get('inspection'):
            # Don't select a blocked hand when a different hand is still available.
            q=scene.get(source)
            eligible=[]
            for j,b in enumerate(c['pairs']):
                k=visibility10.failed_key(scene,a,q,c['end'],b['quat'])
                if (b['fit'] and not visibility10.failed(scene,k)
                    and viewpoint10.separate(scene,a,c['end'],b['quat'])):
                    option=deepcopy(c)
                    set_pose(scene,option,a,j)
                    eligible.append(option)
            if eligible:c=min(eligible,key=priority)
            elif any(b['fit'] for b in c['pairs']):
                c=dict(status='inspect',reason='unchanged failed pose or other hand at endpoint; inspect or change staging')
        rows.append(dict(arm=a,option=c,pick=pick))
    ok=[x for x in rows if x['option']['status']=='candidate' and x['option'].get('pose_fit')
        and x['option']['judgment']['status']!='infeasible']
    rich=[x for x in rows if x.get('pick')]
    choice=max(rich,key=lambda x:x['pick']['score']) if rich else (
           min(ok,key=lambda x:priority(x['option'])) if ok else None)
    if not choice and feature=='anchor':
        # Only when neither arm can stage the requested pregrasp.
        # Never substitute a camera pose for a grip or a transfer fit.
        fallback=[]
        for r in rows:
            hand=r['arm']
            base=initial[hand]
            if not base.get('pairs') or r['option'].get('reason')=='other hand occupies inspection pose':continue
            # Compare IK at the actual observation height. Destination-only
            # failures cannot turn a transfer into a camera proposal.
            missed=r['option'].get('missed_inspection_ik',False)
            if not missed and any(p['source']['fit'] for p in base['pairs']):continue
            alt=viewpoint10.alternative(scene,hand,source,base)
            if alt:
                r.update(vertical=r['option'],option=alt)
                fallback.append(r)
        if fallback:choice=min(fallback,key=lambda x:priority(x['option']))
    if (choice and not choice.get('pick') and feature=='anchor' and destination is None
            and scene.frames and scene.st.step==0 and choice['option'].get('inspection')):
        choice['option']=_inspect_section(scene,source,choice['arm'],choice['option'])
    # View selection uses speculative contacts *only after* restoring all
    # normal endpoint, reservation and pose checks. No proposed contact can
    # reach _pinch, approach, or a close through this branch.
    if (choice and not choice.get('pick') and feature=='anchor' and
            getattr(scene,'interface',None) is not None and scene.frames and
            not choice['option'].get('touch') and not choice['option'].get('load')):
        a=choice['arm']
        row=_current(scene,source,a)
        if row and not scene.lines.get(a) and not scene.mem.held(a) and scene.st.arm(a).gripper>=.5:
            survey=_survey(scene,source,a,row,review[a],height)
            if survey:
                review[a]['survey']=survey[0]
                opt=choice['option']
                if (not opt.get('inspection') and opt.get('pairs')
                    and opt['end'][2]<scene.st.arm(a).tcp_pos[2]-1.e-9
                    and survey[0]['blocked_at'] in ('measured_shaft','open_jaws','descent')):
                    # A measured obstruction needs a new view, not a blind
                    # reduction of the distance to the same collision.
                    alt=viewpoint10.alternative(scene,a,source,initial[a]) if destination is None else None
                    if alt:
                        choice['option']=alt
                    else:
                        survey[0].update(movement='none')
                        choice['option']=dict(status='inspect',reason='inspect obstruction before lowering')
                        choice=None
                if choice:
                    _focus(scene,a,row,choice['option'],survey)
                    if destination is None:
                        updated=_directed(scene,source,a,row,initial[a],choice['option'],survey)
                        if updated is not None:choice['option']=updated
                if review[a]['status']=='not_tested' and not opt.get('verified'):
                    review[a]['reason']='need an independent view before contact sampling'
    scene._write(dict(op='select_arm',step=scene.st.step,candidates=rows,source=source,destination=destination,
                      commit=commit,pinch_review=deepcopy(review),chosen=choice['arm'] if choice else None))
    if choice is None:
        return dict(completed=False,reason='inspect',next='inspect',primitive_requests=0,
                    actions_used=0,completed_stages=0,pinch_review=review,
                    site_evidence={x['arm']:deepcopy(x['option'].get('site_evidence')) for x in rows},
                    details={x['arm']:x['option'].get('reason','unresolved IK or clearance, inspect or choose side approach') for x in rows})
    a=choice['arm']
    c=choice['option']
    answer=dict(arm=a,site=c['origin'],hover=c['end'],quat=c['quat'],source_id=c['id'],
                decision=compact(c),pinch_review=review,completed=False,next='inspect')
    pick=choice.get('pick')
    if pick:
        op=pick['pinch']
        answer.update(site=op['site'],hover=op['hover'],quat=op['quat'],pinch=deepcopy(op),
                      decision=dict(kind='two_pad_proposal',estimate=op['preview']))
    elif c.get('inspection'):
        answer['inspection']=c['inspection']
    surveying=c.get('orientation')=='observe_only'
    section=c.get('orientation')=='section_view'
    if section:
        answer['decision'].update(kind='section_view',fit=None,inspection_endpoint_fit=True,
                                  grip_fit=None,transfer_fit=None)
    if surveying or (not pick and c.get('inspection') and review[a].get('survey') and not section):
        answer['decision'].update(kind='inspection_only',fit=None,inspection_endpoint_fit=True,
                                  grip_fit=None,transfer_fit=None)
    if not pick and scene.frames:
        check=sections10.brief(edge_probe(scene,source,a))
        if check:answer['edge_check']=check
    if not commit and not pick and scene.frames:
        answer.update(current_view(scene,a,scene.get(source),c['id'],name=source))
        if surveying or section or review[a].get('survey'):answer.update(next='inspect')
    expected=getattr(scene,'_expected_prefix',None)
    if commit and expected is not None:
        from jsrua.agent.workflow import signature
        if signature(answer)!=expected:
            return dict(completed=False,primitive_requests=0,actions_used=0,next='inspect',
                        reason='proposal changed on recheck')
    if proposal is not None:
        offered=_offer(scene,source,answer)
        valid=bool(offered and offered['proposal']==proposal)
        scene._write(dict(op='camera_validation',arm=a,step=scene.st.step,target=source,
                          approved=valid,commit=commit,offer=offered))
        if not valid:return stale
    # An existing hover can be reused only for the original named proposal.
    # Never fake arrival/version or reserve a new arm without a move.
    hand=scene.st.arm(a)
    at_pose=(np.linalg.norm(np.subtract(hand.tcp_pos,answer['hover']))<=reach10.POS and
             abs(np.dot(hand.tcp_quat,answer['quat']))>=np.cos(reach10.ANGLE/2))
    if at_pose:
        if scene.frames:
            answer.update(current_view(scene,a,scene.get(source),c['id'],name=source))
        allowed=bool(pick and _reusable(scene,source,a,pick))
        answer.update(completed=False,reason='already_at_hover',primitive_requests=0,
                      completed_stages=0,actions_used=0,next='approach' if allowed else 'inspect',
                      measured=dict(tcp=list(hand.tcp_pos),quat=list(hand.tcp_quat),step=scene.st.step))
        scene._write(dict(op='reuse_hover',arm=a,uid=c['id'],step=scene.st.step,
                          commit=commit,eligible=allowed,primitive_requests=0))
        return answer
    if commit:
        if surveying:
            prior_view=deepcopy(scene.get(source))
        scene.__dict__.setdefault('_pinch',{}).pop(a,None)
        # Use precisely the scored pose for a view or pinch. No implicit
        # wrist retry that would invalidate the projected evidence.
        if pick or c.get('inspection') or expected is not None:
            delta=pick['delta'] if pick else np.subtract(c['end'],c['origin']).tolist()
            step=dict(at=source,feature=feature,offset=delta,steps=steps,quat=answer['quat'])
        else:
            step=dict(at=source,feature=feature,offset=[0.,0.,height],steps=steps,
                      approach='top',destination=destination)
        # Preserve the key of the actual pose before a zero-step return
        # advances only the request counter. Never blacklist explicit commands.
        generated=bool(pick or c.get('inspection'))
        trial=visibility10.failed_key(scene,a,scene.get(source),answer['hover'],answer['quat']) if generated else None
        # Preserve the declared grasp across view moves, including exceptions
        # and other-arm commands. A hover is never a contact receipt.
        if scene.st.arm(a).gripper>=.5 and not scene.mem.held(a):
            entry=dict(step=scene.st.step,target=source,id=c['id'])
            scene.__dict__.setdefault('_await_touch',{})[a]=entry
            scene._write(dict(op='await_contact',arm=a,**entry))
        if proposal is not None:
            scene.__dict__.setdefault('_used_camera_offers',set()).add(proposal)
        waiting=scene.__dict__.setdefault('_unanswered_hover',{})
        submitted=scene.st.step
        submitting=scene.__dict__.setdefault('_submitting_hover',set())
        submitting.add(a)
        waiting[a]=submitted
        try:
            out=scene.route(a,[step])
        finally:
            submitting.discard(a)
        receipt=scene._feedback or {}
        if (not out.get('primitive_requests') or
                (out.get('actions_used') is not None and not receipt.get('receipt_error'))):
            waiting.pop(a,None)
        if surveying and out['primitive_requests']:
            viewpoint10.remember(scene,a,prior_view)
        if trial and out['primitive_requests']:
            visibility10.note_failure(scene,a,trial,scene.pipe.report(a),out['actions_used'])
        answer['proposed']=dict(quat=list(answer['quat']),hover=list(answer['hover']))
        answer.update(out)
        last=out.get('last_requested')
        if last:
            answer.update(quat=last['quat'],hover=last['hover_or_site'])
        if out.get('actions_used'):
            measured=scene.st.arm(a)
            answer['measured']=dict(tcp=list(measured.tcp_pos),quat=list(measured.tcp_quat),step=scene.st.step)
        if out['completed']:
            if scene.st.terminated or scene.st.truncated:
                answer['next']='stop'
                return answer
            current=scene.get(source)
            if scene.frames:
                checked=current_view(scene,a,current,c['id'],name=source)
                checked.pop('next',None)
                answer.update(checked)
                answer['next']='inspect'
                if c.get('inspection') and current and current['id']==c['id']:
                    scene._remember_view(a,source,answer)
                    visibility10.remember(scene,a,current,c['inspection'].get('eye_before'),review=checked)
            if surveying or section:
                answer.update(next='inspect')
                return answer
            if pick or c.get('inspection'):
                dst=scene.get(destination) if destination else None
                if (dst and dst['id']==c.get('destination_id') and not scene.transfer(a)
                      and _current(scene,source,a) and scene.get(source)['id']==c['id']):
                    scene._remember_transfer(a,source,destination,'proposed','check actual load and support')
                record=_stamp(scene,source,a,pick) if pick else None
                if record:
                    scene._pinch[a]=deepcopy(record)
                    answer['next']='approach'
    return answer

def compact(c):
    j=c.get('judgment',{})
    return dict(orientation=c.get('orientation'),fit=c.get('pose_fit'),proxy=j.get('status'),
        source=c.get('id'),destination=c.get('destination_id'),uncertainty=j.get('reason'))

def first(scene):
    """Before the first model request: useful comparisons, not claimed semantics."""
    out={}
    cameras={}
    for uid,q in scene.world().items():
        if q['state']!='visible':continue
        p=np.asarray(q['anchor'])
        h=max(.08,q['center'][2]+q['size'][2]/2+3*q['sigma']-p[2])
        hover=p+[0.,0.,h]
        fits={}
        unseen={}
        for arm in ARMS:
            c=scene.plan(arm,uid,[0.,0.,h],approach='top')
            if c['status']!='candidate' or 'pairs' not in c:continue
            pre=_arm_view(scene,arm,c,uid,'anchor',None,h)
            if (pre.get('reason')!='other hand occupies inspection pose' and
                  (pre.get('missed_inspection_ik') or not any(b['source']['fit'] for b in c['pairs']))):
                unseen[arm]=c
            fits[arm]=dict(fit=pre.get('pose_fit',False),score=pre.get('pose_score',0.),proxy=c['judgment']['status'],
                  look=pre.get('inspection',{}).get('hover',[None]*3)[2])
        good=[a for a,f in fits.items() if f['fit']]
        if not good:
            for arm,c in unseen.items():
                hint=viewpoint10.alternative(scene,arm,uid,c,initial_only=True)
                if hint:cameras.setdefault(uid,{})[arm]=hint
        site=site_evidence(scene,q)
        more=[(v['camera'],*v['rc']) for v in site['sites'] if v['camera']!=q['camera']]
        out[uid]=dict(arms=sorted(good,key=lambda a:-fits[a]['score']),height=round(float(h),4),
            inspect_z={a:round(fits[a]['look'],4) for a in good if fits[a]['look'] is not None},
            check=more[:1],anchor_views=site['views'],stereo=site['stereo'],part='upper_patch' if q.get('upper_face') else 'visible_patch')
        # A raised unassigned optical feature can guide the very first
        # question. Do not assign a hand, destination, or part to it.
        if not site['stereo']:
            edge=sections10.probe(scene,scene.get(uid),ARMS[0])
            if edge:out[uid]['edge_check']=dict(camera=edge['camera'],rc=edge['rc'],
                        ownership='unknown',inspect_only=True)
    for uid,options in cameras.items():
        out[uid]['survey']=sorted(options)
    scene._write(dict(op='pre_control',step=scene.st.step,sites=out,inspection_candidates=cameras))
    return ('# arms = nominal vertical IK, [] = unresolved. inspect_z = optional wrist view height.\n'
            '# survey lists other possible observation arms only. Match RGB then bind and recheck w.prepare(...,commit=False). No contact inferred.\npregrasp='+repr(out)+'\n')

def site_token(scene,name):
    if not name or name=='tcp':return None
    v=scene.get(name)
    if not v:return None
    # Tokens identify a selected site for staleness checks only. Exposing
    # the previous coordinate here would bypass the measurement API.
    import hashlib
    fingerprint=hashlib.sha256(np.asarray(v['anchor'],dtype='<f8').tobytes()).hexdigest()
    return dict(id=v['id'],version=v['version'],reference=fingerprint,
                part=bool(name in getattr(scene,'features',{})),state=v['state'],
                failed=name in getattr(scene,'failures',{}))

def current_reason(scene):
    # A cell may move either arm after a refusal, or relabel in the same
    # frame. Keep historical diagnostics out of current pixel suggestions.
    item=getattr(scene,'_reason',None)
    if not item:return item
    name=item.get('target')
    if (item.get('step')!=scene.st.step or
            (name and (not item.get('site') or item['site']!=site_token(scene,name)))):
        return dict(action='refresh',reason='prior decision superseded',
                    prior_step=item.get('step'),step=scene.st.step)
    return item

def feedback(scene,prior,moved):
    now=scene.world()
    names=set(scene.labels.values())
    changes={k:(v['state'],v['version'],v.get('arm')) for k,v in now.items()
             if k in names or prior.get(k)!=v['state']}
    hints={}
    for label,uid in scene.labels.items():
        q=scene.where(label)
        if q['xyz'] is None and uid in now:
            hints[label]=views(scene,scene.get(label)['anchor'])[:2]
    reason=current_reason(scene) or {}
    if reason.get('action')=='inspect' and reason.get('target') and 'check' in reason:
        hints[reason['target']]=reason['check']
    # Distill the latest capabilities and which sites need a new observation.
    active={}
    searches={}
    for name,uid in scene.labels.items():
        card=scene.describe(name)
        active[name]=dict(id=uid,v=card.get('version'),state=card.get('state','unknown'),
                          ops=card['actions'],features=list(card['locations']),
                          scale_mm=card.get('scale_mm'))
        if card.get('anchor_review'):
            v=card['anchor_review']
            active[name]['anchor_review']={k:v[k] for k in ('status','next','inspect_surface') if k in v}
            # Pixels of the occluder are not positive sightings.
            if v.get('foreground'):active[name]['anchor_review']['blocked']=[x['camera'] for x in v['foreground']]
        if card.get('search'):searches[name]=card['search']
        if card.get('layers'):active[name]['upper_patch']=card['layers']['upper_patch']
        site=card.get('selected_site')
        if site:
            active[name].update(site_views=[x['camera'] for x in site['sites']],stereo=site['stereo'])
    relations={}
    for a in ARMS:
        goal=scene.requested.get(a) or getattr(scene,'goal_hints',{}).get(a)
        if not goal or goal not in active:continue
        item=scene.mem.held(a)
        if item:
            src=item['id']
            relations[a]=dict(source=src,goal=goal,relation=scene.relation(src,goal)
                              if scene.where(goal)['xyz'] is not None else dict(status='unknown'))
    last=getattr(scene,'_feedback',None)
    observed=bool(moved and (not last or last.get('step')!=scene.st.step or last.get('fresh')))
    return dict(step=scene.st.step,changed=changes,inspect_pixels=hints,
                **({'search':searches} if searches else {}),
                objects=active,transfer=relations,
                placements={a:scene.placement(a) for a in getattr(scene,"_placements",{})},
                intents={a:scene.transfer(a) for a in getattr(scene,"_transfers",{})},
                surface_motion={a:r for a in ARMS if hasattr(scene,"motion_evidence") and (r:=scene.motion_evidence(a))},
                alerts=scene.alerts(),
                fresh_frame=observed,last_decision=current_reason(scene),
                hands={a:scene.carry_state(a)['status'] for a in ARMS})


def _arm_view(scene,arm,c,source,feature,destination,height):
    """Automatic hover only. Replan the new height, never just edit the command."""
    import jsrua.perception.visibility as visibility10
    if c['status']!='candidate' or not c.get('pairs'):return c
    row=scene.get(source)
    if not row or not scene.frames:return c
    possible=[]
    tested=[]
    for branch in c['pairs']:
        info=branch.get('view') or visibility10.preview(scene,arm,row,c['end'],branch['quat'],
                    evidence=site_evidence(scene,row,scene.features.get(source)))
        if not info['limited']:
            # Two other cameras may agree while the working wrist stays
            # occluded. Do not spend another automatic hover in that ray.
            prior=visibility10.unresolved(scene,arm,row)
            if not prior or wrist_confirmed(arm,row,c['site_evidence']):return c
            # A stereo update must not turn a previously raised wrist
            # inspection into an automatic descent. Existing measured sites
            # can still be reviewed for contact through the separate branch.
            if c['end'][2]<scene.st.arm(arm).tcp_pos[2]-1.e-9:continue
            frame=branch.get('framing')
            if (not branch['fit'] or not frame or not frame['in_frame']
                    or not frame['distinct_ray'] or frame['coverage']<.5
                    or (frame.get('facing') or {}).get('side')=='back'):continue
            if visibility10.failed(scene,visibility10.failed_key(scene,arm,row,c['end'],branch['quat'])):continue
            option=deepcopy(c)
            set_pose(scene,option,arm,next(j for j,b in enumerate(c['pairs']) if b is branch))
            option['inspection']=dict(info,inspect=True,reason='working_wrist_still_unverified',
                                      eye_goal=frame['eye'],coverage=frame['coverage'])
            possible.append(option)
            continue
        if not info['inspect']:continue
        if visibility10.failed(scene,visibility10.failed_key(scene,arm,row,info['hover'],branch['quat'])):continue
        changed=scene.plan(arm,source,[0.,0.,float(info['hover'][2]-c['origin'][2])],
                          feature=feature,approach='top',destination=destination)
        if changed['status']!='candidate' or changed['judgment']['status']=='infeasible':continue
        for j,p in enumerate(changed.get('pairs',[])):
            if abs(float(np.dot(p['quat'],branch['quat'])))<=1.-1.e-8:continue
            tested.append(p['source']['fit'])
            if p['fit']:
                set_pose(scene,changed,arm,j)
                changed['inspection']=info
                possible.append(changed)
                break
    before_filter=len(possible)
    possible=[x for x in possible if viewpoint10.separate(scene,arm,x['end'],x['quat'])]
    if before_filter and not possible:
        return dict(status='inspect',reason='other hand occupies inspection pose',
                    site_evidence=c.get('site_evidence'))
    if possible:
        choices=sorted(possible,key=priority)
        if (len(choices)==2 and feature=='anchor' and
                np.allclose(choices[0]['end'],choices[1]['end'],atol=1.e-7,rtol=0)):
            quats=[x['quat'] for x in choices]
            audit=sight10.compare(scene,arm,row,choices[0]['end'],quats,
                                  frames=[x.get('framing') for x in choices])
            selected=choices[audit['preferred']]
            # An unresolved surface can inform a camera roll, never identity.
            selected['inspection']=dict(selected['inspection'],local_view=audit)
            return selected
        return choices[0]
    return dict(status='inspect',reason='no useful wrist view at a verified height',
                missed_inspection_ik=bool(tested and not any(tested)),
                site_evidence=c.get('site_evidence'))

def _usable_cloud(scene):
    raw=np.concatenate([x[0].reshape(-1,3) for x in scene.frames.values()])
    return raw[np.isfinite(raw).all(axis=1)&(raw!=0.).any(axis=1)]

def upper_patch(track,points):
    """Visible vertical layers for overhead proposals, never an obstacle or a label.

    The registered upper band is defined on a *measured* patch with multiple
    noncollinear points, not by the corners of the proxy. A lower patch can
    still establish object visibility. It cannot witness the upper one.
    """
    from binding7 import carry6 as rgbd
    if not track or not getattr(track,'surface_samples',()) or track.contact:return {}
    x=track.surface_samples[0]
    sigma=float(track.row['sigma'])
    if (len(x)<6 or not np.isfinite(x).all() or not 0<sigma<np.inf or
            np.ptp(x[:,2])<=2*sigma):return {}
    # Compare just the topmost coherent measured band. Ignore a lone
    # high point or collinear fringe and do not extrapolate into a hole.
    top=x[x[:,2]>=x[:,2].max()-sigma]
    if len(top)<4 or not rgbd._span(top,track.unit):return {}
    from scipy.spatial import cKDTree
    pts=np.asarray(points,float).reshape(-1,3)
    measured=pts[cKDTree(top).query(pts)[0]<=sigma] if len(pts) else pts
    state=('seen' if len(measured)>=4 and rgbd._span(measured,track.unit)
           else 'sparse' if len(measured) else 'unseen')
    return dict(upper_patch=state,upper_samples=len(measured),
                upper_registered=len(top),two_view_points=len(pts))

def _contact_radius(scene,source,row):
    # Body geometry uncertainty is not permission to miss a smaller part.
    focus=scene.features.get(source)
    return min(float(row['sigma']),float((focus or row)['sigma']))

def _reserved_pad(scene,source,arm,row,op):
    """Check both measured contact regions against explicit other-hand parts.

    A reservation only vetoes overlap. It neither proves identity nor grants
    contact on any other region of the body. Check again at the close gate.
    """
    tol=min(_contact_radius(scene,source,row),reach10.POS)
    for name,rule in scene.intent.items():
        owner=rule.get('arm')
        if owner not in ARMS or owner==arm or rule.get('role')!='part':continue
        peer=scene.features.get(name)
        if not peer or peer['id']!=scene.labels.get(name):continue
        # A pad can be supported by a live point within tol (pad_current).
        # Its witness region must be disjoint from the reserved part.
        limit=tol+float(peer['sigma'])
        for pad,contact in op['first_contact'].items():
            gap=float(np.linalg.norm(np.subtract(peer['anchor'],contact['point'])))
            if gap<=limit:
                return dict(reason='contact reserved by other arm',pad=pad,arm=owner,
                            part=name,distance_m=gap,limit_m=limit,
                            point=list(contact['point']),reserved=list(peer['anchor']))
    return None


def _selected_part(scene,name):
    policy=getattr(scene,'site_required',None)
    if policy is not None:return policy(name)
    return name in scene.features or scene.intent.get(name,{}).get('role')=='part'

def _pinches(scene,source,arm,row,height,destination=None):
    """Generate, then check only, using the same scene as actual dispatch."""
    import time
    import jsrua.planning.front_layer as grasp10
    begin=time.perf_counter()
    hand=scene.st.arm(arm)
    uid=row['id']
    track=scene.mem._tracks.get(uid)
    stats={}
    layers={}
    def emit(reason,opts=(),points=0,dropped=()):
        event=dict(op='pinch_candidates',step=scene.st.step,version=row['version'],uid=uid,
            name=source,arm=arm,reason=reason,geometry=stats,layers=layers,samples=points,checked=list(opts),dropped=list(dropped),
            elapsed_s=time.perf_counter()-begin)
        scene._write(event)
        return event
    if (not scene.frames or row.get('status')!='corroborated' or row.get('last_seen')!=scene.st.step
        or row.get('step')!=scene.st.step or row['state']!='visible' or len(set(row['views']))<2
        or not scene.bindarm(source,arm) or not getattr(track,'initial',None)
        or scene.st.terminated or scene.st.truncated or hand.gripper<.5 or scene.mem.held(arm)
        or scene.intent.get(source,{}).get('role','object') not in ('object','part')
        or scene.lines.get(arm) or scene.labels.get(source)!=uid):
        return emit('need a free hand and a current bound surface')
    pts=scene.mem.surface(uid,scene.frames,scene.st.step)
    layers=upper_patch(track,pts)
    if len(pts)<6:return emit('insufficient current two-view support',points=len(pts))
    part=_selected_part(scene,source)
    opts=grasp10.candidates(arm,hand,row,pts,_usable_cloud(scene),height=height,required=part,
                            part_radius=_contact_radius(scene,source,row),stats=stats)
    if not opts and getattr(scene,'interface',None) is not None and hasattr(scene.mem,'local_stereo'):
        # Same strict points, current identity, reach, pad and sweep checks.
        lanes={}
        opts=grasp10.candidates(arm,hand,row,pts,_usable_cloud(scene),height=height,required=part,
                              part_radius=_contact_radius(scene,source,row),stats=lanes,local=True)
        if opts:
            lanes['primary_stop']=stats.get('blocked_at')
            stats=lanes
        else:stats['lane_review']=lanes
    if not opts:
        if stats.get('shaft_witness'):
            from jsrua.memory.observations import return_evidence
            hit=stats['shaft_witness']
            hit['evidence']=return_evidence(scene.st,scene.frames,track,hit['point'])
        return emit('no supported two-pad contact',points=len(pts))
    snap=dict(scene.snapshot(scene.st,arm),touch=[uid],local_overlap={})
    valid=[]
    drops=[]
    def with_recovery():
        yield from opts
        if valid or 'primary_stop' in stats or getattr(scene,'interface',None) is None:return
        # Strict alternatives after IK/reach filtering. Reuse the same
        # measurements, part and contact policy, with no extra robot call.
        fallback={}
        extra=grasp10.candidates(arm,hand,row,pts,_usable_cloud(scene),height=height,
                  required=part,part_radius=_contact_radius(scene,source,row),stats=fallback,local=True)
        stats['after_filter']=fallback
        for other in extra:
            if not any(np.allclose(other['site'],v['site']) and
                       np.isclose(abs(np.dot(other['quat'],v['quat'])),1.) for v in opts):
                yield other
    for opt in with_recovery():
        from jsrua.memory.observations import _REACH
        site=np.array(opt['site'])
        if (np.linalg.norm(site-row['anchor'])>=_REACH or
              np.linalg.norm(site-track.row['anchor'])>=_REACH):
            drops.append('outside common close envelope')
            continue
        if part:
            # A selected pixel is a part. An attractive other edge may not replace it.
            contacts=[p['point'] for p in opt['first_contact'].values()]
            if min(np.linalg.norm(np.subtract(x,row['anchor'])) for x in contacts)>_contact_radius(scene,source,row):
                drops.append('not the selected part')
                continue
        # No robot-like first contact may be offered as a target. Never
        # remove that point from the obstacle cloud or relax path checks.
        from jsrua.memory.observations import return_evidence
        evidence=[return_evidence(scene.st,scene.frames,track,hit['point'])
                  for hit in opt['first_contact'].values()]
        if any(any(e['visual'] for e in v['sources']) for v in evidence):
            drops.append(dict(reason='reobserve possible robot return',returns=evidence))
            continue
        clash=_reserved_pad(scene,source,arm,row,opt)
        if clash:
            drops.append(clash)
            continue
        out=reach10.stroke(arm,hand,opt['hover'],site,opt['quat'],snap)
        if out['status']!='sampled':
            drops.append(out)
            continue
        if destination is not None:
            dest=scene.get(destination)
            if not dest or dest['state']!='visible' or not scene.bindarm(destination,arm):
                drops.append('destination not visible')
                continue
            target=np.asarray((dest.get('upper_face') or {}).get('sample',dest['anchor']))
            fit=reach10.rank(arm,hand,target+[0,0,height],target,[opt['quat']])[0]
            if not fit['fit']:
                drops.append('destination endpoint IK')
                continue
        valid.append(dict(opt,preview=out))
    return emit('sampled' if valid else 'no supported approach',valid,len(pts),drops)

def _body_support(scene,name,c):
    # The selected label pixel must remain visible. For whole objects,
    # stereo confirmation is evaluated *on both contact patches* instead.
    if (not getattr(scene,'interface',None) or _selected_part(scene,name)
            or not c.get('site_evidence',{}).get('views')):return False
    q=scene.get(name)
    return bool(q and q['id']==c['id'] and _body_row(scene,name,q) is not None)

def _body_row(scene,name,q):
    if (not getattr(scene,'interface',None) or _selected_part(scene,name)
        or name in scene.failures or q['state']!='visible' or not q.get('_site_evidence',{}).get('views')
        or scene.labels.get(name)!=q['id'] or q.get('last_seen')!=scene.st.step
        or q.get('step')!=scene.st.step or scene.intent.get(name,{}).get('role')!='object'):return None
    b=scene.mem.get(q['id'])
    if (not b or b['state']!='visible' or b['status']!='corroborated'
        or len(set(b['views']))<2 or b['version']!=q['version']
        or b['last_seen']!=scene.st.step or b['step']!=scene.st.step
        or np.linalg.norm(np.subtract(b['anchor'],q['anchor']))>min(q['sigma'],b['sigma'])):return None
    return dict(q,status=b['status'],views=b['views'],registration_views=q['views'])

def _current(scene,source,arm):
    q=scene.get(source)
    if (not q or q['state']!='visible' or q.get('last_seen')!=scene.st.step or
        q.get('step')!=scene.st.step or not scene.bindarm(source,arm)
        or q['id']!=scene.labels.get(source)):return None
    return q

def _grip_row(scene,name,arm):
    q=_current(scene,name,arm)
    return (_body_row(scene,name,q) or q) if q else None

def local_review(scene,uid,arm,height=.08,*,part=None):
    """Inspection-only encounter. No selected identity, IK, stamp or motion."""
    from jsrua.memory.observations import return_evidence
    import jsrua.planning.front_layer as grasp10
    track=scene.mem._tracks.get(uid)
    r=scene.mem.get(uid)
    out=dict(step=scene.st.step,uid=uid,arm=arm,ownership='unknown',
             contact_authorized=False,descent_authorized=False,points=0,poses=0,
             stage='no_local_stereo',check=[])
    if (not track or not r or r.get('step')!=scene.st.step or scene.st.terminated or scene.st.truncated
        or not hasattr(scene.mem,'local_stereo')
        or track.ambiguous or track.contact or scene.mem.held(arm)
        or scene.st.arm(arm).gripper<.5 or scene.lines.get(arm)):return out
    pts=scene.mem.local_stereo(uid,scene.frames,scene.st.step)
    out.update(points=len(pts),version=r['version'])
    if len(pts)<6:return out
    if part is not None:r=dict(r,anchor=part['anchor'])
    info={}
    poses=grasp10.candidates(arm,scene.st.arm(arm),r,pts,_usable_cloud(scene),height=height,
        required=part is not None,part_radius=min(r['sigma'],(part or r)['sigma']),stats=info,local=True)
    focus=info.get('unassigned') or info.get('span_witness') or []
    if info.get('shaft_witness'):focus=[info['shaft_witness']['point']]
    if 'sweep_witness' in info:focus=[info['sweep_witness']]
    if poses:focus=[h['point'] for h in poses[0]['first_contact'].values()]
    elif not focus and info.get('survey_pairs'):focus=info['survey_pairs'][0]
    out.update(stage=info.get('blocked_at') or 'geometry_only',poses=len(poses),stages=info['remaining'],
        check=[views(scene,x)[:2] for x in focus[:2]],
        returns=[return_evidence(scene.st,scene.frames,track,x) for x in focus[:2]])
    # Only return observation sites, never an executable pose.
    if focus:
        from scipy.spatial import cKDTree
        out.update(inspect_points=focus[:2],
            nearest_stereo_mm=(1000*cKDTree(pts).query(focus[:2])[0]).tolist())
    return out


def _survey(scene,name,arm,row,review,height):
    # WorldRUA grasps: look at the missing contact side, then resample.
    # Keep our unknown volume unknown. No substitution into Memory.surface.
    import jsrua.planning.front_layer as grasp10
    if (review.get('reserved_contacts') or row['status'] not in ('unverified','corroborated')
            or name in scene.failures or row.get('branch')=='rebind'):return None
    uid=row['id']
    if review.get('sampled'):return None
    track=scene.mem._tracks.get(uid)
    if not track or track.row['version']!=row['version']:return None
    pts=scene.mem.survey_samples(uid,scene.frames,scene.st.step)
    stats={}
    opts=[]
    if len(pts)>=6:
        opts=grasp10.candidates(arm,scene.st.arm(arm),row,pts,_usable_cloud(scene),
            height=height,required=_selected_part(scene,name),
            part_radius=_contact_radius(scene,name,row),stats=stats)
    pairs=stats.get('survey_pairs',[])
    shaft=review.get('shaft_witness') or stats.get('shaft_witness')
    uncertain=([shaft['point']] if shaft else [stats['sweep_witness']]
               if 'sweep_witness' in stats else stats.get('unassigned',[]))
    why=('check_shaft_obstruction' if shaft else 'check_swept_region' if 'sweep_witness' in stats
         else 'check_first_contact_identity' if uncertain else
         'verify_opposing_faces' if pairs else 'measure_visible_extent')
    if opts and not shaft:
        # A clean site takes priority over an unrelated rejected sweep.
        pairs=[[o['first_contact'][k]['point'] for k in ('link7','link8')] for o in opts]
        why,uncertain='verify_opposing_faces',[]
    elif stats.get('blocked_at') in ('width','patch'):
        why='check_contact_span'
        uncertain=stats.get('span_witness',[])
    local=local_review(scene,uid,arm,height,part=row if _selected_part(scene,name) else None)
    # An independent two-view patch can guide inspection without
    # publishing it as the old named object or authorizing a closure.
    if (not opts and not pairs and local.get('inspect_points') and
            not review.get('shaft_witness') and local['stage'] in ('target_first','geometry_only','swept_unknown')):
        uncertain=local['inspect_points']
        why='verify_local_contact'
        shaft=None
    focus=uncertain[:2] or (pairs[0] if pairs else [row['anchor']])
    report=dict(step=scene.st.step,uid=uid,version=row['version'],purpose=why,
        inspection_only=True,contact_authorized=False,descent_authorized=False,local=local,
        views=sorted(row['views']),points=len(pts),stages=stats.get('remaining',{}),
        body_status=track.row['status'],anchor_stereo=bool(row.get('_site_evidence',{}).get('stereo')),
        strict_run=review['status']!='not_tested',survey_options=len(opts),
        stereo_samples=len(scene.mem.surface(uid,scene.frames,scene.st.step)),
        mode='inspect' if review['status']=='not_tested' else 'review_geometry',
        blocked_at=stats.get('blocked_at'),pair_count=len(pairs),ownership='unknown',
        check=[views(scene,x)[:2] for x in focus],shaft=shaft)
    from jsrua.memory.observations import return_evidence
    report['returns']=[return_evidence(scene.st,scene.frames,track,x) for x in focus]
    if pairs and uncertain and why=='check_swept_region':
        # The first provisional pair may have failed prior-contact, so
        # use the exact candidate that generated this blocker.
        matched=stats['sweep_pair']
        pairs=[matched]+[p for p in pairs if p!=matched]
        report['pair_count']=len(pairs)
        report['linked_sweep']=True
    elif pairs and uncertain:
        # An unrelated rejection is not evidence about a different pair.
        pairs=[]
        report['pair_count']=0
    if pairs and uncertain:
        report['returns'] += [return_evidence(scene.st,scene.frames,track,x) for x in pairs[0]]
    if pairs:
        # Use the actual closing direction. Diagonal witness displacement
        # also contains height variation; it is not the jaw axis.
        if opts and not shaft:
            axis=visibility10._basis(opts[0]['quat'])[:,1]
        else:
            axis=stats['sweep_axis'] if report.get('linked_sweep') else stats['survey_axes'][0]
        report['jaw_axis']=np.asarray(axis).tolist()
    # Keep the points in the tool only until the camera ranking is done.
    return report,pairs,uncertain

def _focus(scene,arm,row,option,work):
    report,pairs,unknown=work
    inspect=option.get('inspection')
    report['movement']='camera' if inspect and inspect.get('inspect') else 'nominal_hover'
    if not inspect or not inspect.get('inspect') or not (pairs or unknown):return
    if (viewpoint10.mount(scene,arm) is None or report['step']!=scene.st.step
        or report['uid']!=row['id'] or report['version']!=row['version']
        or row['id']!=option['id'] or option['step']!=scene.st.step
        or not np.allclose(option['end'],inspect['hover'],atol=1.e-7,rtol=0)):
        report['projection']='unverified'
        return
    def score(q):
        import jsrua.planning.front_layer as grasp10
        hand=scene.st.arm(arm)
        basis=visibility10._basis(q)
        fingers=grasp10._fingers(arm,hand.gripper)
        _,test,_=sight10._projector(scene.frames[arm+'_wrist'],hand,np.asarray(option['end']),
                                     basis,fingers,scene,float(row['sigma']))
        anchor=bool(test(np.asarray([row['anchor']]))[0][0])
        rays=(test(np.asarray(pairs).reshape(-1,3))[0].reshape(-1,2)
              if pairs else np.empty((0,2),bool))
        blocks=test(np.asarray(unknown))[0] if unknown else np.empty(0,bool)
        return (dict(anchor=anchor,pairs=int(rays.all(axis=1).sum()),blockers=int(blocks.sum())),
                np.r_[rays.ravel(),blocks])
    try:
        primary,seen=score(option['quat'])
        report.update(predicted=primary,changed_roll=False)
        # Never replace a refined or oblique view, trade an anchor or
        # repeat a failed ray. Compare the same TCP and the same arm.
        if (not primary['anchor'] or option.get('orientation') in ('observe_only','section_view')
            or len(option.get('pairs',()))!=2 or 'variant' not in option
            or not inspection_roll_ok(option,option['variant'])):return
        other=1-option['variant']
        if not inspection_roll_ok(option,other):return
        p=option['pairs'][other]
        q=p['quat']
        if not (np.allclose(axes(option['quat'])[1],q,atol=1.e-6) or
                np.allclose(axes(option['quat'])[1],-np.array(q),atol=1.e-6)):return
        if (not viewpoint10.separate(scene,arm,option['end'],q) or
            visibility10.failed(scene,visibility10.failed_key(scene,arm,row,option['end'],q))):return
        trial,visible=score(q)
        report.update(other=trial)
        if (np.any(seen&~visible) or not trial['anchor'] or trial['blockers']<primary['blockers'] or trial['pairs']<primary['pairs']
            or trial==primary):return
        if (inspect.get('local_view') or {}).get('gain'):return
        if (p['framing']['coverage']<option['framing']['coverage'] or
            option['framing']['facing']['side']=='front' and p['framing']['facing']['side']!='front'):return
        section=edge_probe(scene,option['name'],arm)
        if section and not sight10.preserve_section(scene,arm,option['end'],
                [option['quat'],q],section)['preserved']:return
        set_pose(scene,option,arm,other)
        option['inspection']=deepcopy(p['view'])
        report.update(changed_roll=True,predicted=trial,other=primary)
    except (KeyError,ValueError,TypeError,AttributeError):
        report['projection']='unavailable'

def _directed(scene,name,arm,row,base,current,survey):
    report,pairs,unknown=survey
    info=current.get('inspection') or {}
    if (info.get('local_view') or {}).get('gain'):
        report['guidance']=dict(changed=False,reason='preserve local view gain')
        return None
    if (report.get('movement')!='camera' or report.get('projection') or
            not report.get('predicted') or not info.get('inspect') or
            current.get('orientation')=='section_view'
            or current.get('touch') or current.get('seat') or current.get('load')
            or not (pairs or unknown) or not base.get('pairs')):return None
    section=edge_probe(scene,name,arm)
    # A possible moving robot return is not a stationary target to
    # triangulate. Keep its collision evidence, re-observe the target.
    if any(e['kind'] in ('fixed_visual_match','conflicting','commanded_finger_match','stroke_only')
           for e in report['returns']):
        report['guidance']=dict(changed=False,reason='reobserve target without chasing robot return')
        return None
    rank=sight10.side_rank(scene,arm,row,current,report,pairs,unknown,section)
    if rank is None:return None
    pick=viewpoint10.alternative(scene,arm,name,base,rank_view=rank)
    if pick is None:return None
    score=pick['inspection'].get('direction_score')
    if score is None:return None
    report['guidance'].update(changed=True,selected_score=score,
        previous_hover=current['end'],previous_quat=current['quat'])
    # Recompute for the chosen pose. This variant has no alternate roll.
    old=report.pop('predicted')
    _focus(scene,arm,row,pick,survey)
    if 'predicted' not in report:
        report.update(predicted=old)
        report['guidance']['changed']=False
        return None
    report['previous_visibility']=old
    report['guidance']['wrist_pairs_before']=old['pairs']
    report['guidance']['wrist_pairs_after']=report['predicted']['pairs']
    return pick

def inspection_roll_ok(option,i):
    p=option['pairs'][i]
    frame=p.get('framing') or {}
    info=p.get('view') or {}
    return (p['fit'] and info.get('inspect') and np.allclose(info['hover'],option['end'],rtol=0,atol=1.e-7)
            and frame.get('in_frame') and frame.get('distinct_ray') and not frame.get('occluder_views')
            and np.allclose(frame['tcp'],option['end'],rtol=0,atol=1.e-7)
            and frame['coverage']>=.5 and (frame.get('facing') or {}).get('side') in ('front','edge'))

def _report(checks):
    geometry=checks['geometry']
    gate=geometry.get('blocked_at')
    report=dict(step=checks['step'],version=checks['version'],uid=checks['uid'],
                samples=checks['samples'],sampled=len(checks['checked']),
                status='proposal' if checks['checked'] else 'inspect',reason=checks['reason'])
    clashes=[d for d in checks['dropped'] if isinstance(d,dict)
             and d.get('reason')=='contact reserved by other arm']
    if clashes:
        report.update(reserved_contacts=len(clashes),reservation=deepcopy(clashes[0]))
    if checks.get('layers'):
        report.update(checks['layers'])
        if report['upper_patch']!='seen':
            report['note']='Inspect missing upper evidence. Lower returns do not prove the upper region is clear.'
    if 'shaft_witness' in geometry:report['shaft_witness']=deepcopy(geometry['shaft_witness'])
    # Preserve the actual rejected sweep. A blocker belongs to this view
    # request, not to the object or to a new permission to touch.
    if not checks['checked'] and not clashes:
        for attempt in [geometry,geometry.get('lane_review',{})]:
            reason=attempt.get('blocked_at')
            pts=(attempt.get('unassigned',[]) if reason=='target_first' else
                 [attempt['sweep_witness']] if reason=='swept_unknown' and 'sweep_witness' in attempt else [])
            if pts:
                report['resolve_returns']=dict(gate=reason,points=deepcopy(pts[:2]),
                    ownership='unknown',contact_authorized=False)
                break
    if gate:
        report['gate']=gate
        if gate in ('proxy_center','proxy_shaft','proxy_pads'):
            hint='Check the part and its extent. Box test only. Consider a different grasp direction.'
        elif gate in ('measured_shaft','open_jaws','descent'):
            hint='Inspect clearance along the open approach or choose another direction.'
        elif gate=='both_pads':
            report['pad_support']=dict(geometry['pad_support'])
            hint='Inspect the opposing faces. Neither a single visible face nor separate hits suffice.'
        elif gate in ('width','patch'):
            hint='Measure the separation and local support of the opposite contact patches.'
        elif gate in ('target_first','prior_contact','swept_unknown'):
            hint='Inspect unassigned returns between the open pads and target from a different view.'
        elif gate=='part':
            hint='Supported contact misses the selected part. Confirm the part before retargeting.'
        else:hint='Check the selected surface in two views and hand readiness.'
        report['inspect']=hint
    elif checks['dropped'] and not checks['checked']:
        report['rejected']=list(dict.fromkeys(str(d.get('reason') or d.get('status')) if isinstance(d,dict)
                                            else str(d) for d in checks['dropped']))[:3]
    return report

def _potential(scene,name,arm,c,destination,height,review=None):
    row=_grip_row(scene,name,arm)
    if not row:return None
    checks=_pinches(scene,name,arm,row,height,destination)
    if review is not None:review[arm]=_report(checks)
    from jsrua.agent.workflow import rank_shape
    for op in rank_shape(scene,name,row,checks['checked']):
        delta=np.subtract(op['hover'],row['anchor'])
        hov=scene.plan(arm,name,delta,quat=op['quat'])
        if hov['status']!='candidate' or hov['judgment']['status']=='infeasible':continue
        if hov['id']!=c['id']:continue
        if not viewpoint10.separate(scene,arm,op['hover'],op['quat']):continue
        if visibility10.failed(scene,visibility10.failed_key(scene,arm,row,op['hover'],op['quat'])):
            # Return a NEW proposal only. No descent without review.
            continue
        return dict(pinch=op,delta=delta.tolist(),version=row['version'],id=row['id'],
                    destination=c.get('destination_id'),step=scene.st.step,
                    score=op['score'],height=height,anchor=row['anchor'],name=name,
                    part=checks['geometry']['required_part'],radius=_contact_radius(scene,name,row))
    if review is not None and checks['checked']:
        review[arm].update(status='inspect',reason='no new eligible hover')
    return None

def _same_target(scene,row,record):
    name=record['name']
    part=_selected_part(scene,name)
    return (part==record.get('part') and
            np.linalg.norm(np.subtract(row['anchor'],record['anchor']))<=
            min(_contact_radius(scene,name,row),record['radius']))

def _reusable(scene,source,arm,pick):
    rec=getattr(scene,'_pinch',{}).get(arm)
    row=_grip_row(scene,source,arm)
    if (not rec or not row or rec['name']!=source or rec['id']!=row['id']
        or rec['step']!=scene.st.step or rec['version']!=row['version']
        or rec['destination']!=pick['destination'] or rec['height']!=pick['height']
        or not _same_target(scene,row,rec) or not np.array_equal(rec['anchor'],row['anchor'])):
        return False
    return _matching(scene,arm,rec,pick['pinch'])


def _matching(scene,arm,rec,option):
    row=scene.get(rec['name'])
    if _reserved_pad(scene,rec['name'],arm,row,rec['pinch']):return False
    h=scene.st.arm(arm)
    if (np.linalg.norm(np.subtract(option['hover'],h.tcp_pos))>reach10.POS or
            abs(np.dot(option['quat'],h.tcp_quat))<np.cos(reach10.ANGLE/2)):
        return False
    for pad,old in rec['pinch']['first_contact'].items():
        if np.linalg.norm(np.subtract(option['first_contact'][pad]['point'],old['point']))>min(
                rec['radius'],_contact_radius(scene,rec['name'],row)):return False
    return True


def _stamp(scene,source,arm,record):
    """Only a measured arrival creates a one-step invitation to reassess."""
    row=_grip_row(scene,source,arm)
    if (not row or row['id']!=record['id'] or row['version']<=record['version']
            or scene.st.step<=record['step'] or scene.st.terminated or scene.st.truncated
            or row['status']!='corroborated' or len(set(row['views']))<2
            or not _same_target(scene,row,record)):return None
    hand=scene.st.arm(arm)
    op=record['pinch']
    if _reserved_pad(scene,source,arm,row,op):return None
    if (np.linalg.norm(np.subtract(op['hover'],hand.tcp_pos))>reach10.POS or
            abs(np.dot(hand.tcp_quat,op['quat']))<np.cos(reach10.ANGLE/2)):return None
    return dict(record,version=row['version'],step=scene.st.step,anchor=list(row['anchor']))

def approach(scene,source,*,arm,steps=25,commit=False):
    """Open descent only, never close, never follow a stale pregrasp."""
    from copy import deepcopy
    if arm not in ARMS or type(commit)!=bool:raise ValueError('arm and boolean commit')
    def stop(reason):
        if commit:scene._close_problem(arm,source,reason)
        return dict(completed=False,reason=reason,action='inspect',next='inspect',step=scene.st.step)
    if scene.st.terminated or scene.st.truncated:return dict(completed=False,next='stop',reason='terminal')
    rec=getattr(scene,'_pinch',{}).get(arm)
    row=_grip_row(scene,source,arm)
    if (not rec or not row or rec['name']!=source or rec['id']!=row['id']
            or rec['step']!=scene.st.step or rec['version']!=row['version']
            or not _same_target(scene,row,rec) or not np.array_equal(rec['anchor'],row['anchor'])):
        return stop('prepare and reobserve the intended source first')
    found=_pinches(scene,source,arm,row,rec['height'])
    selected=next((x for x in found['checked'] if _matching(scene,arm,rec,x)),None)
    if not selected:
        review=_report(found)
        if found['checked']:review.update(status='inspect',reason='prepared hover or contacts not reproduced')
        return dict(stop('measured pads or hover changed, choose the part again'),pinch_review={arm:review})
    stage=dict(at=source,feature='anchor',offset=np.subtract(selected['site'],row['anchor']).tolist(),
               touch=[source],steps=steps,quat=selected['quat'])
    if commit:
        scene._pinch.pop(arm,None)
        # route keeps a failed named attempt unresolved, including on exceptions.
    result=scene.route(arm,[stage],commit=commit)
    result.update(estimate=deepcopy(selected),hold_confirmed=False,
                  next='stop' if scene.st.terminated or scene.st.truncated else 'inspect')
    if commit and result.get('completed') and not scene.st.terminated and not scene.st.truncated:
        # Keep the rejection context even when the evidence is lost:
        # a failed named contact must never become a bare native close.
        line=scene.lines.get(arm)
        if line and line.get('id')==rec['id']:
            line['pinch_record']=dict(deepcopy(rec),pinch=deepcopy(selected))
            if pad_current(scene,arm,line['pinch_record']):
                result['next']='review_close'
                getattr(scene,'_close_issues',{}).pop(arm,None)
            else:
                scene._close_problem(arm,source,'remeasure both pads')
                result['contact_status']='remeasure both pads'
        else:
            scene._close_problem(arm,source,'approach missing current contact record')
    return result


def pad_current(scene,arm,rec):
    row=_grip_row(scene,rec['name'],arm)
    if (not row or row['id']!=rec['id'] or row['version']<=rec['version']
            or row['status']!='corroborated' or scene.st.step<=rec['step']
            or scene.st.terminated or scene.st.truncated
            or not _same_target(scene,row,rec)):
        return False
    h=scene.st.arm(arm)
    op=rec['pinch']
    clash=_reserved_pad(scene,rec['name'],arm,row,op)
    if clash:
        scene._write(dict(op='pinch_reservation_conflict',step=scene.st.step,arm=arm,
                          target=rec['name'],uid=row['id'],reservation=clash))
        return False
    if (h.gripper<.5 or np.linalg.norm(np.subtract(h.tcp_pos,op['site']))>reach10.POS or
            abs(np.dot(h.tcp_quat,op['quat']))<np.cos(reach10.ANGLE/2)):return False
    pts=scene.mem.surface(row['id'],scene.frames,scene.st.step)
    if len(pts)<6:return False
    radius=min(_contact_radius(scene,rec['name'],row),rec['radius'])
    tol=min(radius,reach10.POS)
    # The same current sample must support a pad AND the selected part.
    # A live point for each separately does not prove their intersection.
    if set(op['first_contact'])!={'link7','link8'}:return False
    site=np.linalg.norm(pts-np.asarray(row['anchor']),axis=1)<=radius if rec['part'] else None
    matched=False
    for p in op['first_contact'].values():
        support=np.linalg.norm(pts-np.asarray(p['point']),axis=1)<=tol
        if not support.any():return False
        if rec['part'] and np.linalg.norm(np.subtract(p['point'],row['anchor']))<=radius:
            matched|=bool(np.any(site&support))
    return not rec['part'] or matched


def _site_resolution(scene,row,part):
    """A registration residual cannot set the tolerance of an optical ray."""
    from binding7 import carry6 as rgbd
    ref=part if part is not None else row
    try:
        point=np.asarray(row['anchor'],float)
        sigma=float(ref['sigma'])
        known=float(ref.get('scale',sigma/3.))
        if (point.shape!=(3,) or not np.isfinite(point).all() or
                not 0<known<=sigma<np.inf):return None
    except (KeyError,ValueError,TypeError,OverflowError):return None
    scales={}
    for name,f in scene.frames.items():
        if name not in CAMERAS:continue
        try:
            uv,z,m=rgbd._project(point,rgbd._frame(f))
            if np.isfinite(uv).all() and clip.visible(z,0.) and np.isfinite(m) and m>0:
                scales[name]=float(m)
        except (ValueError,TypeError,AttributeError):continue
    if not scales:return None
    # Clamp at the *registration* optical pitch, not today's distance to
    # the original camera. In particular it may now be blocked or out of
    # frame. Uncalibrated old rows still follow the conservative fallback.
    if 'origin_pitch' in ref:
        saved=ref['origin_pitch']
        if (type(saved) not in (float,int) or not 0<saved<np.inf):return None
        unit=min(known,saved)
    else:
        unit=min(known,scales.get(ref.get('camera'),min(scales.values())))
    return unit,min(sigma,3*unit)


def _anchor_sites(scene,row,part,resolution=None):
    """Recheck the requested pixel's own ray and local RGB-D support.

    A nearby visible face can keep the track alive. It cannot stand in for
    an occluded centre pixel, even if the 3x3 majority still matches.
    """
    from binding7 import carry6 as rgbd
    frames={}
    for k,f in scene.frames.items():
        if k not in CAMERAS:continue
        try:
            frames[k]=rgbd._frame(f)
        except (TypeError,ValueError,AttributeError):
            continue
    if not frames:return []
    point=np.asarray(row['anchor'],float)
    ref=part if part is not None else row
    color=np.asarray(ref.get('color'),float)
    resolution=resolution or _site_resolution(scene,row,part)
    if not resolution or color.shape!=(3,) or not np.isfinite(color).all():return []
    unit,sigma=resolution
    from jsrua.scene.compiler import center_free
    if any(center_free(point,unit,f) for f in frames.values()):return []
    hit,empty,conflict,src=rgbd._rays(point[None],color[None],unit,frames)
    if not hit[0] or conflict[0] or empty[0]:return []
    from jsrua.memory.observations import anchor_pixel
    sites=[]
    for name,f in frames.items():
        if not src[name][0]:continue
        site=anchor_pixel(point,color,sigma,unit,f)
        if site is not None:sites.append(dict(camera=name,**site[1]))
    return sorted(sites,key=lambda v:abs(v['depth_gap_mm']))


def site_evidence(scene,row,part=None):
    """Per-decision anchor support. Body extent and grasp pad tests stay separate."""
    if (not row or row.get("state")!="visible" or row.get("last_seen")!=scene.st.step
            or row.get("step",scene.st.step)!=scene.st.step or scene.st.terminated or scene.st.truncated):
        return dict(views=[],stereo=False,sites=[],pairs=[])
    resolution=_site_resolution(scene,row,part)
    if not resolution:return dict(views=[],stereo=False,sites=[],pairs=[])
    unit,sigma=resolution
    sites=_anchor_sites(scene,row,part,resolution)
    def sight(v):
        f=scene.frames[v['camera']]
        return visibility10._eye(f[3]),f[0][tuple(v['rc'])]
    eyes=[sight(v) for v in sites]
    pairs=[[sites[i]["camera"],sites[j]["camera"]] for i,(a,p) in enumerate(eyes)
           for j,(b,q) in enumerate(eyes[:i]) if np.linalg.norm(a-b)>4*unit
           and np.linalg.norm(p-q)<=sigma]
    # A third eye may see a surface near the anchor but disagree with
    # both endpoints. Do not let it borrow support from that pair.
    paired={name for pair in pairs for name in pair}
    if pairs:sites=[v for v in sites if v["camera"] in paired]
    return dict(views=[v["camera"] for v in sites],stereo=bool(pairs),sites=sites,pairs=pairs)


def anchor_loss(scene,row,part=None):
    """Why a tracked entity cannot currently supply its reference pixel.

    A point selected with observe and the default point of an entity use the
    same optical check. No object association, contact or motion is granted.
    An independently fitted surface can survive loss of this one pixel.
    """
    from binding7 import carry6 as rgbd
    import jsrua.memory.observations as memory9
    if not row or row.get('state') not in ('visible','occluded','unknown'):return
    ref=part if part is not None else row
    if part is not None and ref.get('id')!=row['id']:return
    if (not scene.frames or not any(k in CAMERAS and f[0].ndim==3 and min(f[0].shape[:2])>=3
                                    for k,f in scene.frames.items())):
        # Geometry-only planning has no optical channel. Camera-derived
        # tracks still require their measurement, including during outages.
        if row.get('geometry')=='partial_surface':
            return dict(status='unobserved',step=scene.st.step,next='remeasure',foreground=[])
        return
    ray=dict(row,anchor=ref['anchor'])
    if site_evidence(scene,ray,part)['sites']:return
    resolution=_site_resolution(scene,ray,part)
    result=dict(status='unobserved',step=scene.st.step,next='remeasure',foreground=[])
    if not resolution or scene.st.terminated or scene.st.truncated:return result
    unit,sigma=resolution
    anchor=np.asarray(ray['anchor'],float)
    conflict=False
    for k,f in scene.frames.items():
        if k not in CAMERAS:continue
        f=rgbd._frame(f)
        uv,z,scale=rgbd._project(anchor,f)
        if not np.isfinite(uv).all() or not clip.visible(z,0.):continue
        c,r=np.rint(uv).astype(int)
        if not (0<=r<f[0].shape[0] and 0<=c<f[0].shape[1]):continue
        p=f[0][r,c]
        if not np.isfinite(p).all() or not p.any():continue
        px,depth,u=rgbd._project(p,f)
        if not clip.visible(depth,0.) or np.max(np.abs(px-[c,r]))>=.5:continue
        if depth<z-3*max(scale,unit):
            item=dict(camera=k,rc=[int(r),int(c)],nearer_mm=round(float(z-depth)*1000,2))
            try:match=memory9.fixed_foreground(scene.st,f,item['rc'],u)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError,AttributeError):match=None
            if match:item['possible_robot']=match
            result['foreground'].append(item)
        elif (depth>z+3*max(scale,unit) or
              (abs(depth-z)<=sigma and not rgbd._similar(f[1][r,c].astype(float),np.asarray(ref['color'],float)))):
            conflict=True
    if conflict:result.update(status='conflict',next='relocalize')
    elif result['foreground']:result.update(status='occluded',next='change_view')
    return result

def wrist_confirmed(arm,row,evidence):
    camera=arm+'_wrist'
    return bool(row.get('status')=='corroborated' and camera in row.get('views',())
                and any(camera in pair for pair in evidence['pairs']))


def current_view(scene,arm,row,uid,*,name=None):
    stale=dict(measurement='relocalize',check_nearby=[],check_site=[],next='relocalize')
    if (scene.st.terminated or scene.st.truncated or not row or row['id']!=uid or
            row.get('state')!='visible' or row.get('last_seen')!=scene.st.step or
            row.get('step',scene.st.step)!=scene.st.step):
        return stale
    # Store.get replaces the anchor of a selected part but deliberately keeps
    # the entity colour. Use the selected part's measurement, never a sibling.
    part=getattr(scene,'features',{}).get(name)
    if name is not None and (name in getattr(scene,'failures',{}) or
            getattr(scene,'labels',{}).get(name,name)!=uid):return stale
    if part is not None and (part['id']!=uid or part['camera']!=row['camera'] or
            not np.array_equal(part['rc'],row['rc']) or
            not np.array_equal(part['anchor'],row['anchor'])):return stale
    camera=arm+'_wrist'
    evidence=site_evidence(scene,row,part)
    sites=evidence['sites']
    pair=next((p for p in evidence['pairs'] if camera in p),None)
    if pair is None and evidence['pairs']:pair=evidence['pairs'][0]
    if pair:sites=[v for v in sites if v['camera'] in pair]
    sites.sort(key=lambda v:v['camera']!=camera)
    wrist=camera in row.get('views',())
    anchored=any(s['camera']==camera for s in sites)
    verdict='wrist_support' if wrist_confirmed(arm,row,evidence) else 'inspect'
    return dict(measurement=verdict,check_nearby=inspection_sites(scene,row,arm),
                next='review_surface' if verdict=='wrist_support' else 'inspect',
                check_site=sites[:2],wrist_in_track=wrist,wrist_at_anchor=anchored,
                observed_step=scene.st.step)

def inspection_sites(scene,row,arm):
    """Current, measured inspection pixels. Never an association or contact.

    Look for nearby depth transitions around the registered patch. A rim,
    neighbouring surface and unrelated foreground may look alike. The caller
    can inspect the actual pixels and observe a *new* part if appropriate.
    """
    from binding7 import carry6 as rgbd
    if not row or row.get('state')!='visible' or row.get('last_seen')!=scene.st.step:return []
    c=np.asarray(row['center'],float)
    h=np.asarray(row['size'],float)/2
    s=float(row['sigma'])
    v={k:rgbd._frame(f) for k,f in scene.frames.items()}
    hits=[]
    # Prefer a current second view. Group by camera and azimuth around
    # the patch to avoid repeating a single favourable pixel.
    for camera in sorted(v,key=lambda cam:(cam!=arm+'_wrist',cam)):
        xyz,rgb,K,E=v[camera]
        near=np.isfinite(xyz).all(2)&np.any(xyz!=0.,axis=2)
        # Search outwards at most the observed patch radius, not a fixed task scale.
        radius=max(float(np.linalg.norm(h)),s)
        margin=np.max(abs(xyz-c)-h,axis=2)
        ok=near&(margin>s)&(margin<=radius)&(xyz[:,:,2]>=c[2]-h[2])
        if not ok.any():continue
        r,k=np.nonzero(ok)
        p=xyz[r,k]
        uv,z,unit=rgbd._project(p,v[camera])
        ok=clip.visible(z,s)&(np.max(np.abs(uv-np.c_[k,r]),axis=1)<=1.5)
        if not ok.any():continue
        r,k,p,unit=r[ok],k[ok],p[ok],unit[ok]
        # Local height variation is a search preference. It never changes
        # which triangles belong to the object.
        az=np.arctan2(p[:,1]-c[1],p[:,0]-c[0])
        quadrant=np.floor((az+np.pi)*2/np.pi).astype(int)%4
        for side in np.unique(quadrant):
            idx=np.flatnonzero(quadrant==side)
            scores=(p[idx,2]-c[2])-np.abs(margin[r[idx],k[idx]]-s)
            order=idx[np.argsort(-scores,kind='stable')[:32]]
            scale=float(np.median(unit[order]))
            color=rgb[r[order],k[order]].astype(float)
            hit,free,bad,src=rgbd._rays(p[order],color,scale,v)
            j0=np.flatnonzero(hit&~free&~bad&src[camera])
            for j in j0:
                refs=sorted(cam for cam in v if src[cam][j])
                if not any(np.linalg.norm(-E[:,:3].T@E[:,3]+v[cam][3][:,:3].T@v[cam][3][:,3])>4*scale for cam in refs):continue
                i=order[j]
                hits.append(dict(camera=camera,rc=[int(r[i]),int(k[i])],views=refs,
                    ordinal=int(side),step=scene.st.step,ownership='unknown',
                    elevation_mm=round(float(1000*(p[i,2]-c[2])),1)))
                break
    out=[]
    for h in sorted(hits,key=lambda x:-x['elevation_mm']):
        if all(h['ordinal']!=a['ordinal'] for a in out):out.append(h)
        if len(out)>=2:break
    return [{k:v for k,v in x.items() if k!='ordinal'} for x in out]
