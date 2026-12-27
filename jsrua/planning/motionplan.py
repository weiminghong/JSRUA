"""Open-motion planning. Observation gaps cannot grant a contact.

Design references: WorldRUA d22db31 rsr/primitives/grasps.py (look at a
missing lane, solve again); HERON 99e5953 prompt_code_motion.md (local
preflight before a prefix). No extra robot tools, hidden trials or closures.
"""
from copy import deepcopy
import numpy as np

import jsrua.planning.alternatives as alternatives
import jsrua.planning.decisions as decisions
import jsrua.planning.views as decision10
import jsrua.perception.visibility as v
import jsrua.planning.viewpoint as viewpoint10
import jsrua.agent.workflow as workflow


def _lane(row):
    """A missing endpoint is a question to check, not a predicted contact."""
    obs = row.get('evidence', {}).get('observed', {})
    hits = obs.get('exact_stereo_samples', [])
    points = obs.get('points', [])
    if len(points) != 2 or len(hits) != 2 or all(hits):
        return None
    xyz = np.asarray([p['point'] for p in points], float)
    if xyz.shape != (2, 3) or not np.isfinite(xyz).all():
        return None
    return xyz, [i for i, hit in enumerate(hits) if not hit]


def _direction(ends, i):
    d = ends[i] - ends[1-i]
    d[2] = 0.
    if np.linalg.norm(d) < 1.e-9:
        return None
    return d / np.linalg.norm(d)


def _ranker(m, arm, ends, i, sigma):
    d = _direction(ends, i)
    if d is None:
        return None
    xyz, K, E = v._frame(m.frames[arm+'_wrist'])
    hand = m.st.arm(arm)
    R0 = v._basis(hand.tcp_quat)
    def rank(frame, goal, quat, robot):
        # Forecast both endpoints, including self-occlusion at the
        # proposed pose. The renderer does not certify a visible finger.
        W = E[:, :3] @ R0 @ v._basis(quat).T
        P = np.column_stack((W, E[:, :3] @ hand.tcp_pos + E[:, 3] - W @ goal))
        uv,z = v._project(ends,K,P)
        if not v._inside(uv,z,xyz.shape).all():
            return None
        eye = v._eye(P)
        line = eye - ends[i]
        norm = np.linalg.norm(line)
        if norm <= 2*sigma or line @ d <= sigma:
            return None
        centres,radii = robot
        # Ignore the camera housing surrounding the camera origin.
        delta = centres-ends[i]
        t = (delta @ line) / (norm*norm)
        gap = np.linalg.norm(delta-t[:,None]*line,axis=1)-radii
        if np.any((t>0) & (t<1) & (gap<sigma) &
                  (np.linalg.norm(centres-eye,axis=1)>radii+sigma)):
            return None
        return float(line @ d / norm + frame['parallax_sin'])
    rank.aim = ends[i],d
    return rank


def views(s,name,arm,height,preview,rows):
    """Add an endpoint-directed view to the *same* recomputable menu."""
    if not rows or any(x['kind']=='pregrasp' for x in rows):
        return rows
    section = next((x for x in rows if x.get('origin')=='front_section'
                    and _lane(x) is not None),None)
    if section is None:
        return rows
    m = s._m
    q = decision10._current(m,name,arm)
    if not q or not alternatives.permitted(s,arm,name):
        return rows
    bounds = alternatives.limits(m,arm,name,preview)
    if bounds['reserved'] or viewpoint10.mount(m,arm) is None:
        return rows
    ends,missing = _lane(section)
    # When neither endpoint is corroborated, seek the side least exposed
    # to the cameras currently supporting the anchor.
    eyes = [v._eye(m.frames[c][3]) for c in q['views'] if c in m.frames]
    def exposed(i):
        direction = _direction(ends,i)
        if direction is None or not eyes:
            return 0.
        return max((eye-ends[i]) @ direction / max(np.linalg.norm(eye-ends[i]),q['sigma'])
                   for eye in eyes)
    i = min(missing,key=exposed)
    rank = _ranker(m,arm,ends,i,q['sigma'])
    if rank is None:
        return rows
    base = m.plan(arm,name,[0.,0.,height],feature='anchor',approach='top')
    alt = viewpoint10.alternative(m,arm,name,base,rank_view=rank)
    if not alt:
        return rows
    choice, _ = decisions._direct(s,name,arm,height,dict(
        arm=arm,source_id=q['id'],inspection=alt['inspection'],hover=alt['end'],
        quat=alt['quat'],pinch_review=preview.get('pinch_review',{})))
    if not choice or choice['proxy']!='feasible':
        return rows
    if any(np.linalg.norm(np.subtract(choice['tcp'],r['tcp'])) < 1.e-6 and
           abs(np.dot(choice['quat'],r['quat'])) > 1.-1.e-8 for r in rows):
        return rows
    choice.update(kind='open_stage', origin='lane_view',
                  reason='inspect unresolved end of measured section',
                  missing_end=i, forecast_only=True, endpoints_m=ends.tolist(),
                  next='inspect the measured jaw span again before any descent')
    return [choice]+rows


def _surface(m,name):
    import jsrua.perception.surfaces as surfaces
    return surfaces.describe(m,name)


def _replacement(s,name,surface):
    """An object-level same-track sample can be reviewed after site loss."""
    m=s._m
    q=m.get(name)
    if (s._draft or name not in s._live or s._live[name]['role']!='object'
        or s._live[name].get('parent') or name in s._unresolved or not q
        or surface.get('support')!='supported' or not surface.get('point_paired') or surface.get('point_m') is None
        or surface.get('uid')!=m.labels.get(name) or q['id']!=surface['uid']
        or q['version']!=surface.get('version') or surface.get('step')!=m.st.step
        or s.where(name).get('xyz') is not None):
        return None
    rc=surface.get('surface_rc') or {}
    for camera,pixel in sorted(rc.items()):
        if camera in m.frames:
            request=dict(uid=q['id'],step=m.st.step,version=q['version'],camera=camera,rc=list(pixel))
            if workflow.shadow(s).reanchor(name,**request).get('ok'):
                return request
    return None


def _question(row,checks):
    observed = _lane(row)
    if row.get('origin')=='lane_view':
        return dict(missing=[row['missing_end']], endpoints_m=row['endpoints_m'],
                    source='section', forecast_only=True)
    if observed:
        ends,missing=observed
        return dict(missing=missing,endpoints_m=ends.tolist(),source='section',forecast_only=True)
    if checks.get('unassigned_pixels'):
        return dict(missing=['first surface ownership'],source='sweep',forecast_only=True)
    return dict(missing=[] if row['kind']=='pregrasp' else ['opposing patches'],
                source='preview',forecast_only=True)


def _choice(menu):
    # Never relax path constraints, descend, or pick another arm implicitly.
    rows=sorted(menu['options'],key=lambda r:(r['kind']!='pregrasp',r['origin']!='lane_view'))
    if menu['continuing'] or menu['next']=='stop':
        return None
    return next((r for r in rows if r['contact'] is False and r['proxy']=='feasible'
                 and (r['kind'] in ('pregrasp','inspect') or
                      r['origin'] in ('front_section','lane_view'))),None)


def _intent(s,name,arm,height):
    m=s._m
    spec=s._live.get(name,{})
    parent=spec.get('parent')
    q=m.get(name) or {}
    return dict(name=name,arm=arm,height=height,uid=m.labels.get(name),
                version=q.get('version'),step=m.st.step,revision=s._revision,
                role=spec.get('role'),parent=parent,parent_uid=m.labels.get(parent))


def plan(s,name,arm=None,height=.08,*,remember=True):
    """Preview all eligible arms. Advance requires an explicitly chosen arm."""
    d=decisions.menu(s,name,arm,height,remember=remember)
    m=s._m
    intent=_intent(s,name,arm,height)
    row=_choice(d)
    d['intent']=intent
    if getattr(m,'_measurement_step',m.st.step)!=m.st.step and d['next']!='stop':
        d.update(next='review',options=[],continuing=[])
        row=None
        proposal=dict(kind='review',arm=arm,reason='no current measurement; inspect latest receipt',
                      contact_authorized=False)
    elif row is not None:
        proposal=dict(kind=row['kind'],arm=row['arm'],reason=row['reason'],
                      index=d['options'].index(row),contact_authorized=False,
                      **_question(row,d['checks'].get(row['arm'],{})))
    elif d['continuing'] or d['next']=='stop':
        proposal=dict(kind=d['next'],arm=arm,reason='review existing commitment',
                      contact_authorized=False)
    else:
        replacement=_replacement(s,name,_surface(m,name)) if name in s._live else None
        proposal=dict(kind='reanchor' if replacement else 'review',arm=arm,
            reason='same entity, alternate observed site' if replacement else 'no feasible directed open prefix',
            measurement=replacement,contact_authorized=False)
    d['proposal']=proposal
    if remember:
        s._advance_offer=deepcopy((intent,proposal,row,getattr(m,'_program',0)))
        m._write(dict(op='intent_preview',step=m.st.step,intent=deepcopy(intent),
                     proposal=deepcopy(proposal)))
    return d

def advance(s,offer,*,allow_look=False,steps=25):
    """Revalidate one decision, dispatch at most one noncontact prefix.

    Never trust a caller-supplied command or permit a stale offer to grant a
    different action. A reanchor is an observation edit, returned for review
    without motion. A physical inspection returns a new plan, not a descent.
    """
    m=s._m
    if type(allow_look) is not bool or type(steps) is not int or steps<=0:
        raise ValueError('allow_look must be boolean and steps a positive integer')
    def finish(action,reason,*,result=None,current=None,ok=False,edit=None):
        out=dict(next=action,reason=reason,completed=ok,contact_authorized=False,
                 primitive_requests=result.get('primitive_requests',0) if result else 0,
                 actions_used=result.get('actions_used',0) if result else 0)
        if current is not None:out['current']=current
        if result is not None:out['result']=result
        if edit is not None:out['edit']=edit
        m._write(dict(op='advance_result',step=m.st.step,**{
            k:r for k,r in out.items() if k not in ('current','result','edit')}))
        return out

    if m.st.terminated or m.st.truncated:return finish('stop','episode ended')
    saved=getattr(s,'_advance_offer',None)
    if type(offer) is not dict or not saved:
        return finish('review','request a current s.decide plan')
    intent,proposal,selected,program=saved
    name,arm,height=(intent[k] for k in ('name','arm','height'))
    if arm is None:return finish('review','choose an explicit arm first')
    if (not intent['uid'] or program!=getattr(m,'_program',0)
        or not decisions._same(intent,offer.get('intent'))
        or not decisions._same(proposal,offer.get('proposal'))
        or not decisions._same(intent,_intent(s,name,arm,height))
        or s._draft or s._stale(name) or name not in s._live
        or m.mem._step!=m.st.step or getattr(m,'_measurement_step',m.st.step)!=m.st.step
        or m._bad_receipt(arm)
        or decision10._pending(m,arm) or decisions.peer_conflict(m,name,arm)
        or getattr(m,'_paused_program',None)==getattr(m,'_program',-1)
        or getattr(getattr(m,'pipe',None),'blocked',None)==getattr(m,'_program',-1)):
        return finish('review','expired intent, unresolved commitment or arm unavailable')
    if proposal['kind']=='approach':
        return finish('approach' if workflow.ready(s,arm,name) else 'review',
                      'check prior measured preparation')
    if proposal['kind']=='review':
        return finish('review',proposal['reason'])
    if proposal['kind']!='pregrasp' and not allow_look:
        return finish('inspect','explicit allow_look=True required for inspection')
    if selected is not None:
        rows=offer.get('options')
        i=proposal['index']
        if type(rows)!=list or i>=len(rows) or not decisions._same(selected,rows[i]):
            return finish('review','changed candidate')
    # Consumed once. Rehearse on current data, retaining the exact object,
    # selected arm, measured site and proposed action. Dispatch rechecks again.
    s._advance_offer=None
    def resolve():
        return plan(s,name,arm,height)
    now=resolve()
    if (not decisions._same(now['intent'],intent)
        or not decisions._same(now['proposal'],proposal)):
        return finish('review','revised proposal; inspect refreshed choices',current=now)
    if proposal['kind']=='reanchor':
        args=proposal['measurement']
        edit=s.reanchor(name,**args)
        if not edit.get('ok') or m.labels.get(name)!=intent['uid']:
            return finish('review',edit.get('reason','reanchor rejected'),edit=edit)
        return finish('decide','same object; review new site before moving',
                      current=resolve(),edit=edit)
    if (not selected or not decisions._same(now['options'][proposal['index']],selected)
        or selected['arm']!=arm or selected['uid']!=intent['uid']
        or selected['contact'] is not False or selected['proxy']!='feasible'):
        return finish('review','new geometry or path',current=now)
    step=m.st.step
    s._advance_offer=None
    result=decisions.execute(s,selected,steps)
    if m.st.terminated or m.st.truncated or result.get('next')=='stop':
        return finish('stop','episode ended',result=result)
    if (not result.get('completed') or not workflow._arrived(m,arm,step)
        or result.get('primitive_requests')!=1 or result.get('actions_used')!=m._feedback['executed_steps']
        or m.labels.get(name)!=intent['uid'] or m.mem._step!=m.st.step
        or getattr(m,'_measurement_step',m.st.step)!=m.st.step
        or getattr(m,'_paused_program',None)==getattr(m,'_program',-1)):
        return finish('review',result.get('reason') or 'unconfirmed outcome',result=result)
    current=resolve()
    if selected['kind']=='pregrasp':
        if result.get('next')!='approach' or not workflow.ready(s,arm,name):
            return finish('review','pregrasp unconfirmed',result=result,current=current)
        return finish('approach','recheck before descent',result=result,current=current,ok=True)
    return finish('decide','new observation; re-evaluate opposing surfaces',
                  result=result,current=current,ok=True)
