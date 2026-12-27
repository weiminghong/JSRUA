"""One observed decision, one executable prefix. No rollout or contact authority.

WorldRUA d22db31: directed wrist before unknown contact, new plan after observation.
HERON 99e5953: explicit arm / reachable alternatives, failures as data.
"""
from copy import deepcopy
import numpy as np
import json
import jsrua.revision.focus as focus13
import jsrua.agent.workflow as workflow
import jsrua.planning.alternatives as alt
import jsrua.planning.views as decision10
import jsrua.perception.visibility as visibility10
import jsrua.planning.reach as reach10
import jsrua.planning.viewpoint as viewpoint10

def peer_conflict(m,name,arm):
    """One guard for measured picks and approach selection. Separate unrelated hands."""
    uid=m.labels.get(name)
    if not uid:return None
    for other in decision10.ARMS:
        if other==arm:continue
        held=m.mem.held(other)
        committed=getattr(m,'commitments',{}).get(other)
        if ((held and held.get('id')==uid) or
            (isinstance(committed,(tuple,list)) and uid in committed)):
            return 'other arm has a load or placement commitment; verify before switching'
        for field in ('_pinch','_await_touch','lines','commitments','_unconfirmed_loads','_close_issues'):
            peer=getattr(m,field,{}).get(other)
            if not isinstance(peer,dict):continue
            label=peer.get('name') or peer.get('target')
            if not (peer.get('prior_id')==uid or peer.get('id')==uid or
                    label==name or (isinstance(label,str) and m.labels.get(label)==uid)):continue
            if field in ('_pinch','_await_touch','lines') and label and label!=name:
                # Distinct measured sites may share a rigid parent. Existing
                # site/arm binding, pad reservations and path checks still apply.
                a,b=(m.features.get(k) for k in (name,label))
                if (a and b and all(m.intent.get(k,{}).get('role')=='part' for k in (name,label))
                   and m.labels.get(label)==uid and m.bindarm(name,arm)
                   and np.linalg.norm(np.subtract(a['anchor'],b['anchor']))>max(a['sigma'],b['sigma'])):
                    continue
            return 'other arm has pending contact; review before switching'
    return None

def withdraw_hint(m,arm):
    if (not getattr(m,'_await_touch',{}).get(arm) or m.st.arm(arm).gripper<.5
        or m.mem.held(arm) or m._bad_receipt(arm) or decision10._pending(m,arm)
        or any(arm in getattr(m,f,{}) for f in ('_pinch','lines','_unconfirmed_loads','commitments','_close_issues'))):
        return None
    return dict(arm=arm,kind='review_open_reservation',
        api='s.cancel_contact(arm,reason)',next='only after verifying open empty hand and abandoning the old intent, then s.decide(name)')

def _reason(s,name,arm):
    m=s._m
    if m.st.terminated or m.st.truncated:return 'episode ended'
    if s._draft:return 'check or discard pending edits'
    if s._stale(name) or name not in s._live:return 'remeasure target in current images'
    if s._live[name]['role'] not in ('object','part'):return 'target is not an object or a part'
    if getattr(m,'_paused_program',None)==getattr(m,'_program',-1) or getattr(getattr(m,'pipe',None),'blocked',None)==getattr(m,'_program',-1):
        return 'stop this program and review the latest receipt'
    if m._bad_receipt(arm) or decision10._pending(m,arm):return 'unconfirmed motion receipt'
    if why:=peer_conflict(m,name,arm):return why
    if m.mem.held(arm) or m.st.arm(arm).gripper<.5:return 'hand not free; verify load'
    if any(arm in getattr(m,k,{}) for k in ('_close_issues','_unconfirmed_loads','lines','commitments','_pinch','_await_touch')):
        return 'review active contact or pending load'
    if not alt.permitted(s,arm,name):return 'inspect binding, current pixels or arm reservation'
    return None

def _direct(s,name,arm,h,p):
    m=s._m
    q=m.get(name)
    b=alt.limits(m,arm,name,p)
    grip=p.get('pinch')
    if not grip and not b['planned_look']:return None,'no directed pose'
    if (decision10._reserved_pad(m,name,arm,q,grip) if grip else b['reserved']):
        return None,'contact reservation'
    if grip and b['new_ray']:return None,'wrist view remains unresolved'
    if p.get('arm')!=arm or p.get('source_id')!=q['id']:return None,'unmatched preview'
    if p.get('reason')=='already_at_hover':return None,'already at this pose; remeasure'
    tcp,quat=p.get('hover'),p.get('quat')
    if tcp is None or quat is None:return None,'incomplete pose'
    hand=m.st.arm(arm)
    frame=visibility10.framing(m,arm,q,tcp,quat)
    if not grip and not alt.allow_view(b,hand.tcp_pos,tcp,frame):
        return None,'need a different clear view above the obstruction'
    if visibility10.failed(m,visibility10.failed_key(m,arm,q,tcp,quat)):
        return None,'previous zero-motion attempt'
    if not viewpoint10.separate(m,arm,tcp,quat):return None,'other hand in approach'
    offset=np.subtract(tcp,q['anchor']).tolist()
    c=m.plan(arm,name,offset,quat=quat)
    if (c.get('status')!='candidate' or c['mode']!='measured' or c['id']!=q['id']
        or c['touch'] or c['load'] or c['judgment']['status']=='infeasible'
        or not np.allclose(c['end'],tcp,atol=1.e-8,rtol=0)):
        return None,c.get('reason') or 'open path not available'
    kind='pregrasp' if grip else 'inspect'
    row=dict(name=name,arm=arm,kind=kind,step=m.st.step,revision=s._revision,
        uid=q['id'],version=q['version'],height=h,origin=kind,contact=False,
        anchor=q['anchor'],offset=offset,tcp=tcp,eef=c['eef'],quat=quat,
        proxy=c['judgment']['status'],reason='two observed contact patches' if grip else
        (p.get('pinch_review',{}).get(arm,{}).get('reason') or 'missing view of intended contact'),
        next='check approach before closing' if grip else 'remeasure and request new grasps')
    if grip:
        row.update(site=grip['site'],width_mm=grip['width_mm'],
                   pads=[v['point'] for v in grip['first_contact'].values()])
    else:row['camera']=arm+'_wrist'
    return row,None

def candidates(s,name,arm,h,preview=None,*,diagnostic=None):
    """Never replace a directed view by an empty generic-stage list."""
    import jsrua.agent.store as agent9
    c=workflow.shadow(s)
    if (why:=_reason(c,name,arm)):return [],why
    p=preview if preview is not None else workflow.rehearse(c,arm,name,dict(height=h,destination=None))
    primary,why=_direct(c,name,arm,h,p)
    out=[primary] if primary else []
    if not primary or primary['kind']!='pregrasp':
        stats={} if diagnostic is None else diagnostic
        grip=p.get('pinch_review',{}).get(arm,{})
        stages=alt.section_views(c,arm,name,h,p,stats)
        stats['pinch']=grip.get('reason') or p.get('reason')
        # Preserve a useful directed first view. After measuring, prefer a
        # pose covering the proposed finger lanes to yet another centre view.
        target=c._m.get(name)
        if target and target.get('status')=='corroborated' and stages:
            out=stages+out
        else:out.extend(stages)
    if not out or (primary and primary['kind']=='pregrasp'):
        # A refused camera orientation may have other non-contact views.
        # Do not clear obstruction, visibility or reservation checks.
        rows=alt._rows(c,arm,name,h,p,allow_other=not primary)
        rows.sort(key=lambda r:(r['proxy']!='feasible',r['view'],-r['fit']))
        for r in rows:
            if any(np.linalg.norm(np.subtract(o['tcp'],r['tcp']))<=reach10.POS and
               abs(np.dot(o['quat'],r['quat']))>=np.cos(reach10.ANGLE/2) for o in out):continue
            if p.get('inspection'):
                r.update(kind='inspect',origin='redirected',camera=arm+'_wrist',
                         reason=why or 'alternative wrist view',next='remeasure from new wrist view')
            else:r.update(reason='alternative approach, no grasp inferred',next='measure before contact')
            out.append(r)
            if len(out)>=2:break
    import jsrua.planning.motionplan as motionplan
    out=motionplan.views(c,name,arm,h,p,out)
    return agent9.clean(out),None if out else (why if why!='no directed pose' else
        p.get('reason') or p.get('details',{}).get(arm) or 'inspect target and adjacent surfaces')

def _compact(x):
    # Human reading only. The dispatcher never reads these rounded positions.
    keys=('kind','name','arm','step','version','uid','camera','reason','next','site','pads','width_mm','tcp','quat','contact','missing_end','endpoints_m','forecast_only')
    def small(v):
        if isinstance(v,list):return [small(i) for i in v]
        return round(v,6) if type(v) is float else v
    short={k:small(x[k]) for k in keys if k in x}
    if x.get('origin')=='front_section':
        obs=x['evidence']['observed']
        short['section']=dict(stereo_samples=obs.get('stereo'),anchor_views=obs.get('anchor_views'),end_pixels=[[p['camera'],*p['rc']] for p in obs['points']],
            span_mm=round(obs['span_mm'],2),contact_authorized=False)
        pixels=x['evidence']['hypothesis'].get('review_pixels')
        if pixels:
            short['section'].update(check_pixels=pixels,ownership='unknown',visibility='predicted only')
    return short

def relocalize_row(s,name):
    m=s._m
    if (m.st.truncated or m.st.terminated or s._draft or name not in s._live or
        s._live[name]['role'] not in ('object','part') or s.where(name).get('xyz') is not None):
        return None
    cams={k:list(v[0].shape[:2]) for k,v in m.frames.items()}
    if not cams:return None
    return dict(kind='relocalize',name=name,uid=m.labels.get(name),step=m.st.step,revision=s._revision,
        cameras=cams,contact=False,api='s.recover(row, camera=cam, rc=[r,c])',
        next='call s.recover(row) for current search hints, then remeasure only after identifying the object')

def recover(s,row,camera='head',rc=None):
    """Inspect or test an explicit current pixel. Does not move or create a new identity."""
    if type(row)!=dict or row.get('kind')!='relocalize':raise ValueError('need a relocalize row')
    name=row.get('name')
    m=s._m
    def finish(action,**kw):
        m._write(dict(op='decision_relocalize',step=m.st.step,name=name,camera=camera,
                      action=action,primitive_requests=0))
        return dict(next=action,primitive_requests=0,contact_authorized=False,**kw)
    if m.st.terminated or m.st.truncated:return finish('stop')
    if not _same(relocalize_row(s,name),row):return finish('review',reason='expired recovery')
    if camera not in m.frames:raise ValueError('unknown camera')
    if rc is None:
        return finish('identify',camera=camera,shape=row['cameras'][camera],
            read='robo.image(camera)',suggestions=s.where(name).get('inspect',{}),
            note='image and projections are not identity evidence by themselves')
    if name in s._unresolved or any(peer_conflict(m,name,a) or decision10._pending(m,a) or m._bad_receipt(a) for a in decision10.ARMS):
        return finish('review',reason='resolve pending identity or contact before reassociation')
    if s._live[name].get('parent') and s.where(s._live[name]['parent']).get('xyz') is None:
        return finish('review',reason='remeasure parent first')
    hit=s.observe(name,rc,camera=camera)
    if hit.get('xyz') is None:
        return finish('review',reason='association rejected; inspect report, check a new label separately',measurement=hit)
    return finish('decide',measurement=hit,decision=menu(s,name))

def menu(s,name,arm=None,height=.08,*,remember=True):
    import jsrua.agent.store as agent9
    agent9.key(name)
    if arm is not None and arm not in agent9.ARMS:raise ValueError('arm')
    if type(height) not in (int,float) or not np.isfinite(height) or height<=0:raise ValueError('height')
    m=s._m
    rows=[];why={};diagnostics={}
    for side in (agent9.ARMS if arm is None else [arm]):
        diagnostics[side]={}
        found,reason=candidates(s,name,side,float(height),diagnostic=diagnostics[side])
        if found and getattr(m,'_decision_receipt',None):
            import jsrua.revision.policy as policy14
            eligible=[r for r in found if not policy14.repeats_miss(s,r)]
            if len(eligible)!=len(found):
                diagnostics[side]['excluded_missed_pose']=len(found)-len(eligible)
                if not eligible:reason='last open pose missed; inspect or change the target pose'
            found=eligible
        if reason:why[side]=reason
        rows+=found
    order={'pregrasp':0,'inspect':1,'open_stage':2}
    rows.sort(key=lambda r:(r['kind']!='pregrasp',r['proxy']!='feasible',r['origin']!='lane_view',
                            r['origin']!='front_section' if (m.get(name) or {}).get('status')=='corroborated' else r['kind']!='inspect',
                            order[r['kind']]))
    continuing=[]
    if not (m.st.terminated or m.st.truncated or s._draft or s._stale(name)
            or getattr(m,'_paused_program',None)==getattr(m,'_program',-1)):
        for side in decision10.ARMS:
            if not peer_conflict(m,name,side) and workflow.ready(s,side,name):
                continuing.append(dict(kind='approach',arm=side,name=name,
                    api='s.approach(arm,name)',expires='any movement or binding change'))
    recover=[]
    if not (m.st.terminated or m.st.truncated or s._draft or continuing):
        for side in decision10.ARMS:
            if hint:=withdraw_hint(m,side):
                if m._await_touch[side].get('id')==m.labels.get(name):recover.append(hint)
    if not rows and not continuing:
        item=relocalize_row(s,name)
        if item:recover.append(item)
    if getattr(m,'_measurement_step',m.st.step)!=m.st.step:
        rows=[]; continuing=[]
        why={side:'no current measurement' for side in diagnostics}
    if remember and name in s._live and not s._stale(name):focus13.focus(s,name,arm,float(height))
    evidence=s.evidence(name)
    s._m._write(dict(op='decision_menu',step=m.st.step,revision=s._revision,
                       arm=arm,name=name,options=deepcopy(rows),blocked=why,recovery=deepcopy(recover),checks=diagnostics))
    return dict(name=name,step=m.st.step,revision=s._revision,evidence=evidence,options=rows,blocked=why,continuing=continuing,recovery=recover,checks=diagnostics,
                next='approach' if continuing else 'select' if rows else 'stop' if m.st.terminated or m.st.truncated else 'review')

def _same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)

def execute(s,option,steps=25):
    if type(option)!=dict or type(steps)!=int or steps<=0:raise ValueError('option and steps')
    name,arm=option.get('name'),option.get('arm')
    if arm not in decision10.ARMS:raise ValueError('explicit arm required')
    if (not (s._m.st.terminated or s._m.st.truncated) and
            getattr(s._m,'_measurement_step',s._m.st.step)!=s._m.st.step):
        return dict(completed=False,primitive_requests=0,reason='no current observation',next='review')
    menu_now=menu(s,name,arm,option.get('height'),remember=False)
    row=next((v for v in menu_now['options'] if _same(v,option)),None)
    if not row:
        s._m._write(dict(op='selection_expired',choice=deepcopy(option),step=s._m.st.step))
        return dict(completed=False,primitive_requests=0,reason='changed or ineligible option',
                    next='stop' if menu_now['next']=='stop' else 'review',current=menu_now)
    m=s._m
    focus13.focus(s,name,arm,row['height'])
    m._write(dict(op='decision_selected',step=m.st.step,name=name,arm=arm,
                  choice=deepcopy(row),index=menu_now['options'].index(row),steps=steps))
    if row['kind']=='pregrasp':
        # Only the checked preparation path can stamp a new measured grasp.
        # Pin the exact selected contact geometry across the second preview.
        m._selected_pregrasp=deepcopy(row)
        try:result=s.prepare(arm,name,height=row['height'],steps=steps)
        finally:del m._selected_pregrasp
    else:
        result=alt.dispatch(s,row,steps,menu_now['options'])
    result=deepcopy(result)
    result['selection']=row['kind']
    result['hold_confirmed']=False
    cp=result.get('checkpoint') or {}
    if m.st.terminated or m.st.truncated or result.get('ended') or cp.get('action')=='stop' or result.get('next')=='stop':
        result['next']='stop'
    elif cp.get('action') not in (None,'continue'):
        result['next']=cp['action']
    elif not result.get('completed') or not workflow._arrived(m,arm,row['step']):
        result['next']='replan' if not result.get('actions_used') and not m._bad_receipt(arm) else 'inspect'
    elif row['kind']!='pregrasp':
        result['next']='remeasure' if (result.get('observation') or {}).get('measurement')!='relocalize' else 'relocalize'
    else:
        result['next']='approach' if workflow.ready(s,arm,name) else 'inspect'
    m._write(dict(op='decision_result',name=name,arm=arm,step=m.st.step,
                  start=row['step'],kind=row['kind'],executed=result.get('actions_used'),
                  requests=result.get('primitive_requests',0),completed=bool(result.get('completed')),
                  next=result['next']))
    return result

def update(s):
    """At the Program boundary offer both free hands from the new observation.
    No motion, task labels, user code or future tape reads in this step."""
    m=s._m
    if m.st.terminated or m.st.truncated or s._draft:return None
    focus=focus13.select(s)
    if not focus:return None
    name,preferred,h=focus
    if name not in s._live:return None
    # A paused old program is not a reason to suppress alternatives for the
    # next program. Use a private future program number, never a future frame.
    c=workflow.shadow(s)
    c._m._program=m._program+1
    import jsrua.planning.motionplan as motionplan
    bundle=motionplan.plan(c,name,None,h,remember=False)
    rows=bundle['options']
    chosen=[]
    proposal=deepcopy(bundle.get('proposal',{}))
    if 'index' in proposal:
        chosen.append(rows[proposal['index']])
        proposal['index']=0
    for x in rows:
        if not any(y['arm']==x['arm'] for y in chosen):chosen.append(x)
    report=dict(name=name,step=m.st.step,evidence=bundle['evidence'],requested=preferred,options=[_compact(x) for x in chosen],
                uid=m.labels.get(name), checks=bundle['checks'],
                blocked=bundle['blocked'],height=h,api='s.decide(name, height=height); s.execute(row)')
    report['proposal']=proposal
    last=getattr(m,'_decision_receipt',{})
    if last.get('step')==m.st.step and last.get('uid') and last['uid']==m.labels.get(name) and (preferred is None or last['arm']==preferred):report['outcome']=deepcopy(last)
    # Compare actual finger travel with visible geometry in TCP space.
    # A successful native planner return is not a contact measurement.
    f=getattr(m,'_feedback',None) or {}
    arm=f.get('arm')
    if arm in decision10.ARMS and f.get('method')=='move_to' and f.get('step')==m.st.step:
        report['arrival']=arrival(c,name,arm,f)
    if bundle['recovery']:report['recovery_options']=bundle['recovery']
    if bundle['continuing']:
        report.update(continuing=bundle['continuing'],recovery='prioritize measured pregrasp before moving another hand')
    elif not rows:
        report.update(recovery='check binding or receipt before moving')
        where=c.where(name)
        if where.get('xyz') is None:
            report.update(recovery='locate in current images; use s.observe(name, rc, camera=...) only with matching identity; on rejection measure a fresh name and recheck, never inherit contact')
        else:
            for arm in decision10.ARMS:
                if not peer_conflict(c._m,name,arm) and workflow.ready(c,arm,name):
                    report.update(recovery='verify current approach; use s.approach(arm,name) before a separate close',arm=arm)
    if proposal.get('kind')=='reanchor':
        # A site edit has no executable motion row. Bind it to a new
        # preview so a saved suggestion cannot supply stale coordinates.
        report['api']="d=s.decide(name, height=height); s.reanchor(name, **d['proposal']['measurement']) if d['proposal']['kind']=='reanchor' else None"
        report['recovery']='Check the replacement in RGB. A successful edit changes the site only. Decide again before motion.'
    m._write(dict(op='decision_feedback',step=m.st.step,name=name,
                  evidence=report['evidence'],proposal=report.get('proposal'),outcome=report.get('outcome'),options=deepcopy(chosen),blocked=bundle['blocked'],recovery=deepcopy(bundle['recovery']),checks=bundle['checks'],arrival=report.get('arrival')))
    return report


def arrival(c,name,arm,f):
    import jsrua.planning.front_layer as grasp10
    m=c._m
    report=dict(arm=arm,contact_authorized=False,tcp_error_mm=round(f['tcp_mm'],2) if f.get('tcp_mm') is not None else None,
        motor=f.get('reason'),site='unknown',next='verify current site')
    import jsrua.revision.refine as refine13
    report['refinement']=refine13.assess(c,name,arm,f)
    if not refine13.compatible(c,name,arm,f):
        report.update(tcp_error_mm=None,motor='unmatched receipt')
        return report
    report['motor_scope']='named' if f.get('approach_check') else 'arm only'
    if report['refinement']['status']=='unknown':return report
    if _reason(c,name,arm) not in (None,'review active contact or pending load'):return report
    q=m.get(name)
    hand=m.st.arm(arm)
    w=grasp10.contact_window(arm,hand,q,m.frames,m.features.get(name))
    j=grasp10.jaw_evidence(arm,hand,q,m.frames,m.features.get(name))
    from scipy.spatial.transform import Rotation
    R=Rotation.from_quat(np.roll(hand.tcp_quat,-1)).as_matrix()
    jaw_tilt=float(np.degrees(np.arcsin(np.clip(abs(R[2,1]),0.,1.))))
    ref=np.subtract(hand.tcp_pos,q['anchor'])
    report.update(jaw_tilt_deg=round(jaw_tilt,2),tcp_minus_anchor_mm=np.round(1000*ref,2).tolist(),
        site=w['status'],window=w.get('reason'),gap_mm=w.get('gap_mm'),
        pads={k:v['status'] for k,v in j['sides'].items()},opposition=j['status'],
        next='review measured approach before closing' if j['status']=='opposed' else
        'open approach: recheck orientation and working depth from actual TCP' if w['status']!='supported' else
        'one local patch is insufficient: inspect opposing side or reorient in free space')
    return report
