"""Advisory review of one incremental, open-hand approach.

A chain of local translations can quietly turn tracking error into a change
of target. Keep the measured line from the first translation and compare the
very next requested TCP with the same axial depth on that line. Neither a
simulator nor an authority over control. All distances are metres internally.
"""
import hashlib
import json
import numpy as np
from binding7 import carry6 as rgbd
from jsrua.planning.path import CLEARANCE, NOISE
from jsrua.planning.front_layer import _fingers
from jsrua.memory.observations import _external, _REACH
from jsrua.revision.feedback import _pose
from jsrua.scene.entity import changed


def _mm(m):
    return round(float(m)*1000,3)


def _token(scene):
    # Even a reused ID can refer to a newly chosen part. Do not span programs.
    keys=('_program','labels','features','intent','requested','goal_hints','_await_touch','failures')
    return json.dumps([getattr(scene,k,None) for k in keys],sort_keys=True,allow_nan=False,
                      default=lambda x: x.tolist())


def _frames(fs):
    out={k:rgbd._frame(f) for k,f in fs.items() if k in ('head','right_wrist','left_wrist')}
    for xyz,rgb,K,E in out.values():
        if (not np.allclose(K[2],[0.,0.,1.]) or not np.allclose(E[:,:3]@E[:,:3].T,np.eye(3),atol=1.e-4) or
                np.linalg.det(E[:,:3])<=0):
            raise ValueError('calibration')
    return out


def _calibration(prev,cur,arm,p,R,q,S,other_before,other_after):
    """Verify rigid wrist motion and static head against the original poses."""
    for k,old in prev.items():
        new=cur[k]
        if old[0].shape!=new[0].shape or not np.allclose(old[2],new[2],atol=1.e-6):return False
        a,b=old[3],new[3]
        if k=='head':
            if not np.allclose(a,b,rtol=0.,atol=1.e-6):return False
            continue
        if k==arm+'_wrist':
            x,U,y,V=p,R,q,S
        else:
            x,U,_=other_before
            y,V,_=other_after
        # Both wrists must move rigidly with their own hand. Neither the
        # image nor the calibration on a resting arm may fake parallax.
        if (np.linalg.norm((a[:,:3]@x+a[:,3])-(b[:,:3]@y+b[:,3]))>NOISE or
                _REACH*np.linalg.norm(a[:,:3]@U-b[:,:3]@V)>NOISE):return False
    return True


def _digest(fs):
    sig=hashlib.blake2s(digest_size=16)
    for k in sorted(fs):
        sig.update(k.encode())
        for x in fs[k]:sig.update(np.ascontiguousarray(x))
    return sig.digest()


def _other(st,arm):
    p,R,g=rgbd._hand(st,'left' if arm=='right' else 'right')
    return p.copy(),R,g


def _still(a,b):
    p,r,g=a
    q,s,h=b
    return (abs(g-h)<=1.e-5 and np.linalg.norm(p-q)<=NOISE and
            _REACH*np.linalg.norm(s-r,ord=2)<=NOISE)


def _request(scene,st,arm,kw):
    if (arm not in ('left','right') or kw.get('arm')!=arm or
            st.terminated or st.truncated or
            any(getattr(scene,key,{}).get(arm) for key in
                ('touching','contact_modes','lines','_close_issues','commitments'))):
        return
    if getattr(scene,'mem',None) is not None and scene.mem.held(arm):return
    # A user-specified wrist orientation or change of opening is a new intent.
    if kw.get('quat') is not None or kw.get('gripper') is not None or kw.get('val') is not None:return
    eef,tip,rot,g=_pose(st.arm(arm))
    R=rot.as_matrix()
    goal=np.asarray(kw['xyz'],float)
    if goal.shape!=(3,) or not np.isfinite(goal).all() or g<.5:return
    delta=goal-eef
    length=float(np.linalg.norm(delta))
    if (length<=NOISE or length>_REACH or delta@R[:,0]<=NOISE or
            np.linalg.norm(np.cross(delta,R[:,0]))>NOISE):return
    other=_other(st,arm)
    if np.linalg.norm(tip-other[0])<=2*_REACH+length:return
    return tip,R,g,delta,other


def _matches(history,scene,st,frames,cmd):
    if not history:return False
    p,R,g,d,other=cmd
    u=history['axis']
    return (history['step']==st.step and history['token']==_token(scene) and
            _still(history['opposite'],other) and _still(history['last'],(p,R,g)) and
            _REACH*np.linalg.norm(R-history['R'],ord=2)<=CLEARANCE*2 and
            d@u>0 and np.linalg.norm(np.cross(d,u))<=NOISE and
            np.linalg.norm(np.cross(history['command_sum']+d,u))<=NOISE and
            _digest(frames)==history['digest'])


def _executed(report):
    # Offline prefix reconstruction records zero new sends and the old count
    # separately. The owner must still verify the recorded command/path ledger.
    n=report.get('executed_steps')
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<=0:return False
    if report.get('offline_reconstruction') is True:
        return report.get('sent_in_process')==0 and report.get('archive_executed')==n
    return report.get('sent_in_process',n)==n


def advance(scene,arm,method,kw,old_state,previous_frames,report):
    """After every primitive, retain only a contiguous sequence of real arrivals."""
    prior=getattr(scene,'_line_history',{}).get(arm)
    scene._line_history={}
    prior_notice=getattr(scene,'_line_inspections',None)
    if prior_notice and scene.st.step!=prior_notice[0][0]:
        scene._line_inspections=None
    try:
        st=scene.st
        if (method!='move_to' or st.step!=old_state.step+1 or st.terminated or st.truncated
                or not report or report.get('receipt_error')
                or getattr(scene,'_measurement_step',st.step)!=st.step or report.get('terminated')
                or report.get('truncated') or report.get('stop_reason','completed')!='completed'
                or report.get('dispatch','returned')!='returned' or report.get('arm')!=arm
                or report.get('step',st.step)!=st.step or report.get('method')!=method
                or report.get('action')!='continue' or not report.get('pose_ok')
                or not report.get('moved') or not report.get('fresh')
                or report.get('held') is not False or not _executed(report)):
            return
        cmd=_request(scene,old_state,arm,kw)
        if cmd is None:return
        p,R,g,d,other=cmd
        tip,rot,jaw=rgbd._hand(st,arm)
        if (abs(g-jaw)>1.e-5 or not np.isfinite(np.asarray(report['after_tcp'])).all()
                or not np.isfinite(np.asarray(report['goal_tcp'])).all()
                or np.linalg.norm(tip-report['after_tcp'])>NOISE or
                np.linalg.norm(p+d-report['goal_tcp'])>NOISE or
                not _still(other,_other(st,arm)) or np.linalg.norm(tip-other[0])<=2*_REACH or
                (tip-p)@d<=NOISE*np.linalg.norm(d)):return
        prev,cur=_frames(previous_frames),_frames(scene.frames)
        if (not cur or prev.keys()!=cur.keys() or not changed(prev,cur)
                or not _calibration(prev,cur,arm,p,R,tip,rot,other,_other(st,arm))):return
        if (_matches(prior,scene,old_state,prev,cmd) and
                _calibration(prior['initial'],cur,arm,prior['origin'],prior['R'],tip,rot,prior['opposite'],_other(st,arm))):
            row=prior.copy()
        else:
            row=dict(start=old_state.step,origin=p.copy(),R=R.copy(),axis=d/np.linalg.norm(d),
                     token=_token(scene),opposite=other,command_sum=np.zeros(3),
                     initial={k:tuple(x.copy() for x in f) for k,f in prev.items()})
        row.update(step=st.step,last=(tip.copy(),rot.copy(),jaw),digest=_digest(cur),
                   command_sum=row['command_sum']+d,offline=bool(report.get('offline_reconstruction')))
        scene._line_history[arm]=row
    except (AttributeError,TypeError,KeyError,ValueError,IndexError,OverflowError):
        return


def _rays(x,c,unit,frames):
    """Per-camera current direct ray AND neighbouring consensus; abstain on holes."""
    hit,empty,bad,votes=rgbd._rays(x,c,unit,frames)
    ok=hit&~bad&~empty
    direct={}
    errors={}
    for cam,f in frames.items():
        uv,z,px=rgbd._project(x,f)
        u,v=np.rint(uv).astype(int).T
        h,w=f[0].shape[:2]
        inside=(u>=0)&(u<w)&(v>=0)&(v<h)&rgbd.visible(z,0.)
        ids=np.clip(v,0,h-1),np.clip(u,0,w-1)
        world=f[0][ids].astype(float)
        projected,depth,_=rgbd._project(world,f)
        good=(inside&np.isfinite(world).all(1)&world.any(axis=1)&rgbd.visible(depth,0.)
              &(np.abs(projected-np.c_[u,v]).max(1)<.5))
        tol=3*np.maximum(px,unit)
        ok&=~(good&(depth-z>tol))
        errors[cam]=np.linalg.norm(world-x,axis=1)
        direct[cam]=(good&votes[cam]&(errors[cam]<=tol)
                     &rgbd._similar(f[1][ids].astype(float),c))
    return {k:v&ok for k,v in direct.items()},errors


def _eye(f):
    E=f[3]
    return -E[:,:3].T@E[:,3]


def _proof(history,cur,arm,p,R,g,end,alt):
    """The SAME external patch must be measured from different eyes and times."""
    ref=history['initial']
    pads,_,r,_=_fingers(arm,g)
    offsets=pads[:4]@R.T
    r=r[:4]
    start=p+offsets
    finish=end+offsets
    line=alt+offsets
    best=None
    for cam,f in cur.items():
        xyz,rgb,_,_=f
        for j,target in enumerate(finish):
            # A capped pixel crop, no segmentation or actor state.
            uv,z,unit=rgbd._project(target,f)
            if not np.isfinite(uv).all() or z<=0:continue
            radius=r[j]+CLEARANCE
            width=int(min(max(xyz.shape[:2]),np.ceil(radius/max(1.e-6,unit)*2)+2))
            u,v=np.rint(uv).astype(int)
            a,b=max(0,v-width),max(0,u-width)
            if v+width<a or u+width<b:continue
            patch=xyz[a:v+width+1,b:u+width+1]
            row,col=np.where(np.linalg.norm(patch-target,axis=2)<radius)
            if len(row)<4:continue
            idx=np.linspace(0,len(row)-1,min(512,len(row)),dtype=int)
            rc=(row[idx]+a,col[idx]+b)
            x=xyz[rc].astype(float)
            c=rgb[rc].astype(float)
            uv,z,scale=rgbd._project(x,f)
            if not np.isfinite(scale).all() or not (scale>0).all():continue
            unit=float(np.median(scale))
            gap=np.linalg.norm(x-target,axis=1)-r[j]
            def gap_to(poses):
                return (np.linalg.norm(x[:,None]-poses,axis=2)-r).min(1)
            before,alternative=gap_to(start),gap_to(line)
            keep=(rgbd.visible(z,0.)&((np.abs(uv-np.c_[rc[1],rc[0]]).max(1))<.5)
                  &(gap<CLEARANCE)&(alternative>CLEARANCE)&(before>CLEARANCE)
                  &(alternative-gap>CLEARANCE)&(before-gap>unit)&(x!=0).any(axis=1))
            if keep.sum()<4:continue
            keep&=_external((x-p)@R,arm,unit)
            keep&=_external((x-history['origin'])@history['R'],arm,unit)
            if keep.sum()<4:continue
            current,new_errors=_rays(x,c,unit,cur)
            prior,errors=_rays(x,c,unit,ref)
            # A coarse witness can support the presence of a surface yet not
            # resolve the remaining margin. Require an independent remeasurement
            # in the old frames precise enough for THIS decision boundary.
            # Bound all three gap comparisons by the largest allowed
            # sample displacement. This does not bound calibration bias.
            precision=np.minimum.reduce([np.full_like(gap,CLEARANCE*.5),CLEARANCE-gap,
                        before-CLEARANCE,alternative-CLEARANCE])
            # Counting a static camera twice cannot confirm a near-threshold
            # gap. Require a distinct viewpoint for the precision witness,
            # even for a moving wrist with the same physical camera id.
            eye=_eye(f)
            def independent(k):
                a=_eye(ref[k])
                if np.linalg.norm(a-eye)<=4*unit:return np.zeros(len(x),bool)
                u=x-a
                v=x-eye
                lateral=np.linalg.norm(np.cross(u,v),axis=1)
                return lateral>4*unit*np.maximum(np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1))
            distances=np.stack([np.where(ok&independent(k),errors[k],np.inf) for k,ok in prior.items()])
            error=distances.min(axis=0)
            keep&=(error<precision)&(scale<precision)
            for witness,past in prior.items():
                if (witness==cam or np.linalg.norm(_eye(ref[witness])-_eye(f))<=4*unit or
                        np.linalg.norm(_eye(cur[witness])-_eye(f))<=4*unit or
                        np.linalg.norm(_eye(ref[witness])-_eye(ref[cam]))<=4*unit):continue
                usable=keep&current[cam]&past
                if usable.sum()<4 or not rgbd._span(x[usable],unit):continue
                # Three independent source pixels do not prove three distinct
                # measurements at the other resolution. Require a spread.
                rays=rgbd._project(x[usable],ref[witness])[0]
                count=len(np.unique(np.rint(rays),axis=0))
                if count<2:continue
                i=int(np.argmin(np.where(usable,gap,np.inf)))
                both=usable&current.get(witness,False)&(new_errors[witness]<precision)
                stereo=bool(both.sum()>=4 and rgbd._span(x[both],unit) and
                    len(np.unique(np.rint(rgbd._project(x[both],cur[witness])[0]),axis=0))>=2)
                if stereo:i=int(np.argmin(np.where(both,gap,np.inf)))
                distinct=bool(distances[tuple(prior).index(witness),i]<precision[i])
                prev_camera=witness if distinct else tuple(prior)[int(distances[:,i].argmin())]
                separate=prev_camera!=cam
                key=(separate,stereo,-float(gap[i]))
                if best is None or key>best[0]:
                    prev_uv=rgbd._project(x[i],ref[prev_camera])[0]
                    best=key,dict(pad='link7' if j<2 else 'link8',pad_sphere=j,
                        previous_camera=witness,camera=cam,rc=[int(v[i]) for v in rc],
                        reference_match_camera=prev_camera,reference_match_mm=_mm(errors[prev_camera][i]),
                        precision_mm=float(1000*precision[i]),error_mm=float(1000*errors[prev_camera][i]),
                        precision_source='different_camera' if separate else 'moving_camera',
                        surface_only=not separate,coarse_witness=not distinct,
                        reference_match_rc=np.rint(prev_uv[::-1]).astype(int).tolist(),
                        witness_mm=_mm(errors[witness][i]),point=x[i].tolist(),matched=int(usable.sum()),reference_pixels=count,
                        current_stereo=stereo,stereo_matches=int(both.sum()),
                        kind='old and current depth agree at this sample; not a contact test',
                        gap_mm=_mm(gap[i]),current_gap_mm=_mm(before[i]),
                        reference_line_gap_mm=_mm(alternative[i]),pixel_mm=_mm(unit))
    return best[1] if best else None


def review(scene,arm,kw):
    """Pure advice for this move only. Never issue, rewrite or permit a command."""
    try:
        hist=getattr(scene,'_line_history',{}).get(arm)
        if not hist or getattr(scene,'_measurement_step',scene.st.step)!=scene.st.step:return
        cmd=_request(scene,scene.st,arm,kw)
        if cmd is None:return
        cur=_frames(scene.frames)
        if not _matches(hist,scene,scene.st,cur,cmd):return
        p,R,g,d,other=cmd
        end=p+d
        rel=end-hist['origin']
        alt=hist['origin']+hist['axis']*(rel@hist['axis'])
        drift=float(np.linalg.norm(end-alt))
        if drift<=NOISE:return
        result=dict(step=int(scene.st.step),arm=arm,reference_step=int(hist['start']),
            action='continue',reason='line_offset_only',advisory=True,dual_evidence=False,
            offline_reconstruction=hist['offline'],
            lateral_mm=_mm(drift),request_tcp=end.tolist(),line_tcp=alt.tolist(),
            clearance_mm=_mm(CLEARANCE))
        if drift<=CLEARANCE:return result
        evidence=_proof(hist,cur,arm,p,R,g,end,alt)
        if evidence:
            result.update(action='inspect',reason='off_line_open_pad_margin',
                          dual_evidence=not evidence['surface_only'],evidence=evidence)
        return result
    except (AttributeError,TypeError,ValueError,KeyError,IndexError,OverflowError):
        return


def _integer(x):
    return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_))


def _clear_for_line(scene,arm):
    """An intentionally narrow scope, independent of a named route or contact."""
    st=scene.st
    if st.terminated or st.truncated or getattr(scene._r,'done',False) is True:
        return 'terminal'
    if (scene.mem._step!=st.step or scene.mem._ended or not scene.frames or
            (st.step and getattr(scene,'_measurement_step',None)!=st.step)):
        return 'need current observation'
    if getattr(scene,'_unanswered_hover',{}) or getattr(scene,'_submitting_hover',set()):
        return 'unconfirmed previous hover, require fresh observation'
    if getattr(scene,'_routing',False) or getattr(scene,'_active_reference',None):
        return 'named motion in progress'
    if getattr(scene.pipe,'blocked',None) is not None and scene.pipe.blocked==scene._program:
        return 'previous motion rejected'
    if scene.mem._watch or scene.mem._pending or any(
            getattr(t,'contact',None) is not None or t.row.get('state') in ('pending','held')
            for t in scene.mem._tracks.values()):
        return 'unresolved hand contact'
    for side in ('left','right'):
        if (not np.isclose(float(st.arm(side).gripper),1.,rtol=0.,atol=1.e-5) or
                scene.mem.held(side) or scene.motion_evidence(side)):
            return 'require two free open hands'
        if any(side in getattr(scene,k,{}) for k in
               ('_await_touch','_close_issues','commitments','requested','_seat_witness')):
            return 'reserved hand or contact'
        if any(getattr(scene,k,{}).get(side) for k in
               ('lines','touching','contact_modes','overlap')):
            return 'active named contact'
        check=scene.checkpoint(side)
        if check.get('step')!=st.step or check.get('action')!='continue':
            return 'review '+side+' checkpoint: '+str(check.get('reason'))
    return None


def _line_arrival(scene,arm,start,before,target,ret,substeps):
    """Verify a new, complete native move against the measured state and ledger."""
    f=getattr(scene,'_feedback',None)
    if not f or f is before or f.get('offline_reconstruction'):
        return 'no new live receipt'
    if f.get('receipt_error'):return f['receipt_error']
    if (not _executed(f) or f.get('step')!=start+1 or scene.st.step!=start+1 or
            f.get('method')!='move_to' or f.get('arm')!=arm or not f.get('fresh')
            or f.get('sent_in_process')!=f['executed_steps'] or f.get('dispatch')!='returned'):
        return 'unconfirmed motion'
    if (getattr(ret,'arm',None)!=arm or not getattr(ret,'planned',False) or
            not getattr(ret,'reached',False) or getattr(ret,'stop_reason',None)!='completed' or
            getattr(ret,'terminated',False) or getattr(ret,'truncated',False) or
            not _integer(ret.actions_used) or ret.actions_used!=f['executed_steps']):
        return 'motion did not finish'
    # RPent sets waypoints to the actual (possibly shorter) sampled path.
    # A short plan may finish; a partially executed plan may not continue.
    n=getattr(ret,'waypoints',None)
    if not _integer(n) or n!=ret.actions_used or n>substeps:
        return 'incomplete waypoint receipt'
    if f.get('action')!='continue' or not f.get('pose_ok') or f.get('held') is not False:
        return f.get('reason') or 'inspect endpoint'
    hand=scene.st.arm(arm)
    actual=np.asarray(hand.eef_pos,float)
    final=np.asarray(getattr(ret,'final_eef_pos',None),float)
    dist=np.asarray(getattr(ret,'final_dist_m',None),float)
    if (not np.array_equal(target,getattr(ret,'target_xyz',None))
            or final.shape!=(3,) or dist.shape!=() or not 0<=float(dist)<=.01
            or not np.allclose(actual,final,atol=NOISE,rtol=0.)
            or not np.isclose(dist,np.linalg.norm(actual-target),atol=NOISE,rtol=0.)
            or not np.allclose(hand.tcp_pos,f['after_tcp'],atol=NOISE,rtol=0.)):
        return 'endpoint or target mismatch'
    return None


def _guarded_review(scene,arm,kw,frames):
    """Keep only measured stop evidence at this exact state and destination.

    A program boundary or alias can invalidate intent, not the measured gap
    for the very same next step. Never memoize permissions or raw advice.
    """
    from copy import deepcopy
    st=scene.st
    def pose(side):
        h=st.arm(side)
        return (tuple(h.eef_pos),tuple(h.tcp_pos),tuple(getattr(h,'eef_quat',h.tcp_quat)),
                tuple(h.tcp_quat),float(h.gripper))
    prior=getattr(scene,'_line_inspections',None)
    note=None if prior else review(scene,arm,kw)
    if not prior and (not note or note['action']!='inspect'):return note
    stamp=(st.step,pose('left'),pose('right'),_digest(frames))
    key=(arm,tuple(kw['xyz']))
    if prior and prior[0]!=stamp:
        scene._line_inspections=prior=None
    if prior and key in prior[1]:
        return deepcopy(prior[1][key])
    if note is None:note=review(scene,arm,kw)
    if (note and note['action']=='inspect' and note['reason']=='off_line_open_pad_margin'
            and note.get('evidence') and note['step']==st.step and note['arm']==arm):
        notices=dict(prior[1]) if prior else {}
        notices[key]=deepcopy(note)
        scene._line_inspections=(stamp,notices)
    return note


def advance_line(scene,arm,delta,count,*,substeps=8):
    """Execute up to count explicit relative EEF translations in world metres.

    Opt in to stopping BEFORE an off-line pad warning. The next waypoint is
    always measured EEF + delta. No lateral correction, grasp, retry, hidden
    camera motion, or substitution of line_tcp for an EEF command.
    """
    from binding7.kin4 import _BIAS
    if arm not in ('left','right'):raise ValueError('arm')
    if not _integer(count) or not _integer(substeps) or not 2<=substeps<=8 or not 1<=count<=24:
        raise ValueError('positive count up to 24 and 2..8 substeps')
    d=np.asarray(delta)
    if d.shape!=(3,) or d.dtype.kind not in 'fiu' or not np.isfinite(d).all():
        raise ValueError('finite three-vector in world metres')
    d=d.astype(float)
    length=float(np.linalg.norm(d))
    # Public near-surface guidance (robotwin.move_to) is 5-10 mm per
    # increment. Bound a single authorization to one EEF-to-TCP span.
    if not .005-1.e-12<=length<=.010+1.e-12 or length*count>_BIAS+1.e-12:
        raise ValueError('5-10 mm per increment, at most one tool length total')
    axis=d/length
    count,substeps=int(count),int(substeps)
    start=scene.st.step
    result=dict(arm=arm,initial_step=start,delta=d.tolist(),count=count,substeps=substeps,
                stages=[],primitive_requests=0,actions_used=0,executed=0,completed=False,check=[])
    def end(reason,*,next_action='inspect',**kw):
        from copy import deepcopy
        ret=dict(result,step=scene.st.step,reason=reason,next=next_action,**kw)
        scene._write(deepcopy(dict(op='advance_line',**ret)))
        return ret

    first=None
    anchor=None
    for i in range(count):
        why=_clear_for_line(scene,arm)
        if why:return end(why,next_action='stop' if why=='terminal' else 'inspect')
        st=scene.st
        eef,tip,rot,g=_pose(st.arm(arm))
        R=rot.as_matrix()
        if first is None:
            first=(tip.copy(),R.copy(),_other(st,arm),_token(scene))
        origin,R0,peer,token=first
        target=eef+d
        kw=dict(arm=arm,xyz=target.tolist(),substeps=substeps)
        if getattr(st,'actions_left',(count-i)*substeps)<(count-i)*substeps:
            return end('insufficient remaining action budget',withheld=kw)
        cmd=_request(scene,st,arm,kw)
        hist=getattr(scene,'_line_history',{}).get(arm)
        frames=_frames(scene.frames)
        if not frames:return end('missing calibrated observation',withheld=kw)
        on_line=bool(cmd and _matches(hist,scene,st,frames,cmd))
        # A rigid wrist can rotate by a small amount over several increments.
        # Compare a continuation with the existing axis, not that drifted axis.
        ref=hist['axis'] if on_line else R0[:,0]
        if (not cmd or np.linalg.norm(tip-eef-_BIAS*R[:,0])>NOISE or
                np.linalg.norm(np.cross(count*d,ref))>NOISE or
                np.linalg.norm(tip-peer[0])<=2*_REACH+(count-i)*length or
                not _still(peer,_other(st,arm)) or token!=_token(scene) or
                (tip+d-origin)@axis>count*length+NOISE):
            return end('outside declared open-hand approach',withheld=kw)
        if i and (not on_line or hist['start']!=anchor):
            return end('approach reference changed',withheld=kw)
        note=_guarded_review(scene,arm,kw,frames)
        if note and note['action']=='inspect':
            evidence=note['evidence']
            return end(note['reason'],withheld=kw,diagnostic=note,
                       check=[dict(camera=evidence['camera'],rc=evidence['rc'])])
        # An absent prior at the start is valid. A lost prior in a continuing
        # segment must not silently reset an accumulated tracking error.
        if on_line and not note:
            rel=tip+d-hist['origin']
            if np.linalg.norm(np.cross(rel,hist['axis']))>NOISE:
                return end('no valid incremental comparison',withheld=kw)
        prior=getattr(scene,'_feedback',None)
        prev=st.step
        native_count=getattr(st,'take_action_cnt',None)
        result['primitive_requests']+=1
        try:
            ret=scene._r.move_to(arm,kw['xyz'].copy(),substeps=substeps)
        except Exception as exc:
            # Unknown send count. Never retry or invent zero executed steps.
            result['actions_used']=None
            return end('motion raised '+type(exc).__name__,next_action='stop',
                       unconfirmed=kw)
        n=getattr(ret,'actions_used',None)
        valid=_integer(n) and n>=0
        result['actions_used']=result['actions_used']+int(n) if valid else None
        pending=dict(command=kw,actions_used=int(n) if valid else None)
        if scene.st.terminated or scene.st.truncated:
            return end('terminal',next_action='stop',unconfirmed=pending)
        if (native_count is not None and (not valid or
                getattr(scene.st,'take_action_cnt',None)!=native_count+int(n))):
            result['actions_used']=None
            return end('native count mismatch',unconfirmed=pending)
        why=_line_arrival(scene,arm,prev,prior,target,ret,substeps)
        if why:return end(why,unconfirmed=pending)
        hist=getattr(scene,'_line_history',{}).get(arm)
        if not hist or hist.get('step')!=prev+1 or hist.get('offline'):
            return end('no current calibrated arrival',unconfirmed=pending)
        if i==0:anchor=hist['start']
        if (hist['start']!=anchor or token!=_token(scene) or
                not _still(peer,_other(scene.st,arm))):
            return end('approach reference changed',unconfirmed=pending)
        at=np.asarray(scene.st.arm(arm).tcp_pos,float)
        along=(at-tip)@axis
        if ((at-origin)@axis>(i+1)*length+NOISE or
                along>length+NOISE or along<=max(NOISE,np.linalg.norm(np.cross(at-tip,axis)))
                or np.linalg.norm(at-peer[0])<=2*_REACH):
            return end('outside measured advance window',unconfirmed=pending)
        why=_clear_for_line(scene,arm)
        if why:return end(why,next_action='stop' if why=='terminal' else 'inspect',unconfirmed=pending)
        result['executed']+=1
        result['stages'].append(dict(step=scene.st.step,eef=kw['xyz'],actions_used=int(n)))
    result['completed']=True
    return end('declared increments completed',next_action='review')
