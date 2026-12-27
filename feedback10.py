"""Endpoint feedback from public PyRUA ArmState only, without executing commands.

WorldRUA execution/move.py compares measured TCP and intended TCP. Here
PyRUA sends EEF xyz and wxyz quaternion, and exposes only a commanded
gripper value. A scene observer, never the jaw command, supplies held.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _v(value,n=3):
    x=np.asarray(value,float)
    if x.shape!=(n,) or not np.isfinite(x).all():
        raise ValueError('invalid pose')
    return x


def _rot(value):
    q=_v(value,4)
    if not np.isclose(np.linalg.norm(q),1.,atol=.001):
        raise ValueError('expected unit [w,x,y,z]')
    return Rotation.from_quat(np.roll(q,-1))


def _quat(r):
    return np.roll(r.as_quat(),1).tolist()


def _grip(value):
    g=float(value)
    if not 0<=g<=1:raise ValueError('gripper command outside [0,1]')
    return g


def _angle(a,b):
    return float(np.rad2deg((a*b.inv()).magnitude()))


def _mm(v):
    return float(np.linalg.norm(v)*1000)


def _pose(hand):
    tcp=_v(hand.tcp_pos)
    eef=_v(hand.eef_pos)
    r=_rot(hand.tcp_quat)
    if hasattr(hand,'eef_quat') and _angle(r,_rot(hand.eef_quat))>.01:
        raise ValueError('TCP and EEF must use identical orientation')
    return eef,tcp,r,_grip(hand.gripper)


def measure(before,after,method,kw,observations_changed,*,executed_steps=None,held=None):
    """Return diagnostics even when a move failed. No sensor data are assumed.

    observations_changed means a caller checked image contents, not frame
    indices. Supply actions_used separately. held is True for verified load,
    False for verified free, otherwise None. Images can change independently
    of the object or the command, so fresh never certifies a successful hold.
    """
    if not isinstance(observations_changed,(bool,np.bool_)):
        raise ValueError('expected image change boolean')
    if held is not None and not isinstance(held,(bool,np.bool_)):
        raise ValueError('expected verified hold boolean or None')
    if held is not None:held=bool(held)
    if executed_steps is not None:
        if isinstance(executed_steps,bool) or not isinstance(executed_steps,(int,np.integer)) or executed_steps<0:
            raise ValueError('expected executed action count')
        executed_steps=int(executed_steps)
    x0,t0,r0,g0=_pose(before)
    x1,t1,r1,g1=_pose(after)
    x,r=x0,r0
    g=g0 if kw.get('gripper') is None else _grip(kw['gripper'])
    if method=='move_to':
        x=_v(kw['xyz'])
        if kw.get('quat') is not None:r=_rot(kw['quat'])
    elif method=='rotate_wrist':
        yaw=float(kw['delta_yaw_deg'])
        if not np.isfinite(yaw):raise ValueError('invalid yaw')
        r=Rotation.from_euler('z',yaw,degrees=True)*r0
    elif method in ('set_gripper','release'):
        g=_grip(kw['val'] if method=='set_gripper' else kw.get('val',1.))
    else:
        raise ValueError('unsupported primitive')
    # A jaw command has no Cartesian setpoint. Its residual is pose drift
    # relative to the preceding state, never an asserted planner target.
    offset=r0.inv().apply(t0-x0)
    goal=x+r.apply(offset)
    eef_mm,tcp_mm,angle=_mm(x-x1),_mm(goal-t1),_angle(r,r1)
    dt,dx,da=_mm(t1-t0),_mm(x1-x0),_angle(r1,r0)
    changed=bool(observations_changed)
    moved=max(dt,dx)>.5 or da>.25
    requested=max(_mm(x-x0),_mm(goal-t0))>.5 or _angle(r,r0)>.25
    fresh=bool(executed_steps and changed)
    grip_error=abs(g-g1)
    jaw=method in ('set_gripper','release') or abs(g-g0)>1e-5
    # Position tolerance matches PyRUA's Move.reached EEF distance, but
    # this additional test also requires TCP and angular agreement.
    pose_ok=max(eef_mm,tcp_mm)<=10. and angle<=3.
    if executed_steps is None:
        action,reason='inspect','execution_unconfirmed'
    elif not executed_steps:
        action,reason='replan','zero_steps'
    elif not changed:
        action,reason='inspect','unchanged_observation'
    elif grip_error>1e-5:
        action,reason='inspect','gripper_command_mismatch'
    elif jaw:
        action='inspect'
        reason='verify_release' if g>g0 else 'verify_coupling' if g<g0 else 'jaw_command_only'
    elif requested and not moved:
        action,reason='replan','no_arm_progress'
    elif not pose_ok and held is not False:
        action='inspect'
        reason='verify_payload_offset' if held else 'verify_hold_state'
    elif angle>3.:
        action,reason='reorient','orientation_miss'
    elif not pose_ok:
        action,reason='relocalize','position_miss'
    else:
        action,reason='continue','pose_within_tolerance'
    return dict(method=method,arm=kw.get('arm'),executed_steps=executed_steps,
                fresh=fresh,observations_changed=changed,held=held,
                eef_mm=eef_mm,tcp_mm=tcp_mm,angle_deg=angle,
                gripper_command_error=grip_error,gripper_mm=None,
                commanded_gripper=g,reported_command=g1,pose_ok=pose_ok,
                moved=moved,travel_mm=dt,eef_travel_mm=dx,rotation_deg=da,
                jaw_change=jaw,goal_tcp=goal.tolist(),goal_quat=_quat(r),
                after_tcp=t1.tolist(),after_quat=_quat(r1),
                tcp_residual_m=(goal-t1).tolist(),action=action,reason=reason)


def reference(arm,command,band=None):
    """Version-independent geometry of a requested, named free-space move.

    No identity inference from the nearest point, and no claim of clearance.
    The signed distance is the projection on the selected offset, not distance
    to an identified obstacle. It is valid only as a comparison to that plan.
    """
    if (not command or command.get('mode')!='measured' or not command.get('id')
        or not command.get('name') or command.get('touch') or command.get('load')
        or command.get('seat')):return None
    if band is not None and not 0.<band<np.inf:raise ValueError('invalid approach band')
    return dict(arm=arm,band=band,name=command['name'],uid=command['id'],step=command['step'],
                point=list(command['origin']),goal=list(command['end']),
                feature=command['feature'])


def review(scene,arm,ref,f):
    """Executed endpoint and visible target are distinct conditions.

    WorldRUA execution/move.py uses post-motion TCP for a missed move.
    Here an observation failure overrides an orientation correction, even
    when the motor target was reached. A failed plan cannot lose a site by
    this rule. Raw moves, holding, allowed contacts and jaw changes have
    separate handlers. No update to a surface or to its estimated position.
    """
    if (ref is None or ref['arm']!=arm or f.get('arm')!=arm or f.get('method')!='move_to'
            or f.get('receipt_error') not in (None,'motion_interrupted')
            or f.get('jaw_change') or f.get('held') is not False
            or not f.get('fresh') or not f.get('executed_steps')
            or f.get('step')!=scene.st.step or ref['step']+1!=scene.st.step
            or scene.st.terminated or scene.st.truncated
            or scene.st.arm(arm).gripper<.5 or scene.mem.held(arm)
            or not np.allclose(f['goal_tcp'],ref['goal'],rtol=0,atol=1.e-6)
            or not np.allclose(f['after_tcp'],scene.st.arm(arm).tcp_pos,rtol=0,atol=1.e-6)):
        return
    q=scene.get(ref['name'])
    live=bool(q and q['id']==ref['uid'] and q['state']=='visible' and
              q.get('views') and q.get('last_seen')==q.get('step')==f['step']
              and scene.bindarm(ref['name'],arm))
    if f.get('receipt_error'):
        if not live and f.get('executed_steps')==f.get('sent_in_process') and f['executed_steps']>0:
            scene._close_problem(arm,ref['name'],'lost on interruption')
            f['lost_on_interruption']=True
        return
    v=_v(ref['goal'])-_v(ref['point'])
    norm=np.linalg.norm(v)
    # Project the signed remainder onto the old approach line. At a
    # zero-offset waypoint there is no well-defined approach direction.
    left=None if norm<=1.e-6 else float(np.dot(_v(f['after_tcp'])-_v(ref['point']),v/norm))
    crossed=bool(left is not None and left<0.)
    risk=bool(f.get('moved')) and crossed and (not f['pose_ok'] or (ref.get('band') is not None and left < -ref['band']))
    info=dict(target=ref['name'],id=ref['uid'],feature=ref['feature'],step=f['step'],
              observed=live,planned_mm=float(1000*norm),
              remaining_mm=None if left is None else 1000*left,plane_crossed=crossed,requires_review=risk,
              band_mm=None if ref.get('band') is None else float(1000*ref['band']),
              motor_action=f['action'],motor_reason=f['reason'])
    f['approach_check']=info
    if not live or risk:
        # Losing a distant observation has no touch authority to cancel.
        # Stop now, but let a new measured observation resolve this warning.
        # Preserve a signed crossing even if the surface also disappeared.
        f.update(action='inspect',reason='approach_overrun' if risk else 'named_reference_lost')
        if not crossed and left is not None and left>(ref.get('band') or 0.):
            scene._view_loss(arm,ref)
        else:
            scene._close_problem(arm,ref['name'],f['reason'])
    scene._write(dict(op='approach_check',arm=arm,action=f['action'],reason=f['reason'],**info))

def view_arrival(arm,ref,old,new,ret,f):
    """Check a later free-space move against its actual same-arm receipt.

    This answers only the motor part. The caller revalidates the original
    named surface and any outstanding contact, transfer or holding hazards.
    """
    used=getattr(ret,'actions_used',None)
    # receipt() must already have validated the native return and counts.
    # replay9.archived_counts checks the exact command and execution prefix,
    # marks the old count separately and always reports zero new sends.
    if f.get('offline_reconstruction') is True:
        if f.get('sent_in_process')!=0 or f.get('archive_executed')!=used:return False
    elif f.get('sent_in_process')!=used:return False
    if (ref['arm']!=arm or not ref['step']<new.step or old.step+1!=new.step
            or f.get('method')!='move_to' or f.get('step')!=new.step or f.get('arm')!=arm
            or f.get('action')!='continue' or f.get('reason')!='pose_within_tolerance'
            or f.get('receipt_error') or f.get('dispatch')!='returned'
            or not (f.get('pose_ok') and f.get('fresh') and f.get('moved'))
            or f.get('jaw_change') or f.get('held') is not False
            or min(old.arm(arm).gripper,new.arm(arm).gripper)<.5
            or new.terminated or new.truncated or getattr(ret,'arm',None)!=arm
            or not getattr(ret,'planned',False) or not getattr(ret,'reached',False)
            or type(used) is not int or used<=0
            or f.get('executed_steps')!=used or getattr(ret,'stop_reason',None)!='completed'):
        return False
    check=f.get('approach_check')
    if check and (not check['observed'] or check['requires_review'] or check['plane_crossed']
                  or (check['target'],check['id'])!=(ref['name'],ref['uid'])):
        return False
    # A raw endpoint on or beyond the earlier surface must not retire the
    # guard merely because its own Cartesian goal was reached accurately.
    d=_v(ref['goal'])-_v(ref['point'])
    norm=np.linalg.norm(d)
    return bool(norm>1.e-6 and np.dot(_v(new.arm(arm).tcp_pos)-ref['point'],d/norm)>(ref.get('band') or 0.))


def retarget(report,hand,*,goal_tcp=None,payload_offset=None,goal_payload=None):
    """Recompute EEF from a fresh observed world target, never add drift twice.

    New values must be measured by the caller. For a verified held object
    use goal_payload and its measured world offset (object minus TCP).
    Rotation is then preserved. No release, auto-retry or motion dispatch.
    """
    def stop(why):return dict(status='inspect',reason=why,xyz=None,quat=None)
    if (not report['fresh'] or report['jaw_change'] or report['gripper_command_error']>1e-5
        or report['reason']=='no_arm_progress'):
        return stop(report['reason'])
    x,t,r,g=_pose(hand)
    if (_mm(t-_v(report['after_tcp']))>.5 or _angle(r,_rot(report['after_quat']))>.25
        or abs(g-report['reported_command'])>1e-5):
        return stop('stale_feedback')
    if report['held'] is None:return stop('verify_hold_state')
    if report['held']:
        if payload_offset is None or goal_payload is None or goal_tcp is not None:
            return stop('need_measured_payload_and_goal')
        goal=_v(goal_payload)-_v(payload_offset)
        target=r
    else:
        if payload_offset is not None or goal_payload is not None:
            return stop('no_verified_payload')
        if goal_tcp is None:return stop('need_fresh_target')
        goal=_v(goal_tcp)
        target=_rot(report['goal_quat'])
    if _mm(goal-t)<=.5 and _angle(target,r)<=.25:
        return stop('already_at_target')
    # This response cannot authorize an unexamined retry of a missed target.
    if _mm(goal-_v(report['goal_tcp']))<=.5:
        return stop('change_approach_before_retry')
    eef=goal-target.apply(r.inv().apply(t-x))
    return dict(status='candidate',reason='recheck_path',xyz=eef.tolist(),
                quat=_quat(target),goal_tcp=goal.tolist())



def jaw_matches(ret,arm,command,reported):
    """PyRUA Gripper has separate commanded target and final readback.
    Their agreement says nothing about contact force or object identity.
    """
    if getattr(ret,'arm',None)!=arm:return False
    def value(x):
        return (not isinstance(x,(bool,np.bool_)) and isinstance(x,(int,float,np.integer,np.floating))
                and np.isfinite(x) and 0<=x<=1)
    target,final=getattr(ret,'target',None),getattr(ret,'final',None)
    return bool(all(value(x) for x in (command,reported,target,final)) and
                abs(target-command)<=1.e-5 and abs(final-reported)<=1.e-5 and
                abs(final-command)<=1.e-5 and abs(command-reported)<=1.e-5)


def receipt(ret,arm,method,f,before,ledger):
    # Same local send ledger and native return. Requested substeps can
    # differ from actions used; only compare counters of executed actions.
    if (getattr(ret,'arm',arm)!=arm or ledger.get('arm',arm)!=arm or
            ledger.get('step',before)!=before or f['arm']!=arm):
        return 'motion_receipt_mismatch'
    used=getattr(ret,'actions_used',None)
    if (used is None or f.get('sent_in_process')!=used or
            f['executed_steps']!=used):
        return 'execution_count_mismatch'
    flags=('terminated','truncated')
    if any(bool(getattr(ret,k,False))!=bool(f.get(k,False)) for k in flags):
        return 'motion_terminal_mismatch'
    ended=any(f.get(k,False) for k in flags)
    if not ended and getattr(ret,'stop_reason',None)=='native_success':
        return 'motion_terminal_mismatch'
    if not used:return None
    if not ended and getattr(ret,'stop_reason',None)!='completed':
        return 'motion_interrupted'
    if f.get('dispatch')!='returned' and not (f.get('dispatch')=='arrival_mismatch'
            and method in ('move_to','rotate_wrist') and not getattr(ret,'reached',True)):
        return 'motion_dispatch_mismatch'
    if method=='move_to' and not getattr(ret,'planned',False):return 'motion_plan_mismatch'
    # A terminal may legitimately interrupt interpolation. The terminal
    # gate always stops the chain and cannot authorize another command.
    if (not ended and method in ('set_gripper','release') and not
            jaw_matches(ret,arm,f.get('commanded_gripper'),f.get('reported_command'))):
        return 'gripper_receipt_mismatch'
    return None


def arrival_error(ret,arm,report,before,step):
    if (not report or report.get('method')!='move_to' or report.get('arm')!=arm or
            getattr(ret,'arm',arm)!=arm or report.get('step')!=step or step<=before):
        return 'no measured endpoint'
    if getattr(ret,'stop_reason','completed') not in ('completed','native_success'):
        return 'motion_interrupted'
    if not ret.actions_used or report.get('executed_steps')!=ret.actions_used:
        return 'execution_count_mismatch'
    if (report.get('dispatch') not in (None,'returned','arrival_mismatch') or
            report.get('dispatch')=='arrival_mismatch' and ret.reached):
        return 'motion_dispatch_mismatch'
    return None


def control_report(motor,checkpoint):
    """An endpoint receipt describes one primitive. The decision is current.

    Keep bad receipts and native replan/stop outcomes primary. Never use
    an advisory from another arm or a different action to change this result.
    """
    if (not checkpoint or not motor or motor.get('arm')!=checkpoint.get('arm')
            or motor.get('step')!=checkpoint.get('step') or not motor.get('arm')
            or motor.get('step') is None or motor.get('action')!='continue'
            or checkpoint.get('action') in (None,'continue')
            or not checkpoint.get('reason') or motor.get('receipt_error')
            or motor.get('terminated') or motor.get('truncated')):
        return dict(motor)
    endpoint=dict(pose_ok=motor.get('pose_ok'),reason=motor.get('reason'))
    return dict(motor,endpoint=endpoint,action=checkpoint['action'],reason=checkpoint['reason'])
