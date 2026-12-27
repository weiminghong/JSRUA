"""Experimental layer for Program mode. All observations use the same robot API.
Use toolkit in place of routine.toolkit in a new experiment, never over a live arm.
"""
from functools import wraps
import json
import numpy as np
import time
from . import routine
from .review import Transfers, decide
from .evidence import describe

NOTE="""
Inside def run(robo), scene and robo.scene are the same helper. Verify each
role before carrying. A visible lookalike can fit the hand but be the wrong
referent. The target can lie outside the proposed patches. Check the expected
parts, size and context. At step 0 scene.world()['coverage']['fringe'] gives (camera,rc,xyz) of some
measured surfaces, not objects or waypoints. If uncertain, seek a different
attainable wrist view before committing. When retrying, check whether you are
only changing the motion while holding the same doubtful destination fixed.
scene.review() gives a current signal. scene.route(continue_plan=f, inspect=g,
reopen=h) runs one supplied no-argument callback. Preserve reliable subplans.
Immediately after release, scene.witness(role,camera,rc,lo,hi) checks a point
(role must be your scene.observe point name, tracked while being carried)
of a reidentified item against a current world XYZ box for that point. Supply
only if you can justify both the point and the bounds. It does not identify
the object, measure contact or score success.
"""

def compact(d):
    p=d['plane']
    result=dict(coverage='unknown',reference=p['confidence'],z_m=None,fringe=[])
    if p['z_m'] is None:
        return result
    result['z_m']=round(p['z_m'],4)
    result['fringe']=[[r['camera'],r['rc'],[round(v,3) for v in r['xyz']]]
                      for r in d['regions'] if not r['conflict'] and r['zone']=='border']
    result['z_ranges_m']={c:None if a['z_range_m'] is None else
                           [round(v,3) for v in a['z_range_m']] for c,a in d['views'].items()}
    return result

def attach(scene):
    track=Transfers()
    reports=[]
    # Same parent across hands retires that chain. Independent, evidenced
    # operations on another object must not erase this object's reports.
    def owner(part,parent):
        return ('parent',parent) if parent else ('part',part)
    def key(row):
        return owner(row['role'],row['parent'])

    notices=[]
    carrying={}
    released={}
    grasp_points={}
    # Capture exactly the public response to the stateful primitive, before
    # the existing scene synchronizer asks for another copy. A read of an
    # old step is not a motion and must never replace the live scene cache.
    original_stateful=scene._r._stateful
    @wraps(original_stateful)
    def stateful(*args,**kw):
        old=getattr(scene._r,'_last_state',None)
        result=original_stateful(*args,**kw)
        new=getattr(scene._r,'_last_state',None)
        if scene._turn and new is not None and new is not old:
            scene._state_cache=new
        return result
    scene._r._stateful=stateful

    def versions(name):
        src=scene._parts.get(name,{})
        goal=scene._parts.get(src.get("goal"),{})
        def ver(obj):
            return scene._parts.get(obj,{}).get('generation')
        return (src.get('generation'),ver(src.get('parent')),
                goal.get('generation'),ver(goal.get('parent')))
    def coherent(name):
        s=scene._parts.get(name,{})
        goal=scene._parts.get(s.get("goal"),{})
        return versions(name)==(s.get('generation'),s.get('parent_version'),
                                s.get('gid'),goal.get('parent_version'))

    def latest():
        # RobotBase._absorb parses each public response. Reuse its fresh
        # sample only before control returns to user code (which may issue
        # historical reads). No peek at an evaluator or simulator state.
        now=scene._read()
        old=track.last
        new=track.observe(now)
        if old is not None and old.step==now.step:
            return now
        if now.terminated or now.truncated or (old is not None and now.step!=old.step+1):
            reports.clear()
            notices.clear()
            carrying.clear()
            released.clear()
            grasp_points.clear()
            return now
        for arm in routine.ARMS:
            if old is not None and old.arm(arm).gripper>=.5>now.arm(arm).gripper:
                # A new grasp retires the last decision, including a prior alert.
                notices.clear()
                released.clear()
                carrying.pop(arm,None)
                grasp_points[arm]={}
                for name,t in scene._parts.items():
                    q=t.get('info') or {}
                    if (q.get('step')==now.step and t.get('arm')==arm and q.get('source') is not None
                            and q.get('branch') not in ('rebind','stop') and 'surface' in q['views'].values()):
                        grasp_points[arm][name]=(t['generation'],list(q['source']))
        for row in new:
            arm=row['arm']
            held=carrying.pop(arm,{})
            released.clear()
            released.update(step=row['step'],arm=arm,parts=held)
            signal=track.review()
            scene._write(dict(op='transfer_trace',observed=row,review=signal))
            notices.clear()
            if signal['branch']=='inspect':
                notices.append(dict(signal,next_check='Similar transfer commands. Check goal identity and release. Grasp and outcome are unknown.'))
        # Only the existing tracker can propose a carried point.
        for arm in routine.ARMS:
            carrying.pop(arm,None)
            if arm not in track.sources or now.arm(arm).gripper>=.5:
                continue
            for name,t in scene._parts.items():
                info=t.get('info') or {}
                if (info.get('step')!=now.step or info.get('holdArm')!=arm
                    or info.get('carried') is not True or info.get('intent_conflict')
                    or info.get('branch') in ('rebind','stop') or t.get('src') is None):
                    continue
                origin=grasp_points.get(arm,{}).get(name)
                if not origin or origin[0]!=t['generation'] or not coherent(name):
                    continue
                p,color,scale,noise=t['src']
                carrying.setdefault(arm,{})[name]=dict(origin=origin[1],versions=versions(name),p=np.array(p),color=np.array(color),
                        scale=scale,noise=noise,generation=t['generation'],parent=t.get('parent'),
                        goal=t.get('goal'),gid=t.get('gid'),step=now.step)
        return now

    def valid_report(r):
        return (versions(r['role'])==r['versions'] and coherent(r['role']))
    def review():
        now=latest()
        if scene._ended(now):
            return decide([],done=True)
        if not track.rows or not released or released['step']!=track.rows[-1]['step']:
            return decide([])
        recent=track.rows[-1]
        if reports and reports[-1]['step']==recent['step']:
            if not valid_report(reports[-1]) or now.step!=reports[-1]['observed_at']:
                return dict(branch='native',reason='expired_witness')
            if reports[-1]['outcome']=='unknown':
                return dict(branch='inspect',reason='no_independent_motion_witness')
            same=[r for r in reports if key(r)==key(reports[-1])]
            return decide(same[-2:])
        return track.review() if now.step==recent['step'] else decide([])
    def witness(role,camera,rc,lo,hi):
        now=latest()
        if scene._ended(now):
            return decide([],done=True)
        if not track.rows or not released or released['step']!=now.step:
            return dict(branch='native',reason='no_current_release')
        current=track.rows[-1]
        if reports and reports[-1]['step']==current['step']:
            return dict(branch='inspect',reason='already_reported_for_release')
        if not isinstance(role,str) or not role.strip() or len(role)>100:
            raise ValueError('short role required')
        if camera not in routine.CAMERAS:
            raise ValueError('unknown camera')
        low,high=routine.arr(lo),routine.arr(hi)
        if not np.all(high>low):
            raise ValueError('nonpositive goal volume')
        pair=np.asarray(rc)
        if pair.shape!=(2,) or not np.issubdtype(pair.dtype,np.integer):
            raise ValueError('integer row and column required')
        hit=routine.sample(pair[::-1],scene._view(now.step,camera))
        if hit is None:
            return dict(branch='inspect',reason='no_surface')
        pt,_,tol,_=hit
        outside=bool(np.any((pt+tol<low)|(pt-tol>high)))
        inside=bool(np.all((pt-tol>=low)&(pt+tol<=high)))
        state='outside' if outside else ('inside' if inside else 'unknown')
        role=role.strip()
        held=released.get('parts',{}).get(role)
        if held and (not coherent(role) or held['versions']!=versions(role)):
            notices.clear()
            released.clear()
            scene._write(dict(op='expired_witness',step=now.step,role=role))
            return dict(branch='inspect',reason='changed_binding',identity_verified=False)
        corroborated=False
        if (held and held['step']+1==now.step==released.get('step')
            and scene._parts.get(role,{}).get('generation')==held['generation']
            and scene._prior[0]==held['step'] and scene._epoch==now.step):
            # Require measured disappearance AND new occupancy, not just
            # two readings of the same background with a different timestamp.
            from tools.world import _rays
            old=scene._prior[1]
            def rays(where,frames):
                return _rays([routine.measure(where,frames[cam],held['color'],
                             held['scale'],held['noise']) for cam in routine.CAMERAS if cam in frames])
            before=rays(pt,old)
            after=rays(pt,scene._cache)
            departed=rays(held['p'],scene._cache)
            corroborated=(before['state']=='free' and after['state']=='surface'
                          and after['votes'].count('surface')>=2
                          and departed['state']=='free'
                          and np.linalg.norm(held['p']-pt)>tol+held['scale'])
        if inside and not corroborated:
            # An unverified positive may suppress this notice, never erase
            # independently evidenced reports, or confirm task success.
            notices.clear()
            released.clear()
            # Do not infer failure for this transfer from motor proximity alone.
            track.rows[-1]['skip_next']=True
            scene._write(dict(op='unverified_inside',step=now.step,identity_verified=False))
            return dict(branch='native',reason='unverified_inside',identity_verified=False)
        if inside:
            # Do not reuse an earlier failure after plausible positive evidence.
            group=owner(role,held.get('parent'))
            reports[:]=[r for r in reports if key(r)!=group]
            current.update(owner=group,skip_next=True)
            for r in track.rows:
                if r.get('owner')==group:
                    r['skip_next']=True
            notices.clear()
            released.clear()
            scene._write(dict(op='positive_reset',step=now.step,identity_verified=False))
            return dict(branch='native',reason='compatible_point',identity_verified=False)
        if not corroborated:
            state='unknown'
        report=dict(current,role=role,versions=versions(role),outcome=state,evidence=f'{camera}@{now.step}' if corroborated else '',
                    dst=((low+high)/2).tolist(),scale_m=tol,box=[low.tolist(),high.tolist()],
                    generation=scene._parts.get(role,{}).get('generation'),parent=(held or {}).get('parent'),
                    landing=pt.tolist(),origin=(held or {}).get('origin'),
                    goal=(held or {}).get('goal'),gid=(held or {}).get('gid'),observed_at=now.step,
                    release_tcp=current['dst'])
        group=key(report)
        if corroborated:
            current['owner']=group
        history=[r for r in reports if key(r)==group]
        if history:
            prev=history[-1]
            # Unknown intervening transfers cannot be assumed independent.
            gap=[r for r in track.rows if prev['step']<r['step']<current['step']]
            if (any(r.get('owner') in (None,group) for r in gap)
                or prev['role']!=role or prev['outcome']!='outside'
                or any(prev[k]!=report[k] for k in ('parent','arm','goal','gid'))
                or prev['versions'][1:]!=report['versions'][1:]
                or not report['origin']
                or np.linalg.norm(np.subtract(report['origin'],prev['landing']))>prev['scale_m']+tol
                or np.linalg.norm(np.subtract(report['release_tcp'],prev['release_tcp']))>current['scale_m']*2
                or np.max(np.abs(np.array(prev['box'])-report['box']))>prev['scale_m']+tol):
                reports[:]=[r for r in reports if key(r)!=group]
        reports.append(report)
        signal=review() if corroborated else dict(branch='inspect',reason='no_independent_motion_witness')
        notices.clear()
        if signal['branch'] in ('reopen','inspect'):
            notices.append(dict(signal,outcome=state,identity_verified=False))
        scene._write(dict(op='conditional_witness',reported=report,pixel=pair.tolist(),xyz=pt.tolist(),signal=signal))
        return dict(signal,outcome=state,point=pt.tolist(),identity_verified=False)
    def route(*,continue_plan,inspect,reopen):
        q=review()
        if q['branch']=='stop':
            return None
        fn={'native':continue_plan,'inspect':inspect,'reopen':reopen}[q['branch']]
        if not callable(fn):
            raise TypeError('supply a callback')
        scene._write(dict(op='review_branch',decision=q))
        return fn()

    scene.review,scene.route,scene.witness=review,route,witness
    scene._r.scene=scene
    for name in ('move_to','rotate_wrist','set_gripper','release','render'):
        if not hasattr(scene._r,name):
            continue
        def install(fn,method):
            @wraps(fn)
            def wrapped(*a,**kw):
                if not scene._turn:
                    return fn(*a,**kw)
                if track.last is None and (scene._parts or method=='set_gripper' or kw.get('gripper') is not None):
                    latest()
                out=fn(*a,**kw)
                latest()
                return out
            return wrapped
        setattr(scene._r,name,install(getattr(scene._r,name),name))
    def fresh():
        if not released or not track.rows:
            return False
        if reports and reports[-1]['step']==released['step']:
            return track.last.step==released['step'] and valid_report(reports[-1])
        return True  # historical motor pattern, not a directive to switch
    return notices,fresh

def toolkit(original,log,*,audit=False,interrupt=False):
    from .shared_v3 import attach_world,summarize,geometry
    if interrupt and not audit:raise ValueError('offline audit only')
    Base=routine.toolkit(original,log)
    pool=[]
    class ReviewToolkit(Base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self._notices,self._fresh=attach(self._scene)
            if audit:attach_world(self._scene,interrupt=interrupt)
            pool.append(self)

        @staticmethod
        def initial_prompt(images):
            text=Base.initial_prompt(images)
            scene=pool[0]._scene
            t=time.perf_counter_ns()
            report=describe({c:scene._view(0,c) for c in routine.CAMERAS})
            summary=compact(report)
            scene._world['coverage']=summary
            extra=NOTE+"\ncoverage = "+repr(summary)+"\n"
            scene._write(dict(op='coverage',step=0,summary=summary,elapsed_ns=time.perf_counter_ns()-t))
            if audit:
                candidates=scene._seed_shared()
                index=summarize(candidates)
                scene._world['parts_index']=index
                scene._write(dict(op='parts_index',count=len(candidates),values=index,elapsed_ns=time.perf_counter_ns()-t))
                # Display one index only; the legacy references remain queryable.
                text=("The initial patches are available via scene.world()['patches'] at step zero. "
                      "Use robo.scene.world()['parts_index'] at step zero. "
                      "Each entry is a fragment, not a confirmed object or cavity. "
                      "Use rc in its named camera. Check a second view when partial. "
                      "Before committing a transfer check all plausible receivers, including clipped or off-plane surfaces. "
                      "Use q=robo.scene.preview('release',arm=arm) to review geometry. "
                      "For a doubtful release use the following pattern with your own inspection callback. "
                      "Compare another camera or compute an alternative, never invent motion when uncertain. "
                      "Return immediately if branching to inspection, before any retreat.\n"
                      "def finish_transfer(arm, inspect):\n    return robo.scene.choose_release(arm,inspect=inspect,proceed=lambda q: robo.release(arm))\n"
                      "Use scene.specify(role,part_name,robo.state().step,arm=arm) after visual comparison. Use an exact observed part name when a parent has several parts. A source without a goal remains an observation only. "
                      "If the current declared destination contradicts a tracked transfer during opening, recheck both sites before issuing a new command. Unknown identity is not a veto. "

                      "No visibility is not evidence of absence.\nparts_index = "+repr(index)+"\n")
            return text+extra

        def _run_program(self,args):
            self._notices.clear()
            self._scene._public_advice=None
            result=super()._run_program(args)
            advice=self._scene._public_advice
            if audit and advice:
                from pyrualean.arms import MAX_TEXT_CHARS
                candidate=dict(result.result,scene_evidence=advice)
                fits=len(json.dumps(candidate,indent=2,ensure_ascii=False,default=str))<=MAX_TEXT_CHARS
                if fits:result.result['scene_evidence']=advice
                self._scene._write(dict(op='evidence_delivery',included=fits,advice=advice))
            if self._notices and self._fresh():
                msg=self._notices[-1]
                # Never displace original fields or images with a long review.
                from pyrualean.arms import MAX_TEXT_CHARS
                candidate=dict(result.result,scene_review=msg)
                fits=len(json.dumps(candidate,indent=2,ensure_ascii=False,default=str))<=MAX_TEXT_CHARS
                if fits:
                    result.result['scene_review']=msg
                self._scene._write(dict(op='review_delivery',notice=msg,included=fits))
            return result
    return ReviewToolkit

