"""RPent implementation informed by HERON-WorldRUA 99e5953 scene_model, motion, executor."""
import hashlib, time, itertools
import numpy as np
from .kin4 import sample
from .register4 import Registry, GUIDE
from .updated_v3 import toolkit as observed_toolkit
GRID=np.array(list(itertools.product((-0.5,0.,0.5),repeat=3)))
ARMS=('left','right')
def fingerprint(p):
    return hashlib.sha256(np.ascontiguousarray(p,dtype='<f8').tobytes()).hexdigest()

def lattice(q,path):
    x=np.vstack((q,path))
    return np.vstack((x[:1],(x[:-1,None,:]+np.diff(x,axis=0)[:,None,:]*
                 np.array([.25,.5,.75,1.])[None,:,None]).reshape(-1,6)))

def waypoints(path,n):
    if n==1:return path[-1:]
    if n>=2 and len(path)>n:return path[np.linspace(0,len(path)-1,n).astype(int)]
    return path

def bodies(arm,q,grip,held):
    p=sample(arm,q,grip)
    xyz=p['centers']
    rad=np.asarray(p['radii'])
    names=list(p['names'])
    robot_n=len(names)
    if held:
        obj=GRID*np.asarray(held['size'])+held['offset']
        h=p['tcp'][:,None,:]+np.einsum('nij,kj->nki',p['rot'],obj)
        xyz=np.concatenate([xyz,h],axis=1)
        rad=np.r_[rad,np.zeros(len(GRID))]
        names+=['held:'+held['name']]*len(GRID)
    if not np.isfinite(xyz).all() or not np.isfinite(rad).all():raise ValueError('invalid fk')
    return xyz,rad,names,robot_n

def check_path(arm,start,path,grip,scene):
    held=scene.get('held')
    touch=set(scene.get('touch',()))
    obs=[x for x in scene['obstacles'] if x['name'] not in touch and
         (held is None or x['name']!=held['name'])]
    result=dict(nodes=len(path),samples=1+4*len(path),sha=fingerprint(path),
                obstacles=len(obs),verdict='unchecked' if not obs else 'clear_sampled',
                issues=[],rejected=False)
    if not obs:return result
    xyz,r,names,count=bodies(arm,lattice(start,path),grip,held)
    low=(xyz.min(axis=0)-r[:,None]).min(axis=0)-.003
    high=(xyz.max(axis=0)+r[:,None]).max(axis=0)+.003
    for item in obs:
        center=np.array(item['center'],float)
        half=np.array(item['size'],float)*.5
        if (half.shape!=(3,) or center.shape!=(3,) or np.any(half<=0)
             or not np.isfinite(center+half).all()):raise ValueError('invalid registered box')
        if np.any(center+half<low) or np.any(center-half>high):continue
        gap=np.abs(xyz-center)-half
        dist=np.linalg.norm(np.maximum(gap,0),axis=2)+np.minimum(gap.max(axis=2),0)-r
        for lo,hi in ((0,count),(count,len(names))):
            if lo==hi:continue
            ds=dist[:,lo:hi]
            start_gap=float(ds[0].min())
            floor=.003 if start_gap>=.003 else start_gap-.0005
            rows=np.nonzero(ds.min(axis=1)<floor)[0]
            if len(rows)==0:continue
            row=int(rows[0]); body=lo+int(np.argmin(ds[row]))
            hard=bool(item.get('hard',False))
            if item.get('hard_source')=='auto' and (dist[0].min()<.003 or dist[-1].min()<.003):
                hard=False
            if lo and not held.get('measured'):hard=False
            result['issues'].append(dict(name=item['name'],body=names[body],sample=row,
                    progress=round(row/(len(ds)-1),5),point=xyz[row,body].round(5).tolist(),
                    gap_mm=round(float(dist[row,body])*1000,3),required_mm=round(floor*1000,3),
                    hard=hard))
    if result['issues']:
        result['issues'].sort(key=lambda x:(not x['hard'],x['sample']))
        result['rejected']=result['issues'][0]['hard']
        result['verdict']='replan' if result['rejected'] else 'advisory'
    return result

class Pipeline:
    """One validated path per native request. A rejected proposal takes zero actions."""
    def __init__(self,scene):
        self.scene=scene
        self.reg=Registry(scene)
        self.robot=scene._r
        prim=self.robot._backend.toolkit._primitives
        self.prim=prim
        self.request=None
        self.last={}
        self.blocked=None
        self.latest=None
        self.plan=prim.env.plan_arm_path
        self.apply=prim.apply_qpos_updates
        self.jaw=prim.set_gripper
        self.step=prim.env.step
        prim.env.plan_arm_path=self.plan_path
        prim.apply_qpos_updates=self.submit
        prim.env.step=self.send
        prim.set_gripper=self.grip
        self.old=self.robot._stateful
        self.robot._stateful=self.dispatch
        scene.replan=self.replan
        scene.last_plan=self.report

    def report(self,arm):
        import copy
        return copy.deepcopy(self.last.get(arm,{}))

    def replan(self,arm,*,attempt,revise):
        if arm not in ARMS or not callable(attempt) or not callable(revise):raise ValueError('arm and two callbacks required')
        previous=self.last.get(arm)
        r=attempt()
        report=self.last.get(arm)
        if previous is report or not report or not report.get('retryable') or self.robot.done:return r
        self.scene._write(dict(op='replan_callback',arm=arm,reason=report['reason']))
        self.blocked=None
        return revise(self.report(arm))

    def ctx(self,arm):
        c=self.request
        if c is None or c['arm']!=arm:raise RuntimeError('missing motion context')
        return c

    def assess(self,arm,path,n,grip):
        c=self.ctx(arm)
        if c.get('path') is not None:raise RuntimeError('reused motion request')
        if path.ndim!=2 or path.shape[1]!=6 or not len(path) or not np.isfinite(path).all():
            raise ValueError('invalid native plan')
        selected=waypoints(path,n)
        c['path']=selected.copy()
        c['grip']=grip
        raw=self.prim.env.last_info['robot_state']
        i=ARMS.index(arm)*6
        start=np.asarray(raw['arm_qpos_real12'][i:i+6],dtype=float)
        g=max(float(raw[arm+'_gripper']),float(np.max(grip)))
        fk=sample(arm,start.reshape(1,6),float(raw[arm+'_gripper']))
        err=float(np.linalg.norm(fk['tcp'][0]-np.array(raw[arm+'_tcp_pose'][:3])))
        if err>.002:raise RuntimeError('kinematic calibration drift')
        dense=check_path(arm,start,path,g,c['snapshot'])
        applied=dense if len(path)==len(selected) else check_path(arm,start,selected,g,c['snapshot'])
        c.update(raw=dense,commanded=applied,fk_error=err,
                 predicted_steps=len(selected),actual=[],rejected=bool(applied['rejected'] or dense['rejected']))
        if c['rejected']:
            evidence=applied if applied['rejected'] else dense
            c['conflict']=evidence['issues'][0]
        return not c['rejected']

    def plan_path(self,arm,target):
        c=self.ctx(arm)
        result=self.plan(arm,target)
        if result['status']!='Success' or result.get('position') is None:
            c['native_failure']=str(result['status'])
            return result
        path=np.asarray(result['position'],dtype=float)
        grip=c['args'].get('gripper')
        if grip is None:grip=self.prim.env.last_info['robot_state'][arm+'_gripper']
        if self.assess(arm,path,int(c['args']['substeps']),[float(grip)]):return result
        return dict(result,status='SceneBlocked',position=None,velocity=None)

    def grip(self,*,arm,val,steps=10,_primitive_name='set_gripper'):
        c=self.ctx(arm)
        raw=self.prim.env.last_info['robot_state']
        k=ARMS.index(arm)*7
        path=np.tile(raw['qpos_target14'][k:k+6],(steps,1))
        now=float(raw[arm+'_gripper'])
        values=[now+(val-now)*j/steps for j in range(1,steps+1)]
        if not self.assess(arm,path,0,values):
            return dict(completed=False,requested_steps=0,executed_steps=0,stop_reason='scene_blocked',
                        success=False,gripper_val=now)
        return self.jaw(arm=arm,val=val,steps=steps,_primitive_name=_primitive_name)

    def submit(self,updates):
        c=self.ctx(updates[0]['arm'])
        if c.get('rejected',True) or len(updates)!=len(c['path']):raise RuntimeError('missing precheck')
        if c.get('submitted'):raise RuntimeError('duplicate submission')
        for i,u in enumerate(updates):
            if u['arm']!=c['arm'] or ('arm_qpos' in u and not np.array_equal(u['arm_qpos'],c['path'][i])):
                raise RuntimeError('submission differs from checked path')
        c['submitted']=True
        return self.apply(updates)

    def send(self,action,*,action_type='qpos'):
        c=self.request
        if not c or not c.get('submitted') or c['rejected'] or action_type!='qpos':
            raise RuntimeError('no checked plan')
        i=len(c['actual']);k=ARMS.index(c['arm'])*7
        q=np.asarray(action,float)[k:k+6]
        if not np.array_equal(q,c['path'][i]):raise RuntimeError('qpos changed after check')
        if (len(c['grip'])>1 or c['args'].get('gripper') is not None or c['method'] in ('set_gripper','release')):
            g=c['grip'][i if len(c['grip'])>1 else 0]
            if abs(float(action[k+6])-g)>1e-8:raise RuntimeError('gripper changed after check')
        out=self.step(action,action_type=action_type)
        c['actual'].append(q.copy())
        return out

    def dispatch(self,method,kw,build):
        if method=='render':
            result=self.old(method,kw,build)
            self.latest=self.robot._last_state
            return result
        if method not in ('move_to','rotate_wrist','set_gripper','release'):
            return self.old(method,kw,build)
        self.robot._guard()
        arm=kw['arm']
        if self.blocked is not None and self.blocked==self.scene._program:
            self.scene._write(dict(op='chain_halt',arm=arm,method=method))
            raise RuntimeError('Interrupted action chain. Inspect scene.last_plan and current images, then submit a revised program.')
        previous=self.last.get(arm)
        t=time.monotonic()
        old=self.latest
        if old is None:old=self.scene._read()
        self.scene._state_cache=old
        snapshot=self.reg.snapshot(old,arm)
        snapshot['bindings']=[]
        for label,b in self.scene._parts.items():
            info=b.get('info') or {}
            if info.get('step')!=old.step or info.get('source') is None or info.get('branch') in ('stop','rebind'):continue
            snapshot['bindings'].append(dict(name=label,arm=b.get('arm'),goal=b.get('goal'),
                    point=info['source'],version=b.get('generation'),branch=info['branch']))
        # Exclude both arms including proximal links from automatic geometry.
        raw=self.prim.env.last_info['robot_state']
        for ai,side in enumerate(ARMS):
            pose=sample(side,np.array(raw['arm_qpos_real12'][6*ai:6*ai+6])[None,:],float(raw[side+'_gripper']))
            for box in snapshot['obstacles']:
                if box.get('hard_source')!='auto' or not box['hard']:continue
                gap=np.abs(pose['centers'][0]-box['center'])-np.array(box['size'])/2
                if np.any(np.linalg.norm(np.maximum(gap,0),axis=1)<pose['radii']+.003):
                    box.update(hard=False,filter='robot_overlap')
                for b in snapshot['bindings']:
                    if b['arm']==arm and np.all(np.abs(np.subtract(b['point'],box['center']))<=np.array(box['size'])/2):
                        box.update(hard=False,filter='bound_contact_candidate')
        if snapshot['step']!=old.step:raise RuntimeError('expired scene')
        c=dict(arm=arm,method=method,args=kw,snapshot=snapshot,actual=[],rejected=False)
        if self.request is not None:raise RuntimeError('concurrent requests')
        self.request=c
        try:
            self.scene._write(dict(op='plan_in',step=old.step,arm=arm,method=method,args=kw,
                              snapshot=snapshot,revising=bool(previous and previous.get('retryable'))))
            out=self.old(method,kw,build)
            new=self.robot._last_state
            self.latest=new
            if new is not None:self.reg.after(old,new,arm)
            planned=bool(getattr(out,'planned',True))
            retry=(c['rejected'] or not planned or not getattr(out,'reached',True)) and not self.robot.done
            reason=('scene_blocked' if c['rejected'] else 'planner_failed' if not planned
                    else 'arrival_mismatch' if retry else 'returned')
            brief=dict(arm=arm,step=old.step,reason=reason,conflict=c.get('conflict'),
                       retryable=retry,executed=len(c['actual']))
            self.last[arm]=brief
            if c['rejected']:self.blocked=self.scene._program
            if retry:
                self.scene._public_advice=dict(replan=brief,action='Inspect the actual result. Revise your waypoint or contact declaration before continuing.')
            return out
        except Exception as exc:
            c['error']=type(exc).__name__
            raise
        finally:
            self.request=None
            actual=np.asarray(c.pop('actual'),float).reshape(-1,6)
            checked=c.pop('path',None)
            c.pop('snapshot',None)
            match=not len(actual) or (checked is not None and np.array_equal(actual,checked[:len(actual)]))
            self.scene._write(dict(op='plan_out',step=old.step,trace=c,executed=len(actual),
                sent_sha=fingerprint(actual),prefix_ok=match,elapsed_s=time.monotonic()-t))

def toolkit(original,log,*,audit=True,interrupt=False):
    if not audit or interrupt:raise ValueError('invalid evaluation mode')
    Parent=observed_toolkit(original,log,audit=True,interrupt=False)
    active=[]
    class Executable(Parent):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.pipeline=Pipeline(self._scene)
            active.append(self.pipeline)
        @staticmethod
        def initial_prompt(images):
            initial=Parent.initial_prompt(images)
            active[0].latest=active[0].robot._last_state
            return initial+GUIDE+"""
Native motion checks the planned joint sweep and the actual downsampled path against registered geometry.
Automatic patches can be incomplete. Inspect scene.last_plan(arm) after failure. A scene rejection executes no steps.
If a scene rejection occurs the remaining motions in this program stop unless you used scene.replan.\nAlways check planned/reached or stop_reason before subsequent moves. Stop a failed chain, correct evidence or
use a different waypoint. For one explicit fallback in the same program:
    def try_move(arm, xyz, other):
        return scene.replan(arm, attempt=lambda: robo.move_to(arm,xyz),
                            revise=lambda report: robo.move_to(arm,other))
Supply only alternatives you independently consider appropriate. Never assume a grasp or placement succeeded.
"""
    return Executable
