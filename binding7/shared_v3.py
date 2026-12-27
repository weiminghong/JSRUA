"""Decision audit. Coordinates in metres, quaternions wxyz, pixels row,column.
No task names, success signals, simulator assets or policy-specific positions.
"""
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from .evidence import _view, _plane, _ray

def rot(q):
    return Rotation.from_quat(np.roll(np.asarray(q),-1)).as_matrix()

def rounded(x):
    return np.round(np.asarray(x,dtype=float),5).tolist()

def geometry(frames,step):
    views={k:_view(v) for k,v in frames.items()}
    plane=_plane(views['head'])
    z0=plane['z_m']
    objects={}
    if z0 is None:
        return objects, None
    for camera,v in views.items():
        w=v['w']
        d=np.where(v['valid'],v['depth'],0)
        kernel=np.ones((3,3),np.uint8)
        spread=cv2.dilate(d,kernel)-cv2.erode(d,kernel)
        valid=v['valid']&(spread<9*v['scale'])
        for sign,layer in [(1,'above'),(-1,'below')]:
            mask=(valid&((w[...,2]-z0)*sign>3*v['scale'])).astype(np.uint8)
            n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
            for j in np.argsort(-stats[1:,4])+1:
                x,y,b,h,count=map(int,stats[j])
                if count<kernel.size:break
                area=labels[y:y+h,x:x+b]==j
                dt=cv2.distanceTransform(np.pad(area.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
                if dt.max()<2:continue
                r,c=np.unravel_index(dt.argmax(),dt.shape)
                r,c=int(r+y),int(c+x)
                point=w[r,c]
                s=float(v['scale'][r,c])
                votes={k:_ray(point,u,s) if k!=camera else 'measured' for k,u in views.items()}
                pts=w[y:y+h,x:x+b][area]
                lo,hi=np.quantile(pts,[.025,.975],axis=0)
                clipped=min(x,y,mask.shape[0]-y-h,mask.shape[1]-x-b)==0
                # Vertical relief in opposing directions around a low patch.
                # A partial rim can also be a clutter boundary or a concave tool.
                low=pts[pts[:,2]<=lo[2]+3*s]
                center=np.median(low,axis=0)
                high=pts[pts[:,2]>=hi[2]-3*s]
                delta=high[:,:2]-center[:2]
                sectors=0
                if hi[2]-lo[2]>9*s and len(high)>=kernel.size:
                    angles=np.arctan2(delta[:,1],delta[:,0])
                    sectors=int(sum(np.histogram(angles,bins=8,range=(-np.pi,np.pi))[0]>=3))
                axes=np.sort(hi[:2]-lo[:2])
                shape='surface'
                if sectors>=4 and axes[0]>9*s and hi[2]-lo[2]<axes[1]:shape='rim_candidate'
                elif layer=='below' and clipped:shape='partial_boundary'
                elif hi[2]-lo[2]>axes[1] and axes[0]>3*s:shape='upright_candidate'
                rgb=frames[camera][1][r,c].astype(int)
                tone='neutral' if max(rgb)-min(rgb)<=np.sqrt(max(rgb)+1)*3 else 'chromatic'
                label=f'{camera}/{layer}/{shape}/{j}@{step}'
                objects[label]=dict(id=label,camera=camera,rc=[r,c],bbox=[y,x,y+h,x+b],
                    xyz=rounded(point),rgb=rgb.tolist(),tone=tone,
                    lo=rounded(lo),hi=rounded(hi),scale=round(3*s,6),votes=votes,
                    area=count,layer=layer,kind=shape,clipped=clipped,
                    floor_sample=rounded(center),rim_sectors=sectors,relief=round(float(hi[2]-lo[2]),4),
                    consistent='free' not in votes.values(),semantic='unknown')
    return objects,z0

def related(u,v):
    # Group compatible fragments, never assert physical identity.
    if u['camera']!=v['camera']:return False
    a,b,c,d=u['bbox'];e,f,g,h=v['bbox']
    if max(a,e)>=min(c,g) or max(b,f)>=min(d,h):return False
    gap=np.maximum(0,np.maximum(np.subtract(u['lo'],v['hi']),np.subtract(v['lo'],u['hi'])))
    extent=min(np.linalg.norm(np.subtract(t['hi'],t['lo'])) for t in (u,v))
    ambiguity=sum(1/np.sqrt(max(1,sum(t['rgb']))) for t in (u,v))
    return (np.linalg.norm(gap)<=extent+u['scale']+v['scale']
            and np.linalg.norm(chroma(u['rgb'])-chroma(v['rgb']))<=ambiguity)

def select(G,limit=6):
    """Limit shown references, not internal evidence. Keep diversity by geometry."""
    rows=[t for t in G.values() if t['consistent']]
    def key(t):
        return (t['camera']!='head',-t['area'],t['id'])
    out=[]
    for kind in ('rim_candidate','partial_boundary','upright_candidate'):
        picks=sorted([t for t in rows if t['kind']==kind],key=key)
        if picks:out.append(picks[0])
    # Prefer new source appearances over repeated surfaces of one item.
    for t in sorted(rows,key=lambda v:(v['tone']!='chromatic',*key(v))):
        if t in out or any(related(t,p) for p in out):continue
        if any(np.linalg.norm(np.subtract(t['xyz'],p['xyz']))<=t['scale']+p['scale'] for p in out):continue
        out.append(t)
        if len(out)>=limit:break
    return out[:limit]

def chroma(rgb):
    a=np.asarray(rgb,float)
    return a/np.maximum(1.,a.sum(-1,keepdims=True))

def witness(frames,tcp,radius,hue):
    found={}
    for cam,(w,image,_,_) in frames.items():
        delta=chroma(image)-hue
        # Tolerance from photon-count scale, not calibrated confidence.
        error=np.sqrt(1/np.maximum(image.astype(float).sum(-1),1.))
        ok=(np.linalg.norm(delta,axis=-1)<=2*error)&(image.max(-1)>0)
        ok&=np.linalg.norm(w-tcp,axis=-1)<=radius
        pts=w[ok]
        if len(pts)>=9:
            found[cam]=dict(center=rounded(np.median(pts,axis=0)),n=len(pts))
    return found

def sweep(start,end,radius,obstacles,ignore=()):
    # Conservative line vs expanded observed AABBs. Not an IK or link check.
    a=np.asarray(start,float)
    d=np.asarray(end,float)-a
    risks=[]
    for c in obstacles:
        if c['id'] in ignore:continue
        lo=np.subtract(c['lo'],radius+c['scale'])
        hi=np.add(c['hi'],radius+c['scale'])
        still=np.abs(d)<1e-10
        if np.any(still&((lo>a)|(hi<a))):continue
        p=(lo[~still]-a[~still])/d[~still]
        q=(hi[~still]-a[~still])/d[~still]
        if np.minimum(p,q).max(initial=0)<=np.maximum(p,q).min(initial=1):
            risks.append(c['id'])
    return dict(status='possible_overlap' if risks else 'unknown',objects=risks,
                model='line proxy; partial hulls, no link or IK guarantee')

class Shared:
    """Observation snapshots G, kinematics B and separate tentative tracks H."""
    def __init__(self):
        self.G={}
        self.H={}
        self.B={}
        self.reserved=set()
        self.step=None
        self.goal=None
        self.attempted=set()
    def start(self,frames,state):
        self.G,self.plane=geometry(frames,state.step)
        self.H.clear();self.reserved.clear();self.goal=None;self.attempted.clear()
        self.step=state.step
        self.B={a:float(np.linalg.norm(np.subtract(state.arm(a).tcp_pos,state.arm(a).eef_pos)))
                for a in ('left','right')}
    def propose(self,arm,state,frames):
        hand=state.arm(arm)
        tcp=np.array(hand.tcp_pos)
        # A tip pose is evidence of proximity only. Never infer contact.
        possible=[]
        for item in self.G.values():
            if not item['consistent'] or item['tone']!='chromatic':continue
            dist=np.linalg.norm(np.maximum(0,np.maximum(tcp-item['hi'],item['lo']-tcp)))
            if dist>self.B[arm]/2+item['scale']:continue
            observed=witness(frames,tcp,self.B[arm]/2,chroma(item['rgb']))
            if observed:possible.append((item,observed))
        possible.sort(key=lambda p:-p[0]['area'])
        if possible and all(related(possible[0][0],p[0]) for p in possible[1:]):
            fragments=[p[0]['id'] for p in possible[1:]]
            possible=possible[:1]
        else:fragments=[]
        if len(possible)!=1:
            return dict(source=None,alternatives=[p['id'] for p,_ in possible],status='unknown')
        obj,hits=possible[0]
        source=obj['id']
        if source in self.reserved or any(h.get('source')==source for h in self.H.values()):
            return dict(source=None,alternatives=[source],status='conflict')
        anchor=np.median([r['center'] for r in hits.values()],axis=0)
        return dict(source=source,anchor=rounded(anchor),status='hypothesis',fragments=fragments,off=rounded(
                    rot(hand.tcp_quat).T@(anchor-tcp)),observed=hits,step=state.step)
    def advance(self,arm,old,new,frames):
        if new.step==old.step:return
        if new.step!=old.step+1 or new.terminated or new.truncated:
            self.H.clear();self.G.clear();self.goal=None
            return
        a,b=old.arm(arm),new.arm(arm)
        if a.gripper>=.5>b.gripper:
            self.H[arm]=self.propose(arm,new,frames)
        elif b.gripper>=.5>a.gripper:
            h=self.H.pop(arm,None)
            if h and h['source']:self.reserved.add(h['source'])
            self.goal=None
    def specify(self,name,anchor,step):
        """Semantic assertion by the policy. Not verified by geometry."""
        if not isinstance(name,str) or not name.strip() or anchor not in self.G:
            raise ValueError('expected role and a registered candidate')
        self.goal=(name,anchor,step)

    def check(self,state,frames,method,kw):
        arm=kw.get('arm')
        q=dict(method=method,step=state.step,arm=arm,identity='unknown',
               offset='unknown',collision={'status':'unknown'},branch='native')
        if state.terminated or state.truncated:return dict(q,branch='stop')
        if arm not in self.B:return q
        hand=state.arm(arm)
        tcp=np.asarray(hand.tcp_pos)
        h=self.H.get(arm)
        if not h or not h.get('source'):return q
        obj=self.G[h['source']]
        off=rot(hand.tcp_quat)@h['off']
        predicted=tcp+off
        q.update(source=obj['id'],predicted_anchor=rounded(predicted))
        opening=method in ('release','set_gripper') and kw.get('val',1)>=.5
        opening|=method in ('move_to','rotate_wrist') and kw.get('gripper') is not None and kw['gripper']>=.5
        if method=='move_to':
            Q=rot(hand.eef_quat)
            nq=kw.get('quat')
            T=Q if nq is None else rot(nq)
            end=np.array(kw['xyz'])+T@Q.T@(predicted-hand.eef_pos)
            radius=np.linalg.norm(np.subtract(obj['hi'],obj['lo']))/2
            q['collision']=sweep(predicted,end,radius,[o for o in self.G.values()
                if o['consistent'] and o['id'] not in self.reserved],ignore=(obj['id'],))
        if not opening:return q
        q['reobserved']=witness(frames,predicted,self.B[arm]/2,chroma(obj['rgb']))
        if len(q['reobserved'])>=2:
            points=[p['center'] for p in q['reobserved'].values()]
            if all(np.linalg.norm(np.subtract(p,predicted))<=obj['scale']*3 for p in points):
                q['offset']='multi_view_consistent'
        matches=[]
        views={k:_view(f) for k,f in frames.items()}
        for candidate in self.G.values():
            if candidate['kind']!='rim_candidate' or not candidate['consistent']:continue
            if candidate['id'] in self.reserved:continue
            pad=obj['scale']+candidate['scale']
            if np.any(predicted[:2]<np.subtract(candidate['lo'][:2],pad)) or np.any(
                     predicted[:2]>np.add(candidate['hi'][:2],pad)):continue
            votes={k:_ray(candidate['xyz'],v,candidate['scale']/3) for k,v in views.items()}
            if 'free' in votes.values():continue
            matches.append(dict(id=candidate['id'],partial=candidate['clipped'],votes=votes))
        q['receptacles']=matches
        if self.goal and self.goal[2]==state.step and len(matches)==1 and self.goal[1]==matches[0]['id']:
            if list(matches[0]['votes'].values()).count('depth_match')>=2:
                q['identity']='declared_geometry_supported'
        if matches and q['identity']=='unknown' and any(t['partial'] for t in matches):
            q.update(branch='inspect',reason='partial opening with no independently bound destination',
                     check='Inspect distinct boundaries and verify role before release. No collision verdict.',
                     alternatives=[p['id'] for p in select(self.G) if p['kind']=='partial_boundary'])
        return q

def attach_world(scene,*,interrupt=False):
    """Shared observer with a controller-visible evidence update. Interrupt only for an explicitly offline audit.
    Same backend hook for release, set_gripper and combined motion commands.
    """
    robot=scene._r
    shared=Shared()
    original=robot._stateful
    scene.shared=shared
    def frames_at(n):
        return {c:scene._view(n,c) for c in robot.CAMERAS}
    latest=[None]
    def seed():
        st=scene._r.state(step=0)
        if st.step!=0:raise ValueError('missing startup state')
        shared.start(frames_at(0),st)
        latest[0]=st
        return shared.G
    scene._seed_shared=seed
    def ready():
        if latest[0] is None:
            state=scene._read()
            if shared.step is None:
                if state.step!=0:raise ValueError('missing initial observation')
                shared.start(frames_at(0),state)
            latest[0]=state
        return latest[0]
    # Source observations and transfer intent have independent lifetimes.
    from functools import wraps
    from inspect import signature
    bind=scene.bind
    sig=signature(bind)
    intents={}
    @wraps(bind)
    def register(*a,**kw):
        args=sig.bind(*a,**kw)
        args.apply_defaults()
        p=args.arguments
        missing=p['transfer'] is True and (p['goal'] is None or
                    isinstance(p['goal'],str) and not p['goal'].strip())
        if missing:
            p['transfer']=False
            p['goal']=None
        result=bind(*args.args,**args.kwargs)
        name=p['name']
        if result['branch']=='stop':return result
        # Do not reinterpret a prior declaration after a same-frame rebind.
        for arm,d in list(intents.items()):
            if name in (d.get('part'),d.get('parent'),d.get('requested')) or (
                p.get('parent') and p['parent']==d.get('requested')):
                del intents[arm]
                scene._write(dict(op='intent_expired',arm=arm,reason='rebind',step=result['step']))
        if missing:
            scene._parts[name]['pending_goal']=True
            result.update(transfer_ready=False,transfer_reason='goal_required',
                          next_action='Observe destination and repeat binding with goal=part name before transferring.')
            scene._write(dict(op='pending_transfer',name=name,step=result['step'],observed=result.get('source') is not None))
        return result
    scene.bind=register

    def describe_target(name,step):
        result=dict(requested=name,step=step,status='unknown',identity_verified=False)
        if not isinstance(name,str) or not name.strip():return dict(result,reason='name_required')
        row=scene._parts.get(name)
        children=[k for k,r in scene._parts.items() if r.get('parent')==name]
        if name in shared.G:
            if row or children:return dict(result,reason='ambiguous_namespace')
            obj=shared.G[name]
            if step!=shared.step or not obj['consistent'] or name in shared.reserved:
                return dict(result,reason='stale_fragment')
            return dict(result,status='fragment',candidate=name)
        if not row:
            if len(children)!=1:
                return dict(result,reason='ambiguous_parts' if children else 'unbound',parts=children)
            name=children[0]
            row=scene._parts[name]
        info=row.get('info') or {}
        parent=row.get('parent')
        result.update(part=name,generation=row['generation'],parent=parent)
        if row.get('parent_version')!=scene._parts.get(parent,{}).get('generation'):
            return dict(result,reason='parent_changed')
        if (info.get('step')!=step or info.get('source') is None or info.get('intent_conflict')
            or info.get('branch') not in ('approach','carry') or info.get('hold') in ('possible','moving')
            or info.get('carried') or row.get('pending_goal')):
            return dict(result,reason=info.get('reason','refresh'))
        return dict(result,status='observed',point=list(info['source']),scale=info['sigma'])

    def specify(name,anchor,step,*,arm=None):
        st=ready()
        if arm is not None and arm not in shared.B:raise ValueError('unknown arm')
        if arm is None:shared.goal=None
        intents.pop(arm,None)
        if not isinstance(name,str) or not name.strip():raise ValueError('role required')
        if st.terminated or st.truncated or step!=st.step:
            d=dict(status='unknown',reason='stale_step',step=st.step,identity_verified=False)
        else:
            d=describe_target(anchor,step)
            if d['status']=='fragment' and arm is None:shared.goal=(name,anchor,step)
        d.update(role=name,arm=arm)
        intents[arm]=d
        scene._write(dict(op='declaration',target=d))
        from copy import deepcopy
        return deepcopy(d)
    shared.specify=specify
    scene.specify=specify

    def assess(state,method,kw):
        arm=kw.get('arm')
        opening=(method in ('release','set_gripper') and kw.get('val',1)>=.5
                 or method in ('move_to','rotate_wrist') and kw.get('gripper') is not None and kw['gripper']>=.5)
        q=shared.check(state,frames_at(state.step) if opening and shared.H else None,method,kw)
        if arm not in shared.B or q['branch']=='stop':return q
        intent=intents.get(arm,intents.get(None))
        if arm in intents:q['identity']='unknown'
        if intent and intent['step']==state.step:
            from copy import deepcopy
            q['destination']=deepcopy(intent)
        # Only author-declared transfers associated with this hand can supply
        # evidence. Never guess a receiver from proximity, colour or task.
        pairs=[]
        for part,r in scene._parts.items():
            if r.get('arm')!=arm or not r.get('transfer'):continue
            target=describe_target(r.get('goal'),state.step)
            if target.get('generation')!=r.get('gid'):target=dict(status='unknown',reason='rebound_goal')
            f=r.get('info') or {}
            pairs.append(dict(source=part,source_step=f.get('step'),decision=f.get('branch'),
                              goal=target,carried=bool(f.get('carried') and f.get('holdArm')==arm
                                               and f.get('step')==state.step and f.get('allow'))))
        if pairs:q['transfers']=pairs
        # Contradictory, live geometry can trigger a new look. A line proxy,
        # missing depth or an unverified label alone must not veto a motion.
        if (opening and state.arm(arm).gripper<.5 and len(pairs)==1 and pairs[0]['carried']
                and pairs[0]['decision']=='carry'):
            g=pairs[0]['goal']
            d=q.get('destination',{})
            if (d.get('status')==g['status']=='observed' and d.get('arm')==arm
                    and d.get('parent') and g.get('parent') and d['parent']!=g['parent']
                    and d['part']!=g['part']):
                if np.linalg.norm(np.subtract(d['point'],g['point']))>d['scale']+g['scale']:
                    q.update(branch='inspect',reason='conflicting_measured_targets')
        return q

    def dry_run(method,**kw):
        state=ready()
        q=assess(state,method,kw)
        scene._write(dict(op='preview',report=q))
        return q
    scene._public_advice=None
    scene.preview=dry_run
    def choose_release(arm,*,inspect,proceed):
        # Only a policy can opt into a branch. Shadow mode never vetoes an
        # authorized release because of uncertainty or a line proxy.
        q=dry_run("release",arm=arm)
        if q['branch']=='stop':return None
        alt=q['branch']=='inspect'
        scene._write(dict(op='release_branch',alternative=alt,assessment=q))
        return (inspect if alt else proceed)(q)
    scene.choose_release=choose_release
    def dispatch(method,kw,build):
        if not scene._turn:
            latest[0]=None
            return original(method,kw,build)
        old=ready()
        arm=kw.get('arm')
        release=(method in ('release','set_gripper') and kw.get('val',1)>=.5) or (
            method in ('move_to','rotate_wrist') and kw.get('gripper') is not None and kw['gripper']>=.5)
        q=assess(old,method,kw)
        import json
        scene._write(dict(op='preflight',report=q,command=json.loads(json.dumps(kw,default=lambda z:np.asarray(z).tolist())),hands=shared.H))
        if release:
            scene._public_advice=dict(before_step=old.step,arm=arm,release_check=q,
                        reminder='Past release proposal only. Recheck observed outcome and destination before repeating.')
        elif method=='move_to' and arm in shared.H:
            risks=q['collision'].get('objects',[])
            if risks:
                scene._public_advice=dict(before_step=old.step,arm=arm,possible_overlap=risks[:3],
                           caution='Straight line vs partial boxes only. Check actual clearance and object offsets.')
        if q['branch']=='stop':
            robot._guard()
            raise RuntimeError('terminal state')
        if q['branch']=='inspect':
            # No blind retries or invented arm movements. Once per observation.
            key=(old.step,arm)
            if q.get('reason')=='conflicting_measured_targets':
                scene._write(dict(op='return_for_revision',step=old.step,arm=arm,report=q))
                raise NeedsInspection('Two current destinations for the same transfer disagree. '
                                      'Reobserve both, then rebind or correct the declaration before opening.')
            if interrupt and key not in shared.attempted:
                shared.attempted.add(key)
                for c in robot.CAMERAS:robot.show(c)
                scene._write(dict(op='offline_fork',step=old.step,report=q))
                raise NeedsInspection(q['reason'])
        latest[0]=None
        result=original(method,kw,build)
        new=robot._last_state
        latest[0]=new
        scene._write(dict(op="dispatched",method=method,arm=arm,step=new.step if new is not None else None))
        if new is not None and new.step!=old.step:
            intents.clear()
            shared.goal=None
        if new is not None and arm in shared.B:
            closing=old.arm(arm).gripper>=.5>new.arm(arm).gripper
            shared.advance(arm,old,new,frames_at(new.step) if closing else None)
            if closing:
                scene._public_advice=dict(step=new.step,arm=arm,tentative_grasp=shared.H.get(arm),
                      next_check='Check held object and destination before transport. Inspect incomplete boundaries. No measured contact.')
            if closing or release:
                scene._write(dict(op='hand_hypotheses',step=new.step,hands=shared.H))
        return result
    robot._stateful=dispatch
    return shared

class NeedsInspection(RuntimeError):
    """A control request returned for review. No replacement motion is inferred."""

def summarize(G):
    return [dict(id=v['id'],rc=v['rc'],xyz=v['xyz'],bbox=v['bbox'],votes=v['votes'],
            visible_relief_m=v['relief'],partial=v['clipped'],uncertainty_scale_m=v['scale'],
            rim_support_of_8=v['rim_sectors'],rgb=v['rgb'],semantic='unknown') for v in select(G)]

