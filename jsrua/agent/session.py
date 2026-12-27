"""One native run(robo) writes an observation-backed scene and acts on it.
Only numeric geometry crosses into Blender. No generated bpy or extra model call.
"""
from copy import deepcopy
import re
from itertools import combinations
import time
import numpy as np
from scipy.spatial.transform import Rotation
import jsrua.agent.store as agent9
import jsrua.backends.blender.depth as depth_check
from binding7.evidence import _view

GUIDE = """
In run(robo) author the scene and control together. Use current RGB, world_map
and measured robot poses. s=robo.scene persists. Pixels are [row,col], world metres.
Write a scene program first. Use Python functions/loops and your own measured pixels:
    p=s.program()
    obj=p.object('item',views={'head':rc})
    part=p.part('tip',obj,views={'head':tip_rc})  # only for a real part
    ref=p.object('ref',views={'head':ref_rc},role='goal')
    p.relate('higher','above',part,ref)
    p.prepare('stage',part,arm,above=ref,height=.08)
    print(s.compile(p))
Only declare relevant components. p.use(name) reuses a binding in a replacement
program. Relations: near (margin in m), above (z), inside (site in hypothetical
solid). Optional requires=['higher'] gates a preparation. above=ref raises
clearance by positive ref minus target z. Inspect s.components() after feedback.
On successful compile, inspect a=s.propose('stage'). If appropriate and 'plan'
in a, use s.perform(a,allow_look=True) for one checked open motion or site edit.
Re-propose after any change. Never treat a volume test as proof of task success.
Keep one stable name per object. Locate a feature with s.observe(name,rc,camera=cam).
Another visible patch on this object may be added separately using s.observe again.
For the SAME physical point in multiple cameras use s.add(name,views={cam:rc,...})
then print(s.check()). For a distinct part add a label with parent=name and role='part'.
Optional role goal/obstacle/articulated. Optional box/cylinder/sphere hypotheses
take position, full size, rotation xyzw. Blender checks geometry against depth.
A visible patch gives partial extent, never the complete shape. Validate semantics
against RGB. s.surface(name) keeps object evidence even if one site is lost.
Never carry contact to a new name. Use s.relation(a,b) for checked sites.

For a free arm, choose a goal and let geometry inspect missing sides or stage OPEN:
    d=s.decide(name,arm)
    print(d['proposal'], d['evidence'])
    if not d['continuing']:
        r=s.advance(d,allow_look=True)
        print(r['next'],s.checkpoint(arm))
        if robo.done: return
        d=s.decide(name,arm)
        print(d['proposal'],d['blocked'])
Alternatively s.execute(row) selects a current d['options'] row. Never use old
options or silently switch targets. s.recover(row) reads relocalization hints
from d['recovery']. Inspect current RGB after a move. Only use s.approach(arm,name)
after a confirmed pregrasp next='approach'. Check s.contact_view(name,arm) and
both pads before any close. Only s.close(arm,name) after review_close and fresh
confirmation. Verify holding and co-motion after lift before transfer.
A partial result, paused program, bad receipt or termination ends this sequence.
A zero-step planning miss calls for a different path, not a new object label.

To refine, use s.evidence(name) for the exact point. For measured v from
s.contact_view(name,arm)['refinement'], call s.preview_alignment(name,arm,
pixels=v['pixels'],working_tcp=work_point,step=v['step'],version=v['version'],
uid=v['uid'],revision=v['revision']). With just a wrist sample you can query
s.lateral(name,arm,camera=cam,rc=rc,normal=plane_normal,working_tcp=work_point,
uid=uid,version=version,step=step) from s.surface(name) for an advisory tangent
offset only. Never descend by that value or infer a grasp. Recheck after moving.
Native Python is available: move_to uses EEF, scene targets use TCP, wrist
quaternions wxyz. Check s.progress(name,arm), current images and real receipts.
Do not chase a certificate. Reuse valid measurements, not obsolete poses.
"""

def _vector(v,n):
    a=np.asarray(v)
    if a.shape!=(n,) or a.dtype.kind not in 'ifu' or not np.isfinite(a).all():
        raise ValueError('expected finite numeric vector')
    return a.astype(float)

def solid(shape,position,size,rotation):
    import trimesh
    center=_vector(position,3)
    extent=_vector(size,3)
    q=_vector(rotation,4)
    if (extent<=0).any() or not np.isclose(np.linalg.norm(q),1,atol=.001):
        raise ValueError('positive extents and unit xyzw required')
    if shape=='box':
        mesh=trimesh.creation.box(extent)
    elif shape=='sphere' and np.allclose(extent,extent[0]):
        mesh=trimesh.creation.icosphere(subdivisions=2,radius=extent[0]/2)
    elif shape=='cylinder' and np.isclose(extent[0],extent[1]):
        mesh=trimesh.creation.cylinder(radius=extent[0]/2,height=extent[2],sections=32)
    else:raise ValueError('invalid shape or diameter')
    v=Rotation.from_quat(q).apply(mesh.vertices)+center
    return dict(vertices=v.tolist(),faces=mesh.faces.tolist())

def verify_solid(spec,rays,views):
    summary={}
    for cam,hits in rays.items():
        row=views[cam]
        n=match=free=0
        if hits:
            r,c,z,_=np.asarray(hits).T
            ij=r.astype(int),c.astype(int)
            ok=row['valid'][ij]
            delta=row['depth'][ij]-z
            tol=3*row['scale'][ij]
            n=int(ok.sum())
            match=int((ok & (abs(delta)<=tol)).sum())
            free=int((ok & (delta>tol)).sum())
        summary[cam]=dict(samples=n,supported=match,free=free)
    for cam,rc in spec['views'].items():
        v=views[cam]
        R=Rotation.from_quat(spec['rotation'])
        p=np.abs(R.inv().apply(v['w'][tuple(rc)]-spec['position']))
        half=np.array(spec['size'])/2
        if spec['shape']=='sphere':error=abs(np.linalg.norm(p)-half[0])
        elif spec['shape']=='cylinder':error=abs(max(np.linalg.norm(p[:2])-half[0],p[2]-half[2]))
        else:error=abs(max(p-half))
        summary[cam]['anchor_residual_m']=float(error)
        if error>3*v['scale'][tuple(rc)]:return 'anchor_off_shape',summary
        if summary[cam]['supported']<9:return 'insufficient_shape_support',summary
    if any(z['samples']>=9 and z['free']>=z['samples']/2 for z in summary.values()):
        return 'shape_in_observed_free_space',summary
    return None,summary

from functools import wraps

def _motion(fn):
    # All public motion exits share the same execution barrier, including
    # exceptions caught inside user Python. A new program can use feedback.
    @wraps(fn)
    def run(self,*args,**kw):
        m=self._m
        active=getattr(m,'_program',0)
        if active and active==getattr(m,'_paused_program',None):
            return dict(completed=False,next='inspect',reason='replan from fresh feedback')
        if fn.__name__ in ('pick','prepare') and kw.get('commit',True) is False:
            return fn(self,*args,**kw)
        answer=None
        before=m.st.step
        try:
            answer=fn(self,*args,**kw)
            return answer
        finally:
            if active and not (fn.__name__=='pick' and answer and answer.get('staged') and answer.get('next') in ('measure','prepare')) and (not answer or not answer.get('completed') or
                           answer.get('next') in ('stop','inspect','verify_load')):
                # A pure planning miss has no execution side effects. A new
                # independent candidate may be tested in the same program.
                # Never clear a pause set by the executor, a partial path,
                # an unexpected exception or an unresolved contact.
                soft=(answer and answer.get('next')=='inspect' and m.st.step==before
                      and not answer.get('primitive_requests') and not answer.get('actions_used')
                      and not m.st.terminated and not m.st.truncated and
                      not getattr(m,'_unanswered_hover',{}) and not m.lines
                      and not getattr(m,'_await_touch',{}) and not getattr(m,'_close_issues',{})
                      and not getattr(m,'_unconfirmed_loads',{}) and not getattr(m,'_pinch',{})
                      and not getattr(m,'commitments',{}) and not self._draft
                      and not any(m.mem.held(a) or m._bad_receipt(a) for a in agent9.ARMS)
                      and (answer.get('reason') in ('inspect or revise target','destination unavailable',
                          'need visible grasp site and free hand','recheck identity, parent or arm')
                           or answer.get('planning_miss') is True or answer.get('retryable') is True))
                if soft:
                    answer['retryable']=True
                    m._write(dict(op='workflow_retryable',program=active,step=before,method=fn.__name__))
                elif getattr(m,'_paused_program',None)!=active:
                    m._paused_program=active
                    m._write(dict(op='workflow_pause',step=m.st.step,program=active,
                                  method=fn.__name__,reason=(answer or {}).get('reason')
                                  or (answer or {}).get('next') or ('failed' if answer else 'exception')))
    return run

class Scene:
    def __init__(self,store):
        self._m=store
        store.mem.use_faces=True
        self._draft={}
        self._rejected={}
        self._live={}
        self._revision=0
        self._invalid=set()
        self._unresolved=set()
        self._graph=None
        self._recipe_offer=None

    def program(self):
        from jsrua.scene.program import Program
        return Program(self._m.st.step, self._revision)

    def compile(self, program):
        from jsrua.scene.program import install
        return install(self, program)

    def components(self):
        if self._graph is None:
            raise ValueError('compile a scene program first')
        return self._graph.refresh(self)

    def propose(self, action):
        from jsrua.scene.program import propose
        return propose(self, action)

    def perform(self, offer, *, allow_look=False, steps=25):
        from jsrua.scene.program import perform
        return perform(self, offer, allow_look, steps)

    def _stale(self,name):
        # A child cannot keep an expired parent's permissions.
        seen=set()
        while name:
            if name in self._invalid or name in self._unresolved or name in seen:return True
            seen.add(name)
            name=self._live.get(name,{}).get('parent')
        return False

    def add(self,name,*,views,shape='surface',position=None,size=None,
            rotation=None,parent=None,role=None):
        m=self._m
        agent9.key(name)
        if name in self._unresolved:raise ValueError('unresolved identity; measure under a fresh name')
        if re.fullmatch('e[0-9]+',name):raise ValueError('reserved track name')
        if parent is not None:agent9.key(parent)
        if role is None:role='part' if parent else 'object'
        if role not in ('part','object','goal','obstacle','articulated') or name==parent:
            raise ValueError('invalid relation')
        if not isinstance(views,dict) or not views:raise ValueError('give at least one pixel')
        pixels={}
        for cam,rc in views.items():
            if cam not in m.frames:raise ValueError('not an observed camera')
            r,c=_vector(rc,2)
            h,w=m.frames[cam][0].shape[:2]
            if not (r.is_integer() and c.is_integer() and 0<=r<h and 0<=c<w):
                raise ValueError('out of image or fractional pixel')
            pixels[cam]=[int(r),int(c)]
        if name in self._live and (self._live[name]['parent']!=parent or self._live[name]['role']!=role):
            raise ValueError('preserve parent and role for existing names')
        if name not in self._draft and len(self._draft)>=agent9.compiler9.QUERY_LIMIT:
            raise ValueError('split declarations into smaller checks')
        spec=dict(shape=shape,role=role,parent=parent,views=pixels,step=m.st.step)
        if shape=='surface':
            if any(x is not None for x in (position,size,rotation)):
                raise ValueError('supply a concrete primitive for geometry')
        else:
            q=[0,0,0,1] if rotation is None else rotation
            solid(shape,position,size,q)
            spec.update(position=_vector(position,3).tolist(),size=_vector(size,3).tolist(),
                        rotation=_vector(q,4).tolist())
        self._rejected.clear()
        self._draft[name]=spec
        m._write(dict(op='scene_add',step=m.st.step,name=name,spec=deepcopy(spec)))
        return name

    def discard(self):
        self._rejected.clear()
        self._draft.clear()
        self._m._write(dict(op='scene_discard',step=self._m.st.step))

    def _validate(self):
        m=self._m
        graph={**self._live,**self._draft}
        views={k:_view(f) for k,f in m.frames.items()}
        problems={}
        shapes={}
        details={}
        for name,spec in self._draft.items():
            node=name
            seen=set()
            while node is not None:
                if node in seen or node not in graph:
                    problems[name]='missing or cyclic parent'
                    break
                seen.add(node)
                node=graph[node]['parent']
            if spec['step']!=m.st.step:problems[name]='stale pixels'
            samples=[]
            for cam,rc in spec['views'].items():
                v=views[cam]
                if not v['valid'][tuple(rc)]:
                    problems[name]='invalid depth in '+cam
                    break
                samples.append((v['w'][tuple(rc)],v['scale'][tuple(rc)]))
            if name in problems:continue
            if any(np.linalg.norm(a-p)>3*(u+b) for (p,u),(a,b) in combinations(samples,2)):
                problems[name]='different 3D locations; correct pixel or split parts'
            elif spec['shape']!='surface':
                shapes[name]=solid(*(spec[k] for k in ('shape','position','size','rotation')))
        if shapes:
            start=time.monotonic()
            renders,receipt=depth_check.cast(m.frames,list(shapes.values()))
            for name,rays in zip(shapes,renders,strict=True):
                why,details[name]=verify_solid(self._draft[name],rays,views)
                if why:problems[name]=why
            receipt.update(elapsed_s=time.monotonic()-start)
            m.spent+=receipt['elapsed_s']
            m._write(dict(op='solid_check',step=m.st.step,receipt=receipt,details=details))
        return problems,details
    def check(self):
        m=self._m
        # Failed observations are quarantined, not an open write transaction.
        # Explicit same-frame recheck can retry the unchanged group atomically.
        if not self._draft and self._rejected and all(
                x['step']==m.st.step for x in self._rejected.values()):
            self._draft,self._rejected=self._rejected,{}
            for name,spec in self._draft.items():
                m._write(dict(op='scene_add',step=m.st.step,name=name,spec=deepcopy(spec)))

        if not self._draft:
            available=[n for n in self._live if self.where(n).get('xyz') is not None]
            invalid=[n for n in self._live if n not in available]
            return dict(ready=bool(available and not invalid and not self._rejected),
                        status='no_pending_edits',revision=self._revision,step=m.st.step,
                        checked_now=False,available=available,unavailable=invalid,
                        issues={n:'no current site' for n in invalid})
        problems,details=self._validate()
        m._unbound_views={}
        if not problems:
            rows={}
            for name,spec in self._draft.items():
                # Deterministic tie break independent of Python dictionary order.
                cam=min(spec['views'],key=lambda c:(float(_view(m.frames[c])['scale'][tuple(spec['views'][c])]),c))
                rows[name]=dict(camera=cam,rc=spec['views'][cam],role=spec['role'],parent=spec['parent'])
                if spec.get("arm"):rows[name]["arm"]=spec["arm"]
            # Stage bindings and track updates as a unit. A failed later part
            # must not retarget an earlier part. Keep measurement receipts.
            fields=('mem','labels','features','intent','_late','failures','_surfaces',
                    '_repairs','_entities','_pinch','_alerts','_parts','requested',
                    'goal_hints','lines','last','_seat_witness','_close_issues',
                    '_await_touch','_missed_site','_contact_review','_transfers','commitments')
            saved=deepcopy({k:vars(m)[k] for k in fields if k in vars(m)})
            ok=False
            try:
                results=m.build(rows)
                for name,r in results.items():
                    req=self._draft[name].get('require_uid')
                    if req is not None and m.labels.get(name)!=req:
                        problems[name]='pixel does not support requested identity'
                    if (r.get('xyz') is None and not r.get('supplemental_view')) or r.get('unconfirmed_parent'):
                        problems[name]=r.get('reason') or r['status']
                # Compare the committed and proposed contact sites, after the
                # entire edit. A skipped supplement (busy hands, ambiguous view,
                # batch edits) must not fall through to a wider contact gate.
                # Moving a site deliberately still requires new evidence.
                for name in rows:
                    if name in problems:continue
                    uid=saved.get('labels',{}).get(name)
                    if uid is None or uid!=m.labels.get(name):continue
                    a=saved['features'].get(name)
                    b=m.features.get(name)
                    if not a or not b or a['id']!=uid or b['id']!=uid:continue
                    old=saved['mem'].get(uid)
                    new=m.mem.get(uid)
                    if not old or not new:continue
                    before=min(old['sigma'],a['sigma'])
                    after=b['sigma']
                    if (after>a['sigma'] and
                        np.linalg.norm(np.subtract(a['anchor'],b['anchor']))<=before):
                        problems[name]='same site has coarser evidence; keep prior tolerance and remeasure'
                # Validate again after all names, including dependencies on
                # another name revised in the same transaction.
                for name in rows:
                    if name not in problems and not results[name].get('supplemental_view') and m.where(name).get('xyz') is None:
                        problems[name]='anchor invalidated by another edit'
                ok=not problems
            finally:
                if not ok:
                    for k in fields:
                        if k in saved:setattr(m,k,saved[k])
                        else:vars(m).pop(k,None)
                    m._write(dict(op='scene_rollback',step=m.st.step,names=list(rows)))
            if not problems:
                self._revision+=1
                for label,spec in self._draft.items():
                    if results[label].get('supplemental_view'):
                        # Preserve the original site and shape. Its old shape check
                        # cannot be renewed by validating just one projected point.
                        self._draft[label]=deepcopy(self._live[label])
                        continue
                    obj=m.get(label)
                    spec['checked']=(obj['id'],obj['version'],m.st.step)
                self._invalid.difference_update(self._draft)
                self._live.update(self._draft)
                import jsrua.revision.focus as focus13
                focus13.committed(self,list(self._draft))
                self._draft.clear()
                import jsrua.perception.surfaces as surfaces
                surfaces.sync(m)
        result=dict(ready=not problems,revision=self._revision,step=m.st.step,
                    issues=problems,geometry=details)
        if problems and m._unbound_views:
            result['local_inspection']=deepcopy(m._unbound_views)
        m._unbound_views={}
        m._write(dict(op='scene_check',**deepcopy(result),names=list(self._live),
                      bindings={n:m.labels[n] for n in self._live if n in m.labels}))
        if problems:
            # Do not keep a failed proposed replacement of an existing label
            # available as if it had been confirmed. Descendants inherit this.
            self._invalid.update(self._draft.keys() & self._live.keys())
            self._rejected,self._draft=self._draft,{}
            m._write(dict(op='scene_discard',step=m.st.step,reason='failed transaction'))
            m._write(dict(op='scene_quarantine',step=m.st.step,failed=list(problems),
                          invalid=sorted(self._invalid),rolled_back=list(self._rejected)))
        result['available']=[n for n in self._live if not self._stale(n)
                             and m.where(n).get('xyz') is not None]
        return result

    def where(self,name):
        if self._draft or name not in self._live or self._stale(name):
            return dict(status='unchecked',xyz=None,name=name,version=None)
        r=self._m.where(name)
        spec=self._live[name]
        r.update(shape=spec['shape'],parent=spec['parent'],role=spec['role'])
        if r.get('xyz') is None and not (self._m.st.terminated or self._m.st.truncated):
            hints=self._m._search(name)
            if hints:r['inspect']=hints
        if (spec.get('checked')==(r.get('id'),r.get('version'),self._m.st.step) and r.get('xyz') is not None and spec['shape']!='surface'):
            r['geometry_hypothesis']=deepcopy(spec)
        self._m._write(dict(op='scene_lookup',step=self._m.st.step,name=name,
                            revision=self._revision,usable=r.get('xyz') is not None))
        return deepcopy(r)

    def surface(self,name):
        import jsrua.revision.policy as policy14
        return policy14.surface(self,name)

    def reanchor(self,name,*,uid,step,version,camera,rc):
        import jsrua.revision.policy as policy14
        return policy14.reanchor(self,name,uid=uid,step=step,version=version,camera=camera,rc=rc)

    def lateral(self,name,arm,**kw):
        import jsrua.revision.policy as policy14
        return policy14.lateral(self,name,arm,**kw)

    def advance(self,plan,*,allow_look=False,steps=25):
        import jsrua.planning.motionplan as motionplan
        return motionplan.advance(self,plan,allow_look=allow_look,steps=steps)

    def evidence(self,name,*,point_m=None,tolerance_mm=None):
        import jsrua.memory.evidence as evidence13
        report=evidence13.describe(self,name,point_m=point_m,tolerance_mm=tolerance_mm)
        import jsrua.revision.policy as policy14
        report['object']=policy14.compact(self.surface(name))
        self._m._write(dict(op='site_review',name=name,report=deepcopy(report)))
        return deepcopy(report)

    def align(self,name,arm,*,pixels,working_tcp,step,version,uid,revision):
        import jsrua.revision.refine as refine13
        if type(revision)!=int or revision!=self._revision or not uid or self._m.labels.get(name)!=uid:
            return refine13._unknown('identity or scene changed',arm)
        report=refine13.align(self,name,arm,pixels=pixels,working_tcp=working_tcp,step=step,version=version)
        self._m._write(dict(op='endpoint_alignment',name=name,arm=arm,report=deepcopy(report)))
        return report

    def preview_alignment(self,name,arm,*,pixels,working_tcp,step,version,uid,revision):
        # Recompute, never trust an editable correction or an unbound old site.
        # Keep current standoff in world axes. No lateral correction under contact.
        m=self._m
        if (type(revision)!=int or revision!=self._revision or not uid or m.labels.get(name)!=uid
             or arm not in agent9.ARMS or any(arm in getattr(m,k,{}) for k in
                    ('lines','_pinch','_await_touch','touching'))):
            return dict(arm=arm,status='review',reason='binding changed or contact reserved')
        review=self.align(name,arm,pixels=pixels,working_tcp=working_tcp,step=step,version=version,uid=uid,revision=revision)
        if review['status']!='measured' or review['below_resolution']:
            return dict(arm=arm,status='review',alignment=review)
        h=m.st.arm(arm)
        target=np.add(h.tcp_pos,review['delta_m'])
        delta=np.subtract(target,self.where(name)['xyz']).tolist()
        # Changing orientation would also move a noncentral working point.
        plan=self.plan(arm,name,delta,quat=list(h.tcp_quat))
        return dict(arm=arm,status='preview',alignment=review,plan=plan,offset_m=delta,
                    quat=list(h.tcp_quat),requires_new_measurement=True,contact_authorized=False)

    def point(self,name,local=(0,0,0)):
        """A construction in the current hypothesis, never a sensed contact."""
        row=self.where(name)
        spec=row.get('geometry_hypothesis')
        if not spec or self._draft or row.get('state')!='visible':return None
        point=Rotation.from_quat(spec['rotation']).apply(_vector(local,3))+spec['position']
        self._m._write(dict(op='scene_point',step=self._m.st.step,name=name,
                            revision=self._revision,point=point.tolist()))
        return point.tolist()

    def relation(self,a,b):
        if self.where(a)['xyz'] is None or self.where(b)['xyz'] is None:
            return dict(status='unknown')
        return deepcopy(self._m.relation(a,b))

    def state(self,arm):
        return deepcopy(self._m.carry_state(arm))

    def checkpoint(self,arm):
        return deepcopy(self._m.checkpoint(arm))

    def progress(self,name,arm):
        # Cheap check inside native Python loops; never grants contact.
        q=self.where(name)
        cp=self.checkpoint(arm)
        reason=cp.get('reason')
        action=cp.get('action','inspect')
        if action=='continue':
            from jsrua.planning.decisions import peer_conflict
            if conflict:=peer_conflict(self._m,name,arm):
                action,reason='inspect',conflict
            elif q.get('xyz') is None or self._stale(name):
                action,reason='relocalize',q.get('reason','lost target')
            elif q.get('status')!='corroborated':
                action,reason='inspect','no current corroboration'
        return dict(name=name,step=self._m.st.step,arm=arm,action=action,reason=reason,
                    version=q.get('version'),views=q.get('views',[]),contact_authorized=False,
                    peer_load_unknown=cp.get('peer_load_unknown'))

    def contact_view(self,name,arm):
        import jsrua.planning.decisions as decisions
        if arm not in agent9.ARMS:raise ValueError('unknown arm')
        m=self._m
        f=getattr(m,'_feedback',None) or {}
        if f.get('arm')!=arm or f.get('step')!=m.st.step:f={}
        return decisions.arrival(self,name,arm,f)

    def cancel_contact(self,arm,reason):
        return deepcopy(self._m.cancel_contact(arm,reason))

    def world(self):
        # Older programs bind numeric IDs. Build the public catalogue on
        # demand only, never take an ID/coordinate from a saved transcript.
        m=self._m
        if not self._draft and not self._live and not m.mem.snapshot() and m.st.step==0:
            m.compile(None)
        return deepcopy(m.observed_world())

    def observe(self,name,rc,*,camera='head',arm=None):
        return self._measure(name,rc,camera,arm,None)

    def _measure(self,name,rc,camera,arm,uid):
        if arm is not None and arm not in agent9.ARMS:raise ValueError('arm')
        if name in self._unresolved:return dict(status='reobserve',xyz=None,reason='measure a fresh name')
        if name in self._live:self._invalid.add(name)
        if self._draft:return dict(status='pending edits',xyz=None)
        prior=self._live.get(name,{})
        self.add(name,views={camera:rc},role=prior.get('role'),parent=prior.get('parent'))
        self._draft[name].update(arm=arm,require_uid=uid)
        report=self.check()
        if not report['ready']:
            self.discard()
            return dict(status='reobserve',xyz=None,report=report,recovery='verify identity or measure a fresh name; recheck before contact')
        return self.where(name)

    def bind(self,name,uid,*,arm=None):
        return self._identify(name,uid,arm,None)

    def rebind(self,name,uid,previous_version,*,arm=None):
        if type(previous_version)!=int:
            if name in self._live:self._invalid.add(name)
            return dict(status='reobserve',reason='no measured prior version',xyz=None)
        return self._identify(name,uid,arm,previous_version)

    def _identify(self,name,uid,arm,previous):
        if arm is not None and arm not in agent9.ARMS:raise ValueError('arm')
        def missing():
            if name in self._live:self._invalid.add(name)
            return dict(status='reobserve',reason='use fresh pixels and confirm identity',xyz=None)
        if self._draft or name in self._unresolved:return missing()
        self.world()
        m=self._m
        old=m.get(name)
        if previous is not None and (not old or old['version']!=previous):return missing()
        q=m.mem.get(uid)
        if (not q or q['id']!=uid or q['step']!=m.st.step or q['state']!='visible'
            or q['last_seen']!=m.st.step or (previous is None and name in m.labels and m.labels[name]!=uid)):
            return missing()
        if (name in self._live and name not in self._invalid and m.labels.get(name)==uid and
            previous is None and (arm is None or m.intent.get(name,{}).get('arm')==arm)):
            return self.where(name)
        if m.st.step==0 and q['version']==1:
            return self._measure(name,q['rc'],q['camera'],arm,uid)
        if q.get('anchor') is None:return missing()
        for v in agent9.decision10.views(m,q['anchor']):
            pix=m.frames[v['camera']][0][tuple(v['rc'])]
            if np.linalg.norm(pix-np.asarray(q['anchor']))<=3*q['sigma']:
                return self._measure(name,v['rc'],v['camera'],arm,uid)
        return missing()

    def decide(self,name,arm=None,*,height=.08):
        import jsrua.planning.motionplan as motionplan
        return motionplan.plan(self,name,arm,height)

    def recover(self,row,*,camera='head',rc=None):
        import jsrua.planning.decisions as decisions
        return decisions.recover(self,row,camera,rc)

    def options(self,name,arm=None,*,height=.08):
        return self.decide(name,arm,height=height)['options']

    def execute(self,option,steps=25):
        import jsrua.planning.decisions as decisions
        return decisions.execute(self,option,steps)

    def stage(self,option,steps=25):
        return self.execute(option,steps)

    def plan(self,arm,name,offset,**kw):
        if self.where(name).get('xyz') is None:return dict(status='inspect')
        import jsrua.agent.workflow as workflow
        plan=deepcopy(workflow.shadow(self)._m.preview_plan(arm,name,offset,**kw))
        if arm in agent9.ARMS and self._m.bindarm(name,arm):
            import jsrua.revision.focus as focus13
            focus13.focus(self,name,arm)
        return plan

    def carry_state(self,arm):
        return self.state(arm)

    def place_on(self,arm,name,load):
        if (self._draft or any(k not in self._live or self._stale(k) for k in (name,load))
            or getattr(self._m,'_paused_program',None)==getattr(self._m,'_program',-1)):
            return dict(status='inspect')
        try:return deepcopy(self._m.place_on(arm,name,load))
        except ValueError as exc:
            if getattr(self._m,'_program',0):self._m._paused_program=self._m._program
            return dict(status='inspect',reason=str(exc),completed=False)

    def _adaptive_height(self,arm,name,stage,q):
        # Only a free overhead staging intent is adaptable. Never infer a
        # grasp from a side move, direct pose, transfer, goal or touch.
        m=self._m
        if (stage.get('at')!=name or stage.get('approach','auto')!='auto' or
            stage.get('quat') is not None or stage.get('touch') or stage.get('exact') or
            stage.get('feature') not in ('anchor','center') or q.get('role') not in ('part','object')
            or q.get('state')!='visible' or not getattr(m,"frames",None) or m.st.arm(arm).gripper<.5 or
            m.mem.held(arm) or arm in m.lines or getattr(m,'_pinch',{}).get(arm) or name in m.failures):
            return None
        x,y,h=stage['offset']
        if x!=0 or y!=0 or h<=0:return None
        obj=m.get(name)
        if not obj or obj['id']!=q['id'] or obj['last_seen']!=obj['step'] or obj['step']!=m.st.step:return None
        z=obj[stage['feature']][2]+h
        if (z<=obj['center'][2]+.5*obj['size'][2]+2*obj['sigma'] or z<=obj['anchor'][2]
                or arm in getattr(m,'_unconfirmed_loads',{}) or m.payload(arm)):return None
        return float(z-obj['anchor'][2])

    def _request(self,arm,name,stage):
        if arm not in agent9.ARMS:raise ValueError("unknown arm")
        m=self._m
        if getattr(m,'_paused_program',None)==getattr(m,'_program',-1):
            return dict(completed=False,next='inspect',reason='replan from fresh feedback')
        q=self.where(name)
        if self._draft or q['xyz'] is None or q['role']=='obstacle':
            return dict(completed=False,reason='inspect or revise target',next='inspect',
                        inspect=q.get('inspect'))
        if q.get('state')=='held' and q.get('arm')!=arm:
            return dict(completed=False,reason='other hand holds target',next='inspect')
        if m.st.terminated or m.st.truncated:
            return dict(completed=False,next='stop')
        if ('prepare' in stage or 'approach_open' in stage) and (
                q.get('state')!='visible' or q.get('role') not in ('part','object')
                or m.st.arm(arm).gripper<.5 or m.mem.held(arm)):
            return dict(completed=False,next='inspect',reason='need visible grasp site and free hand')
        if not m.bindarm(name,arm):
            return dict(completed=False,reason='recheck identity, parent or arm',next='inspect')
        auto=self._adaptive_height(arm,name,stage,q)
        if auto is not None or 'prepare' in stage or 'approach_open' in stage or 'close' in stage or stage.get('touch'):
            from jsrua.planning.decisions import peer_conflict
            if reason:=peer_conflict(m,name,arm):
                return dict(completed=False,next='inspect',primitive_requests=0,reason=reason,planning_miss=True)
        m._write(dict(op='scene_command',name=name,arm=arm,step=m.st.step,adaptive_height=auto,
                      revision=self._revision,uid=q['id'],version=q['version'],request=deepcopy(stage)))
        if stage.get('prepare',{}).get('commit',True):
            import jsrua.revision.focus as focus13
            height=stage.get('prepare',{}).get('height',auto or .08)
            focus13.focus(self,name,arm,height)
        m.requested_label=name
        try:
            if auto is not None or 'prepare' in stage:
                import jsrua.agent.workflow as workflow
                options=dict(height=auto,steps=stage['steps']) if auto is not None else dict(stage['prepare'])
                commit=options.pop('commit',True)
                if not commit:
                    return deepcopy(workflow.rehearse(self,arm,name,options,trace=True))
                result=workflow.pregrasp(self,arm,name,options,adaptive=auto is not None)
            elif 'approach_open' in stage:
                result=m.approach(name,arm=arm,commit=True,steps=stage['approach_open'])
            else:result=m.route(arm,[{k:v for k,v in stage.items() if k!='exact'}])
            result=deepcopy(result)
            if stage.get('prepare',{}).get('commit',True):
                cp=result['checkpoint']=self.checkpoint(arm)
                if cp['action']!='continue' and result.get('next') in ('approach','review_close','carry'):
                    result['next']=cp['action']
                    result['reason']=cp['reason']
            return result
        finally:
            m.requested_label=None

    @_motion
    def prepare(self,arm,name,destination=None,*,height=.08,steps=25,commit=True):
        if type(commit)!=bool or type(steps)!=int or steps<1:raise ValueError('commit, steps')
        if destination is not None:
            d=self.where(destination)
            if d.get('xyz') is None or d.get('role')=='obstacle':
                return dict(completed=False,next='inspect',reason='destination unavailable')
        return self._request(arm,name,dict(prepare=dict(destination=destination,
                             height=height,steps=steps,commit=commit)))

    @_motion
    def pick(self,arm,name,destination=None,*,steps=25,close_steps=10,commit=True):
        import jsrua.agent.workflow as workflow
        if type(close_steps)!=int or close_steps<1:raise ValueError('close_steps')
        return workflow.pick(self,arm,name,destination,steps,close_steps,commit)

    def _after_view(self,p,arm,name,destination,height,before):
        # A view may yield a new *plan*, never an inferred motion receipt.
        # Recompute using today's full contact, path and binding checks.
        m=self._m
        survey=p['pinch_review'][arm]['survey']
        now=m.st.step
        state=dict(step=now,contact_authorized=False,descent_authorized=False,
                   next='inspect',reason='no fresh matched view')
        p['recheck']=state
        q=m.get(name)
        f=m._feedback or {}
        if (now!=before+1 or survey['step']!=before or not getattr(m,'_fresh',False)
                or not f.get('fresh') or f.get('step')!=now or f.get('arm')!=arm
                or agent9.decision10.viewpoint10.mount(m,arm) is None
                or f.get('method')!='move_to' or not f.get('executed_steps')
                or not f.get('pose_ok') or f.get('receipt_error') or f.get('action')!='continue'
                or m.st.terminated or m.st.truncated or not q or q['state']!='visible'
                or q['id']!=survey['uid'] or q['version']<=survey['version']
                or q.get('last_seen')!=now or q.get('step')!=now
                or self._draft or self.where(name).get('xyz') is None or not m.bindarm(name,arm) or m.mem.held(arm)
                or arm in m.lines or arm in m._pinch or m.st.arm(arm).gripper<.5):
            return
        cp=self.checkpoint(arm)
        # A view without stereo can still explain the next measurement.
        # Do not authorize a retry over any pending checkpoint.
        if cp['action']!='continue' and cp.get('reason')!='no wrist confirmation after hover':
            state.update(reason=cp.get('reason','pending check'))
            return
        if destination is not None and self.where(destination).get('xyz') is None:
            state.update(reason='destination unavailable')
            return
        import jsrua.agent.workflow as workflow
        again=workflow.rehearse(self,arm,name,dict(destination=destination,height=height))
        review=again.get('pinch_review',{}).get(arm,{})
        need=review.get('survey') or {}
        state.update(uid=q['id'],version=q['version'],sampled=review.get('sampled',0),
                     reason=need.get('purpose') or review.get('reason') or again.get('reason'),
                     check=need.get('check',[]),gate=review.get('gate') or need.get('blocked_at'))
        if (again.get('pinch') and again.get('source_id')==q['id'] and not again.get('reason')
                and review.get('sampled',0)>0 and review.get('status')=='proposal' and
                cp['action']=='continue' and m.st.step==now and
                m.get(name)['version']==q['version'] and not again.get('completed')):
            state.update(next='prepare',reason='fresh checked hover, review before moving')
            p['next']='prepare'
        m._write(dict(op='survey_recheck',arm=arm,name=name,prior_step=before,**deepcopy(state)))

    @_motion
    def approach(self,arm,name,steps=25):
        if type(steps)!=int or steps<1:raise ValueError('steps')
        return self._request(arm,name,dict(approach_open=steps))

    @_motion
    def route(self,arm,stages):
        # One stage per observation. Never drain a precomputed list after
        # an adaptive view has changed the endpoint.
        if not isinstance(stages,(list,tuple)) or len(stages)!=1 or type(stages[0]) is not dict:
            raise ValueError('supply one named waypoint and review the receipt')
        r=deepcopy(stages[0])
        if set(r)<= {'close','steps'} and 'close' in r:
            if type(r.get('steps',10))!=int or r.get('steps',10)<1:raise ValueError('invalid close')
            return self.close(arm,r['close'],r.get('steps',10))
        if r.get('at')=='tcp':
            # A previous camera move is not a valid relative contact origin.
            # Permit only explicit unloaded, non-contact relative waypoints.
            if (r.get('touch') or self._draft or self._m.mem.held(arm)
                    or arm in self._m.lines or arm in getattr(self._m,'_pinch',{})
                    or arm in getattr(self._m,'_await_touch',{})
                    or set(r)-{'at','steps','offset','touch','quat'}):
                return dict(completed=False,next='inspect',reason='use a checked named approach before contact')
            return deepcopy(self._m.route(arm,[r]))
        if set(r)-{'at','feature','offset','steps','quat','approach','touch','exact'}:
            raise ValueError('unsupported stage')
        name=r['at']
        agent9.key(name)
        r.setdefault('feature','anchor')
        r.setdefault('steps',25)
        if (r['feature'] not in ('anchor','center','upper') or type(r['steps'])!=int or r['steps']<1
            or type(r.get('exact',False))!=bool or r.get('approach','auto') not in ('keep','auto')
            or type(r.get('touch',[])) is not list or (r.get('touch') and name not in r['touch'])):
            raise ValueError('invalid named stage')
        if any(self.where(k).get('xyz') is None or not self._m.bindarm(k,arm) for k in r.get('touch',[])):
            return dict(completed=False,next='inspect',reason='unverified contact patch')
        r['offset']=_vector(r['offset'],3).tolist()
        if 'quat' in r:
            if r.get('approach','auto')!='auto':raise ValueError('choose keep or quat')
            r['quat']=_vector(r['quat'],4).tolist()
        return self._request(arm,name,r)

    @_motion
    def move(self,arm,name,offset,*,quat=None,steps=25,touch=False,keep=False,exact=False):
        if type(touch) is not bool:raise ValueError('touch must be boolean')
        if type(keep)!=bool or (quat is not None and keep):raise ValueError('choose keep or quat')
        if type(exact)!=bool:raise ValueError('exact must be bool')
        request=dict(at=name,feature='anchor',offset=_vector(offset,3).tolist(),
                     steps=steps,touch=[name] if touch else [])
        if quat is None:request['approach']='keep' if keep else 'auto'
        else:request['quat']=_vector(quat,4).tolist()
        if exact:request['exact']=True
        return self.route(arm,[request])

    @_motion
    def close(self,arm,name,steps=10):
        if type(steps)!=int or steps<1:raise ValueError('invalid close')
        if self._draft or name not in self._live:
            return dict(completed=False,next='inspect',reason='unverified scene')
        q=self._m._jaw_review(arm,name,steps)
        if q.get('action')!='review_close':
            return dict(completed=False,next='inspect',reason=q.get('reason'),review=q,hold_confirmed=False)
        result=self._request(arm,name,dict(close=name,steps=steps))
        result.update(hold_confirmed=False)
        return result

class MeasuredStore(agent9.Store):
    def initialize(self,images):
        # Reuse only the native frame/state bootstrap. No automatic proposals.
        self.read_initial(images)
        self.mem.observe(self.st,self.frames)
        self._write(dict(op='scene_input',step=0,cameras=sorted(self.frames)))
        return 'Camera shapes [rows,cols]: '+repr({k:list(v[0].shape[:2]) for k,v in self.frames.items()})+'\n'

    def after(self,old,new,arm):
        import jsrua.perception.surfaces as surfaces
        super().after(old,new,arm)
        surfaces.sync(self)

    def bindarm(self,name,arm):
        s=getattr(self,'interface',None)
        if isinstance(s,Scene) and s._stale(name):return False
        return super().bindarm(name,arm)

    def _bind_site(self,name,uid,o,d):
        # New pixels are proposals. Never steal a live label or a payload.
        old=self.labels.get(name)
        edit=self.interface._draft.get(name,{})
        observed=edit.pop('_survey_only',None)
        if observed is not None:
            current=self.mem.get(old)
            if old==uid and current and observed==(uid,current['version'],self.st.step):
                result=self.where(name)
                result['supplemental_view']=dict(camera=o['camera'],rc=o['rc'],contact_authorized=False)
                return result
            return dict(status='reobserve',xyz=None,reason='supplement expired')
        def reject(why):
            if (uid and old and uid!=old and name in self.interface._draft and
                    hasattr(self,'_unbound_views') and
                    d.get('role') in ('object','part') and uid not in self.labels.values()):
                # This new patch dies on rollback. Only pixel suggestions for
                # a new measurement may escape, never a candidate ID or pose.
                for arm in agent9.ARMS:
                    local=agent9.decision10.local_review(self,uid,arm,part=o if d.get('role')=='part' else None)
                    if local['points']>=6:
                        local.pop('uid',None)
                        local.pop('inspect_points',None)
                        local.pop('returns',None)
                        self._unbound_views.setdefault(name,[]).append(local)
            return dict(status='reobserve',xyz=None,reason=why)
        prior=self.intent.get(name,{}).get('arm')
        # A different arm is a new approach, never an implicit handover.
        # Only a fresh measurement on the SAME visible, unencumbered track
        # allows changing declared intent. check() rolls back the whole edit.
        if uid and uid==old and prior and d.get('arm') and prior!=d['arm']:
            obj=self.mem.get(uid)
            if (not obj or obj['state']!='visible' or obj['last_seen']!=self.st.step
                    or obj['step']!=self.st.step or self.mem._tracks[uid].contact
                    or any(self.st.arm(side).gripper<.5 or self.mem.held(side)
                           or any(side in getattr(self,k,{}) for k in
                               ('lines','_pinch','_await_touch','_unconfirmed_loads','_close_issues','commitments'))
                           for side in (prior,d['arm']))):
                return reject('cannot change approach hand during contact or disputed load')
            self.intent[name]['arm']=None
            if not super().bindarm(name,d['arm']):return reject('conflicting arm reservation')
        if uid and old and uid!=old:
            if name in self.interface._live and d.get('role')!=self.interface._live[name]['role']:
                return reject('role conflict')
            if d.get('parent_hint'):return reject('remeasure parent first')
            if any(k!=name and v==uid and k in self.interface._live for k,v in self.labels.items()):
                return reject('candidate belongs to a different label')
            before=self.mem.get(old)
            if not before:return reject('missing prior evidence')
            if d.get('role')=='obstacle':return reject('retain previous obstacle')
            # Reacquisition is arm-neutral. A previously moving hand may only
            # be used to predict displacement, never as the new action owner.
            predict=agent9.association10._hand_prediction
            hands=[a for a in agent9.ARMS if predict(self.mem._tracks[old],self.mem,a) is not None]
            if len(hands)>1:return reject('ambiguous hand evidence')
            owner=hands[0] if hands else None
            report=self.rebind(name,uid,before['version'],arm=owner)
            if self.labels.get(name)!=uid:return reject(report.get('reason','unconfirmed reassignment'))
            self.intent[name]['arm']=None
            self._write(dict(op='reacquired',step=self.st.step,name=name,old=old,
                uid=uid,predictor=owner,grasp_transferred=False))
        return super()._bind_site(name,uid,o,d)

    def site_required(self,name):
        # The declaration controls contact specificity. A part must still
        # be evidenced at the selected site, even when its parent is visible.
        spec=self.interface._live.get(name)
        return not (spec and spec.get('role')=='object' and not spec.get('parent'))

    def _common_contact(self,arm,name,uid):
        # A family link proposes a comparison, never a collision exemption.
        # Only direct parent/child measurements can share the same pad locus.
        labels=self.interface._live
        if name not in labels or self.interface._draft or self.mem.held(arm):return {}
        found={}
        for peer,spec in labels.items():
            if not (spec.get('parent')==name or labels[name].get('parent')==peer):continue
            if spec.get('role') not in ('object','part') or not self.bindarm(peer,arm):continue
            part=self.get(peer)
            if not agent9.visible(part) or part['id']==uid or part['status']!='corroborated':continue
            other=part['id']
            if any(self.intent.get(alias,{}).get('role')=='obstacle'
                   for alias,ref in self.labels.items() if ref==other):continue
            if any(other==line.get('id') for side,line in self.lines.items() if side!=arm):continue
            match=agent9.association10.associate(self.mem,self.frames,uid,other)
            if match['confirmed']:
                found[other]=dict(match['evidence'],confirmed=True,
                        versions={uid:self.mem.get(uid)['version'],other:part['version']})
        return found

    def plan(self,arm,name,offset,**kwargs):
        c=super().plan(arm,name,offset,**kwargs)
        if (c.get('status')=='candidate' and c.get('mode')=='measured'
                and c.get('verified') and c.get('touch')==[c.get('id')]
                and not c.get('load') and not c.get('seat')):
            c['local_overlap'].update(self._common_contact(arm,name,c['id']))
        return c

    def _close_overlap(self,arm,line,target):
        # Rebuild after the move. Do not carry a permission across frames.
        fresh=self._common_contact(arm,line.get('name'),target['id'])
        return {uid:data for uid,data in fresh.items() if uid in line.get('local_overlap',{})}

    def dispatch(self,method,kw,build):
        if method in ('move_to','rotate_wrist','set_gripper','release'):
            if getattr(self,'_paused_program',None)==getattr(self,'_program',-1):
                self._write(dict(op='workflow_halt',step=self.st.step,reason='new observation required'))
                raise RuntimeError('Review the updated scene before another motion.')
            hand=kw.get('arm')
            line=self.lines.get(hand,{})
            value=kw.get('val',kw.get('gripper'))
            if (line.get('name') and self.interface._stale(line['name']) and
                    value is not None and value<self.st.arm(hand).gripper):
                self._paused_program=getattr(self,'_program',0)
                self._write(dict(op='workflow_halt',step=self.st.step,reason='cancelled contact'))
                raise RuntimeError('Remeasure the invalidated contact before closing.')
            label=getattr(self,'requested_label',None)
            entity=(self.mem.get(self.labels[label]) or {}) if label else {}
            self._write(dict(op='control_source',step=self.st.step,
                mode='named' if label else 'native',name=label,arm=kw.get('arm'),method=method,
                uid=entity.get('id'),version=entity.get('version'),
                revision=self.interface._revision,dirty=bool(self.interface._draft)))
            if self.interface._draft:
                raise RuntimeError('Check revised scene or discard edits before motion.')
        try:
            before=self.st.step
            result=super().dispatch(method,kw,build)
            if method in ('move_to','rotate_wrist','set_gripper','release') and self.st.step!=before:
                import jsrua.revision.policy as policy14
                policy14.feedback(self,kw['arm'],method,label,entity.get('version'))
            return result
        except Exception:
            if method in ('move_to','rotate_wrist','set_gripper','release') and getattr(self,'_program',0):
                self._paused_program=self._program
            raise

def feedback(store):
    points={arm:store.checkpoint(arm) for arm in agent9.ARMS}
    info=dict(checkpoint={arm:{k:r[k] for k in ('step','action','reason','load','warning_step','check')
                               if k in r} for arm,r in points.items()})
    f=store._feedback
    if f:
        report=agent9.feedback10.control_report(f,points.get(f.get('arm')))
        info['motion']={k:report[k] for k in ('arm','step','executed_steps','pose_ok','endpoint',
                             'reason','action','held','receipt_error') if k in report}
    return info

def toolkit(original,log):
    from jsrua.backends.pyrua.program import isolated
    worlds=[]
    class Tool(isolated(original)):
        def __init__(self,robo,*a,**kw):
            super().__init__(robo,*a,**kw)
            if worlds or self.arm!='program':raise RuntimeError('expected a single program session')
            self._scene=m=MeasuredStore(robo,log)
            self.pipeline=m.pipe
            worlds.append(m)
            m.interface=Scene(m)
            robo.scene=self._globals['scene']=self._builtins['scene']=m.interface

        @staticmethod
        def initial_prompt(images):
            return worlds[0].initialize(images)

        def _run_program(self,args):
            from pyrualean.arms import MAX_TEXT_CHARS
            import json
            m=self._scene
            m._program+=1
            m._first_warning={}
            m._feedback=m._reason=None
            m._fresh=False
            m._camera_hints={}
            m._revisions=[]
            start=m.spent
            before=m.st.step
            m._write(dict(op='workflow_begin',program=m._program,step=before,revision=m.interface._revision))
            out=super()._run_program(args)
            m._write(dict(op='workflow_end',program=m._program,step=m.st.step,revision=m.interface._revision,
                          paused=m._program==getattr(m,'_paused_program',None),status=out.result.get('status')))
            # Preserve official stdout / image payloads. Feedback describes
            # current evidence only, with no injected high-level instructions.
            info=dict(step=m.st.step,revision=m.interface._revision,paused=m._program==getattr(m,"_paused_program",None),
                      pending=list(m.interface._draft),status={})
            if not (m.st.terminated or m.st.truncated):
                for name in m.interface._live:
                    p=m.interface.where(name)
                    info['status'][name]=dict(state=p.get('state',p['status']),kind=p.get('xyz_kind','unknown'),version=p.get('version'))
                    if p.get('inspect'):info.setdefault('inspect',{})[name]=p['inspect']
            info.update(feedback(m))
            graph=m.interface._graph
            if graph is not None:
                info['program']=graph.feedback(m.interface)
                m._write(dict(op='program_review',step=m.st.step,**deepcopy(info['program'])))
            import jsrua.planning.decisions as decisions
            # A generic menu can recommend a different arm or a conditionally
            # blocked action. Prefer the authored recipes when they exist.
            decision=None if graph and graph.actions else decisions.update(m.interface)
            if decision:info['decision']=decision
            mode='none'
            for short in (False,True):
                view=info if not short else {k:v for k,v in info.items() if k not in ('status','inspect')}
                payload={**out.result,'scene_update':agent9.clean(view)}
                if len(json.dumps(payload,indent=2,ensure_ascii=False,default=str))<=MAX_TEXT_CHARS:
                    out.result=payload
                    mode='checkpoint' if short else 'scene_update'
                    break
            if graph and mode!='none':
                graph.pending.clear()
            if mode=='none' and decision:
                # Preserve native text and images when the response is full.
                # Fit an explicit hint only if it does not truncate native output.
                brief=dict(name=decision['name'],step=decision['step'],api=decision['api'],height=decision['height'],
                           actions=[[x['kind'],x['arm']] for x in decision['options']])
                for key in ('continuing','recovery_options','recovery','evidence','arrival','proposal','outcome'):
                    if key in decision:brief[key]=decision[key]
                payload={**out.result,'scene_update':dict(decision=brief)}
                if len(json.dumps(payload,indent=2,ensure_ascii=False,default=str))<=MAX_TEXT_CHARS:
                    out.result=payload
                    mode='brief'
            m._write(dict(op='scene_delivery',step=m.st.step,included=mode!='none',
                          decision=bool(decision and mode!='none'),
                          target=decision.get('name') if decision and mode!='none' else None,
                          mode=mode,changed_from=before,checkpoint=info['checkpoint'],
                          motion=info.get('motion')))
            m._write(dict(op='scene_time',step=m.st.step,seconds=m.spent-start))
            return out
    return Tool

