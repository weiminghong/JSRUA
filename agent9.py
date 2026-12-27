"""Per-episode control with one observation store for hints, decisions and dispatch."""
import json, time, re
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image
from binding7 import motion4
from binding7.routine import arr,rotation,CAMERAS,ARMS
import coupling10, visibility10, sections10, line10
import geometry8, compiler9, memory9, scene9, path9, association10, approach10, decision10, entity10, feedback10, placement10

def _check(*args):
    return path9.check_path(*args)

class Checked(motion4.Pipeline):
    # Override the path checker in this class alone, keeping native submit checks.
    def assess(self,arm,path,n,grip):
        snap=self.ctx(arm)['snapshot']
        state=self.prim.env.last_info['robot_state']
        other=next(x for x in ARMS if x!=arm)
        j=6*ARMS.index(other)
        fixed=motion4.sample(other,np.array(state['arm_qpos_real12'][j:j+6])[None,:],float(state[other+'_gripper']))
        snap['obstacles']=list(snap['obstacles'])+[dict(name=f'{other}_link_{i}',hard=True,
            hard_source='other_arm',other_arm=True,size=[2*float(rad)]*3,center=c.tolist())
            for i,(rad,c) in enumerate(zip(fixed['radii'],fixed['centers'][0],strict=True))]
        snap.update(grip_start=float(self.prim.env.last_info['robot_state'][arm+'_gripper']),grip_end=float(grip[-1]))
        import hashlib
        self.ctx(arm)['check_geometry']=hashlib.sha256(json.dumps(clean(snap),sort_keys=True,allow_nan=False).encode()).hexdigest()
        return self.checked(arm,path,n,grip)
    def check_jaw(self,st,snapshot,steps,*,check_end=None):
        """Replay only the native jaw *calculation*. No robot, transport,
        new observation or live request is attached to this checker.
        Keep native commanded setpoints for the path test. Actual finger
        contact is a separate question, not observable in the command.
        """
        from types import SimpleNamespace
        if type(steps)!=int or steps<=0:raise ValueError('expected positive integer steps')
        arm=snapshot['arm']
        if (self.request is not None or getattr(self,'latest',None) is not st
                or snapshot['step']!=st.step or st.terminated or st.truncated
                or steps>st.actions_left):
            return dict(verdict='unknown',reason='state changed, busy or insufficient actions')
        raw=self.prim.env.last_info['robot_state']
        for side in ARMS:
            h=st.arm(side)
            if (not np.array_equal(raw[side+'_tcp_pose'],[*h.tcp_pos,*h.tcp_quat])
                    or float(raw[side+'_gripper'])!=h.gripper):
                return dict(verdict='unknown',reason='robot pose changed')
        frozen={k:deepcopy(raw[k]) for k in ('arm_qpos_real12','qpos_target14','left_gripper',
                                            'right_gripper','left_tcp_pose','right_tcp_pose')}
        probe=object.__new__(Checked)
        probe.prim=SimpleNamespace(env=SimpleNamespace(last_info={'robot_state':frozen}))
        cmd=dict(arm=arm,val=0.,steps=steps)
        rec=probe.request=dict(arm=arm,args=cmd,method='set_gripper',snapshot=deepcopy(snapshot))
        # Native grip() calls jaw only after a nonrejected assessment.
        # A sentinel detached from the transport cannot move anything.
        reached=object()
        probe.jaw=lambda **kw:reached
        outcome=probe.grip(**cmd)
        geom=rec['commanded']
        if (rec['actual'] or (outcome is reached)==rec['rejected']
                or geom['nodes']!=steps or geom['rejected']!=rec['rejected']):
            raise RuntimeError('inconsistent offline jaw check')
        first=next(iter(geom['issues']),None)
        # The arm is commanded to hold its existing setpoint, which need
        # not be its measured pose. Stationary closure is only an estimate.
        # Expose the consistency verdict, never the internal joint targets.
        end={}
        if check_end is not None and geom['verdict']=='clear_sampled':
            from scipy.spatial.transform import Rotation
            fk=motion4.sample(arm,rec['path'][-1:],float(st.arm(arm).gripper))
            pose=SimpleNamespace(tcp_pos=fk['tcp'][0].tolist(),gripper=st.arm(arm).gripper,
                   tcp_quat=np.roll(Rotation.from_matrix(fk['rot'][0]).as_quat(),1).tolist())
            end=dict(setpoint_check=check_end(pose))
        return dict(**end,verdict=geom['verdict'],issue_count=len(geom['issues']),
                    first=None if not first else {k:first[k] for k in
                        ('name','body','hard','sphere','sample','gap_mm','required_mm') if k in first},
                    nodes=geom['nodes'],samples=geom['samples'],path_sha=geom['sha'])

    from types import FunctionType
    checked=FunctionType(motion4.Pipeline.assess.__code__,dict(vars(motion4),check_path=_check))


GUIDE="""
Use w=robo.scene inside run(robo). The scene below is a step-zero reading,
not Python globals. Match the RGB images to the instruction first. Each id
is a measured surface. No recognition, solid, contact or free space is
guaranteed. pregrasp lists possible observation arms. parts and edge_check
are hypotheses. xyz and offset are world metres, pixels are [row,col].

For a chosen object and open hand, use the result in THIS program. Example
helper inside run, with src and uid already chosen from current evidence:

    w = robo.scene
    def stage(src, uid, arm, dst=None):
        b = w.bind(src, uid)
        if b.get('xyz') is None:
            return w.describe(src)
        p = w.prepare(src, dst, arm=arm, commit=False)
        if 'hover' not in p or p.get('reason') == 'already_at_hover':
            return p
        if not (p.get('inspection') or p.get('pinch')):
            return p
        r = w.prepare(src, dst, arm=arm, commit=True)
        if robo.done or not r.get('arm'):
            return r
        return (r['arm'], r.get('next'), r.get('reason'), r.get('completed'),
                w.checkpoint(r['arm']), w.where(src), r.get('pinch'))

Call print(stage(src, uid, arm)) with your chosen arguments.
Use arm=None for automatic choice. For transfer pass the bound dst label fourth. Use stage for one open
approach or survey. Do not rebind or repeat stage after arrival.
Otherwise use w.observe(src,rc,camera='head',arm=arm) for a selected pixel
or part. For an explicit waypoint use
w.route(arm,[dict(at=src,feature='anchor',offset=delta,steps=n)]).
It can choose a symmetric wrist on a free overhead move. approach='keep'
or an explicit quat preserves intentional control. w.plan only previews.
Its optional look is a DIFFERENT anchor-based survey. Never combine it
with the original motion in a blind sequence.

Recheck w.where(src), w.describe(src) and w.checkpoint(arm) after movement.
If xyz is None check w.describe(src).get('anchor_review'). A nearer return
can hide one point on a still-visible item. Check inspect_surface in the RGB,
then use w.observe with a new part label only if it is the intended feature.
Never grasp a projected pixel. Remeasure stale contacts before closing. w.understand(src,dst) also gives relations,
both hands and alerts. With a confirmed part and next='approach', review
the two proposed pad sites. w.approach(src,arm=arm,commit=True) descends
open. Confirm next='review_close' and the actual part before requesting
w.route(arm,[dict(close=src,steps=n)]). Preview that exact close first with
commit=False. On review_contact check diagnostic['jaw']. For inspect check
the missing pad side, for change_approach replan. Only review_close suggests
examining a pinch. A jaw command never confirms a grasp.
After a touch, intervening moves invalidate closure. Remeasure and reach
again or explicitly abandon the grasp via w.cancel_contact(arm,reason).
For repeated small straight open advances, w.advance_line(arm,delta,count)
can stop BEFORE a risky increment. Both hands fully open, free and unreserved.
Use 5 to 10 mm per step along the approach axis, at most 120 mm total and
2 to 8 substeps per step. This cannot replace w.approach. Inspect next and check.
For a pick, lift straight with w.route(arm,[dict(at='tcp',offset=[0,0,dz])]).
Check w.checkpoint(arm) BEFORE the next move. Endpoint arrival alone never
means grasp success. Use w.carry_state(arm) to verify the object before transfer.
For lift_review, check the original and predicted hand pixels in current RGB.
A passive match is unnamed. w.hold only reads evidence, never attaches an item.
Check both arms after occlusion. After opening check w.placement(arm).
w.help(topic) gives details for 'measure','approach','carry','recover'.
Native actions remain available. Inspect uncertain cases and avoid repeating
failed moves. Termination overrides all further actions.
"""

DETAILS={
    'measure':"""
Use w=robo.scene. w.understand(src,dst) returns current entities, measured
parts, signed gaps, hands, per-arm alerts and measured motion errors. w.describe(name) lists
locations, actions, binding, views and constraints. Empty locations mean inspect.
For a named part, selected_site.rgb is its reference colour, entity_color is the
parent's. Use only current selected_site.sites as sightings. check lists places
to look for missing evidence. stereo means two views agree on this site.
Read alerts even after the other hand moved. The current locations and actions
supersede previous values. An inspection pixel is a prediction, not a sighting.
Possible openings require a new check, never infer free space. Operations on a
surface are proposals. Endpoints end_a/end_b and surface are sample features.
After motion query again, react to a stale part, a new blocker or slip; the
program refreshes its state after each command. A failed attempt can advance
the request number while giving you the same physical view.
Inspect the precomputed scene program alongside the original RGBs. Its ids
describe partial SURFACES in world metres. Match the pixels first. Hidden
thickness, identity, load-bearing and grasp success are never guaranteed.
Inside run(robo), w=robo.scene. w.world() gives current evidence. Coupling alone does not prove lift. Mark hinged or sliding parts with role='articulated'. Use w.rebind(name,new_id,old_version,arm=arm) only after re-localizing a lost identity. Bind a visible
id via w.bind(label,id), or w.observe(label,rc,camera='head',arm=arm) at a
part in native [row,col]. w.where(label)['xyz'] may be None. An
unconfirmed_parent is a name hint only. Measure both to declare a relation.
If r=w.observe(...) returns r.get('same_site'), a second camera observed the
requested point and its surface passed rechecking. Inspect both pixels. Use
r=w.remeasure(label,r['same_site']['proposal']) to accept only that patch.
Check r['xyz'] and plan again. This does not verify identity or a grasp.
""",
    'approach':"""
First match the instruction to the visible item, contact part and final constraint
using the original RGBs. Inspect pregrasp with the scene. Candidate ids are not
semantic labels. Bind the intended source and, when relevant, destination in
the SAME program. E.g. w=robo.scene, w.bind(src,i), w.bind(dst,j), then
p=w.prepare(src,dst,commit=True). It ranks both open hands, vertical wrist
variants, approach and nominal destination IK. This ONLY moves to a hover.
With no vertical solution it may look from a different angle. An inspection
predicts visibility only, never descent or placement. Recheck from the new
images. 'already_at_hover' uses zero moves. Don't repeat an unchanged hover.
Omit dst for no transfer. Use p['arm'] only after p['completed'] or
'already_at_hover' with next='approach' (an existing measured proposal).
Read p['next'] and reobserve the part after arrival. If 'approach', check the
two proposed contact points in p['pinch'] against the intended part, then
use r=w.approach(src,arm=p['arm'],commit=True) for open descent ONLY. It
rechecks current depth, both pads, proximal clearance and hypothetical IK.
Completed means motion only. To consider an explicit close after w.approach,
require next='review_close' and inspect the part again. Lost evidence means inspect. upper_patch='unseen'
means current two-view support misses a registered upper region. Inspect that
region before an overhead pinch or explicitly measure an alternative part.
If 'inspect', read pinch_review by arm. Its step labels the evidence BEFORE
the proposed motion. Check the new view before acting. A proxy exclusion,
unassigned point or missed proposal does not establish an obstacle or a grasp.
If requested, inspect the indicated contact region or change the approach.
Committed prepare reserves that open hand until a measured named close or
explicit w.cancel_contact(arm,reason). No raw close from a hover. For
side access, articulation or manual control give your own quat or approach='keep'.
Use an observe pixel to select a part rather than treating a patch as a solid.
w.relation(a,b)
gives relative geometry. w.plan(arm,label,offset,feature='anchor') previews
a TCP move. A named, open hover preview can include p.get('look') FIRST.
This is an optional different camera waypoint based on current measurements.
If useful instead of the planned move, call w.prepare(label,arm=arm,
commit=True,proposal=p['look']['proposal']) once. It rechecks all evidence.
On stale or unavailable, remeasure. Never send both moves blindly. Inspect
again after a view. Features include 'upper' (top sample) and 'center' (visible bounds).
Use w.route(arm,[dict(at=label,feature='upper',offset=delta,steps=n,
alternatives=[other_delta])]) for actual motion. Offsets are world XYZ metres.
Supply only acceptable alternatives. Before descending to touch, read any
observation on the previous stage. Refine from current pixels if requested.
edge_check is an unassigned raised contour, never a target. Compare RGB
there with the intended part. After a hover inspect w.checkpoint(arm).
edge_review.check lists paired pixels on a subset still observed there.
Confirm the part before naming it with observe. Missing overlap means
reassess, never infer movement, clearance, a grasp or object identity.
check_nearby lists unbound surfaces, not part identities or grasps.
For a final approach add touch=[label]. In a descent loop stop if
result.get('next')=='review_contact': no deeper move was sent. Inspect
diagnostic['check'] and the named part. A pad may reach it now; this is NOT
proof of contact. diagnostic['jaw'] previews a separate 10-step command.
For your own step count use p=w.route(arm,[dict(close=label,steps=n)],commit=False).
Read p['preview']. For inspect, check any missing side using predicted pixels
only to find a new viewpoint. For change_approach revise the trajectory.
Neither step count nor contact is inherited. If appropriate request a
separate named close at the previously reached site. Use
approach='keep' for a deliberate manual move after reviewing the evidence.
Check completed. Close only at the intended site with w.route(arm,[dict(
close=label,steps=n)]). Lift via dict(at='tcp',offset=delta) if appropriate.
""",
    'carry':"""
Use a straight TCP trial lift before lateral transfer. completed only refers
to requested motion. Check lift_review in w.carry_state(arm) after lift.
inspect_pixels compares the original site to a hypothetical point by the hand.
These are projections, not observed features. w.review_move(arm,xyz) for a raw
EEF command is advice only. reconsider means check the source. inspect means
check other views for co-motion before transfer. If identity is lost, reobserve a
visible surface from a current camera. w.motion_evidence(arm) compares
subsequent motion with earlier free space. A probe id cannot be bound. co_moving with check pixels means
inspect that patch before retrying a grasp. Never authorize placement from it. Closure alone means no verified hold.
For transfer use dict(at=dst,feature='upper',load=label,offset=delta,
touch=[dst]) to align the HELD VISIBLE CENTER. For bottom-to-support add
seat=True with zero z offset. Inspect before dict(release=dst,load=label).
When ambiguous, inspect, observe again or change approach. Keep the same
identity through occlusion. Avoid cancelling measured coordinates with offsets.
w.transfer(arm) keeps the intended source and destination separate from evidence.
A committed hover only proposes the transfer. A goal supplied to observe is a hint.
After a partial opening or failed transfer, recheck both objects before restating place_on. Only if intentionally
abandoning the placement, use w.cancel_placement(arm, reason). It grants no evidence.
Declare an intentional placement using w.place_on(arm,name,load) or a route with load. Without a transfer
commitment or a matched destination and load, opening falls back to native control and is logged as unverified.
After opening use w.placement(arm). Opening is not placement. If do_not_repeat
is set do not reopen or replay the route. Request a safe withdrawal separately,
check fresh views and the measured site before switching targets. 'consistent'
means visual agreement, not stable contact. On 'retained' inspect the gripper,
on 'displaced' re-localize. No destination means no placement confirmation.
After a failed named approach, reach the intended part again before closing.
If intentionally abandoning that grasp, use w.cancel_contact(arm,reason).
Raw motions remain available. All paths use the same sensed geometry.
""",
    'recover':"""
After a refusal use returned conflict and inspect_pixels to remeasure a
different surface or choose another approach. Repeated frames add no evidence.
A search in w.describe(name), w.correct(arm,name) or feedback lists new
pixel pairs for inspection only. They may be distractors. Verify the RGBs
and observe under a new name if appropriate. Never act on a guessed match.
predicted_only marks an old ray, even when an unrelated object is there.
For an automatic overhead route, read result['next'] and the final stage
observation. If the wrist cannot verify the site, do not repeat a blind
descent. Check the other side, a new feature or another free arm. The same
roll at the same eye centre is not an independent sighting. A failed pose
may be skipped until the geometry changes. Review near-surface evidence
before closing. Tracking range alone is not a pad contact.
For incremental open free approach, request w.advance_line(arm,delta,count,
substeps=8) where delta is one straight world XYZ step, not an absolute goal.
Both hands must be open, free, unreserved. Use 5 to 10 mm per step along the
tool axis, at most 120 mm total, 2 to 8 substeps. Do not use after prepare,
or for contact. Even after completion next='review' requires inspection.
Inspect next, reason, stages, check and actions_used. On inspect stop, remeasure,
and choose a new plan. A completed line is not permission to close.
During repeated straight open approaches keep the initial world line.
Before each raw move check v=w.review_move(arm,xyz). On 'inspect' remeasure
the indicated pad region before continuing. A line_tcp is the original
lateral aim at the requested depth, not proof that the line is clear.
'unavailable' and 'continue' carry no motion or contact authorization.
Inside motion loops check c=w.checkpoint(arm) after each move. On c['action']!='continue'
inspect its reason before the next iteration. For inspect_surface remeasure at the
current check pixel if visible. Never promote an unlabelled patch to a known load.
On named_reference_lost or approach_overrun remeasure before reorienting or
closing. remaining_mm projects the measured TCP onto the old offset direction.
A nonpositive result is not proof of a collision or of an object's movement.
If a manual approach missed, inspect the current site. Pass a changed
offset and the SAME feature to w.correct(arm,label,offset=delta,feature=feature).
For intent='reapproach', send its stage unchanged via w.route if appropriate.
Require a new arrival before closing. Never replay a missed absolute pose.
""",
}

def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x

def key(s):
    if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}',s) or s=='tcp':
        raise ValueError('expected object name')
    return s

def opens(before,after):
    return before<.5 and (after>=.5 or after>before+1.e-4)

def visible(q):
    return bool(q and q['state']=='visible' and q['status'] in ('unverified','corroborated'))

def point(q,feature):
    if feature=='upper':
        f=q.get('upper_face')
        return arr(f['sample']) if f else None
    if feature not in ('anchor','center'):raise ValueError('unknown feature')
    return arr(q[feature])

def eef(a,goal,quat):
    local=rotation(a.tcp_quat).T@(arr(a.tcp_pos)-arr(a.eef_pos))
    return (arr(goal)-rotation(a.tcp_quat if quat is None else quat)@local).tolist()

def concise(q):
    keys='id state status center size anchor sigma scale depth_quality sources camera rc color views arm last_seen reason offset version normal upper_face lift_m peak_lift_m at_build geometry thickness'.split()
    result=clean({k:q[k] for k in keys if k in q})
    if q.get('geometry')=='partial_surface':
        result.update(size_kind='visible_patch_span_m',sigma_kind='matching_gate_m_not_std')
    return result

def poses(q):
    return np.maximum(arr(q['size']),float(q['sigma']))

def as_load(q,st,arm):
    r=rotation(st.arm(arm).tcp_quat)
    return dict(name=q['id'],offset=(r.T@arr(q['offset'])).tolist(),
                size=(np.abs(r.T)@poses(q)).tolist(),measured=True,
                sigma=q['sigma'],world_offset=q['offset'])

def mask_risk(frames,xyz,tcp,views,radius):
    risks=[]
    for cam in views:
        if cam not in frames:continue
        E=frames[cam][3]
        eye=-E[:,:3].T@E[:,3]
        ray=arr(xyz)-eye
        u=np.dot(tcp-eye,ray)/max(float(ray@ray),1.e-12)
        if 0<u<=1 and np.linalg.norm(eye+u*ray-tcp)<=radius:risks.append(cam)
    return risks

class Store:
    def __init__(self,robo,log):
        self._r=robo
        self._log=Path(log)
        self._program=self.seq=0
        self._parts={}
        self.mem=memory9.Memory()
        self._late=coupling10.Observer()
        self.st=None
        self.frames={}
        self.labels={}
        self.features={}
        self.intent={}
        self.lines={}
        self.last={}
        self.touching={}
        self.requested={}
        self.goal_hints={}
        self.commitments={}
        self._transfers={}
        self.failures={}
        self._repairs={}
        self.spent=0.
        self.contact_modes={}
        self.overlap={}
        self._feedback=None
        self._revisions=[]
        self._await_touch={}
        self._unconfirmed_loads={}
        self._fresh=False
        self._entities={}
        self._alerts={}
        self._seat_witness={}
        self._release_watch={}
        self._placements={}
        self._by_arm={}
        self._reason=None
        self.pipe=Checked(self)
        # Registry.__init__ installs legacy actions on the scene instance.
        # Detach every one before publishing the view or registering callbacks.
        for method in ('add','touch','hold','release','drop'):
            delattr(self,method)
        self.pipe.reg=self
        self.robot_motion=self.pipe.robot._stateful
        self.pipe.robot._stateful=self.dispatch
    def _write(self,d):
        self.seq+=1
        with self._log.open('a') as f:
            f.write(json.dumps(clean(dict(d,program=self._program,seq=self.seq)),allow_nan=False)+'\n')
    def _read(self):
        if self.st is None:raise RuntimeError('scene not initialized')
        return self.st
    def read_frames(self,i):
        frames={}
        for cam in CAMERAS:
            meta=self._r.camera_meta(cam,step=i)
            xyz=self._r.world_map(cam,step=i)
            rgb=self._r.image(cam,step=i)
            K=np.asarray(meta['intrinsic_K'],float)
            E=np.asarray(meta['extrinsic_cv'],float)[:3]
            if rgb.shape!=xyz.shape or rgb.shape[-1]!=3 or K.shape!=(3,3) or E.shape!=(3,4) or not np.isfinite(K).all() or not np.isfinite(E).all() or min(K[0,0],K[1,1])<=0:
                raise ValueError('invalid public view')
            frames[cam]=(xyz,rgb,K,E)
        return frames
    def read_initial(self,images):
        if self.st is not None or set(images)!=set(CAMERAS):raise ValueError('one initialization per episode')
        self.frames=self.read_frames(0)
        for c,path in images.items():
            with Image.open(path) as im:
                if not np.array_equal(np.asarray(im.convert('RGB')),self.frames[c][1]):raise ValueError('card mismatch')
        self.st=self._r.state(step=0)
        association10.record_pose(self.mem,self.st)
        self.pipe.latest=self.st
        if self.st.step!=0:raise ValueError('not initial observation')
        self._late.observe(self.st,self.frames)
    def seed(self,images):
        self.read_initial(images)
        self.compile(None,initial=True)
        return self.program()+decision10.first(self)+'# Visible features, hypotheses only\nparts='+repr(entity10.brief(self))+'\n'
    def compile(self,hints,initial=False):
        t=time.monotonic()
        batch=compiler9.compile_scene(self.frames,hints)
        self.spent+=time.monotonic()-t
        objects=batch['objects']
        from focus13 import supplement
        current=supplement(self,objects[0]) if hints and len(objects)==1 and getattr(self,'interface',None) else None
        if not current and hints and len(objects)==1 and getattr(self,'interface',None):
            draft=getattr(self.interface,'_draft',{})
            if len(draft)==1:
                import surfaces
                current=surfaces.offer(self,next(iter(draft)),objects[0])
        ids=[current] if current else self.mem.observe(self.st,self.frames,objects)
        if not initial and not current and hasattr(self,'_late'):
            for uid,obj in zip(ids,objects,strict=True):self._late.offer(self.st,self.frames,uid,obj)
        self._write(dict(op='initial_scene' if initial else 'scene_revision',step=self.st.step,
              receipt=batch['receipt'],ids=ids,observed=[{k:v for k,v in x.items() if k!='mesh'} for x in objects]))
        entity10.refresh(self,'initial' if initial else 'rebuild',fresh=initial or self._fresh)
        return list(zip(ids,objects,strict=True))
    def get(self,name):
        q=self.mem.get(name)
        site=self.features.get(name)
        if site and visible(q) and q['id']==site['id']:
            # A selected part is not the entity's default representative pixel.
            # Test this PARTICULAR point now, independently from identity.
            from binding7.carry6 import _frame,_rays
            p=np.array([site['anchor']])
            color=np.array([site['color']],float)
            views={k:_frame(f) for k,f in self.frames.items()}
            hit,free,bad,refs=_rays(p,color,site['scale'],views)
            evidence=decision10.site_evidence(self,dict(q,anchor=site['anchor']),site)
            q['_site_evidence']=evidence
            if free[0] or bad[0]:q.update(state='unknown',reason='part_conflict',views=[])
            elif not evidence['views']:
                from binding7.carry6 import _project
                blocked=[]
                for cam,f in views.items():
                    uv,z,unit=_project(p,f)
                    if not np.isfinite(uv).all() or z[0]<=0:continue
                    x,y=np.rint(uv[0]).astype(int)
                    if 0<=x<f[0].shape[1] and 0<=y<f[0].shape[0]:
                        v=f[0][y,x]
                        if not np.isfinite(v).all() or not v.any():continue
                        u,d,_=_project(v[None,:],f)
                        if (0<d[0]<z[0]-3*max(site['scale'],unit[0])
                            and abs(u[0]-[x,y]).max()<.5):blocked.append(cam)
                q.update(state='occluded' if blocked else 'unknown',views=[],occluders=blocked,
                         reason='part_hidden' if blocked else 'part_not_observed')
            else:q.update(views=evidence['views'])
            q.update(anchor=deepcopy(site['anchor']),rc=deepcopy(site['rc']),camera=site['camera'],
                     at_build=site['status'],status='corroborated' if visible(q) and evidence['stereo'] else 'unverified',
                     sigma=max(q['sigma'],site['sigma']))
        return q
    def payload(self,arm):
        h=self.mem.held(arm)
        warning=getattr(self,'_unconfirmed_loads',{}).get(arm)
        if h and warning and warning['prior_id']!=h['id']:return None
        if not h or not self._can_test_lift(h['id']):return None
        if h.get('peak_lift_m',h.get('lift_m',0))<=max(2*h['sigma'],poses(h)[2]/2):return None
        return h
    def rebind(self,name,uid,previous_version,*,arm=None):
        key(name)
        if name not in self.labels or self.labels[name]==uid:raise ValueError('different confirmed surface required')
        old=self.labels[name]
        reference=self.mem.get(old)
        if type(previous_version) is not int or reference['version']!=previous_version:
            raise ValueError('stale binding version')
        if arm not in (None,*ARMS):raise ValueError('arm')
        aliases={i.get('arm') for k,i in self.intent.items() if i.get('arm') and
                 self.labels.get(k)==uid and k not in self.failures and visible(self.get(k))}
        if len(aliases)>1 or (arm and aliases and arm not in aliases):
            raise ValueError('ambiguous arm assignment, remeasure the site')
        chosen=arm or next(iter(aliases),None)
        decision=association10.rebind_evidence(self.mem,self.frames,old,uid,chosen,self.st)
        self._write(dict(op='identity_check',step=self.st.step,name=name,old=old,new=uid,arm=chosen,decision=decision))
        if not decision['confirmed']:
            return dict(status='reobserve',xyz=None,id=old,version=previous_version,
                   reason=decision['reason'],branch='inspect',proposal=uid,arm=chosen)
        row=self.mem.rebind(name,uid,previous_version)
        self.intent[name]=dict(self.intent.get(name,{}),arm=chosen)
        for m in (self.requested,getattr(self,'goal_hints',{})):
            for hand,label in list(m.items()):
                if label==name:m.pop(hand)
        self._pinch={}
        self.labels[name]=row['id']
        self.features.pop(name,None)
        self.failures.pop(name,None)
        for child,v in self.intent.items():
            if v.get('parent')==name:self.failures[child]='parent_changed'
        self._expire_touches(self._open_sites(), 'identity changed; verify the selected contact again')
        self.lines.clear()
        getattr(self,'_seat_witness',{}).clear()
        self.last.clear()
        entity10.refresh(self,'rebind',fresh=False)
        self._write(dict(op='rebind',step=self.st.step,name=name,old=old,new=row['id'],version=row['version']))
        return self.where(name)
    def world(self):
        out={uid:concise(q) for uid,q in self.mem.snapshot().items()}
        for uid,q in out.items():
            if q['state']=='held':
                h=self.payload(q['arm'])
                q['lift_observed']=bool(h and h['id']==uid)
        return out
    def observed_world(self):
        # Keep registered collision geometry independent of which pixel is
        # actionable. Never feed the policy a predicted point as a measured p.
        out=self.world()
        for uid,q in out.items():
            row=self.mem.get(uid)
            current=(not self.st.terminated and not self.st.truncated and
                    row.get('step')==row.get('last_seen')==self.st.step)
            if not current or not (visible(q) or q['state']=='held'):
                # No current point. Keep only provenance and state. The
                # private obstacle registry still contains the full bounds.
                for k in ('anchor','center','upper_face','offset','normal','rc',
                          'camera','lift_m','peak_lift_m','lift_observed'):
                    q.pop(k,None)
                q.update(views=[],status='reobserve')
                continue
            if q['state']=='held':
                # Co-motion validates the centre and offset only. Never
                # export a pre-contact support disk or a predicted touch.
                for k in ('anchor','upper_face','normal'):q.pop(k,None)
            else:
                review=decision10.anchor_loss(self,row)
                if review:
                    q.pop('anchor',None)
                    q.pop('upper_face',None)
                    q['anchor_review']=review
        return out
    def program(self):
        valid={n:i for n,i in self.labels.items() if self.where(n)['xyz'] is not None}
        sites={n:self.where(n)['xyz'] for n in valid if n in self.features and visible(self.get(n))}
        return scene9.describe(self.st.step,self.observed_world(),valid)+'sites='+repr(sites)+'\n' 
    def bind(self,label,uid):
        key(label)
        getattr(self,'_repairs',{}).pop(label,None)
        q=self.get(uid)
        if not visible(q):
            self._pinch={}
            self.failures[label]='unavailable'
            return dict(status='reobserve',xyz=None)
        try:self.mem.bind(label,q['id'])
        except ValueError:
            self._pinch={}
            self.failures[label]='identity_conflict'
            return dict(status='identity_conflict',xyz=None)
        # Repeating a live name or adding a pure synonym does not change
        # geometric evidence. Keep only the original, still current hover
        # receipt. No new name obtains a descent or a close permission.
        old=self.labels.get(label)
        keep=(old==q['id'] or
              (old is None and label not in self.intent and label not in self.features
               and q['id'] in self.labels.values()))
        retained={}
        if (keep and label not in self.failures and not self.st.terminated and not self.st.truncated
            and q['step']==q['last_seen']==self.st.step and q['status']=='corroborated'):
            for side,r in getattr(self,'_pinch',{}).items():
                if (r['id']!=q['id'] or r['version']!=q['version'] or r['step']!=self.st.step
                    or self.labels.get(r['name'])!=q['id'] or r['name'] in self.failures
                    or side in getattr(self,'_close_issues',{}) or decision10._pending(self,side)):continue
                now=decision10._current(self,r['name'],side)
                if (now and decision10._same_target(self,now,r) and np.array_equal(r['anchor'],now['anchor'])
                    and decision10._matching(self,side,r,r['pinch'])):retained[side]=r
        self._pinch=retained
        self.labels[label]=q['id']
        # Same-ID binding must preserve an existing part selection.
        if self.features.get(label,{}).get('id')!=q['id']:self.features.pop(label,None)
        self.failures.pop(label,None)
        self._write(dict(op='bind',name=label,step=self.st.step,entity=q['id']))
        return self.where(label)
    def where(self,name):
        q=self.get(name)
        if not q or name in self.failures:
            retry=self._retry_hint(name)
            return dict(status='reobserve',name=name,xyz=None,source=None,branch='rebind',
                        **({'same_site':retry} if retry else {}),
                        id=(q or {}).get('id'),version=(q or {}).get('version'),reason=self.failures.get(name,'missing'))
        live=(not self.st.terminated and not self.st.truncated and (visible(q) or q['state']=='held')
              and q['step']==q['last_seen']==self.st.step)
        review=None
        if (live and visible(q)) or (q.get('state') in ('unknown','occluded')
                and not self.st.terminated and not self.st.truncated and q.get('step')==self.st.step):
            review=decision10.anchor_loss(self,q,self.features.get(name))
            if review:live=False
        p=(q['anchor'] if visible(q) else q['center']) if live else None
        info=dict(concise(q),xyz=p,source=p,xyz_kind=('held_prediction' if q['state']=='held' else 'surface_estimate') if live else 'unknown',name=name,branch=('carry' if q['state']=='held' else 'approach') if live else 'rebind')
        if live and q['state']=='held':
            for k in ('anchor','upper_face','normal','rc'):info.pop(k,None)
        if not live:
            # Projection hints can still be requested via describe().check.
            for k in ('anchor','center','upper_face','offset','rc','normal'):
                info.pop(k,None)
            info.update(views=[],status='reobserve')
            if review:
                info.update(anchor_review=review,branch='inspect' if q.get('last_seen')==self.st.step else 'rebind',reason='selected point '+review['status'])
        if self.intent.get(name,{}).get('parent_hint'):
            info['unconfirmed_parent']=self.intent[name]['parent_hint']
        site=self.features.get(name)
        if site and site['id']==q['id']:
            # A held centre is a payload measurement, not a measurement
            # of a particular surface from before the grasp.
            ev=q.get('_site_evidence') if live and visible(q) else None
            info['selected_site']=dict(rgb=list(site['color']),sigma=site['sigma'],
                step=self.st.step,sites=deepcopy(ev['sites']) if ev else [],
                stereo=bool(ev and ev['stereo']))
            info['entity_color']=info.get('color')
            if visible(q):info['color']=list(site['color'])
        return info
    def _retry_hint(self,name):
        r=getattr(self,'_repairs',{}).get(name)
        if not r:return None
        hint,o,frame,role=r
        parent=role.get('parent')
        if parent and self._parent_ref(parent)!=role.get('parent_ref'):return None
        if (self.st.terminated or self.st.truncated or hint['step']!=self.st.step or
                self.failures.get(name)!='reobserve' or name in self.labels or self.mem.get(name)
                or compiler9._frame_key(self.frames)!=frame):return None
        return deepcopy(hint)

    def _attempt_other_eye(self,name,obj,d):
        """Keep failures until explicit acceptance. A fit is not a binding."""
        import hashlib
        if (name in self.labels or self.mem.get(name) or re.fullmatch(r'e[0-9]+',name)
                or self.st.terminated or self.st.truncated or not obj.get('request_sha')):return None
        start=time.monotonic()
        try:r=compiler9.same_site(self.frames,obj)
        finally:self.spent+=time.monotonic()-start
        if not r:return None
        role=dict(arm=d.get('arm'),role=d.get('role','object'),parent=d.get('parent'))
        if d.get('parent_hint'):role['parent_hint']=d['parent_hint']
        if role['parent']:role['parent_ref']=self._parent_ref(role['parent'])
        core=[obj['request_sha'],r['receipt']['meshes_sha'],self.st.step,name,role]
        token=hashlib.sha256(json.dumps(core,sort_keys=True,allow_nan=False).encode()).hexdigest()
        hint=dict(step=self.st.step,source=[r['source_camera'],*r['source_rc']],
                  alternate=[r['camera'],*r['rc']],residual_mm=round(1000*r['distance_m'],3),
                  identity='unknown',contact=False,proposal=token)
        self._repairs[name]=(hint,deepcopy(r['object']),obj['frame_sha'],deepcopy(role))
        self._write(dict(op='same_site_offer',name=name,step=self.st.step,request_sha=obj['request_sha'],
            origin=r['source_point'],reprojected=r['new_point'],failure=obj['reason'],offer=hint,
            receipt=r['receipt'],surface={k:v for k,v in r['object'].items() if k!='mesh'}))
        return deepcopy(hint)

    def remeasure(self,name,proposal):
        """Accept one verified alternate fit on the unchanged image. No motion."""
        key(name)
        stale=dict(status='reobserve',xyz=None,reason='no current same-site offer')
        hint=self._retry_hint(name)
        if not hint or not isinstance(proposal,str) or proposal!=hint['proposal']:return stale
        _,o,_,role=self._repairs.pop(name)
        for uid,t in self.mem._tracks.items():
            old=t.row
            if not (old.get('aliases') or old.get('arm') or old['state']!='visible' or
                    uid in self.labels.values() or uid in self.intent or t.contact or getattr(t,'ambiguous',False)):continue
            if memory9._match(old,o) is not None or association10.shared_site(t,o,self.frames):
                self._write(dict(op='same_site_refused',step=self.st.step,name=name,
                    reason='overlapping registered measurement',uid=uid,offer=hint))
                return dict(stale,reason='existing track needs explicit identity review',check_id=uid)
        uid,=self.mem.observe(self.st,self.frames,[o])
        if not uid:return dict(stale,reason='ambiguous new measurement')
        if hasattr(self,'_late'):self._late.offer(self.st,self.frames,uid,o)
        self._write(dict(op='same_site_accept',name=name,step=self.st.step,id=uid,offer=hint))
        result=self._bind_site(name,uid,o,role)
        entity10.refresh(self,'remeasure',fresh=False)
        return result

    def _bind_site(self,name,uid,o,d):
        old=self.intent.get(name,{})
        if uid and name in self.labels:
            if old.get('parent') and d.get('parent_hint'):
                self.failures[name]='parent_unavailable'
                return dict(status='reobserve',xyz=None,reason='check previous parent before remeasurement')
            d=dict(d)
            for k in ('arm','parent'):
                if not d.get(k):d[k]=old.get(k)
            if ((old.get('role') in ('articulated','obstacle','goal','part') and
                 d.get('role','object')!=old['role']) or
                 (old.get('arm') and old['arm']!=d['arm']) or
                 (old.get('parent') and old['parent']!=d['parent'])):
                self.failures[name]='identity_conflict'
                return dict(status='identity_conflict',xyz=None,reason='review prior site role and arm')
        w=self.bind(name,uid) if uid else dict(status='reobserve',xyz=None)
        # A newly measured part can be valid while the parent's default
        # point or this label's previous site has become hidden.
        if (w.get('xyz') is not None or (uid and w.get('anchor_review')
                and self.labels.get(name)==uid and name not in self.failures and visible(self.mem.get(uid)))):
            self.features[name]=dict(id=uid,**{k:deepcopy(o[k]) for k in
                ('anchor','rc','camera','color','scale','status','sigma')})
            # Freeze the calibrated optical pitch when the pixel is selected.
            # A later view from a moved wrist is a different measurement.
            from binding7 import carry6 as rgbd
            f=self.frames.get(o['camera'])
            if f is not None:
                _,depth,pitch=rgbd._project(np.asarray(o['anchor'],float),f)
                if np.isfinite(pitch) and pitch>0:
                    self.features[name]['origin_pitch']=float(pitch)
            w=self.where(name)
        if w['xyz'] is not None:
            self.intent[name]=dict(arm=d.get('arm'),role=d.get('role','object'),parent=d.get('parent'))
            if d.get('parent_hint') and not d.get('parent'):
                self.intent[name]['parent_hint']=w['unconfirmed_parent']=d['parent_hint']
        else:self.failures[name]=w['status']
        return w

    def _parent_ref(self,name):
        if not name or name in self.failures:return None
        obj=self.get(name)
        if (not obj or not visible(obj) or
            obj.get('last_seen')!=self.st.step or obj.get('step')!=self.st.step):return None
        return [obj['id'],obj['version']]

    def build(self,spec):
        if not isinstance(spec,dict) or not spec:raise ValueError('expected name to measurement map')
        rows={key(n):dict(d) if isinstance(d,dict) else dict(rc=d) for n,d in spec.items()}
        hints=[]
        for n,d in rows.items():
            if d.keys()-{'camera','rc','role','arm','parent'}:raise ValueError('unsupported measurement property')
            if d.get('arm') not in (None,*ARMS):raise ValueError('arm')
            if d.get('role','object') not in ('part','goal','obstacle','object','articulated'):raise ValueError('role')
            if d.get('parent') is not None:key(d['parent'])
            # _bind_site inherits prior roles. Verify that same effective graph,
            # even if a different row in this batch is going to fail.
            prior=self.intent.get(n,{}).get('parent')
            if prior:
                if d.get('parent') and prior!=d['parent']:raise ValueError('recheck prior parent')
                d['parent']=prior
            hints.append((d.get('camera','head'),tuple(d['rc'])))
        order=[]
        for start in rows:
            seen=set()
            path=[]
            name=start
            while name is not None:
                if name in seen:raise ValueError('cyclic part reference')
                seen.add(name)
                if name in rows and name not in order:path.append(name)
                name=rows.get(name,self.intent.get(name,{})).get('parent')
            order.extend(reversed(path))
        # Compile in the caller's order, then link parents before children.
        samples=dict(zip(rows,self.compile(hints),strict=True))
        out={}
        for name in order:
            uid,o=samples[name]
            d=rows[name]
            parent=d.get('parent')
            if parent and not self._parent_ref(parent):
                d['parent_hint']=d.pop('parent')
            self.__dict__.setdefault('_repairs',{}).pop(name,None)
            w=self._bind_site(name,uid,o,d)
            if not uid:
                retry=self._attempt_other_eye(name,o,d)
                if retry:w['same_site']=retry
            out[name]=w
        entity10.refresh(self,'world_build',fresh=False)
        out={n:out[n] for n in rows}
        self._write(dict(op='world_build',step=self.st.step,results=out))
        return out
    def observe(self,name,rc,camera='head',*,arm=None,parent=None,goal=None,transfer=False,role='object'):
        q=self.build({name:dict(rc=rc,camera=camera,arm=arm,parent=parent,role=role)})[name]
        if transfer and goal and arm:self.goal_hints[arm]=goal
        return q
    def bindarm(self,name,arm):
        intent=self.intent.get(name,{})
        parent=intent.get('parent')
        if parent:
            q=self.get(parent)
            if not q or parent==name or parent in self.failures or q['state'] in ('contradicted','released'):return False
        if name in self.failures or intent.get('arm') not in (None,arm) or intent.get('role')=='obstacle':
            return False
        uid=self.labels.get(name,name)
        row=self.mem.get(uid)
        if not row:return False
        focus=self.features.get(name) or row
        for alias,rule in self.intent.items():
            if alias==name:continue
            other=self.labels.get(alias,alias)
            if rule.get('role')!='obstacle' and rule.get('arm') in (None,arm):continue
            if uid==other:
                # Two different parts can legitimately have different hands.
                prior=self.features.get(alias)
                if (not prior or rule.get('role')!='part' or name not in self.features
                    or intent.get('role')!='part'):return False
                if np.linalg.norm(arr(focus['anchor'])-arr(prior['anchor']))<=max(
                      focus['sigma'],prior['sigma']):return False
            else:
                track=self.mem._tracks.get(other)
                if track is not None and association10.shared_site(track,focus,self.frames):return False
        return True
    def snapshot(self,st,arm):
        if self.st.step!=st.step:raise RuntimeError('scene and dispatch diverged')
        load=self.payload(arm)
        obstacles=[]
        for uid,row in self.world().items():
            if load and load['id']==uid:continue
            if row['state'] not in ('visible','occluded','held'):continue
            foreign=row.get('arm') in ARMS and row['arm']!=arm and row['state']=='held'
            hard=bool((visible(row) and row['status']=='corroborated' and len(row['views'])>=2) or foreign)
            obstacles.append(dict(name=uid,size=poses(row).tolist(),center=row['center'],
                                  hard_source='auto',hard=hard,other_arm=foreign,state=row['state'],
                                  **{k:row.get(k) for k in ('version','views','status','last_seen')}))
        h=as_load(load,st,arm) if load else None
        coupled=self.mem.held(arm)
        return dict(step=st.step,arm=arm,method=getattr(self,'_dispatch_method',None),
             lift_review=self._lift_review(arm),
             unconfirmed_loads=deepcopy(getattr(self,'_unconfirmed_loads',{})),held=h,coupled=coupled['id'] if coupled and not h else None,shared=dict(held=h),contact_mode=self.contact_modes.get(arm),obstacles=obstacles,
             local_overlap=deepcopy(getattr(self,'overlap',{}).get(arm,{})),
             touch=sorted(self.touching.get(arm,())),labels={n:i for n,i in self.labels.items() if self.where(n)['xyz'] is not None},historical_labels=dict(self.labels),
             versions={k:r['version'] for k,r in self.mem.snapshot().items()})
    def placement(self,arm):
        """Most recent observed release. No effect on gripper commands or scoring."""
        if arm not in ARMS:raise ValueError('arm')
        def unknown(reason):
            return dict(status='unknown',action='inspect',reason=reason,observed_step=None)
        if self.st.terminated or self.st.truncated:return unknown('terminal')
        r=getattr(self,'_placements',{}).get(arm)
        if not r:return unknown('no observed release')
        w=getattr(self,'_release_watch',{}).get(arm)
        if w and w['name']:
            if not placement10.valid_target(self,w):
                return unknown('destination binding or visibility changed')
            current=self.get(w['name'])
            if r.get('support_version')!=current['version']:
                return unknown('support measurement superseded')
        return deepcopy(r)

    def _track_placements(self,old,new):
        watches=self.__dict__.setdefault('_release_watch',{})
        outcomes=self.__dict__.setdefault('_placements',{})
        req=getattr(self,'_opening',None)
        for hand in ARMS:
            before,now=old.arm(hand).gripper,new.arm(hand).gripper
            if now<.5:
                watches.pop(hand,None)
                outcomes.pop(hand,None)
                continue
            just_open=before<.5<=now
            if just_open:
                watches.pop(hand,None)
                if req and req['arm']==hand and req['step']==old.step and req['w']:
                    watches[hand]=req['w']
                else:
                    outcomes[hand]=dict(status='unknown',action='inspect',
                        reason='open observed without a verified payload and site',
                        opened_step=new.step,observed_step=new.step,fresh=False)
            w=watches.get(hand)
            if w:
                out=placement10.check(self,w)
                out.update(load=w['load']['id'],destination=w['name'],
                           opened_step=w.setdefault('opened_step',new.step))
                if w['name']:out['support_version']=(self.get(w['name']) or {}).get('version')
                outcomes[hand]=out
            if just_open or w:
                self._write(dict(op='placement_observation',step=new.step,arm=hand,
                                 opening=just_open,result=self.placement(hand)))

    def alerts(self):
        out=deepcopy(getattr(self,'_alerts',{}))
        for a,x in getattr(self,'_unconfirmed_loads',{}).items():
            if a in out:
                out[a]['unconfirmed_load']=deepcopy(x)
            else:out[a]=dict(x,step=self.st.step)
        return out

    def _update_load_evidence(self,old,new,previous):
        """A lost measurement is neither an attachment nor a free hand.

        Motion of either arm changes both observations. Unlike the current
        payload, a warning carries NO coordinates, extent or permissions.
        """
        pending=self.__dict__.setdefault('_unconfirmed_loads',{})
        for side in ARMS:
            load=self.payload(side)
            prev=previous.get(side)
            if new.arm(side).gripper>=.5 or (load and load.get('last_seen')==new.step and
                    (not prev or prev['id']==load['id'])):
                prior=pending.pop(side,None)
                if prior:
                    self._write(dict(op='load_review_ended',arm=side,step=new.step,prior=prior,
                                measured=load['id'] if load else None,open_hand=new.arm(side).gripper>=.5))
                continue
            if prev and side not in pending:
                info=dict(arm=side,prior_id=prev['id'],observed_step=old.step,
                          lost_step=new.step,reason='verify_hold_state',action='inspect')
                pending[side]=info
                self._write(dict(op='load_review',**info))
                self.__dict__.setdefault('_first_warning',{}).setdefault(side,
                        dict(step=new.step,action='inspect',reason=info['reason']))

    def _can_test_lift(self,uid):
        # A pull on a hinge or slider is not a carrying attempt.
        for label,k in getattr(self,'labels',{}).items():
            if k!=uid:continue
            seen=set()
            while label and label not in seen:
                seen.add(label)
                info=getattr(self,'intent',{}).get(label,{})
                if info.get('role') in ('articulated','goal','obstacle'):return False
                label=info.get('parent')
        return True

    def _update_lift_probes(self,old,new,closing):
        """Remember a named close until first payload or a new open command.

        The origin is kinematic, never a target or contact permission.
        """
        probes=self.__dict__.setdefault('_lift_probes',{})
        for arm in ARMS:
            hand=new.arm(arm)
            before=old.arm(arm)
            uid=closing.get(arm)
            if hand.gripper>=.5:
                if arm in probes:
                    self._write(dict(op='lift_review_ended',arm=arm,step=new.step,
                               source_id=probes.pop(arm)['id'],reason='open_command'))
                continue
            # Watch only after a visual association on an actual close.
            declared=bool(uid)
            if not declared and before.gripper>=.5:
                watched=[k for k,t in self.mem._tracks.items() if t.row.get('arm')==arm
                         and t.row.get('step')==new.step and t.row.get('reason')=='unverified_raw_close']
                if len(watched)==1:uid=watched[0]
            if uid and before.gripper>=.5 and self._can_test_lift(uid):
                track=self.mem._tracks.get(uid)
                if track is None:continue
                # Same spatial resolution as the tracker's two-pose test.
                probes[arm]=dict(id=uid,origin=list(hand.tcp_pos),begin=new.step,declared=declared,
                        original_site=deepcopy(track.row.get('anchor')),
                        tolerance=max(path9.NOISE,6*float(track.unit)),tested=False)
            probe=probes.get(arm)
            if not probe:continue
            uid=probe['id']
            load=self.payload(arm)
            if (load and load['id']==uid and load.get('last_seen')==load.get('step')==new.step):
                probes.pop(arm)
                self._write(dict(op='lift_review_ended',arm=arm,step=new.step,
                                 source_id=uid,reason='observed_same_payload'))
                continue
            current=self.mem._tracks.get(uid)
            row=current.row if current else {}
            why=row.get('reason','unknown') if row.get('step')==new.step else 'observation_gap'
            rise=float(hand.tcp_pos[2]-probe['origin'][2])
            if rise>path9.NOISE:probe['tested']=True
            if why=='stationary_evidence' and getattr(current,'last_contact_arm',None)==arm:
                probe['stationary_step']=new.step
            if opens(before.gripper,hand.gripper):
                probe['loosening_step']=new.step
            retry='stationary_step' in probe
            if probe['tested']:
                probe['review']=dict(arm=arm,source_id=uid,step=new.step,closed_step=probe['begin'],
                     action='reconsider' if retry and probe['declared'] else 'inspect',evidence=why,
                     binding='named' if probe['declared'] else 'passive',permission=False,
                     stationary_step=probe.get('stationary_step'),rise_m=rise,
                     reason=('earlier_source_still_seen' if retry else 'first_lift_unverified'))
                # Reproject both hypotheses in the *current* cameras. These
                # are places to inspect, never observations or grasp targets.
                if self._fresh and self.frames and probe['original_site'] is not None:
                    source=probe['original_site']
                    tips=dict(source=decision10.views(self,source)[:1])
                    c=getattr(current,'contact',None)
                    if c is not None and not retry and row.get('arm')==arm:
                        at_hand=arr(hand.tcp_pos)+rotation(hand.tcp_quat)@c['anchor']
                        tips['at_hand']=decision10.views(self,at_hand)[:1]
                    probe['review']['inspect_pixels']={k:v[0] for k,v in tips.items() if v}
                self._write(dict(op='lift_review',**probe['review']))

    def _lift_review(self,arm):
        probe=getattr(self,'_lift_probes',{}).get(arm,{})
        return deepcopy(probe.get('review'))

    def _lift_guard(self,arm,name,offset,quat):
        probe=getattr(self,'_lift_probes',{}).get(arm)
        if not probe or not probe['declared']:return None
        hand=self.st.arm(arm)
        if name=='tcp':
            d=arr(offset)
            tol=probe['tolerance']
            previous=arr(hand.tcp_pos)-arr(probe['origin'])
            up=float(previous[2]+d[2])
            # The sensor resolution limits what we can infer, never the
            # size of a step that is automatically safe to attempt.
            # Permit a straight probe including another pose to check
            # motion, and straight reversal. No cumulative sideways drift.
            if (up>=-path9.NOISE and np.linalg.norm(d[:2])<=path9.NOISE
                    and np.linalg.norm(previous[:2]+d[:2])<=tol
                    and (quat is None or np.allclose(rotation(quat),rotation(hand.tcp_quat)))
                    and (d[2]<=0 or ('stationary_step' not in probe and 'loosening_step' not in probe))):
                return None
        return self._lift_review(arm) or dict(arm=arm,step=self.st.step,source_id=probe['id'],
                 action='inspect',reason='separate_lift_from_transfer')

    def after(self,old,new,arm):
        getattr(self,'_repairs',{}).clear()
        observed_loads={a:x for a in ARMS if (x:=self.payload(a)) and
                        x.get('last_seen')==x.get('step')==old.step and old.arm(a).gripper<.5}
        self.st=new
        self._pinch={}
        association10.record_pose(self.mem,self.st)
        self.last.clear()
        if new.terminated or new.truncated:
            self.lines.clear()
            getattr(self,'_unconfirmed_loads',{}).clear()
            getattr(self,'_lift_probes',{}).clear()
            getattr(self,'_seat_witness',{}).clear()
            self.mem.observe(new,self.frames)
            return
        if new.step==old.step:return
        previous=self.frames
        prior=self.world()
        # A vacant former site retires the contact reference in Memory.
        # Borrow it for this transition's appearance search only. No state
        # restoration and no pixel archive in the command/feedback payload.
        retiring={uid:t.initial for uid,t in self.mem._tracks.items() if uid in self.labels.values()
                  and t.row.get('step')==old.step and (
                     (t.row.get('state')=='visible' and t.row.get('last_seen')==old.step) or
                     (t.row.get('state')=='occluded' and t.row.get('reason')=='foreground_depth'))
                  and new.step==old.step+1 and getattr(t,'initial',None)
                  and not getattr(t,'contact',None) and uid not in self.mem._pending.values()}
        self.frames=self.read_frames(new.step)
        self._fresh=entity10.changed(previous,self.frames)
        if hasattr(self,'_late'):self._late.observe(new,self.frames)
        closing=dict(self.mem._pending)
        self.mem.observe(new,self.frames)
        for hand in ARMS:
            if opens(old.arm(hand).gripper,new.arm(hand).gripper):
                self.mem.release(hand)
                self.lines.pop(hand,None)
                pending=getattr(self,'_transfers',{}).get(hand)
                # Slight opening revokes the grasp but does not finish placement.
                pair=self.commitments.get(hand)
                if new.arm(hand).gripper<.5 and (pending or pair):
                    source=(pending or {}).get('source') or (pair and pair[0])
                    dest=(pending or {}).get('destination') or self.requested.get(hand) or (pair and pair[1])
                    self._invalidate_placement(hand,source,dest,'partial opening, inspect both load and site')
                else:
                    self.requested.pop(hand,None)
                    self.commitments.pop(hand,None)
                    getattr(self,'_transfers',{}).pop(hand,None)
                self.goal_hints.pop(hand,None)
                getattr(self,'_seat_witness',{}).pop(hand,None)
        self._update_load_evidence(old,new,observed_loads)
        self._update_lift_probes(old,new,closing)
        self._revisions=entity10.propose_repair(self,arm,prior)
        self._search_after(arm,prior,retiring,previous)
        entity10.refresh(self,'after_action',fresh=self._fresh)
        self._track_placements(old,new)
        if arm in ARMS and hasattr(self,'_late') and self._fresh and not self.mem.held(arm):
            self._find_moving_surface(arm)
        observations={a:v for a in ARMS if (v:=self.motion_evidence(a))}
        if observations:self._write(dict(op='motion_evidence',step=new.step,observations=observations))
        self._write(dict(op='measurement',step=new.step,arm=arm,tracks=self.world(),
                         fresh=bool(self._fresh and set(self.frames)==set(CAMERAS))))
        # Release an unknown-submission lock only on a later matched send
        # AND measured replacement of all camera/hand states.
        self._measurement_step=new.step if self._fresh and set(self.frames)==set(CAMERAS) else None
    def _search_after(self,arm,prior,retiring=None,previous_frames=None):
        """Offer a fresh inspection after the local repair could not resolve a name."""
        import reobserve10
        self._searches={}
        if (not self._fresh or arm not in ARMS or self.st.terminated or self.st.truncated
                or not self.frames):return
        for name,uid in self.labels.items():
            if prior.get(uid,{}).get('state') not in ('visible','occluded','unknown','contradicted'):continue
            if not self.bindarm(name,arm):continue
            row=self.get(name)
            if (not row or row['state'] not in ('occluded','unknown','contradicted')
                    or row['id']!=uid or row['step']!=self.st.step):continue
            # A local re-fit is only a proposal, but a supported local
            # hypothesis deserves inspection before the broader search.
            if any(v.get('candidate') and v.get('evidence')=='corroborated' and
                   any(t['name']==name and t['prior']==uid for t in v['for_labels'])
                   for v in self._revisions):continue
            tic=time.monotonic()
            previous=(retiring or {}).get(uid) if (
                row['state']=='contradicted' and row.get('reason')=='observed_free_space'
                and prior[uid].get('version',0)+1==row['version']) else None
            value=reobserve10.suggestions(self,name,retired=previous,previous=previous_frames)
            seconds=time.monotonic()-tic
            self.spent=getattr(self,'spent',0.)+seconds
            if value:
                self._searches[name]=dict(arm=arm,site=decision10.site_token(self,name),
                    part=deepcopy(self.features.get(name)),value=deepcopy(value))
            self._write(dict(op='search_after_loss',step=self.st.step,name=name,uid=uid,
                       version=row['version'],arm=arm,seconds=seconds,result=value,permission=False))

    def _search(self,name,arm=None):
        hit=getattr(self,'_searches',{}).get(name)
        if (not hit or self.st.terminated or self.st.truncated or
                self.st.step!=hit['value']['step'] or self.st.step!=self.mem._step
                or self.labels.get(name)!=hit['site']['id'] or not self.bindarm(name,hit['arm'])
                or hit['site']['id'] in self.mem._pending.values() or
                self.features.get(name)!=hit['part'] or
                decision10.site_token(self,name)!=hit['site'] or
                (arm and arm!=hit['arm'])):return {}
        track=self.mem._tracks.get(hit['site']['id'])
        if not track or track.contact or track.row.get('arm'):return {}
        return deepcopy(hit['value'])

    def _remember_view(self,arm,name,review):
        if review.get('measurement')=='wrist_support':
            getattr(self,'_inspect_view',{}).pop(arm,None)
            return
        if not self.frames or review.get('measurement')!='inspect':return
        self.__dict__.setdefault('_inspect_view',{})[arm]=dict(
            name=name,step=self.st.step,site=decision10.site_token(self,name),
            check=deepcopy(review.get('check_nearby',[]))[:1])
        self._collect_checkpoint(arm)

    def _bad_receipt(self,arm):
        r=getattr(self,'_by_arm',{}).get(arm) or {}
        if r.get('receipt_error'):
            return dict(reason=r['receipt_error'],arm=arm,observed_step=r.get('step'),action='inspect')

    def checkpoint(self,arm):
        """Current decision inside a Python program. No motion or model call."""
        if arm not in ARMS:raise ValueError('arm')
        out=dict(arm=arm,step=self.st.step,action='continue',reason='no_pending_check')
        if self.st.terminated or self.st.truncated:
            return dict(out,action='stop',reason='episode_ended')
        if arm in getattr(self,'_unanswered_hover',{}) and arm not in getattr(self,'_submitting_hover',set()):
            out.update(action='inspect',reason='unconfirmed previous hover, require fresh observation')
        reservation=getattr(self,'_await_touch',{}).get(arm)
        if reservation:out['await_contact']=deepcopy(reservation)
        req=self.transfer(arm)
        clue=self.motion_evidence(arm)
        load=self.payload(arm)
        held=load and load['id']
        out['load']=held
        lift=self._lift_review(arm)
        if lift:
            out['lift_review']=lift
            if out['action']=='continue':
                out.update(action=lift['action'],reason=lift['reason'])
        if req:
            out['intent']=[req['source'],req['destination']]
        # Only the current view can supply pixels. Never re-use pixels
        # from earlier in a multi-motion cell after a wrist has moved.
        if req and (req['stage']=='unverified' or (req['stage']=='proposed' and held)):
            out.update(action='inspect',reason=req['reason'])
        if not held and clue and clue['state']=='co_moving':
            out.update(action='inspect_surface' if clue.get('check') else 'inspect',reason='motion_without_identity',
                       check=clue.get('check',[])[:1])
        elif out['action']=='continue':
            f=getattr(self,'_by_arm',{}).get(arm)
            if f and f['step']==self.st.step and f['action']!='continue':
                out.update(action=f['action'],reason=f['reason'])
            alert=getattr(self,'_alerts',{}).get(arm)
            if alert and out['action']=='continue':
                out.update(action=alert['action'],reason=alert['reason'],warning_step=alert['step'])
            if arm in getattr(self,'_placements',{}):
                placement=self.placement(arm)
                named=self._placements[arm].get('destination') or (
                    getattr(self,'_release_watch',{}).get(arm) or {}).get('name')
                if named and (placement.get('status')!='consistent' or placement.get('action')!='continue'):
                    # Preserve only the fact that this was a named placement.
                    # A changed site must not inherit the former identity.
                    out.update(action=placement['action'],reason=placement['reason'])
        for side,warning in getattr(self,'_unconfirmed_loads',{}).items():
            if side!=arm:
                out['peer_load_unknown']=deepcopy(warning)
                continue
            out['unconfirmed_load']=deepcopy(warning)
            if out['action']=='continue':
                out.update(action='inspect',reason=warning['reason'])
        if arm in getattr(self,'_close_issues',{}) and out['action']=='continue':
            issue=self._close_issues[arm]
            out.update(action='inspect',reason='unresolved named approach',target=issue['target'],
                       detail=issue['reason'])
            target=self.get(issue['target']) if issue.get('target') else None
            if target and self.frames:
                why=decision10.anchor_loss(self,target,self.features.get(issue['target']))
                if why:out['anchor_review']=why
                out['check']=[dict(x,predicted_only=True) for x in decision10.views(self,target['anchor'])[:2]]
        review=getattr(self,'_contact_review',{}).get(arm)
        if (review and out['action']=='continue' and review['step']==self.st.step and
                review['site']==decision10.site_token(self,review['target'])):
            out.update(action='review_contact',reason=review['reason'],target=review['target'],
                       check=deepcopy(review['check'])[:1])
            if 'jaw' in review:
                jaw=review['jaw']
                out['jaw']={k:deepcopy(jaw[k]) for k in
                    ('action','reason','steps','pads','sides') if k in jaw}
                if jaw.get('check'):out['check']=deepcopy(jaw['check'])
        revisit=getattr(self,'_inspect_view',{}).get(arm)
        if (revisit and out['action']=='continue' and revisit['step']==self.st.step
                and revisit['site']==decision10.site_token(self,revisit['name'])):
            out.update(action='inspect',reason='no wrist confirmation after hover',
                       target=revisit['name'],check=deepcopy(revisit['check']))
        if out['action']!='continue' and not held:
            receipt=getattr(self,'_by_arm',{}).get(arm,{})
            if receipt.get('prior_increment') and receipt.get('step')==self.st.step:
                out['past_prediction']=deepcopy(receipt['prior_increment'])
            note=receipt.get('approach_check')
            if (note and receipt.get('step')==self.st.step and
                    receipt.get('reason') in ('named_reference_lost','approach_overrun')):
                out['prior_goal']=deepcopy(note)
            pairs={n:q for n in getattr(self,'_searches',{}) if (q:=self._search(n,arm))}
            if pairs:out['search']=pairs
        edge=getattr(self,'_by_arm',{}).get(arm,{}).get('edge_review')
        if edge and edge['step']==self.st.step and edge.get('token')==decision10.site_token(self,edge['target']):
            out['edge_review']=deepcopy(edge)
        # Measured geometry remains available for inspection, never
        # clear a failed dispatch by observing only a plausible pose.
        if (fault:=self._bad_receipt(arm)):
            out.update(action='inspect',reason=fault['reason'],receipt_error=fault)
        return out

    def _collect_checkpoint(self,arm):
        point=self.checkpoint(arm)
        if point['action']!='continue':
            first=self.__dict__.setdefault('_first_warning',{})
            if arm not in first:
                first[arm]={k:point[k] for k in ('step','action','reason')}
            self._write(dict(op='control_checkpoint',report=point))
        return point

    def _record_feedback(self,arm,report):
        # Preserve attention on an unresolved hand across other-arm moves and cells.
        previous=self._bad_receipt(arm)
        if previous and not report.get('receipt_error') and (
                not report.get('fresh') or not report.get('executed_steps')
                or report.get('arm')!=arm or report.get('step')!=self.st.step
                or report['step']<=previous['observed_step']):
            return
        self._by_arm[arm]=deepcopy(report)
        pending_views=getattr(self,'_unanswered_hover',{})
        if (pending_views and report.get('step')==self.st.step==getattr(self,'_measurement_step',None)
                and report.get('arm')==arm and not report.get('receipt_error')
                and report.get('fresh') and report.get('dispatch')=='returned'
                and report.get('executed_steps')==report.get('sent_in_process')
                and (report.get('executed_steps') or 0)>0):
            for side,submitted in list(pending_views.items()):
                if self.st.step>submitted and side not in getattr(self,'_submitting_hover',set()):
                    del pending_views[side]
                    self._write(dict(op='recovered_hover',step=self.st.step,submitted=submitted,arm=side))
        pending=self._alerts.get(arm,{})
        if pending.get('reason') in ('verify_hold_state','verify_coupling','verify_payload_offset') and (
                not report['fresh'] or report.get('held') is None):
            return
        if report['action']!='continue':
            self._alerts[arm]={k:report[k] for k in ('step','reason','action','tcp_mm','held','fresh')}
        elif report['fresh'] and report['step']>pending.get('step',-1):
            self._alerts.pop(arm,None)

    def _open_sites(self):
        # A reached, named open-hand waypoint is a user-declared contact.
        # It must not silently downgrade to a new anonymous close if that
        # waypoint is invalidated. Do not infer intent from proximity.
        return {a:r['name'] for a,r in self.lines.items() if r.get('name')
                and r.get('id') in r.get('touch',()) and not r.get('load')
                and not r.get('seat') and self.st.arm(a).gripper>=.5 and not self.mem.held(a)}

    def _expire_touches(self,sites,reason):
        if self.st.terminated or self.st.truncated:return
        for side,name in sites.items():
            prior=getattr(self,'_close_issues',{}).get(side)
            if not prior or prior.get('observation'):
                self._close_problem(side,name,reason)

    def _view_loss(self,arm,ref):
        # Keep the immediate jaw interlock. A failed inspection cannot
        # replace an older contact failure, overrun or interrupted close.
        pending=self.__dict__.setdefault('_close_issues',{})
        prior=pending.get(arm)
        if prior and not prior.get('observation'):return
        issue=dict(step=self.st.step,target=ref['name'],reason='named_reference_lost',
                   observation=deepcopy(ref))
        pending[arm]=issue
        self._write(dict(op='view_unresolved',arm=arm,**issue))

    def _reconcile_view(self,arm,old,ret,report):
        issue=getattr(self,'_close_issues',{}).get(arm)
        ref=(issue or {}).get('observation')
        if (not ref or issue['step']>=self.st.step or self.touching.get(arm)
                or self.contact_modes.get(arm) or self.lines.get(arm) or self.mem.held(arm)
                or arm in getattr(self,'_unconfirmed_loads',{}) or self._lift_review(arm)
                or arm in getattr(self,'commitments',{}) or self._bad_receipt(arm)
                or self.mem._step!=self.st.step or self.st.step!=getattr(self,'_measurement_step',self.st.step)
                or not feedback10.view_arrival(arm,ref,old,self.st,ret,report)):
            return
        name=ref['name']
        row=self.get(name)
        if (not visible(row) or self.labels.get(name,name)!=ref['uid'] or row['id']!=ref['uid']
                or self.features.get(name,{}).get('id',row['id'])!=row['id'] or not row.get('views')
                or row.get('last_seen')!=row.get('step') or row['step']!=self.st.step
                or not self.bindarm(name,arm)
                or not decision10.site_evidence(self,row,self.features.get(name))['sites']):
            return
        # Retire this observation guard only. Neither release the hover
        # reservation nor create a named contact, grasp or placement right.
        self._close_issues.pop(arm)
        self._write(dict(op='view_recovered',step=self.st.step,arm=arm,target=name,
                         id=row['id'],lost_step=issue['step'],version=row['version']))

    def _close_problem(self,arm,name,why):
        issue=dict(step=self.st.step,target=name,reason=why)
        self.__dict__.setdefault('_close_issues',{})[arm]=issue
        self._write(dict(op='close_unresolved',arm=arm,**issue))

    def cancel_contact(self,arm,reason):
        # Explicit withdrawal of a named grasp, not permission to grasp.
        if arm not in ARMS or not isinstance(reason,str) or not reason.strip():raise ValueError('arm and reason')
        if self.st.terminated or self.st.truncated or self.st.arm(arm).gripper<.5 or self.mem.held(arm):
            return dict(cancelled=False)
        old=getattr(self,'_close_issues',{}).pop(arm,None)
        prior=getattr(self,'_await_touch',{}).pop(arm,None)
        old=old or prior
        if old:
            getattr(self,'_missed_site',{}).pop(arm,None)
            getattr(self,'_contact_review',{}).pop(arm,None)
            self.lines.pop(arm,None)
            self.last.pop(arm,None)
            getattr(self,'_pinch',{}).pop(arm,None)
            self.mem.cancel(arm)
            self._write(dict(op='cancel_contact',arm=arm,step=self.st.step,prior=old,reason=reason))
        return dict(cancelled=bool(old))

    def _descent_review(self,arm,c):
        """Review an optional deeper approach while the last contact is current.

        Do not substitute a guessed grasp. A previously reached named contact
        remains independently checkable, even if the new descent is declined.
        """
        line=self.lines.get(arm)
        h=self.st.arm(arm)
        step=self.st.step
        report=getattr(self,'_by_arm',{}).get(arm) or {}
        if (not line or self.last.get(arm)!=line or line.get('pinch_record') or
                self.st.terminated or self.st.truncated or arm in getattr(self,'_close_issues',{}) or
                line.get('step')!=step or line.get('load') or line.get('seat') or
                report.get('arm')!=arm or report.get('step')!=step or not report.get('fresh') or
                not report.get('pose_ok') or report.get('held') is not False or
                report.get('method')!='move_to' or report.get('action')!='continue' or
                c.get('orientation')!='preserve' or c.get('quat') is not None or
                c.get('mode')!='measured' or c.get('load') or c.get('seat') or
                c.get('step')!=step or c.get('local_overlap') or line.get('local_overlap') or
                any(c.get(k)!=line.get(k) for k in ('id','name','feature','selected_anchor')) or
                c.get('touch')!=[c['id']] or line.get('touch')!=c['touch']):
            return None
        name,uid=c['name'],c['id']
        q=self.get(name)
        if (not visible(q) or q['id']!=uid or q['version']!=line.get('version') or
                q.get('last_seen')!=step or q.get('step')!=step or not self.bindarm(name,arm)
                or self.intent.get(name,{}).get('role','object') not in ('object','part')
                or not self.mem.can_close(arm,uid) or self.mem.held(arm)
                or not np.array_equal(self.features.get(name,{}).get('anchor'),line.get('selected_anchor'))
                or not np.array_equal(line['origin'],c['origin'])):
            return None
        # Only the same straight-in approach. Never intercept a retreat,
        # intentional lateral motion, explicit wrist pose or prepared pinch.
        forward=rotation(h.tcp_quat)[:,0]
        delta=arr(c['end'])-arr(line['end'])
        # The relative waypoint must move straight toward its origin.
        # The measured hand must also advance more than it translates sideways.
        previous=arr(line['origin'])-arr(line['end'])
        measured=arr(c['end'])-arr(h.tcp_pos)
        if (np.linalg.norm(previous)<=path9.NOISE or
                np.linalg.norm(np.cross(delta,previous))>path9.NOISE*np.linalg.norm(previous)
                or measured@forward<=np.linalg.norm(np.cross(measured,forward))
                or delta@forward<=np.linalg.norm(np.cross(delta,forward)) or
                delta@forward<=path9.NOISE or np.linalg.norm(np.cross(delta,forward))>q['sigma']
                or np.linalg.norm(arr(c['end'])-arr(c['origin']))>=np.linalg.norm(arr(line['end'])-arr(line['origin']))):
            return None
        if not decision10._anchor_sites(self,q,self.features.get(name)):return None
        import grasp10
        local=grasp10.contact_window(arm,h,q,self.frames,self.features.get(name))
        if local['status']!='supported':return None
        # A current observation of open-pad interference is distinct from
        # a point inside the future *closing* sweep. Require both observations.
        warning=grasp10.open_pad_interference(arm,h,c['end'],self.mem._tracks[uid],self.frames)
        if not warning:return None
        return dict(action='review_contact',target=name,site=decision10.site_token(self,name),step=step,
                    reason='current sweep reaches the selected surface; deeper approach risks open-pad contact',
                    local=local,prospective=warning,reach_confirmed=False,hold_confirmed=False,
                    check=decision10._anchor_sites(self,q,self.features.get(name))[:2])

    def _close_overlap(self,arm,line,target):
        # Identical local exceptions for inspection and submission.
        related={}
        for uid in line.get('local_overlap',{}):
            match=association10.associate(self.mem,self.frames,target['id'],uid)
            if match['confirmed']:
                related[uid]=dict(match['evidence'],versions={
                    target['id']:target['version'],uid:self.get(uid)['version']})
        return related

    def _jaw_review(self,arm,name,steps):
        """A current, named, stationary alternative. Never reserves a site."""
        from copy import copy
        import grasp10
        if arm not in ARMS or type(steps)!=int or steps<=0:raise ValueError('arm and positive steps')
        key(name)
        st=self.st
        note=dict(arm=arm,target=name,step=st.step,steps=steps,action='inspect',
                  hold_confirmed=False,executed=False)
        if st.terminated or st.truncated:return dict(note,action='stop',reason='episode ended')
        if getattr(self.pipe,'blocked',None)==self._program:
            return dict(note,reason='motion chain halted')
        # _contact normally records the rejection and alerts. Do not publish
        # a failed lookahead as an executed failure or replace live alerts.
        probe=copy(self)
        probe._write=lambda e:None
        target=probe._contact(arm,name)
        if not target:
            why=probe._reason
            reason=why.get('detail',why['reason'])
            if reason=='contact reserved by other arm':note['action']='change_approach'
            if why.get('anchor_review'):note['anchor_review']=deepcopy(why['anchor_review'])
            return dict(note,reason=reason,check=deepcopy(why.get('check',[])))
        uid=target['id']
        line=self.lines[arm]
        snap=self.snapshot(st,arm)
        snap.update(method='set_gripper',contact_mode='grasp',touch=[uid],
                    local_overlap=self._close_overlap(arm,line,target))
        row=self.get(name)
        def evidence(hand):
            return grasp10.jaw_evidence(arm,hand,row,self.frames,self.features.get(name))
        pads=evidence(st.arm(arm))
        def settle(pose):
            later=evidence(pose)
            if later['status']!='opposed':return 'unsupported'
            for side,first in pads['sides'].items():
                other=later['sides'][side]
                if np.linalg.norm(np.subtract(first['point'],other['point']))>min(
                        first['pitch']*3,other['pitch']*3,decision10._contact_radius(self,name,row)):
                    return 'different_site'
            return 'same_sites'
        if isinstance(self.pipe,Checked):
            path=self.pipe.check_jaw(st,snap,steps,
                    check_end=settle if pads['status']=='opposed' else None)
        else:
            path=dict(verdict='unknown',reason='path inspection unavailable')
        note.update(uid=uid,version=target['version'],path=path,pads=pads['status'],
                    sides={k:v['status'] for k,v in pads['sides'].items()},check=pads['check'][:2])
        if pads.get('prior'):note['prior']=deepcopy(pads['prior'])
        if path['verdict']=='replan':
            note.update(action='change_approach',reason='sampled jaw path conflict')
        elif path['verdict'] not in ('advisory','clear_sampled'):
            note.update(reason=path.get('reason','no current path evidence'))
        elif pads['status']!='opposed':
            note.update(reason=pads['reason'])
        elif path['verdict']=='advisory':
            note.update(reason='inspect sampled overlap before closing')
        elif path.get('setpoint_check')!='same_sites':
            note.update(reason='opposition changes at commanded arm pose')
        elif not decision10.site_evidence(self,row,self.features.get(name))['stereo']:
            note.update(reason='verify selected site from a second view')
        else:
            note.update(action='review_close',reason='opposed visible patches and sampled path, verify intended grasp')
        self._write(dict(op='jaw_option',option=note,pad_evidence=pads))
        return note

    def _contact(self,arm,requested=None,method='set_gripper'):
        """One named close predicate for route and primitive dispatch.

        A material ID can cover several independently observed sites. A valid
        contact on one is not permission to close on any alias of that ID.
        """
        line=self.lines.get(arm) or {}
        name=line.get('name') or requested
        q=self.get(name) if name else None
        uid=line.get('id')
        whole=self.get(uid) if uid else None
        hand=self.st.arm(arm)
        detail=None
        if self.st.terminated or self.st.truncated:detail='terminal'
        elif not line and arm in getattr(self,'_await_touch',{}):detail='preparation is not measured contact'
        elif arm in getattr(self,'_close_issues',{}):detail='remeasure the incomplete approach'
        elif not line or not name or line.get('name')!=name or requested not in (None,name):
            detail='missing contact or changed part label'
        elif method!='set_gripper':
            detail='separate movement from closing the gripper'
        elif line.get('selected_anchor') is not None and name not in self.features:
            detail='selected site unavailable'
        elif (self.last.get(arm)!=line or line.get('step')!=self.st.step or
              not whole or not q or uid!=q.get('id') or uid!=whole.get('id') or
              not (whole['version']==q['version']==line.get('version'))):
            detail='stale contact or changed identity'
        elif (uid not in line.get('touch',()) or not self.bindarm(name,arm) or
              line.get('load') or self.mem.held(arm) or hand.gripper<.5):
            detail='incompatible grasp or ownership'
        elif not visible(whole) or not visible(q) or not q.get('views'):
            detail=q.get('reason') or 'part not visible'
        elif not (whole.get('step')==whole.get('last_seen')==q.get('step')==q.get('last_seen')==self.st.step):
            detail=q.get('reason') or 'part not visible'
        elif (name in self.features and (self.features[name]['id']!=uid or
              line.get('selected_anchor') is not None and
              not np.array_equal(line['selected_anchor'],self.features[name]['anchor']))):
            detail='selected site changed'
        elif not np.linalg.norm(arr(q['anchor'])-arr(hand.tcp_pos))<memory9._REACH:
            detail='part outside gripper envelope'
        elif line.get('pinch_record') and not decision10.pad_current(self,arm,line['pinch_record']):
            detail='measured pinch site changed or lost'
        elif not self.mem.can_close(arm,uid):
            detail='selected contact has no current binding evidence'
        elif not line.get('pinch_record') and decision10.anchor_loss(self,q,self.features.get(name)):
            detail='selected point needs current ray evidence'
        elif not line.get('pinch_record'):
            import grasp10
            local=grasp10.contact_window(arm,hand,q,self.frames,self.features.get(name))
            self._write(dict(op='contact_window',arm=arm,step=self.st.step,
                             target=name,uid=uid,version=q['version'],result=local))
            if local['status']!='supported':detail=local['reason']
            elif any(rule.get('arm') in ARMS and rule['arm']!=arm and rule.get('role')=='part'
                     for rule in self.intent.values()):
                # A permitted centre does not grant the other pad access to
                # the peer's part. Use the live one-sided witness as well.
                pads=grasp10.jaw_evidence(arm,hand,q,self.frames,self.features.get(name))
                active={k:v for k,v in pads['sides'].items() if v['status']=='observed'}
                if 'witness' in local:
                    active['local_'+local['pad']]=dict(point=local['witness'])
                clash=decision10._reserved_pad(self,name,arm,q,dict(first_contact=active))
                if clash:
                    detail=clash['reason']
                    self._write(dict(op='pinch_reservation_conflict',step=self.st.step,
                                     target=name,uid=uid,arm=arm,reservation=clash))
        if detail is None:return whole
        site=q['anchor'] if q else None
        if line.get('selected_anchor') is not None and name not in self.features:
            site=line['selected_anchor']
        sites=decision10.views(self,site)[:2] if site is not None and getattr(self,'frames',None) else []
        self._reason=dict(reason='contact expired',detail=detail,action='inspect',target=name,
                          check=sites,step=self.st.step,site=decision10.site_token(self,name))
        if q and not (self.st.terminated or self.st.truncated):
            review=decision10.anchor_loss(self,q,self.features.get(name))
            if review:self._reason['anchor_review']=review
        self._write(dict(op='revision_needed',arm=arm,**self._reason))
        return None

    def help(self,topic=None):
        if topic is None:return list(DETAILS)
        if topic not in DETAILS:raise ValueError("choose a topic in w.help()")
        return DETAILS[topic]

    def advance_line(self,arm,delta,count,*,substeps=8):
        return line10.advance_line(self,arm,delta,count,substeps=substeps)

    def _probe_move(self,arm,kw):
        """Compare proposed tool displacement with a pending grasp.

        A raw movement might be a retreat. Show the evidence without
        changing a user-specified pose or turning it into a named pick.
        """
        review=self._lift_review(arm)
        if not review or review['step']!=self.st.step:return None
        h=self.st.arm(arm)
        if kw.get('gripper') is not None and opens(h.gripper,kw['gripper']):return None
        eef,tcp,r,_=feedback10._pose(h)
        target=feedback10._v(kw['xyz'])
        q=kw.get('quat')
        orient=feedback10._rot(q) if q is not None else r
        shift=target+orient.apply(r.inv().apply(tcp-eef))-tcp
        lateral=float(np.linalg.norm(shift[:2]))
        return dict(arm=arm,step=self.st.step,action=review['action'],
             reason=review['reason'],advisory=True,permission=False,
             lateral_mm=round(1000*lateral,2),rise_mm=round(1000*float(shift[2]),2),
             lift_review=review)

    def review_move(self,arm,xyz,*,quat=None,gripper=None):
        if arm not in ARMS:raise ValueError('arm')
        if self.st.terminated or self.st.truncated:
            return dict(arm=arm,step=self.st.step,action='stop',reason='episode_ended')
        kw=dict(arm=arm,xyz=xyz,quat=quat,gripper=gripper)
        return self._probe_move(arm,kw) or line10.review(self,arm,kw) or dict(arm=arm,step=self.st.step,
                advisory=True,action='unavailable',reason='no current incremental comparison')

    def dispatch(self,method,kw,build):
        if method not in ('move_to','rotate_wrist','release','set_gripper'):
            return self._dispatch(method,kw,build)
        before=self.st
        frames=self.frames
        arm=kw['arm']
        # Named routes already retain their world-space intent. Restrict
        # incremental review to raw Cartesian commands without a contact.
        raw=method=='move_to' and not getattr(self,'_routing',False)
        note=line10.review(self,arm,kw) if raw else None
        if note:self._write(dict(op='line_review',check=note,command=kw))
        if (raw and before and not before.terminated and not before.truncated and
                (check:=self._probe_move(arm,kw))):
            self._write(dict(op='lift_advice',check=check,command=kw))
        self._increment=note
        try:
            out=self._dispatch(method,kw,build)
        except BaseException:
            self._line_history={}
            raise
        finally:
            self._increment=None
        report=getattr(self,'_feedback',None) if raw and self.st is not before else None
        line10.advance(self,arm,method,kw,before,frames,report)
        return out

    def _dispatch(self,method,kw,build):
        if method=='render':
            before=self.st
            sites=self._open_sites()
            out=self.robot_motion(method,kw,build)
            self.after(before,self.pipe.latest,None)
            if self.st.step!=before.step:
                self._expire_touches(sites,'observation advanced; recheck named contact')
            return out
        if method not in ('move_to','rotate_wrist','release','set_gripper'):
            return self.robot_motion(method,kw,build)
        arm=kw['arm']
        if arm not in ARMS:raise ValueError('arm')
        if getattr(getattr(self,'pipe',None),'blocked',None) is not None and self.pipe.blocked==self._program:
            self._write(dict(op='chain_halt',arm=arm,method=method))
            raise RuntimeError('Rejected motion. Review the last plan and revise the approach.')
        old=self.st
        if old.terminated or old.truncated:
            raise RuntimeError('Episode ended. No further motion.')
        line=self.lines.get(arm,{})
        g=kw.get('val',kw.get('gripper'))
        closing=g is not None and g<.5<=old.arm(arm).gripper
        opening=method=='release' or (g is not None and opens(old.arm(arm).gripper,g))
        if opening:
            r=self.release_check(arm,method,kw)
            self._write(dict(op='release_gate',arm=arm,step=old.step,command=kw,method=method,**r))
            if r['action']=='inspect':
                self._reason=dict(action='inspect',reason=r['reason'],target=r.get('destination'),
                                  check=r.get('evidence',{}).get('check',[]),step=old.step,
                                  site=decision10.site_token(self,r.get('destination')))
                raise RuntimeError('Unverified placement. Reobserve payload and support before opening. '+r['reason'])
        prior_grip=old.arm(arm).gripper
        # PyRUA reports the command, not measured finger aperture. After
        # a bad named close receipt a repeated zero is a second close request.
        # Allow a look with no jaw argument, loosening and explicit release.
        tightening=(g is not None and g<prior_grip)
        retry=(g is not None and g==prior_grip and prior_grip<.5)
        if ((tightening and prior_grip>=.5) or
                ((tightening or retry) and arm in getattr(self,'_close_issues',{}))):
            reservation=getattr(self,'_await_touch',{}).get(arm)
            if reservation and not line and arm not in getattr(self,'_close_issues',{}):
                self._close_problem(arm,reservation['target'],'preparation is not measured contact')
            if arm in getattr(self,'_close_issues',{}):
                self._write(dict(op='close_refused',step=old.step,arm=arm,method=method,
                            unresolved=self._close_issues[arm]))
                raise RuntimeError('Unresolved named approach. Remeasure and reach the intended part before closing.')
            if line and not closing:
                if line.get('pinch_record'):
                    raise RuntimeError('Do not partially close a measured pinch. Inspect the selected pads.')
                if not self._contact(arm,method=method):
                    self._close_problem(arm,line.get('name'),self._reason['detail'])
                    raise RuntimeError('Cannot partially close on an unobserved contact. '+self._reason['detail'])
        if closing:
            target=self._contact(arm,method=method) if line else None
            if line and not target:
                self._close_problem(arm,line.get('name'),self._reason['detail'])
                raise RuntimeError('Named contact expired. Inspect the selected part before closing. '+self._reason['detail'])
            name=target['id'] if target else None
            # Keep the native path available. No identity from nearest-neighbour guessing.
            captured=self.mem.close(arm,name) if name else None
            if not name:
                possible=self.mem.watch(arm)
                self._write(dict(op='passive_observation',step=old.step,arm=arm,
                                 hypothesis=possible,permission=False))
            if name and captured!=name:
                self._write(dict(op='revision_needed',reason='not in contact region',step=old.step,arm=arm))
                raise RuntimeError('Reobserve the selected contact before closing')
            if name and captured==name:
                self.overlap[arm]=self._close_overlap(arm,line,target)
                self.touching[arm]=[name]
                self.contact_modes[arm]='grasp'
        self._fresh=False
        self._pinch={}
        getattr(self,'_contact_review',{}).pop(arm,None)
        getattr(self,'_missed_site',{}).pop(arm,None)
        self._dispatch_method=method
        waiting_close=bool(closing and line)
        try:
            snap=self.snapshot(old,arm)
            self._write(dict(op='preflight',method=method,command=kw,report=snap,closing=closing))
            # Save evidence before the real robot callback releases the track.
            self._opening=None
            if opening and old.arm(arm).gripper<.5:
                self._opening=dict(arm=arm,step=old.step,w=placement10.capture(
                    self,arm,precheck=r.get('evidence'),passive=not r['verified']))
            prior_sites=self._open_sites()
            # A checked replacement approach owns its own success/failure
            # record in route. A validated close consumes the contact below.
            if closing or (getattr(self,'_routing',False) and self.touching.get(arm)):
                prior_sites.pop(arm,None)
            # Retain an arrival only after a witnessed zero-step rejection
            # on exactly the same state, hands and observation.
            def observed_state():
                return (self.st.step,line10._digest(self.frames),tuple(
                    (tuple(self.st.arm(a).tcp_pos),tuple(self.st.arm(a).tcp_quat),
                     tuple(self.st.arm(a).eef_pos),float(self.st.arm(a).gripper)) for a in ARMS))
            before_proof=observed_state() if prior_sites and method=='move_to' else None
            unchanged=False
            try:
                out=self.robot_motion(method,kw,build)
                if (before_proof and self.st is old and getattr(out,'arm',None)==arm
                    and getattr(out,'planned',None) is False and getattr(out,'reached',None) is False
                    and type(getattr(out,'actions_used',None)) is int and out.actions_used==0
                    and getattr(out,'stop_reason',None)=='planner_failed'
                    and not (getattr(out,'terminated',False) or getattr(out,'truncated',False))):
                    ledger=self.pipe.report(arm)
                    unchanged=(ledger.get('arm')==arm and ledger.get('step')==old.step
                              and ledger.get('reason')=='planner_failed'
                              and type(ledger.get('executed')) is int and ledger['executed']==0
                              and before_proof==observed_state())
            finally:
                if not unchanged:
                    self._expire_touches(prior_sites,'motion after named touch; remeasure before closing')
            if self.st is not old:
                held=True if self.payload(arm) else None
                if self.st.arm(arm).gripper>=.5 and not self.mem.held(arm):held=False
                report=self.pipe.report(arm)
                self._feedback=feedback10.measure(old.arm(arm),self.st.arm(arm),method,kw,self._fresh,
                       executed_steps=getattr(out,'actions_used',report.get('executed')),held=held)
                self._feedback.update(step=self.st.step,dispatch=report.get('reason'),
                                      sent_in_process=report.get('executed'),
                                      terminated=bool(self.st.terminated),truncated=bool(self.st.truncated),
                                      stop_reason=getattr(out,'stop_reason',None))
                mismatch=feedback10.receipt(out,arm,method,self._feedback,old.step,report)
                if (not mismatch and method=='move_to' and getattr(out,'planned',False)
                        and getattr(out,'reached',None) is False and self._feedback.get('action')=='continue'
                        and not (self.st.terminated or self.st.truncated)):
                    mismatch='native_arrival_unconfirmed'
                if mismatch:
                    self._feedback.update(receipt_error=mismatch,action='inspect',reason=mismatch)
                elif self.st.terminated or self.st.truncated:
                    self._feedback.update(action='stop',reason='episode_ended')
                if (closing and line and not mismatch and self.st.step==old.step+1
                        and type(getattr(out,'actions_used',None)) is int
                        and feedback10.jaw_matches(out,arm,g,self.st.arm(arm).gripper)
                        and self._feedback.get('executed_steps',0)>0 and
                        self.st.arm(arm).gripper<.5 and self._feedback['gripper_command_error']<=1.e-5):
                    # End the open-hand reservation only after the actual
                    # checked closure. A touch declaration is never enough.
                    waiting_close=False
                    getattr(self,'_await_touch',{}).pop(arm,None)
                ref=getattr(self,'_active_reference',None)
                feedback10.review(self,arm,ref,self._feedback)
                if ref and self._feedback.get('approach_check'):
                    edge=sections10.verify(self,getattr(self,'_active_edge',None))
                    if edge:
                        edge.update(target=ref['name'],token=decision10.site_token(self,ref['name']))
                        self._feedback['edge_review']=edge
                        self._write(dict(op='edge_review',result=edge))
                incremental=getattr(self,'_increment',None)
                if (incremental and incremental['action']=='inspect' and not mismatch
                        and self._feedback.get('action')=='continue'):
                    # The warning refers to the prior view. Do not return
                    # its pixel as if it were measured AFTER this move.
                    self._feedback.update(action='inspect',reason='check_drift_after_move',
                        prior_increment=dict(step=incremental['step'],pad=incremental['evidence']['pad'],
                            lateral_mm=incremental['lateral_mm'],predicted_gap_mm=incremental['evidence']['gap_mm']))
                self._record_feedback(arm,self._feedback)
                self._reconcile_view(arm,old,out,self._feedback)
                point=self._collect_checkpoint(arm)
                # Keep the native endpoint receipt for arrival checks. A
                # good pose on its own never clears a scene review.
                report=feedback10.control_report(self._feedback,point)
                self._write(dict(op='outcome',step=self.st.step,feedback=report))
            if not unchanged and not self.touching.get(arm) and method in ('move_to','rotate_wrist'):
                self.lines.pop(arm,None)
            return out
        finally:
            self._opening=None
            self._dispatch_method=None
            if closing:
                self.touching.pop(arm,None)
                getattr(self,'overlap',{}).pop(arm,None)
                self.contact_modes.pop(arm,None)
            if closing and (self.st.step==old.step or self.st.arm(arm).gripper>=.5):self.mem.cancel(arm)
            if waiting_close and not (self.st.terminated or self.st.truncated):
                self._close_problem(arm,line['name'],'unconfirmed jaw command; inspect before any retry')
                self._collect_checkpoint(arm)

    def _remember_transfer(self,arm,src,dst,stage,reason):
        q,t=self.get(src),self.get(dst)
        rec=dict(arm=arm,source=src,destination=dst,stage=stage,reason=reason,
                 source_id=(q or {}).get('id'),destination_id=(t or {}).get('id'),
                 source_version=(q or {}).get('version'),destination_version=(t or {}).get('version'),
                 step=self.st.step,program=self._program,site=deepcopy((t or {}).get('anchor')),
                 feature=deepcopy(self.features.get(dst,{}).get('anchor')),
                 sigma=(t or {}).get('sigma'))
        self.__dict__.setdefault('_transfers',{})[arm]=rec
        return deepcopy(rec)

    def transfer(self,arm):
        """Remember what was requested separately from what can be observed."""
        if arm not in ARMS:raise ValueError('arm')
        rec=deepcopy(getattr(self,'_transfers',{}).get(arm))
        if rec is None:return None
        def expire(msg):
            rec.update(stage='unverified',reason=msg)
            return rec
        if rec['stage']=='unverified':return rec
        if rec['stage']=='proposed' and rec['source'] is None:
            if self.st.terminated or self.st.truncated:return expire('episode ended')
            return rec
        a,b=rec['source'],rec['destination']
        q,t=self.get(a),self.get(b)
        if (self.st.terminated or self.st.truncated or not q or not visible(t)
            or t.get('last_seen')!=self.st.step or t.get('step')!=self.st.step
            or (q['id'],t['id'])!=(rec['source_id'],rec['destination_id'])
            or not self.bindarm(a,arm) or not self.bindarm(b,arm)
            or t['version']<rec['destination_version'] or q['version']<rec['source_version']):
            return expire('reobserve source and destination')
        if (not np.array_equal(rec['feature'],self.features.get(b,{}).get('anchor')) or
            np.linalg.norm(arr(rec['site'])-arr(t['anchor']))>min(rec['sigma'],t['sigma'])):
            return expire('support site changed')
        h=self.payload(arm)
        if rec['stage']=='committed':
            if (not h or h['id']!=q['id'] or h.get('last_seen')!=self.st.step or
                self.requested.get(arm)!=b or self.commitments.get(arm)!=(q['id'],t['id'])):
                return expire('confirm measured load and destination')
        return rec

    def _inspect_transfer(self,arm,req):
        motion=self.motion_evidence(arm)
        if not motion or motion['state']!='co_moving':return req
        return dict(req,motion=motion,advice='reobserve this moving patch; identity not established')

    def _invalidate_placement(self,arm,source,dest,reason):
        transfer=self._remember_transfer(arm,source,dest,'unverified',reason)
        for table in (self.requested,getattr(self,'commitments',{}),getattr(self,'_seat_witness',{})):
            table.pop(arm,None)
        self._write(dict(op='transfer_unverified',step=self.st.step,arm=arm,transfer=transfer))

    def cancel_placement(self,arm,reason):
        if arm not in ARMS or not isinstance(reason,str) or not reason.strip():
            raise ValueError('arm and explicit change of intent required')
        rec=getattr(self,'_transfers',{}).pop(arm,None)
        for table in (self.requested,self.commitments,getattr(self,'goal_hints',{}),
                      getattr(self,'_seat_witness',{})):table.pop(arm,None)
        for table in (self.last,self.lines):
            # Revoking a delivery cannot cancel a grasp contact check.
            if (table.get(arm) or {}).get('load'):table.pop(arm,None)
        self._write(dict(op='cancel_placement',step=self.st.step,arm=arm,reason=reason,previous=rec))
        return dict(status='cancelled',arm=arm,verified=False)

    def release_check(self,arm,method,kw):
        if (fault:=self._bad_receipt(arm)) and (self.commitments.get(arm) or self.requested.get(arm)):
            return dict(action='inspect',verified=False,reason=fault['reason'],receipt_error=fault)
        name=self.requested.get(arm)
        observed=self.mem.held(arm)
        h=self.payload(arm)
        transfer=self.transfer(arm)
        if transfer and (transfer['stage']=='unverified' or
                         transfer['stage']=='proposed' and (h or arm in getattr(self,'_unconfirmed_loads',{}))):
            reason=(transfer['reason'] if transfer['stage']=='unverified' else
                    'declare actual placement with place_on, or explicitly revise intent')
            return dict(action='inspect',reason=reason,verified=False,destination=transfer['destination'],
                        payload=h['id'] if h else None,transfer=self._inspect_transfer(arm,transfer),
                        evidence=dict(check=(self.motion_evidence(arm) or {}).get('check',[])))
        if not getattr(self,'commitments',{}).get(arm) and (not name or not h):
            return dict(action='native',reason='uncommitted_payload' if h else
                        'coupling_only' if observed else 'no_declared_placement',
                        payload=h['id'] if h else None,verified=False)
        if method in ('move_to','rotate_wrist'):
            return dict(action='inspect',reason='separate movement from release',verified=False)
        r=self.preview('release',arm=arm)
        ok=r['status']=='aligned'
        return dict(action='allow' if ok else 'inspect',reason=r['reason'],verified=ok,
                    destination=name,payload=h['id'] if h else None,evidence=r)
    def _find_moving_surface(self,arm):
        """One targeted reconstruction after unverified closure and travel.

        Never write this hypothesis into the named geometry or the obstacle
        registry. This avoids inventing a static obstacle attached to the arm.
        """
        proposal=self._late.suggest(self.st,self.frames,arm)
        if not proposal:return
        clock=time.monotonic()
        cam,rc=proposal['camera'],proposal['rc']
        batch=compiler9.compile_scene(self.frames,[(cam,rc)])
        cost=time.monotonic()-clock
        self.spent+=cost
        obj=batch['objects'][0]
        key='probe-'+arm+'-'+str(self.st.step)
        self._late.offer(self.st,self.frames,key,obj)
        self._write(dict(op='surface_probe',step=self.st.step,arm=arm,proposal=proposal,
                     status=obj['status'],receipt=batch['receipt'],seconds=cost,
                     observed=self.motion_evidence(arm),permission=False))

    def motion_evidence(self,arm):
        if arm not in ARMS:raise ValueError('arm')
        if not hasattr(self,'_late') or self.st.terminated or self.st.truncated:return None
        report=self._late.report(arm)
        if not report or report['observed_step']!=self.st.step:return None
        report['permission']=False
        report['check']=report.get('check',[]) if report['state']=='co_moving' else []
        report['action']='inspect_surface' if report['check'] else 'inspect'
        report['reference']='diagnostic patch only; not a world id'
        return report
    def carry_state(self,arm):
        q=self.payload(arm)
        h=self.mem.held(arm)
        clue=self.motion_evidence(arm)
        return dict(held=concise(q) if q else None,coupled=concise(h) if h else None,step=self.st.step,
                    unconfirmed=deepcopy(getattr(self,'_unconfirmed_loads',{}).get(arm)),
                    surface=clue,lift_review=self._lift_review(arm),receipt_error=self._bad_receipt(arm),
                    status='lift_observed' if q else 'coupled_only' if h else 'unknown')
    def after_lift(self,arm,*,carry=None,reconsider=None,inspect=None):
        r=self.carry_state(arm)
        if not any((carry,reconsider,inspect)):return r
        if not all(map(callable,(carry,reconsider,inspect))):raise ValueError('callbacks incomplete')
        if (fault:=self._bad_receipt(arm)):return inspect(dict(r,receipt_error=fault))
        if r['unconfirmed']:return inspect(r)
        if r['held']:
            task=self.transfer(arm)
            if task and (task['stage']=='unverified' or task['source_id']!=r['held']['id']):
                return inspect(dict(r,transfer=task))
            return carry(r)
        if (r.get('surface') or {}).get('state')=='co_moving':return inspect(r)
        if r['lift_review']:
            if r['lift_review'].get('action')=='reconsider':return reconsider(r)
            return inspect(r)
        if any(t.row.get('reason')=='stationary_evidence' and t.row['step']==self.st.step
               and getattr(t,'last_contact_arm',None)==arm for t in self.mem._tracks.values()):
            return reconsider(r)
        return inspect(r)
    def target(self,name,arm,offset):
        q=self.where(name)
        a=self.st.arm(arm)
        if q['xyz'] is None or not self.bindarm(name,arm):return None
        return (arr(q['xyz'])+arr(offset)+arr(a.eef_pos)-arr(a.tcp_pos)).tolist()
    def relation(self,a,b):
        u,v=self.get(a),self.get(b)
        if not u or not v or a in self.failures or b in self.failures:return dict(status='unknown')
        return scene9.relation(u,v)
    def specify(self,role,name,step,arm=None):
        if role=='destination' and arm in ARMS:
            # A named site without a current source is only a proposal.
            # Never silently switch to a different held object when revising it.
            key(name)
            original=self.transfer(arm)
            h=self.payload(arm)
            source=(original or {}).get('source') or (h or {}).get('id')
            if step!=self.st.step or not visible(self.get(name)) or not self.bindarm(name,arm):
                self._invalidate_placement(arm,source,name,'reobserve requested site for this hand')
                return dict(status='reobserve')
            if h:
                try:self.place_on(arm,name,source)
                except ValueError:return dict(status='reobserve')
            elif source or self.commitments.get(arm):
                self._invalidate_placement(arm,source,name,'confirm source before changing destination')
                return dict(status='reobserve')
            else:
                self._remember_transfer(arm,None,name,'proposed','destination only, declare a measured load')
                self.requested[arm]=name
            return self.where(name)
        if step!=self.st.step or not visible(self.get(name)):return dict(status='reobserve')
        if role=='destination' and arm is None:
            # A target without an owner suggests where to look. Never let
            # it grant permission on both hands, or outlive a cancellation.
            for hand in ARMS:
                if hand not in self.requested:self.goal_hints[hand]=name
        elif role=='source' and arm in ARMS:
            if not self.bindarm(name,arm):return dict(status='reobserve')
            # A direct UID and its aliases refer to the same constrained hand.
            if name not in self.labels:
                ref=self.bind(name,self.get(name)['id'])
                if ref.get('xyz') is None:return dict(status='reobserve')
            self.intent[name]=dict({'role':'object'},**self.intent.get(name,{}))
            self.intent[name]['arm']=arm
        else:return dict(status='unknown')
        return self.where(name)
    def place_on(self,arm,name,load):
        if arm not in ARMS:raise ValueError('arm')
        key(name);key(load)
        h=self.payload(arm)
        q=self.get(load)
        dest=self.get(name)
        if (not h or not q or h['id']!=q['id'] or not visible(dest) or dest['id']==h['id']
                or not self.bindarm(name,arm) or not self.bindarm(load,arm)
                or dest.get('last_seen')!=self.st.step or h.get('last_seen')!=self.st.step):
            reason='reobserve the intended destination and measured payload'
            self._invalidate_placement(arm,load,name,reason)
            raise ValueError(reason)
        self._remember_transfer(arm,load,name,'committed','measured pair, verify geometry before release')
        self.commitments[arm]=(h['id'],dest['id'])
        self.requested[arm]=name
        return self.preview('release',arm=arm)
    def hold(self,arm,name):
        h=self.mem.held(arm)
        if h and self.get(name) and h['id']==self.get(name)['id']:return self.carry_state(arm)
        return dict(status='unknown',reason='check independent motion evidence',held=None)
    def _current_support(self,name,target):
        if not target.get('upper_face') or not visible(target):return None
        d=self.describe(name)
        p=d['locations'].get('upper')
        radius=d.get('limits',{}).get('visible_support_radius_m')
        if (p is None or radius is None or d.get('step')!=self.st.step or
            d.get('version')!=target['version'] or d.get('id')!=target['id'] or
            d.get('state')!='visible'):return None
        return dict(target,upper_face=dict(sample=p,clearance_xy=radius))

    def _cache_seat(self,arm,name,load):
        """Remember only the measured support immediately before a named seat."""
        if not hasattr(self,'_seat_witness'):self._seat_witness={}
        self._seat_witness.pop(arm,None)
        target=self.get(name)
        payload=self.payload(arm)
        if (not payload or not target or payload['id']!=(self.get(load) or {}).get('id')
                or payload['id']==target['id'] or not self.bindarm(name,arm)
                or not self.bindarm(load,arm)):return False
        current=self._current_support(name,target)
        if current is None:return False
        views=self.describe(name)['limits'].get('support_views',[])
        if len(set(views))<2:return False
        w=dict(step=self.st.step,arm=arm,target_id=target['id'],load_id=payload['id'],
               target_version=target['version'],load_version=payload['version'],name=name,load=load,
               center=target['center'],sample=current['upper_face']['sample'],
               radius=current['upper_face']['clearance_xy'],offset=payload['offset'],
               load_center=payload['center'],load_size=payload['size'],views=views)
        self._seat_witness[arm]=deepcopy(w)
        self._write(dict(op='support_before_seat',witness=w,step=self.st.step))
        return True

    def _occluded_seat(self,arm,name,target,h):
        w=getattr(self,'_seat_witness',{}).get(arm)
        report=getattr(self,'_by_arm',{}).get(arm,{})
        # The turn-local fresh flag resets at the next run_program. Tie
        # freshness to the measured motion and exact sensor step instead.
        if (not w or w['arm']!=arm or w['name']!=name
            or w['step']+1!=self.st.step or target['version']!=w['target_version']+1
            or h['version']!=w['load_version']+1 or h['arm']!=arm or not h.get('measured')
            or (h['id'],target['id'])!=(w['load_id'],w['target_id'])
            or (self.get(w['load']) or {}).get('id')!=w['load_id']
            or not self.bindarm(w['load'],arm) or not self.bindarm(name,arm)
            or report.get('step')!=self.st.step or report.get('method')!='move_to'
            or report.get('arm')!=arm or not report.get('executed_steps')
            or not report.get('held') or not report.get('pose_ok')
            or report.get('dispatch','returned')!='returned'
            or not report.get('fresh') or report.get('action')!='continue'
            or any(t.get('last_seen')!=self.st.step for t in (target,h))):return None
        if (np.linalg.norm(arr(target['center'])-arr(w['center']))>target['sigma']
            or np.linalg.norm(arr(h['offset'])-arr(w['offset']))>2*h['sigma']
            or np.linalg.norm(arr(h['size'])-arr(w['load_size']))>2*h['sigma']):return None
        evidence=entity10.check_seat(self,w,target,h)
        self._write(dict(op='verify_occluded_support',step=self.st.step,arm=arm,evidence=evidence))
        if evidence.get('status')!='observed':return None
        radius=min(w['radius'],evidence['radius'])
        if not np.isfinite(radius) or radius<=0:return None
        restored=dict(target,upper_face=dict(sample=w['sample'],clearance_xy=radius))
        return dict(support(h,restored),basis='prior disk with measured load and current visible surround',
                    evidence=evidence)

    def preview(self,operation,*,arm):
        if operation!='release':raise ValueError('expected release')
        if (fault:=self._bad_receipt(arm)):return dict(status='unknown',reason=fault['reason'],receipt_error=fault)
        h=self.payload(arm)
        name=self.requested.get(arm)
        transfer=self.transfer(arm)
        if transfer and transfer['stage']!='committed':
            return dict(status='unknown',reason=transfer['reason'],transfer=transfer)
        if not name and getattr(self,'goal_hints',{}).get(arm):
            return dict(status='unknown',reason='goal hint only, verify load and select destination with place_on')
        target=self.get(name) if name else None
        if not h or not visible(target) or not self.bindarm(name,arm):
            return dict(status='unknown',reason='inspect held object and intended support')
        pair=getattr(self,'commitments',{}).get(arm)
        if pair and pair!=(h['id'],target['id']):
            return dict(status='unknown',reason='placement identity changed')
        current=self._current_support(name,target)
        if current is not None:
            result=support(h,current)
            if result['status']=='aligned':return result
        checked=self._occluded_seat(arm,name,target,h)
        if checked is not None:return checked
        if current is not None:return result
        return dict(status='unknown',reason='remeasure support',check=self.describe(name).get('check',[]))
    def choose_release(self,arm,*,inspect,proceed):
        r=self.preview('release',arm=arm)
        self._write(dict(op='release_decision',arm=arm,step=self.st.step,evidence=r,
                         action='release' if r['status']=='aligned' else 'inspect'))
        return (proceed if r['status']=='aligned' else inspect)(r)
    def describe(self,name):
        return entity10.describe(self,name)
    def understand(self,focus=None,goal=None):
        return entity10.understand(self,focus,goal)
    def _miss_info(self,arm,c,report):
        # Measured miss of a hand-authored, single-site approach. A new
        # target is never inferred from the old residual or a held object.
        name=c['name']
        q=self.get(name)
        if not (report.get('held') is False and report.get('fresh') and
                report.get('reason')=='position_miss' and not report.get('receipt_error') and
                report.get('step')==self.st.step and report.get('arm')==arm and
                report.get('method')=='move_to' and self.st.arm(arm).gripper>=.5 and
                c.get('quat') is None and c['mode']=='measured' and
                not c['load'] and not c['seat'] and c['touch']==[c['id']] and
                not c['local_overlap'] and self.bindarm(name,arm) and
                visible(q) and q['id']==c['id'] and q['step']==q['last_seen']==self.st.step and
                np.array_equal(c.get('selected_anchor'),self.features.get(name,{}).get('anchor'))):
            return None
        sites=decision10._anchor_sites(self,q,self.features.get(name))
        if not sites:return None
        item=dict(arm=arm,step=self.st.step,target=name,site=decision10.site_token(self,name),
                  feature=c['feature'],origin=c['origin'],old_tcp=c['end'],check=sites[:2])
        self.__dict__.setdefault('_missed_site',{})[arm]=deepcopy(item)
        return item

    def correct(self,arm,name,*,offset=(0.,0.,0.),feature='surface',load=None):
        f=getattr(self,'_by_arm',{}).get(arm) or getattr(self,'_feedback',None)
        q=self.where(name)
        def stop(why):
            card=self.describe(name)
            out=dict(status='inspect',reason=why,views=card.get('check',[]))
            hints=self._search(name,arm)
            if hints:out['search']=hints
            return out
        if not f or f['step']!=self.st.step or f['arm']!=arm or self.st.terminated or self.st.truncated:
            return stop('need current feedback for this hand')
        if not self.bindarm(name,arm) or q.get('xyz') is None:
            result=stop('unconfirmed reference')
            if q.get('anchor_review'):result['anchor_review']=self.describe(name).get('anchor_review',q['anchor_review'])
            return result
        if f.get('receipt_error'):return stop(f['receipt_error'])
        issue=getattr(self,'_close_issues',{}).get(arm)
        previous=getattr(self,'_missed_site',{}).get(arm) if issue else None
        if issue and (load or not previous or issue['target']!=name or
                previous['step']!=self.st.step or previous['target']!=name or
                previous['feature']!=feature or previous['site']!=decision10.site_token(self,name)
                or not decision10._anchor_sites(self,self.get(name),self.features.get(name))):
            return stop('inspect and specify a new named approach')
        c=self.plan(arm,name,offset,feature=feature,load=load,approach='keep',
                    touch=[name] if previous else ())
        if previous and not np.array_equal(c.get('origin'),previous['origin']):
            return stop('re-localize the measured contact site')
        if c['status']!='candidate':return stop(c['reason'])
        h=self.payload(arm)
        if h and not load:return stop('specify verified load')
        params=(dict(goal_payload=arr(c['end'])+arr(h['offset']),payload_offset=h['offset'])
                if h else dict(goal_tcp=c['end']))
        next_pose=feedback10.retarget(f,self.st.arm(arm),**params)
        if next_pose['status']!='candidate':return stop(next_pose['reason'])
        proposal=dict(at=name,offset=list(offset),feature=feature,load=load,quat=next_pose['quat'])
        if previous:
            # Retain only the earlier single contact. Do not implicitly
            # transfer a pinch, a second touch or touchdown permission.
            proposal.update(touch=[name],retry_site=deepcopy(previous))
        self._write(dict(op='correction',step=self.st.step,arm=arm,old=f['goal_tcp'],new=next_pose,proposal=proposal))
        return dict(status='candidate',stage=proposal,version=q['version'],step=self.st.step,arm=arm,
                    intent='reapproach' if previous else 'retarget',requires_new_arrival=True)
    def approach(self,source,**kw):
        return decision10.approach(self,source,**kw)
    def preview_plan(self,arm,name,offset,*,feature='anchor',touch=(),load=None,quat=None,
                     seat=False,approach='auto',destination=None):
        # Public preview only. Internal planning and explicit motion stay
        # exact. No repeated prepare -> plan -> prepare recursion.
        result=self.plan(arm,name,offset,feature=feature,touch=touch,load=load,quat=quat,
                         seat=seat,approach=approach,destination=destination)
        if result['status']!='candidate':
            hint=self._retry_hint(name)
            return dict(result,same_site=hint) if hint else result
        if (result['mode']!='measured' or
                feature not in ('anchor','center','upper','surface') or
                touch or load or seat or quat is not None or approach!='auto' or
                destination is not None or result['end'][2]<=result['origin'][2]):return result
        look=decision10.camera_advice(self,name,arm)
        if look is None:return result
        self.__dict__.setdefault('_camera_hints',{})[arm]=(name,deepcopy(look))
        self._write(dict(op='camera_advice',step=self.st.step,target=name,arm=arm,
                         previous=result['end'],feature=feature,alternative=look))
        return dict(look=look,**result)

    def prepare(self,source,destination=None,**kw):
        return decision10.prepare(self,source,destination,**kw)
    def plan(self,arm,name,offset,*,feature='anchor',touch=(),load=None,quat=None,seat=False,approach='auto',destination=None):
        s=self.st
        hand=s.arm(arm)
        start=arr(hand.tcp_pos)
        measured=self.payload(arm)
        q=self.get(name) if name!='tcp' else None
        mode='relative'
        def stop(why):return dict(status='inspect',reason=why,name=name,step=s.step)
        if s.terminated or s.truncated:return stop('terminal')
        if (fault:=self._bad_receipt(arm)):return dict(stop(fault['reason']),receipt_error=fault)
        lift=self._lift_guard(arm,name,offset,quat)
        if lift:return dict(stop(lift['reason']),lift_review=lift)
        if name!='tcp':
            if arm in getattr(self,'_unconfirmed_loads',{}):
                return stop('verify previous load before a named movement')
            if not q or not self.bindarm(name,arm):return stop('unbound target')
            if q.get('step')!=s.step or (visible(q) and q.get('last_seen')!=s.step):
                return stop('target is not current')
            mode='measured'
            if visible(q) and (feature=='anchor' or (feature=='center' and (touch or load))):
                review=decision10.anchor_loss(self,q,self.features.get(name))
                if review:
                    return dict(stop('selected point needs current ray evidence'),anchor_review=review,
                                site_evidence=decision10.site_evidence(self,q,self.features.get(name)))
            if feature in ('surface','end_a','end_b') or (feature=='upper' and visible(q)):
                p=self.describe(name)['locations'].get(feature)
                if p is None:return stop('remeasure requested feature')
                origin=arr(p)
            else:origin=point(q,feature)
            if not visible(q):
                # A descending contact line may continue only when already
                # committed before predicted self occlusion. Never revive a
                # displaced point, allow a new lateral goal, or change owners.
                r=self.lines.get(arm)
                if (not r or q['state']!='occluded' or r['id']!=q['id'] or not r['risk']
                    or name!=r.get('name') or not np.array_equal(r.get('selected_anchor'),self.features.get(name,{}).get('anchor'))
                    or r['step']!=s.step or r.get('version')!=q['version'] or r['feature']!=feature or r['load']
                    or not r['verified'] or name not in touch or quat is not None
                    or hand.gripper<.5 or measured):
                    return stop('new observation required')
                origin=arr(r['origin'])
                before=arr(r['end'])-origin
                after=arr(offset)
                if (np.linalg.norm(before)<1.e-8 or np.linalg.norm(after)>np.linalg.norm(before) or np.dot(before,after)<0
                    or np.linalg.norm(np.cross(before,after))>q['sigma']*np.linalg.norm(before)):
                    return stop('occlusion changes approach line')
                mode='preserved'
            if origin is None:return stop('missing measured feature')
        else:
            if seat or load:return stop('absolute support reference required')
            origin=start
        if load:
            dep=self.get(load)
            if (not dep or not measured or dep['id']!=measured['id'] or dep['id']==q['id']
                or not self.bindarm(load,arm)):return stop('payload identity unconfirmed')
        if seat and (not load or feature!='upper' or name not in touch):return stop('seat requires measured load and upper contact')

        ids=[]
        related={}
        for n in touch:
            a=self.get(n)
            if not a or not self.bindarm(n,arm) or a.get('step')!=s.step or (visible(a) and a.get('last_seen')!=s.step):return stop('unknown contact')
            if measured and a['id']==measured['id']:continue
            if q is None:return stop('contact must be named relative to a measured object')
            if a['id']!=q['id']:
                if name not in touch or measured or load or seat or not visible(q):return stop('unrelated contact')
                match=association10.associate(self.mem,self.frames,q['id'],a['id'])
                if not match['confirmed']:return stop('inspect contact: '+match['reason'])
                related[a['id']]=dict(match['evidence'],versions={q['id']:q['version'],a['id']:a['version']})
                continue
            if a['id'] not in ids:ids.append(a['id'])
        goal=origin+arr(offset)
        if related:
            for ev in related.values():
                common=[p for p,sources in zip(ev['sites'],ev['site_views'],strict=True) if len(sources)==2]
                if not common or np.min(np.linalg.norm(arr(common)-goal,axis=1))>ev['radius_m']:
                    return stop('selected point outside measured common patch')
        task=self.intent.get(name,{}).get('role','object')
        eligible=(mode=='measured' and visible(q) and task in ('object','part')
                  and not (load or measured or self.mem.held(arm) or seat or ids)
                  and not self.lines.get(arm) and feature in ('anchor','upper','center','surface','end_a','end_b'))
        if destination is not None:
            dest=self.get(destination)
            if not (eligible and visible(dest) and dest.get('step')==dest.get('last_seen')==s.step and self.bindarm(destination,arm)
                    and dest['id']!=q['id']):return stop('check source and destination identities')
            if dest.get('upper_face'):
                current=self._current_support(destination,dest)
                if current is None:return stop('remeasure destination surface')
                dest_point=point(current,'upper')
            else:
                if decision10.anchor_loss(self,dest,self.features.get(destination)):
                    return stop('remeasure destination point')
                dest_point=point(dest,'anchor')
        else:dest_point=None
        try:
            quat,orientation=approach10.select(hand,q,origin,goal,explicit=quat,approach=approach,
                                               eligible=eligible,touching=bool(ids))
        except ValueError as exc:return stop(str(exc))
        if (measured or self.mem.held(arm)) and quat is not None and not np.allclose(rotation(quat),rotation(hand.tcp_quat)):
            return stop('rotation requires fresh payload fit')
        if seat:
            if abs(arr(offset)[2])>1.e-8:return stop('seat height determined by visible geometry')
            goal[2]+=poses(measured)[2]/2
            current=self._current_support(name,q)
            if current is None:return stop('remeasure support')
            check=support(dict(measured,center=goal.tolist()),current)
            if check['status']!='aligned':return stop(check['reason'])
        if load:goal=goal-arr(measured['offset'])
        held=None
        if measured:
            held=dict(name=measured['id'],offset=measured['offset'],sigma=measured['sigma'],
                      radius=float(np.linalg.norm(poses(measured))*.5),measured=True)
        proxies={}
        for k,z in self.world().items():
            if visible(z) or z['state'] in ('occluded','held'):
                proxies[k]=dict(xyz=z['center'],sigma=z['sigma'],views=z['views'],role='object',
                    verified=visible(z) and z['status']=='corroborated',
                    radius=float(np.min(poses(z))*.5))
        j=geometry8.judge(start,goal,proxies,ids,held)
        if j['reason']=='invalid_geometry':return stop('invalid geometry')
        # Linear TCP is a ranking proxy. It cannot reject a curved joint
        # trajectory. The native planner checks its actual candidate path.
        risk=mask_risk(self.frames,origin,goal,q['views'],max(q['sigma'],.02)) if visible(q) else []
        if mode=='preserved':risk=list(r['risk'])
        result=dict(status='candidate',mode=mode,step=s.step,name=name,id=q['id'] if q else None,
            orientation=orientation,destination_id=dest['id'] if destination is not None else None,local_overlap=related,
            origin=origin.tolist(),feature=feature,load=load,seat=bool(seat),end=goal.tolist(),
            selected_anchor=deepcopy(self.features.get(name,{}).get('anchor')),
            eef=eef(hand,goal,quat),quat=quat,touch=ids,risk=risk,
            verified=bool(q and q['status']=='corroborated'),judgment=j)
        decision10.orient(self,result,arm,q,orientation,dest_point)
        if result.get('pairs') and self.frames:
            site=decision10.site_evidence(self,q,self.features.get(name))
            result['site_evidence']=site
            for candidate in result['pairs']:
                candidate['view']=visibility10.preview(self,arm,q,result['end'],candidate['quat'],evidence=site)
                candidate['framing']=visibility10.framing(self,arm,q,result['end'],candidate['quat'],evidence=site)
            decision10.set_pose(self,result,arm,0)
        return result
    def route(self,arm,stages,*,commit=True):
        if arm not in ARMS or not isinstance(stages,(list,tuple)) or not stages:raise ValueError('arm and stages required')
        if type(commit)!=bool:raise ValueError('commit must be bool')
        # Only an entered, committed stage may revise intent. A refusal
        # or interruption cannot revive an earlier release authorization.
        pending={}
        prior_reason=getattr(self,'_reason',None)
        counts={'primitive_requests':0,'actions_used':0,'last_requested':None}
        try:
            # The caller may edit the next waypoint in place. Neither
            # the supplied stage nor the returned positions own a record.
            result=self._route(arm,deepcopy(stages),commit,pending,counts)
            result.update(counts,completed_stages=len(result.get('stages',())))
            if (commit and counts['primitive_requests'] and not self.st.terminated and not self.st.truncated
                    and (getattr(self,'_feedback',None) or {}).get('edge_review')):
                edge=self.checkpoint(arm).get('edge_review')
                if edge:result['edge_review']=edge
            if self.st.terminated or self.st.truncated:
                result.update(next='stop',ended=True)
            return deepcopy(result)
        finally:
            if not commit:self._reason=prior_reason
            if counts.get('awaiting_grasp') is not None and not (self.st.terminated or self.st.truncated):
                self._close_problem(arm,counts['awaiting_grasp'],'unconfirmed named approach')
            if pending and not (self.st.terminated or self.st.truncated):
                opened=(self.st.step>pending['step'] and pending['before']<.5<=self.st.arm(arm).gripper)
                if not opened:
                    self._invalidate_placement(arm,pending['source'],pending['destination'],
                                               'delivery incomplete, confirm current load and site')

    def _route(self,arm,stages,commit,pending,counts):
        done=[]
        def count(result):
            counts['primitive_requests']+=1
            n=getattr(result,'actions_used',None)
            if n is None:counts['actions_used']=None
            elif counts['actions_used'] is not None:counts['actions_used']+=int(n)
            return result
        def stop(reason):
            # A previous command (or stage) cannot identify an obstacle
            # for a motion that has never been submitted.
            report=(self.pipe.report(arm) if commit and counts['primitive_requests']>stage_start
                    and hasattr(self.pipe,'report') else {})
            clue=(report.get('conflict') or {}).get('name')
            track=self.get(clue) if clue else None
            ended=self.st.terminated or self.st.truncated
            self._reason=dict(reason=reason,step=self.st.step,report=report,action='stop' if ended else 'inspect',
                    target=clue,site=decision10.site_token(self,clue),
                    check=decision10.views(self,track['anchor']) if track and not ended else [])
            self._write(dict(op='revision_needed',reason=reason,step=self.st.step,arm=arm))
            return dict(completed=False,reason=reason,executed=len(done),stages=done,diagnostic=self._reason)
        for x in stages:
            stage_start=counts['primitive_requests']
            if self.st.terminated or self.st.truncated:return stop('terminal')
            if not isinstance(x,dict):raise ValueError('expected a stage dictionary')
            # A genuinely new look is a new decision. Never let a
            # pre-written route silently repeat an inconclusive lift.
            lift=self._lift_review(arm)
            if done and 'at' in done[-1] and lift and lift['binding']=='named':
                result=stop(lift['reason'])
                self._reason.update(action=lift['action'],lift_review=lift)
                result.update(next=lift['action'],lift_review=lift,do_not_repeat=True)
                return result
            if sum(k in x for k in ('at','close','release'))!=1:raise ValueError('ambiguous stage')
            name=x.get('at',x.get('close',x.get('release')))
            if commit and ('release' in x or ('at' in x and x.get('load'))):
                source=x.get('load')
                if not isinstance(name,str) or (source is not None and not isinstance(source,str)):
                    raise ValueError('expected source and destination labels')
                pending.update(source=source,destination=name,step=self.st.step,before=self.st.arm(arm).gripper)
            named_grasp=bool(commit and 'at' in x and x.get('touch') and not x.get('seat')
                      and not x.get('load') and not self.mem.held(arm) and self.st.arm(arm).gripper>=.5)
            if named_grasp:counts['awaiting_grasp']=name
            if 'close' in x and type(x.get('steps',10))!=int:
                raise ValueError('expected positive integer closing steps')
            steps=int(x.get('steps',25 if 'at' in x else 10))
            if steps<=0:raise ValueError('positive step count required')
            if 'at' not in x:
                if set(x)-{'steps','release','close','load'}:raise ValueError('contact fields')
                if not commit:
                    if 'close' not in x:return stop('contact requires actual observation')
                    option=self._jaw_review(arm,name,steps)
                    return dict(completed=False,preview=option,next=option['action'],
                                reason=option['reason'],executed=0,stages=[])
                last=self.last.get(arm)
                state=self.st
                if 'close' in x and not self._contact(arm,name):
                    # A rejected explicit grasp cannot be retried as an
                    # anonymous closure in the next cell or primitive.
                    if arm not in getattr(self,'_close_issues',{}) and state.arm(arm).gripper>=.5:
                        self._close_problem(arm,name,self._reason['detail'])
                    return dict(completed=False,next='inspect',reason=self._reason['reason'],executed=len(done),
                                stages=done,diagnostic=self._reason)
                q=self.get(name)
                if (not last or not q or last['id']!=q['id'] or last['step']!=state.step or not self.bindarm(name,arm)
                    or q['version']!=last['version'] or q['id'] not in last['touch']):
                    return stop('reach the intended named contact again')
                if 'release' in x:
                    if name!=last.get('name'):return stop('destination label changed')
                    h=self.payload(arm)
                    if (not x.get('load') or last.get('load')!=x['load'] or not last.get('seat') or not h
                        or self.requested.get(arm)!=name or self.get(x['load'])!=h
                        or self.preview('release',arm=arm)['status']!='aligned'):
                        return stop('unconfirmed support or changed load')
                self._feedback=None
                method='release' if 'release' in x else 'set_gripper'
                ret=count(self._r.release(arm,steps=steps) if method=='release'
                          else self._r.set_gripper(arm,0.,steps=steps))
                if self.st.truncated or self.st.terminated:return stop('terminal')
                receipt=self._feedback or {}
                if (receipt.get('receipt_error') or receipt.get('method')!=method
                        or receipt.get('arm')!=arm or receipt.get('step')!=self.st.step
                        or receipt.get('executed_steps')!=getattr(ret,'actions_used',None)
                        or getattr(ret,'stop_reason',None) not in ('completed','native_success')):
                    reason=receipt.get('receipt_error') or 'gripper outcome unconfirmed'
                    if 'close' in x and self.st.arm(arm).gripper>=.5:self._close_problem(arm,name,reason)
                    result=stop(reason)
                    result.update(do_not_repeat=True,next='inspect',confirmed=False)
                    return result
                goal=0. if 'close' in x else 1.
                if not self.st.terminated and (not getattr(ret,'actions_used',None) or ret.actions_used<0
                        or not feedback10.jaw_matches(ret,arm,goal,self.st.arm(arm).gripper)
                        or self.st.step<=state.step
                        or not np.isclose(self.st.arm(arm).gripper,goal,atol=1e-5,rtol=0)):
                    reason='gripper command not confirmed, inspect measured state'
                    if 'close' in x and self.st.arm(arm).gripper>=.5:self._close_problem(arm,name,reason)
                    result=stop(reason)
                    result.update(do_not_repeat=True,next='inspect',confirmed=False)
                    return result
                pending.clear()
                done.append(dict(contact=name,step=state.step,issued=goal,hold_confirmed=False))
                if 'release' in x:
                    observation=self.placement(arm)
                    if observation['status']!='consistent':
                        result=stop('opening issued, placement unverified; do not reissue. Inspect after withdrawal')
                        result.update(placement=observation,do_not_repeat=True)
                        return result
                continue
            if set(x)-{'at','feature','steps','offset','alternatives','touch','load','quat','seat','approach','destination','retry_site'}:
                raise ValueError('unexpected waypoint fields')
            if 'retry_site' in x:
                saved=getattr(self,'_missed_site',{}).get(arm)
                if (not saved or saved!=x['retry_site'] or name!=saved['target'] or
                        saved['step']!=self.st.step or saved['site']!=decision10.site_token(self,name)
                        or x.get('feature')!=saved['feature'] or x.get('touch')!=[name] or
                        x.get('alternatives') or x.get('load') or x.get('seat') or not self.bindarm(name,arm)
                        or not decision10._anchor_sites(self,self.get(name),self.features.get(name))):
                    return stop('expired corrective approach, inspect the current site')
                original=self.correct(arm,name,offset=x['offset'],feature=x['feature'])
                command={k:v for k,v in x.items() if k!='steps'}
                if original.get('stage')!=command:return stop('corrective target needs fresh validation')
            kwargs={k:x[k] for k in ('touch','load','quat','seat','feature','approach','destination') if k in x}
            options=[x.get('offset',[0.,0.,0.]),*x.get('alternatives',[])]
            attempted=[]
            while True:
                decisions=[]
                trials={}
                for delta in options:
                    cand=self.plan(arm,name,delta,**kwargs)
                    cand['delta']=arr(delta).tolist()
                    for idx in range(max(1,len(cand.get('pairs',())))):
                        variant=deepcopy(cand)
                        if 'pairs' in cand:decision10.set_pose(self,variant,arm,idx)
                        if variant['status']=='candidate':
                            cmd=[variant['eef'],variant['quat']]
                            if cmd in attempted or any([v.get('eef'),v.get('quat')]==cmd for v in decisions):continue
                            if variant.get('pairs'):
                                trial=visibility10.failed_key(self,arm,self.get(name),variant['end'],variant['quat'])
                                if visibility10.failed(self,trial):
                                    decisions.append(dict(status='inspect',reason='unchanged failed pose',
                                                          delta=variant['delta'],quat=variant['quat']))
                                    continue
                                trials[len(decisions)]=trial
                            if 'pairs' in cand and not variant['pose_fit']:
                                if idx or kwargs.get('approach')=='top':
                                    decisions.append(dict(status='inspect',reason='unresolved endpoint IK',delta=variant['delta']))
                                    continue
                                variant['fallback']='unresolved IK, native planner required'
                        decisions.append(variant)
                feasible=[i for i,y in enumerate(decisions) if y['status']=='candidate']
                i=min(feasible,key=lambda n:decision10.priority(decisions[n])) if feasible else None
                look=None
                if (i is not None and len(options)==1 and not attempted and x.get('quat') is None
                    and x.get('approach','auto')=='auto' and not x.get('touch') and not x.get('load')
                    and not x.get('seat') and x.get('destination') is None):
                    i,look=decision10.route_view(self,arm,name,decisions,i)
                self._write(dict(op='rehearse',step=self.st.step,arm=arm,options=decisions,
                                 chosen=i,commit=commit,attempted=attempted,route_view=look))
                if i is None:
                    if not commit and decisions and decisions[0].get('anchor_review'):
                        why=self.describe(name).get('anchor_review',decisions[0]['anchor_review'])
                        return dict(completed=False,executed=0,next='inspect',anchor_review=why,
                                    reason=decisions[0]['reason'],preview=decisions[0])
                    result=stop(decisions[0]['reason'] if decisions else 'no distinct option remains')
                    if decisions and decisions[0].get('lift_review'):
                        review=decisions[0]['lift_review']
                        result.update(next=review['action'],lift_review=review,do_not_repeat=True)
                        self._reason.update(action=review['action'],lift_review=review)
                        return result
                    if decisions and decisions[0].get('anchor_review'):
                        why=self.describe(name).get('anchor_review',decisions[0]['anchor_review'])
                        result.update(next='inspect',anchor_review=why)
                        # A projection is only a possible inspection pixel.
                        # It must belong to this site, never the prior conflict.
                        target=self.get(name)
                        part=self.features.get(name)
                        anchor=(part or target)['anchor']
                        self._reason.update(target=name,anchor_review=why,report={},
                                check=decision10.views(self,anchor)[:2],site=decision10.site_token(self,name))
                    return result
                c=decisions[i]
                if not commit:return dict(completed=False,preview=c,executed=0)
                if named_grasp and (review:=self._descent_review(arm,c)):
                    # No attempted motion. Preserve the last arrival and re-check
                    # it from scratch on any later close. Never consume a stage.
                    counts.pop('awaiting_grasp',None)
                    # Sample a stationary alternative now. Never execute it
                    # or read later stages on behalf of a descent request.
                    review['jaw']=self._jaw_review(arm,name,10)
                    self._reason=deepcopy(review)
                    self.__dict__.setdefault('_contact_review',{})[arm]=deepcopy(review)
                    self._write(dict(op='descent_review',arm=arm,step=self.st.step,
                                     withheld=c['end'],review=review))
                    self._collect_checkpoint(arm)
                    return dict(completed=False,next='review_contact',reason=review['reason'],
                                executed=len(done),stages=done,diagnostic=review)
                # A recovery motion is a request to inspect, never a grant
                # to continue a queued transfer with a changed object pose.
                uncertain_before=deepcopy(getattr(self,'_unconfirmed_loads',{}).get(arm))
                before=self.st
                before_step=before.step
                self.touching[arm]=c['touch']
                self.overlap[arm]=deepcopy(c['local_overlap'])
                self.contact_modes[arm]=('seat' if c.get('seat') else 'grasp' if not c['load'] else None) if c['touch'] else None
                try:
                    if c['load']:self.place_on(arm,name,c['load'])
                    if c.get('seat'):
                        if not self._cache_seat(arm,name,c['load']):return stop('inspect support before seating')
                    else:getattr(self,'_seat_witness',{}).pop(arm,None)
                    self._feedback=None
                    counts['last_requested']=dict(arm=arm,name=name,hover_or_site=c['end'],quat=c['quat'])
                    row=self.get(name) if c.get('id') else None
                    band=decision10._contact_radius(self,name,row) if row else None
                    self._active_reference=feedback10.reference(arm,c,band)
                    self._routing=True
                    try:
                        self._active_edge=None
                        if self._active_reference and c['end'][2]>c['origin'][2]:
                            self._active_edge=decision10.edge_probe(self,name,arm)
                        ret=count(self._r.move_to(arm,c['eef'],quat=c.get('quat'),substeps=steps))
                    finally:
                        self._active_reference=None
                        self._routing=False
                        self._active_edge=None
                    if not (ret.planned and ret.reached):getattr(self,'_seat_witness',{}).pop(arm,None)
                except Exception:
                    getattr(self,'_seat_witness',{}).pop(arm,None)
                    raise
                finally:
                    self.touching.pop(arm,None)
                    self.overlap.pop(arm,None)
                    self.contact_modes.pop(arm,None)
                if self.st.truncated or self.st.terminated:return stop('terminal')
                report=getattr(self,'_feedback',None)
                if report and report.get('receipt_error'):
                    return stop(report['receipt_error'])
                if ret.planned and (ret.reached or ret.actions_used):
                    invalid=feedback10.arrival_error(ret,arm,report,before_step,self.st.step)
                    if invalid:return stop(invalid)
                warning=getattr(self,'_unconfirmed_loads',{}).get(arm)
                if uncertain_before and not warning:
                    result=stop('review reacquired load before transfer')
                    result.update(next='inspect',do_not_repeat=True,load=self.carry_state(arm))
                    return result
                if warning:
                    result=stop('verify_hold_state')
                    result.update(next='inspect',do_not_repeat=True,unconfirmed_load=deepcopy(warning))
                    return result
                if report and report.get('reason') in ('named_reference_lost','approach_overrun'):
                    result=stop(report['reason'])
                    result.update(next='inspect',prior_goal=deepcopy(report['approach_check']),
                                  correction=self.correct(arm,name,offset=c['delta'],feature=c['feature']))
                    self._reason.update(target=name,site=decision10.site_token(self,name))
                    self._reason.pop('check',None)
                    return result
                if (named_grasp and ret.planned and ret.actions_used and report and
                        report.get('fresh') and not report.get('pose_ok')):
                    item=self._miss_info(arm,c,report)
                    result=stop('measured approach incomplete: '+report['reason'])
                    result['next']='inspect'
                    result['arrival']=dict(tcp_mm=report.get('tcp_mm'),angle_deg=report.get('angle_deg'),
                                           action=report.get('action'),reason=report['reason'])
                    if item:
                        self._reason.update(target=name,site=item['site'],check=item['check'])
                        result['correction']=dict(status='relocalize',site=deepcopy(item),
                            reason='inspect contact and pass a revised offset to correct before a new named approach')
                    return result
                if (report and report.get('fresh') and not report.get('pose_ok') and not c['touch']
                        and c['id'] and not self.st.terminated and not self.st.truncated):
                    revised=self.correct(arm,name,offset=c['delta'],feature=c['feature'],load=c['load'])
                    result=stop('measure again or use a revised approach')
                    result['correction']=revised
                    return result
                if (ret.planned and ret.reached and report and not self.st.terminated and
                    (report.get('action')!='continue' or report.get('arm')!=arm or report.get('step')!=self.st.step
                     or not report['pose_ok'] or not report['fresh'])):
                    return stop('verify measured endpoint: '+report['reason'])
                if ret.planned and ret.reached:
                    if not self.st.terminated and (not report or report.get('method')!='move_to' or
                            not report.get('executed_steps') or report.get('executed_steps')!=ret.actions_used):
                        return stop('no measured endpoint')
                    if x.get('destination') and c.get('id') and c.get('destination_id'):
                        old=self.transfer(arm)
                        if not old or old['stage']=='proposed':
                            src,dst=self.get(name),self.get(x['destination'])
                            if (src and dst and (src['id'],dst['id'])==(c['id'],c['destination_id'])):
                                self._remember_transfer(arm,name,x['destination'],'proposed',
                                                        'nominal hover only, verify after grasp')
                    pending.clear()
                    done.append(dict(at=name,mode=c['mode'],choice=i,end=c['end'],quat=c['quat'],retries=len(attempted)))
                    self._reason=dict(action='arrived',selection=decision10.compact(c),retries=len(attempted),
                                      step=self.st.step,site=decision10.site_token(self,name),target=name)
                    if c.get('pairs') and self.frames and not (self.st.terminated or self.st.truncated):
                        target=self.get(name)
                        review=decision10.current_view(self,arm,target,c['id'],name=name)
                        if target and c['id']==target['id']:
                            visibility10.remember(self,arm,target,c.get('view',{}).get('eye_before'),review=review)
                        done[-1]['observation']=review
                        self._reason['observation']=review
                        self._remember_view(arm,name,review)
                        self._write(dict(op='verify_view',arm=arm,step=self.st.step,source_id=c['id'],result=review))
                    self.lines.pop(arm,None)
                    if c['id'] and not (self.st.terminated or self.st.truncated):
                        q=self.get(name)
                        if not q or q['id']!=c['id'] or not self.bindarm(name,arm):
                            return stop('endpoint reached but identity changed')
                        if q.get('step')!=self.st.step or (visible(q) and q.get('last_seen')!=self.st.step):
                            return stop('endpoint reached but target measurement is stale')
                        if not visible(q):
                            done[-1]['target_state']=q['state']
                            if not c['touch'] or q['state']!='occluded':
                                return stop('endpoint reached, reobserve target')
                        c.update(version=q['version'],step=self.st.step)
                        self.last[arm]=c
                        if c['touch']:
                            self.lines[arm]=c
                            if (named_grasp and visible(q) and q.get('step')==q.get('last_seen')==self.st.step
                                    and c['id'] in c['touch']):
                                counts.pop('awaiting_grasp',None)
                                getattr(self,'_missed_site',{}).pop(arm,None)
                                getattr(self,'_close_issues',{}).pop(arm,None)
                    break
                info=self.pipe.report(arm)
                if not ret.planned:
                    visibility10.note_failure(self,arm,trials.get(i),info,ret.actions_used)
                if (ret.planned or ret.actions_used or len(feasible)<=1 or self.st.terminated or self.st.truncated
                    or info.get('reason') not in ('planner_failed','scene_blocked') or info.get('executed')!=0
                    or not all(np.allclose(getattr(self.st.arm(h),k),getattr(before.arm(h),k),rtol=0,atol=1.e-6)
                         for h in ARMS for k in ('tcp_pos','tcp_quat','gripper'))
                    or (name!='tcp' and (not visible(self.get(name)) or self.get(name)['id']!=c['id']))
                    or getattr(self,'_fresh',False)
                    or (destination:=x.get('destination')) is not None and
                       (not visible(self.get(destination)) or self.get(destination)['id']!=c['destination_id'])):
                    return stop(info.get('reason','inspect current pose and plan'))
                attempted.append([c['eef'],c['quat']])
                self._write(dict(op='retry',reason=info,step=self.st.step,remaining=len(feasible)-1))
                self.pipe.blocked=None
        result=dict(completed=True,executed=len(done),stages=done)
        lift=self._lift_review(arm)
        if lift:result.update(next=lift['action'],lift_review=lift)
        if done and 'observation' in done[-1]:
            result['next']=done[-1]['observation'].get('next','inspect')
        return result

def support(h,q):
    top=q.get('upper_face')
    if not top or not visible(q):return dict(status='unknown',reason='no measured upper face')
    delta=arr(h['center'])-arr(top['sample'])
    delta[2]-=poses(h)[2]/2
    room=float(top.get('clearance_xy',0.))-np.linalg.norm(delta[:2])-np.linalg.norm(poses(h)[:2])/2
    eps=float(h['sigma']+q['sigma'])
    fits=bool(room>eps and abs(delta[2])<=eps and poses(h)[2]>2*h['sigma'])
    return dict(status='aligned' if fits else 'unknown',reason='partial footprint' if fits else 'inspect support',
                residual=delta.tolist(),margin_xy=float(room),scale=eps)

class API:
    def __init__(self,m):
        from functools import wraps
        def snapshot(fn):
            @wraps(fn)
            def read(*args,**kwargs):
                return deepcopy(fn(*args,**kwargs))
            return read
        for k in ('help','advance_line','describe','understand','review_move','correct','prepare','approach','world','bind','rebind','where','build','observe','remeasure','specify','motion_evidence','checkpoint','carry_state','hold','after_lift',
                  'target','relation','plan','route','place_on','transfer','cancel_contact','cancel_placement','preview','placement','choose_release','replan','last_plan'):
            # Callbacks can return arbitrary native handles. Their reports
            # are already detached before calling the policy.
            method=m.preview_plan if k=='plan' else m.observed_world if k=='world' else getattr(m,k)
            setattr(self,k,method if k in ('replan','choose_release','after_lift') else snapshot(method))
        self.add=self.observe
        self.object=self.resolve=self.relocate=self.where

def toolkit(original,log,*,audit=True,interrupt=False):
    if not audit or interrupt:raise ValueError('invalid deployment')
    worlds=[]
    class Tool(original):
        def __init__(self,robo,*a,**kw):
            super().__init__(robo,*a,**kw)
            if worlds or self.arm!='program':raise RuntimeError('one program tool per session')
            self._scene=m=Store(robo,log)
            self.pipeline=m.pipe
            worlds.append(m)
            robo.scene=self._globals['scene']=self._builtins['scene']=API(m)
        @staticmethod
        def initial_prompt(images):
            return '\n'+worlds[0].seed(images)+'\n'
        def _run_program(self,args):
            from pyrualean.arms import MAX_TEXT_CHARS
            m=self._scene
            m._program+=1
            m._camera_hints={}
            start=m.spent
            st0=m.st.step
            prior={u:v['state'] for u,v in m.world().items()}
            m._reason=None
            m._fresh=False
            m._feedback=None
            m._revisions=[]
            m._first_warning={}
            out=super()._run_program(args)
            if not (m.st.terminated or m.st.truncated):
                delta=decision10.feedback(m,prior,m._fresh)
                f=m._feedback or {}
                if f.get('arm') in ARMS and f.get('step')==m.st.step:
                    f=feedback10.control_report(f,m.checkpoint(f['arm']))
                if m._revisions:delta['recheck']=m._revisions
                if f.get('edge_review') and (current:=m.checkpoint(f['arm']).get('edge_review')):
                    delta['edge_review']=current
                delta['positions']={n:m.where(n)['xyz'] for n in m.labels}
                delta['motion']={k:f[k] for k in ('arm','step','action','reason','endpoint','pose_ok','held','tcp_mm','angle_deg','executed_steps','dispatch') if k in f}
                named={n:m.where(n)['xyz'] for n in m.labels}
                hints={a:(z['stage'],z['source'],z['destination']) for a,z in delta['intents'].items()}
                coupled={a:(v['state'],v.get('id'),v['action']) for a,v in delta['surface_motion'].items()}
                compact=dict(step=m.st.step,surface_motion=coupled,intents=hints,positions=named,hands=delta['hands'],fresh=delta['fresh_frame'],
                             inspect_pixels=delta['inspect_pixels'],
                             alerts=delta['alerts'],placements=delta['placements'],reason=f.get('reason'),decision=(delta['last_decision'] or {}).get('reason'))
                if delta.get('search'):compact['search']=delta['search']
                reviews={k:v['anchor_review'] for k,v in delta['objects'].items() if v.get('anchor_review')}
                if reviews:compact['anchor_review']=reviews
                mode='none'
                urgent=dict(step=m.st.step,surface_motion=coupled,intents=hints,alerts=delta['alerts'],decision=compact['decision'],
                            placements={a:(p['action'],p.get('fresh',True),p.get('observed_step')) for a,p in delta['placements'].items()},refresh='w.understand()')
                # Preserve the exact native payload and its budget. Put small
                # time-critical information first when the full report fits
                # only on the host and might be shortened by the client.
                brief={a:m.checkpoint(a) for a in ARMS}
                brief={a:c for a,c in brief.items() if c['action']!='continue'}
                signal=dict(step=m.st.step,current=brief,first_in_program=m._first_warning)
                if brief or m._first_warning:
                    for z in (delta,compact,urgent):z['checkpoint']=signal
                fallback=dict(step=m.st.step,current=brief,first_in_program=m._first_warning,
                              refresh='w.understand()')
                mode='none'
                original=out.result
                def encode(payload):
                    return json.dumps(payload,indent=2,default=str,ensure_ascii=False)
                native_chars=len(encode(original))
                # PyRUA trims the MIDDLE of long stdout. A pre-motion
                # suggestion may have disappeared despite ordering it first.
                # Recompute before exporting. Never echo a stale token.
                pending={}
                if st0==m.st.step and not out.result.get('exception'):
                    for side,(name,advice) in m._camera_hints.items():
                        token=advice['proposal']
                        if token in original.get('stdout','')[:8000]:continue
                        if decision10.camera_advice(m,name,side)==advice:
                            pending[side]=dict(label=name,**advice)
                if reviews:
                    for z in (urgent,fallback):
                        z['check_points']={k:v['next'] for k,v in reviews.items()}
                if pending:
                    for z in (delta,compact,urgent,fallback):z['optional_look']=pending
                repairs={}
                if st0==m.st.step and not out.result.get('exception'):
                    repairs={n:h for n in getattr(m,'_repairs',{}) if (h:=m._retry_hint(n)) and
                             h['proposal'] not in original.get('stdout','')[:8000]}
                if repairs:
                    for z in (delta,compact,urgent,fallback):z['same_site']=repairs
                # Send the richest report that fits while limiting extra
                # text in long cells. Never truncate the original response.
                for key,payload in [('scene_update',delta),('scene_delta',compact),('scene_attention',urgent),
                                    ('scene_check',fallback)]:
                    if key in original:continue
                    value=clean(payload)
                    # A compact warning precedes large ledger arrays.
                    content={key:value,**original} if (brief or m._first_warning or pending or repairs or reviews) else {**original,key:value}
                    text=encode(content)
                    if len(text)>MAX_TEXT_CHARS:continue
                    if key!='scene_check' and len(text.encode('utf-8'))>10000:continue
                    out.result=content
                    mode=key
                    break
                m._write(dict(op='scene_delivery',step=m.st.step,included=mode!='none',mode=mode,changed_from=st0,
                              native_chars=native_chars,output_chars=len(encode(out.result)),
                              first_in_program=m._first_warning,current=brief,observed_change=m._fresh))
            m._write(dict(op='scene_time',step=m.st.step,seconds=m.spent-start))
            return out
    return Tool
