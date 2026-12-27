"""RoboTwin adapter. Only public robot observations, no simulator or episode files."""
from pathlib import Path
import json,time,subprocess,inspect,hashlib
from collections import Counter
from functools import wraps
from contextlib import contextmanager
import numpy as np

from .clip import visible
J=Path(__file__).resolve().parents[1]
from tools.world import evaluate_payload
PERMIT=frozenset(json.loads((J/'tools/permit.json').read_text()))
GUIDE="""
Use the scene in run(robo) before moving. Pixel pairs everywhere below are [row,col], as in robo.sample_world_xyz. XYZ is metres in the world frame. Use current imagery to identify the requested objects, functional parts and destination, including lookalikes. A visible patch can be hardware, background, part of one object, or multiple objects. Never aim at the centre of a patch just because it exists. A wall is not an opening.
scene.world() gives a copy of the Python snapshot below only at step 0. Each patch reports a head pixel rc, colour there (rgb), a local colour hint (tone_stable flags strong local agreement away from colour boundaries), a surface xyz, a half-open head bbox_rc, visible_span_m along world axes (not full object size), local 3-pixel scale and view support. Confirm identity visually.
Inside the same control program:
    def plan(src_rc, dst_rc, arm, clearance, source_id, destination_id, tone=None, others=()):
        scene.observe("destination", dst_rc, parent=destination_id)
        scene.observe("grasp_site", src_rc, arm=arm, parent=source_id, goal="destination",
                           transfer=True, expected_tone=tone, alternatives=others)
        part=scene.object(source_id)["parts"].get("grasp_site")
        if not part or part["stale"] or part["branch"]!="approach":
            return None
        rel=part["relation"]
        if not rel or not rel["available"]:
            return None
        return scene.target("grasp_site",arm,[0,0,clearance])
scene.object(name) returns a current snapshot. Check each part's step, stale flag, xyz, views and scale_m. A parent may have no measured point even when a part does. visible_span_m covers only a matched initial patch. Unknown pose or size_m is None. A name is a hypothesis. For a clearly coloured local part use expected_tone (red/orange/yellow/green/cyan/blue/violet/pink) and optional alternatives=[...] of plausible same-role points in that camera. Only a unique colour match against clear negatives can be reselected. Check grounding and visually confirm the chosen part. Skip tone for neutral or uncertain colours. Choose semantic names; pass head rc, a step-0 reference such as "R1", or a pixel with camera="left_wrist" etc. Optional witnesses={"right_wrist":[row,col]} must see the SAME point. Declare a rigid group only for points known to move together via parent="body", rigid=True. For transfers between objects first visually distinguish their identities. Pass parent IDs for both and transfer=True on the source. For points expected on/above the dominant horizontal plane, use above_plane=True only if you have confirmed that support. Bind a destination before its dependents. scene.relation(a,b) returns current b-a displacement, not a safe placement.
scene.target returns an EEF xyz or None for a desired TCP at the surface plus offset, same wrist orientation. Before moving check clearance, reach and path. After each primitive q=scene.resolve(name) checks new evidence. For displaced targets try scene.relocate(name) or observe again from a current image. Rebind dependents if their goal changed. Only q["branch"]=="carry" offers q["targetEEF"] under fixed orientation and no slip. Verify support before release. Use q["reason"] to choose alternatives in the same run. scene.choose(name, approach=f, carry=g, inspect=h, recover=i, rebind=j) calls the matching function with q. render refreshes the same view. Never repeat it expecting a new viewpoint. Use native observation and action APIs when the scene lacks evidence. Respect native stop and finish.
"""
CAMERAS=('head','left_wrist','right_wrist')
ARMS=('left','right')
def arr(v):
 x=np.asarray(v,dtype=float)
 if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('finite xyz required')
 return x
def rotation(q):
 q=np.asarray(q,dtype=float);n=np.linalg.norm(q)
 if q.shape!=(4,) or not np.isfinite(n) or n==0:raise ValueError('bad orientation')
 w,x,y,z=q/n
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def transform(old,new,p):
 return arr(new.tcp_pos)+rotation(new.tcp_quat)@rotation(old.tcp_quat).T@(p-arr(old.tcp_pos))
def _checked(reply):
 # Derive key again from the returned facts. Lean proves only the Boolean decision rule.
 e=reply['evidence']; bits=[e[k] for k in ('fresh','live','clean','fixed','carried','closer','towardGoal','stableGrip','clear')]
 if not all(type(q) is bool for q in bits):raise ValueError('bad predicate')
 key=sum(int(x)<<i for i,x in enumerate(bits))
 if key!=reply['key'] or reply['allow'] is not (key in PERMIT):raise ValueError('Lean table disagreement')
 return reply
def sample(uv,frame):
 xyz,rgb,K,E=frame
 xy=np.asarray(uv,dtype=float)
 if xy.shape!=(2,) or not np.isfinite(xy).all():return None
 u,v=np.rint(xy).astype(int);h,w=xyz.shape[:2]
 if u<0 or v<0 or u>=w or v>=h:return None
 p=xyz[v,u].astype(float)
 if not np.isfinite(p).all() or not np.any(p):return None
 f=E@np.r_[p,1.];im=K@f
 if not visible(f[2],0) or np.linalg.norm(im[:2]/im[2]-[u,v],ord=np.inf)>1.5:return None
 # Use a local depth-consistent patch. Uncertainty grows with pixel footprint.
 s=float(3*f[2]/min(K[0,0],K[1,1]))
 roi=np.s_[max(0,v-1):v+2,max(0,u-1):u+2]
 valid=np.linalg.norm(xyz[roi]-p,axis=-1)<=s
 if valid.sum()*2<valid.size:return None
 colors=rgb[roi][valid].astype(float)
 center=np.median(colors,axis=0)
 return p,center,s,float(max(1.,np.quantile(np.linalg.norm(colors-center,axis=1),.9)))
def measure(pt,view,template,sigma,noise):
 xyz,rgb,k,e=view;h,w=xyz.shape[:2]
 z=e@np.r_[pt,1.]
 if not visible(z[2],max(sigma,3*z[2]/min(k[0,0],k[1,1]))):return {}
 u,v=map(int,np.rint((k@z)[:2]/z[2]))
 if not (0<=u<w and 0<=v<h):return {}
 patch=np.s_[max(0,v-1):v+2,max(0,u-1):u+2]
 valid=np.isfinite(xyz[patch]).all(axis=2)&np.any(xyz[patch],axis=2)&visible(xyz[patch]@e[2,:3]+e[2,3],0)
 if valid.sum()*2<valid.size:return {}
 depths=(xyz[patch][valid]-pt)@e[2,:3]
 color=np.linalg.norm(rgb[patch][valid].astype(float)-template,axis=1)
 # Intensity changes across cameras may reject a match, never prove it.
 return dict(samples=np.c_[depths,color].tolist(),sigma=max(sigma,float(3*z[2]/min(k[0,0],k[1,1]))),chroma=noise+float(np.linalg.norm(template))*.15)
def _digest(data):
 return hashlib.sha256(data).hexdigest()

def _canonical(data):
 return json.dumps(data,allow_nan=False,separators=(',',':'),sort_keys=True).encode()

def _surface_candidates(views,regions=None):
 """Suggest compact off-plane surfaces. A component need not be an object.

 Use the dominant horizontal depth mode as a reference, not a hard-coded
 workspace. A marker can denote robot hardware or background. Reject
 depth discontinuities and points failing head reprojection.
 """
 import cv2
 xyz,_,K,E=views['head']
 ok=np.isfinite(xyz).all(axis=-1)&np.any(xyz,axis=-1)
 z=xyz[...,2]
 if not ok.any():return None,[]
 d=xyz[ok]@E[2,:3]+E[2,3]
 if not np.any(d>0):return None,[]
 footprint=float(np.median(d[d>0])/min(K[0,0],K[1,1]))
 bins,count=np.unique(np.rint(z[ok]/footprint),return_counts=True)
 central=float(bins[count.argmax()])*footprint
 support=ok & (np.abs(z-central)<=1.5*footprint)
 if support.sum()<ok.sum()/4:return None,[]
 plane=float(np.median(z[support]))
 support_hull=cv2.convexHull(np.ascontiguousarray(xyz[support,:2],dtype=np.float32))
 if len(support_hull)<3:return None,[]
 # Absolute offset allows for the dominant surface being behind a patch.
 # Neighbours separated by a depth jump are different surfaces even when
 # their silhouettes touch. Only the marker, not the whole silhouette, must
 # be inside the view. No assumption that all surfaces sit above the plane.
 kernel=np.ones((3,3),np.uint8)
 depth=np.where(ok,xyz@E[2,:3]+E[2,3],0.)
 spread=cv2.dilate(depth,kernel)-cv2.erode(depth,kernel)
 interior=(spread<9*footprint) & (depth>0)
 mask=(ok & interior & (np.abs(z-plane)>3*footprint)).astype(np.uint8)
 n,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
 order=sorted(range(1,n),key=lambda j:(-int(stats[j,4]),int(stats[j,1]),int(stats[j,0])))
 items=[]
 for j in order:
  x,y,w,h,area=map(int,stats[j])
  if area<9:break
  if w>=mask.shape[1] or h>=mask.shape[0]:continue
  hull=(labels[y:y+h,x:x+w]==j).astype(np.uint8)
  distance=cv2.distanceTransform(np.pad(hull,1),cv2.DIST_L2,5)[1:-1,1:-1]
  v,u=np.unravel_index(int(distance.argmax()),distance.shape)
  if distance[v,u]<2:continue
  uv=[int(u+x),int(v+y)]
  hit=sample(uv,views['head'])
  if hit is None:continue
  p,c,sigma,noise=hit
  if cv2.pointPolygonTest(support_hull,tuple(p[:2]),True)<=sigma:continue
  # Prefer interior surfaces above a visible tabletop, but do not assume
  # the dominant plane is the tabletop if we see only nearer depths.
  if min(u+x,v+y,mask.shape[0]-v-y-1,mask.shape[1]-u-x-1)<3:continue
  rays=[measure(p,views[key],c,sigma,noise) for key in CAMERAS]
  if regions is not None:
   coords=xyz[y:y+h,x:x+w][hull.astype(bool)]
   desc=_tone_evidence(uv,views['head'],None)
   regions[tuple(uv)]=dict(tone=desc['tone'],stable=desc['verdict']=='match',span=np.ptp(coords,axis=0).round(6).tolist())
  items.append(dict(uv=uv,xyz=p.tolist(),sigma=sigma,views=rays,extent=[x,y,w,h]))
  if len(items)==18:break
 return plane,sorted(items,key=lambda c:c["xyz"][2]<plane)

def _patches(views,refs,plane,regions):
 """Serialize evidence as a Python literal. Do not execute model text here."""
 world=dict(step=0,plane_z_m=None if plane is None else round(plane,5),patches={})
 for name,ref in refs.items():
  u,v=ref["uv"]
  x,y,w,h=ref["extent"]
  props=regions[(u,v)]
  world["patches"][name]=dict(rc=[v,u],rgb=views['head'][1][v,u].tolist(),
    tone=props['tone'],tone_stable=props['stable'],xyz=list(ref['xyz']),bbox_rc=[y,x,y+h,x+w],
    visible_span_m=props['span'],scale_m=ref['sigma'],views=dict(zip(CAMERAS,ref['votes'])))
 return world

def _world_code(world):
 # Exactly the same values in the model's source and live snapshot.
 # Emit only measured primitives. Explicitly quote strings and omit host paths.
 lines=["world = dict(step=0, plane_z_m="+repr(world['plane_z_m'])+", patches={"]
 for k,r in world['patches'].items():
  lines.append("  "+repr(k)+":dict("+",".join(n+"="+repr(x) for n,x in r.items())+"),")
 lines.append("})")
 return "\n"+"\n".join(lines)+"\n"

def _tone(rgb):
 # Descriptive hue of a measured neighbourhood, never a semantic class.
 import colorsys
 r,g,b=(np.asarray(rgb,dtype=float)/255.).tolist()
 h,s,v=colorsys.rgb_to_hsv(r,g,b)
 if v<.18:return 'dark'
 if s<.2:return 'light-neutral' if v>.7 else 'neutral'
 return ('red','orange','yellow','green','cyan','blue','violet','pink','red')[
    sum(h*360>=k for k in (16,44,71,163,191,248,285,339))]

def _tone_evidence(uv,view,expected):
 """Test local colour consistency, never treat this score as an identity."""
 import colorsys
 hit=sample(uv,view)
 if hit is None:return dict(tone=None,verdict='unknown')
 p,col,scale,_=hit
 tone=_tone(col)
 x,y=map(int,uv)
 box=np.s_[max(0,y-1):y+2,max(0,x-1):x+2]
 xyz,rgb=view[0][box],view[1][box]
 colors=rgb[np.linalg.norm(xyz-p,axis=-1)<=scale]
 # Keep uncertain boundaries out of the decision without counting the
 # same visual variation twice. Ask for a stable hue bin across raw
 # chromatic pixels. A neighbouring hue alone cannot refute the target.
 circle=('red','orange','yellow','green','cyan','blue','violet','pink')
 def reliable(c):
  _,s,v=colorsys.rgb_to_hsv(*(np.asarray(c,float)/255))
  return s>=.40 and v>=.24
 count=sum(int(reliable(c) and _tone(c)==tone) for c in colors)
 verdict='unknown'
 if reliable(col) and count*3>=2*len(colors) and tone in circle:
  # The median of RGB channels can invent a colour not present in
  # the patch. Aggregate hue on the circle, using reliable samples
  # in the majority bin. Red straddles zero degrees.
  hues=[colorsys.rgb_to_hsv(*(c/255.))[0]*360 for c in colors if reliable(c) and _tone(c)==tone]
  origin=hues[0]
  h=(origin+float(np.median([(a-origin+180)%360-180 for a in hues])))%360
  if expected is None or tone==expected:
   if min(abs(h-b) for b in (16,44,71,163,191,248,285,339))>=3:verdict='match'
  else:
   distance=abs(circle.index(tone)-circle.index(expected))
   if min(distance,len(circle)-distance)>1:verdict='mismatch'
 return dict(tone=tone,verdict=verdict,n=len(colors),consistent=count)

def initial_geometry(frames):
 """Deterministic geometry from three public world maps, RGB and calibration.

 No environment, task card or file paths are arguments. Camera order and
 numeric encodings are fixed for independent replay on decoded artifacts.
 """
 if set(frames)!=set(CAMERAS):raise ValueError('three named cameras required')
 views={};digests={}
 for cam in CAMERAS:
  w,rgb,k,e=frames[cam]
  w=np.ascontiguousarray(w,dtype='<f8')
  rgb=np.ascontiguousarray(rgb)
  k=np.ascontiguousarray(k,dtype='<f8')
  e=np.ascontiguousarray(e,dtype='<f8')
  if (rgb.dtype!=np.uint8 or rgb.shape!=w.shape or rgb.ndim!=3 or rgb.shape[-1]!=3
      or k.shape!=(3,3) or e.shape!=(3,4) or not np.isfinite(e).all()
      or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0):
   raise ValueError('invalid public camera frame')
  views[cam]=w,rgb,k,e
  digests[cam]=dict(world_sha256=_digest(w.tobytes()),rgb_sha256=_digest(rgb.tobytes()),
                    K_sha256=_digest(k.tobytes()),E_sha256=_digest(e.tobytes()))
 regions={}
 plane,items=_surface_candidates(views,regions)
 h,w=views[CAMERAS[0]][0].shape[:2]
 data=dict(initial=True,step=0,plane=plane,candidates=items,size=[w,h])
 output=evaluate_payload(data)
 refs=output['refs']
 world=_patches(views,refs,plane,regions)
 suffix=_world_code(world)
 return dict(suffix=suffix,world=world,refs=refs,frames=digests,input_sha256=_digest(_canonical(data)),
             output_sha256=_digest(_canonical(output)),suffix_sha256=_digest(suffix.encode()),
             rejected=output['rejected'],candidates=len(items),plane=plane)

def _timed(category):
 """Charge each interval to the innermost layer only."""
 def decorate(fn):
  @wraps(fn)
  def invoke(self,*a,**kw):
   with self._timing(category):return fn(self,*a,**kw)
  return invoke
 return decorate

class Scene:
 def __init__(self,robo,log):
  self._r=robo;self._log=Path(log);self._cache={};self._epoch=None;self._prior=(None,{})
  self._parts={};self._chosen=None;self._branch_id=0;self._observed=None;self._motion_id=0;self._target_id=0;self._pending=None;self._state_cache=None;self._turn=False
  self._initial_refs=None;self._world=None
  self._program=0;self._start_ns=None;self._layer=None;self._times=Counter();self._seq=0
 @contextmanager
 def _timing(self,category):
  if not self._turn:
   yield
   return
  outer=self._layer
  start=time.perf_counter_ns()
  if outer is not None:self._times[outer]+=start-self._start_ns
  self._start_ns=start;self._layer=category
  try:yield
  finally:
   end=time.perf_counter_ns()
   self._times[category]+=end-self._start_ns
   self._start_ns=end;self._layer=outer
 def _initial_prompt(self,images):
  """Called only by the integration before the first native program."""
  if self._program!=0 or self._seq!=0 or self._motion_id!=0 or self._initial_refs is not None:
   raise RuntimeError('initial scene must be prepared once before any program')
  start=time.perf_counter_ns()
  import io
  from PIL import Image
  if set(images)!=set(CAMERAS):raise ValueError('incomplete card images')
  frames={};cards={}
  for camera in CAMERAS:
   # Only the public initial camera calls. No read of score or simulator state.
   raw=Path(images[camera]).read_bytes()
   cards[camera]=_digest(raw)
   frame=self._view(0,camera)
   with Image.open(io.BytesIO(raw)) as im:
    if not np.array_equal(np.asarray(im.convert('RGB')),frame[1]):
     raise ValueError('initial image and public frame disagree: '+camera)
   frames[camera]=frame
  result=initial_geometry(frames)
  suffix=result.pop('suffix')
  self._initial_refs=result['refs'];self._world=result['world']
  end=time.perf_counter_ns()
  self._write(dict(op='initial_scene',step=0,motion_id=0,start_ns=start,end_ns=end,elapsed_ns=end-start,
                   card_sha256=cards,**result))
  return suffix
 def _evaluate(self,data,names):
  # Input order is the per-part result order. Hash includes camera votes,
  # previous views, hand and goal hypotheses but no unrelated task metadata.
  encoded=json.dumps(data,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
  with self._timing('world_python'):
   reply=evaluate_payload(data)
  self._write(dict(op='world_eval',names=names,input_sha256=hashlib.sha256(encoded).hexdigest(),
                   step=self._epoch,motion_id=self._motion_id))
  return reply
 @_timed('state')
 def _read(self):
  # RPent records a new state only on its stateful operations. Cache only
  # inside a native program or cell where every public motion is observed.
  # Outside that scope the caller can advance the robot independently.
  if not self._turn:return self._r.state()
  if self._state_cache is None:self._state_cache=self._r.state()
  return self._state_cache
 @_timed('views')
 def _view(self,k,name):
  if k!=self._epoch:
   self._prior=(self._epoch,self._cache)
   self._cache={};self._epoch=k
  if name not in self._cache:
   m=self._r.camera_meta(name,step=k)
   E=np.asarray(m['extrinsic_cv'],float)[:3];K=np.asarray(m['intrinsic_K'],float)
   xyz=self._r.world_map(name,step=k);rgb=self._r.image(name,step=k)
   if xyz.shape!=rgb.shape or xyz.shape[-1]!=3 or K.shape!=(3,3) or E.shape!=(3,4) or not np.isfinite(E).all() or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError('camera data mismatch')
   self._cache[name]=(xyz,rgb,K,E)
  return self._cache[name]
 @_timed('scene_python')
 def world(self):
  """The task-blind initial Python scene, detached. Never serve stale references."""
  now=self._read()
  if self._ended(now) or now.step!=0 or self._world is None:return None
  self._write(dict(op='world',step=now.step))
  return json.loads(json.dumps(self._world,allow_nan=False))
 @_timed('scene_python')
 def observe(self,name,rc,camera='head',witnesses=None,*,expected_tone=None,alternatives=(),**kw):
  """Bind live evidence to an author hypothesis, optionally checking a local hue."""
  def pixel(p):
   pair=np.asarray(p)
   if pair.shape!=(2,) or not np.issubdtype(pair.dtype,np.integer):
    raise ValueError('expected integer [row,col]')
   return [int(pair[1]),int(pair[0])]
  if camera not in CAMERAS:raise ValueError('unknown camera')
  if witnesses is not None:
   if not isinstance(witnesses,dict) or not set(witnesses)<=set(CAMERAS):
    raise ValueError('expected camera -> [row,col]')
   witnesses={cam:pixel(p) for cam,p in witnesses.items()}
  if not isinstance(alternatives,(tuple,list)):raise ValueError('list of surface candidates required')
  if expected_tone is None:
   if alternatives:raise ValueError('include expected_tone to compare candidates')
   return self.bind(name,rc if isinstance(rc,str) else pixel(rc),camera=camera,witnesses=witnesses,**kw)
  if expected_tone not in ('red','orange','yellow','green','cyan','blue','violet','pink'):
   raise ValueError('expected a supported chromatic tone')
  now=self._read()
  if self._ended(now):return self._empty(name,now,'stop','native_end')
  choices=[]
  for item in (rc,*alternatives):
   if isinstance(item,str):
    uv=(self._initial_refs or {}).get(item,{}).get('uv') if now.step==0 and camera=='head' else None
   else:uv=pixel(item)
   obs=_tone_evidence(uv,self._view(now.step,camera),expected_tone) if uv is not None else dict(tone=None,verdict='unknown')
   choices.append(dict(rc=None if uv is None else uv[::-1],**obs))
  matches=[i for i,p in enumerate(choices) if p['verdict']=='match']
  pick=matches[0] if len(matches)==1 and all(c['verdict']!='unknown' for c in choices) else None
  ids=[tuple(c['rc']) for c in choices if c['rc'] is not None]
  if len(set(ids))!=len(ids):pick=None;why='duplicate_candidate'
  elif len(matches)>1:why='ambiguous_tone'
  elif any(c['verdict']=='unknown' for c in choices):why='uncertain_tone'
  else:why='tone_conflict'
  grounding=dict(step=now.step,camera=camera,expected_tone=expected_tone,candidates=choices,
                 selected_rc=None if pick is None else choices[pick]['rc'],
                 reselected=pick is not None and pick!=0,identity_verified=False)
  # A mismatch invalidates even an earlier valid binding of the same name.
  # Recheck explicit witnesses for the selected point.
  uv=choices[pick]['rc'][::-1] if pick is not None else None
  return self.bind(name,uv,camera=camera,witnesses=witnesses,_grounding=grounding,
                   _refusal=why if pick is None else None,**kw)
 @_timed('scene_python')
 def relation(self,name,other):
  """Compare fresh observations, never turn a measured displacement into permission."""
  a=self.resolve(name);b=self.resolve(other)
  out=dict(step=a['step'],available=False,delta_m=None,distance_m=None,reason='missing_evidence')
  t=self._parts.get(name,{})
  if a['step']!=b['step'] or any(q['branch'] in ('stop','rebind') or q['source'] is None for q in (a,b)):
   pass
  elif name==other or t.get('goal')==other and t.get('gid')!=self._parts.get(other,{}).get('generation'):
   out['reason']='check_identity'
  else:
   delta=arr(b['source'])-arr(a['source'])
   d=float(np.linalg.norm(delta))
   # A 3-pixel footprint describes sampling resolution, not a confidence interval.
   scale=a['sigma']+b['sigma']
   if d<=scale:
    out['reason']='unresolved_points'
   else:
    out.update(available=True,reason='observed_separation',delta_m=delta.tolist(),
               distance_m=d,scale_m=scale,axes_resolved=(np.abs(delta)>scale).tolist())
  out['independent_objects_verified']=False
  out['intent_conflict']=a.get('intent_conflict') or b.get('intent_conflict')
  self._write(dict(op='relation',a=name,b=other,**out))
  return out
 @_timed('scene_python')
 def object(self,name):
  """One-step view of a named surface or group and its directly declared parts.

  A group can have measured parts but no own anchor. Do not infer its centre,
  full shape or pose from those points. A stale link never joins two versions.
  """
  if not isinstance(name,str) or not name.strip():raise ValueError('name required')
  now=self._read()
  ended=self._ended(now)
  if not ended:self._sync(now)
  patches=(self._world or {}).get('patches',{}) if now.step==0 else {}
  def superseded(t):
   return t.get('parent_version')!=self._parts.get(t.get('parent'),{}).get('generation')
  def record(key):
   t=self._parts.get(key,{})
   q=t.get('info')
   if ended:q=self._empty(key,now,'stop','native_end')
   elif not q:q=self._empty(key,now,'rebind','unbound')
   elif q['step']!=now.step:q=self._empty(key,now,'stop','stale')
   point=q['source'] if q['branch'] not in ('stop','rebind') else None
   parent_stale=superseded(t)
   # Reuse a patch only for its exact measured anchor at step zero.
   patch=next((v for v in patches.values() if point is not None and v['xyz']==point),{})
   goal=t.get('goal')
   relation=None
   if goal and point is not None and not parent_stale and not superseded(self._parts.get(goal,{})):
    relation=self.relation(key,goal)
   return dict(name=key,step=now.step,generation=t.get('generation'),
               parent=t.get('parent'),parent_stale=parent_stale,stale=point is None or parent_stale,
               xyz=point,pose=None,size_m=None,visible_span_m=patch.get('visible_span_m'),
               bbox_rc=patch.get('bbox_rc'),scale_m=q['sigma'],views=q['views'],
               identity_verified=False,hold=q['hold'],branch=q['branch'],reason=q['reason'],
               goal=goal,relation=relation)
  out=record(name)
  children={k:t for k,t in self._parts.items() if t['parent']==name}
  out['parts']={k:record(k) for k,t in children.items() if not superseded(t)}
  out['stale_links']=[k for k,t in children.items() if superseded(t)]
  self._write(dict(op='object',name=name,step=now.step,generation=out['generation'],
                   parts=list(out['parts']),stale_links=out['stale_links'],stale=out['stale']))
  return json.loads(json.dumps(out,allow_nan=False))
 @_timed('scene_python')
 def point(self,uv):
  obs=sample(uv,self._view(self._read().step,'head'))
  return None if obs is None else obs[0].tolist()
 @_timed('scene_python')
 def eef(self,arm,tcp):
  a=self._read().arm(arm)
  return (arr(tcp)+arr(a.eef_pos)-arr(a.tcp_pos)).tolist()
 @_timed('scene_python')
 def target(self,name,arm,offset,*,native=None):
  """Return a current-orientation EEF waypoint. No planning or movement.

  The Cartesian offset (metres, world axes) points from the named surface
  to the requested TCP. The caller owns its clearance, orientation and path.
  A fallback is explicitly supplied by the author and receives current info.
  """
  if arm not in ARMS:raise ValueError("invalid arm")
  if native is not None and not callable(native):raise TypeError("pass a fallback callback")
  displacement=arr(offset)
  self._target_id+=1
  self._pending=None
  info=self.resolve(name)
  q=info['branch']
  valid=q in ('approach','carry') and info['source'] is not None and info['arm']==arm
  valid=valid and (info['reason']=='initial_surface' or info['allow'])
  if valid:
   tcp=arr(info['source'])+displacement
   pose=self.eef(arm,tcp)
   self._pending=(self._target_id,info['step'],arm,tuple(pose))
  else:
   pose=None
  fallback=pose is None and q!='stop' and native is not None
  reason='arm_mismatch' if info['arm'] not in (None,arm) and q!='stop' else info['reason']
  self._write(dict(op='target',id=self._target_id,name=name,step=info['step'],branch_id=self._chosen,
                   branch=q,reason=reason,arm=arm,offset=displacement.tolist(),source=info['source'],
                   eef=pose,fallback=fallback))
  if fallback:
   with self._timing('author'):return native(dict(info,reason=reason))
  return pose
 @_timed('scene_log')
 def _write(self,record):
  self._seq+=1
  record=dict(program=self._program,seq=self._seq,**record)
  with self._log.open('a') as dst:dst.write(json.dumps(record,allow_nan=False)+'\n')
 def _evidence(self,before,now,source,goal,arm,clean):
  p,c,s,n=source;points={'fixed':p};arms=[]
  for h in ARMS:
   a=before.arm(h);b=now.arm(h)
   points[h]=transform(a,b,p)
   reach=float(np.linalg.norm(arr(b.tcp_pos)-arr(b.eef_pos)))
   arms.append(dict(name=h,prev=list(a.tcp_pos),cur=list(b.tcp_pos),eef=list(b.eef_pos),
     moved=points[h].tolist(),reach=reach,closing=bool(b.gripper<.5<=a.gripper),opening=bool(a.gripper<.5<=b.gripper),sealed=bool(a.gripper<.5 and b.gripper<.5)))
  views={h:[] for h in points}
  for cam in CAMERAS:
   try:frame=self._view(now.step,cam)
   except (OSError,ValueError,KeyError):
    for name in points:views[name].append({})
    continue
   for name,point in points.items():views[name].append(measure(point,frame,c,s,n))
  return dict(p=p.tolist(),goal=goal,arms=arms,now=now.step,before=before.step,done=bool(self._r.done or now.terminated or now.truncated),sigma=s,arm=arm,views=views,clean=bool(clean))
 def run(self,uv,*,chunks,goal=None,arm=None):
  # Compatibility for historical full-primitive traces only.
  if getattr(self._r,'_primitives',None)=='no-vla':raise ValueError('Use scene.bind and scene.choose with native motion primitives')
  if type(chunks) is not int or chunks<1:raise ValueError('a planned positive chunk count is required')
  if arm is not None and arm not in ARMS:raise ValueError('unknown arm')
  if self._r.done:return {'reason':'native_end','issued':0}
  prev=self._read()
  src=sample(uv,self._view(prev.step,'head'))
  dst=None if goal is None else self.point(goal)
  if src is None or (goal is not None and dst is None):return {'reason':'reselect_visible_surface','issued':0}
  first=prev.step;issued=0
  while issued<chunks:
   if self._r.done:return {'reason':'native_end','issued':issued}
   action=self._r.lingbot_act(chunks=1);issued+=1;self._state_cache=None
   start=time.monotonic()
   if action.terminated or action.truncated or self._r.done or action.stop_reason!='completed':
    result=dict(reason='native_end' if self._r.done or action.terminated or action.truncated else 'review_motion',issued=issued,stop=action.stop_reason)
    self._write(dict(initial=first,requested=chunks,**result));return result
   now=self._read()
   if now.step<=prev.step:
    self._write(dict(reason='stale',step=now.step,issued=issued));return dict(reason='stale',issued=issued)
   try:
    frame=self._evidence(prev,now,src,dst,arm,action.stop_reason=='completed')
    q=_checked(evaluate_payload(frame))
   except Exception as err:
    self._write(dict(reason='scene_error',issued=issued,error=type(err).__name__))
    return dict(reason='scene_error_use_native_views',issued=issued)
   self._write(dict(initial=first,requested=chunks,issued=issued,seconds=time.monotonic()-start,decision=q))
   if not q['allow'] or issued==chunks:
    return dict(issued=issued,**{k:q[k] for k in ('reason','arm','source','delta','targetEEF') if q[k] is not None})
   src=arr(q['anchor']),*src[1:];prev=now
 def _ended(self,state):
  return bool(self._r.done or state.terminated or state.truncated)
 def _empty(self,name,now,branch,reason):
  t=self._parts.get(name,{})
  return dict(name=name,step=now.step,branch=branch,reason=reason,source=None,goal=None,delta=None,
              targetEEF=None,arm=t.get('arm'),parent=t.get('parent'),views={},sigma=None,allow=False,hold='unknown',carried=None)
 def _goal(self,t):
  if t['goal'] is None:return None,False
  other=self._parts.get(t['goal'])
  if not other or other['generation']!=t['gid']:return None,True
  q=other['info']
  if not q or q['source'] is None or q.get('intent_conflict') or q['branch'] in ('stop','rebind'):return None,True
  # A visible surface moving with the hand is not a stationary destination.
  return (None,True) if q.get('hold') in ('moving','possible') else (q['source'],False)
 @_timed('scene_python')
 def bind(self,name,uv,camera='head',parent=None,goal=None,arm=None,witnesses=None,*,rigid=False,transfer=False,above_plane=False,_grounding=None,_refusal=None):
  """Initialize or replace one measured surface. No implicit motion."""
  if not isinstance(name,str) or not name.strip():raise ValueError('name required')
  if camera not in CAMERAS or arm not in (None,*ARMS):raise ValueError('invalid camera or arm')
  if name==goal or name==parent:raise ValueError('name must differ from parent and destination')
  if any(v is not None and not isinstance(v,str) for v in (goal,parent)):raise ValueError('use names for relations')
  if type(transfer) is not bool or type(above_plane) is not bool:raise ValueError('expected boolean constraints')
  if transfer and not goal:raise ValueError('transfer needs a named goal')
  if type(rigid) is not bool or (rigid and not (parent and parent.strip())):raise ValueError('rigid points need a named parent')
  if witnesses is not None and (not isinstance(witnesses,dict) or not set(witnesses)<=set(CAMERAS)):raise ValueError('use camera: [u,v]')
  now=self._read()
  if self._ended(now):return self._empty(name,now,'stop','native_end')
  self._sync(now)
  self._pending=None
  prev=self._parts.get(name,{})
  t=dict(parent=parent,rigid=rigid,goal=goal,arm=arm,transfer=transfer,above_plane=above_plane,generation=prev.get('generation',0)+1,
         parent_version=self._parts.get(parent,{}).get('generation'),
         gid=self._parts.get(goal,{}).get('generation'),src=None,info=None)
  self._parts[name]=t
  self._observed=now
  # Explicit rebinding always invalidates old dependents' target transforms.
  changed={name}
  # Invalidate dependent goal chains in the same step, without waiting
  # for another robot motion to notice their stale parent or destination.
  while changed:
   more=set()
   for k,d in self._parts.items():
    if k==name or not d.get('info') or d['info']['branch']=='rebind':continue
    parent_changed=d['transfer'] and (d['parent']==name or self._parts.get(d['goal'],{}).get('parent')==name)
    if d['parent'] in changed:
     # Never allow an old coordinate to survive a new parent generation.
     # A temporary occlusion does not change generation.
     d['info']=self._empty(k,now,'rebind','parent_changed')
     d['src']=None
     d['lost']=None
     d.pop('track',None)
     more.add(k)
    elif d['goal'] in changed or parent_changed:
     d['info']=self._empty(k,now,'rebind','goal_changed')
     more.add(k)
   changed=more
  ref=uv if isinstance(uv,str) else None
  try:
   if _refusal is not None:raise ValueError(_refusal)
   if ref is not None:
    if now.step!=0 or camera!='head' or not self._initial_refs or ref not in self._initial_refs:
     raise ValueError('invalid_initial_ref')
    uv=self._initial_refs[ref]['uv']
   source=sample(uv,self._view(now.step,camera))
   if source is None:raise ValueError('invalid_surface')
   for cam,pix in (witnesses or {}).items():
    w=sample(pix,self._view(now.step,cam))
    if w is None or np.linalg.norm(source[0]-w[0])>source[2]+w[2]:raise ValueError('inconsistent_binding')
   t['src']=source
   frame=self._update(name,now,now,initial=True)
   reply=self._evaluate(frame,[name])
   with self._timing('lean_table'):
    q=_checked(reply)
   self._apply(name,now,q,frame)
  except (ValueError,KeyError,OSError,subprocess.SubprocessError) as err:
   t['src']=None
   why=_refusal or (str(err) if str(err) in ('inconsistent_binding','invalid_initial_ref') else 'invalid_surface')
   t['info']=self._empty(name,now,'rebind',why)
  if _grounding is not None:
   if t['info']['source'] is None:
    _grounding.update(selected_rc=None,reselected=False)
   t['info']['grounding']=_grounding
   t['expected_tone']=_grounding['expected_tone']
  self._write(dict(op='bind',name=name,rigid=rigid,transfer=transfer,above_plane=above_plane,goal=goal,camera=camera,ref=ref,pixel=np.asarray(uv).tolist() if t['src'] is not None else None,
                   info=t['info']))
  return json.loads(json.dumps(t['info'],allow_nan=False))
 @_timed('scene_python')
 def _update(self,name,before,now,*,initial=False,motion=None,result=None,group=None):
  t=self._parts[name];src=t['src']
  if self._ended(now):
   t['info']=self._empty(name,now,'stop','native_end');return
  if src is None:
   t['info']=self._empty(name,now,'rebind','invalid_binding');return
  dst,changed=self._goal(t)
  goal_info=self._parts[t['goal']]['info'] if dst is not None else None
  active=getattr(result,'arm',None)
  relevant=active is None or t['arm'] in (None,active)
  clean=(not relevant or (getattr(result,'stop_reason','completed')=='completed' and
          getattr(result,'planned',True) and getattr(result,'reached',True)))
  if group is None:
   frame=self._evidence(before,now,src,dst,t['arm'],clean)
  else:
   frame=dict(group[name],goal=dst,clean=bool(clean),rigidPeers=[
    dict(name=k,p=f['p'],sigma=f['sigma'],views=f['views'],before=f['before'],now=f['now'],
         moved={a['name']:a['moved'] for a in f['arms']}) for k,f in group.items() if k!=name])
  frame.update(goalSigma=goal_info['sigma'] if goal_info else None,
               initial=initial,holdArm=t.get("holdArm"),goalChanged=changed,attempted=bool(relevant and motion in ('move_to','rotate_wrist')),
               released=bool(relevant and motion=='release'))
  # Reproject the hypothesized new point in PREVIOUS cameras. The old
  # site's disappearance alone is compatible with a stationary distractor.
  epoch,prior=self._prior
  frame['previous']={}
  for h in frame['arms']:
   frame['previous'][h['name']]=[measure(arr(h['moved']),prior[cam],*src[1:])
      if epoch==before.step and cam in prior else {} for cam in CAMERAS]
  if t.get('occluded'):
   # After loss of sight, do not certify attachment from hand translation.
   frame['identityLost']=True
  return frame
 @_timed('scene_python')
 def _apply(self,name,now,q,frame):
  t=self._parts[name];src=t['src']
  dst=frame['goal'];changed=frame['goalChanged'];initial=frame['initial']
  p=q['anchor']
  t['holdArm']=q['holdArm']
  t['lost']=None
  if q['reason']=='rebind_displaced_target' and frame['now']==frame['before']+1 and not t.get('occluded'):
   t['lost']=(frame,src)
  t['occluded']=p is None
  if p is not None:t['src']=(arr(p),*src[1:])
  elif q['branch'] in ('stop','rebind'):t['src']=None
  # Keep an occluded anchor internally only as a hypothesis. It may never
  # supply an actionable pose until a view supports it again.
  t['info']=dict(name=name,step=now.step,branch=q['branch'],reason=q['reason'],source=p,goal=dst,
                 arm=q['arm'],parent=t['parent'],conflictPart=q.get('conflictPart'),views=dict(zip(CAMERAS,q['votes'])),
                 sigma=src[2],delta=q['delta'],targetEEF=q['targetEEF'],allow=q['allow'],
                 hold=q['hold'],holdArm=q['holdArm'],carried=True if q['evidence']['carried'] else None,key=q['key'])
  # World facts and the author's task requirements have different scope.
  # Keep raw positions visible when the proposed transfer contradicts them.
  conflict=self._conflict(name,t,t['info'])
  if conflict:
   t['info'].update(branch='inspect',reason=conflict,allow=False,delta=None,targetEEF=None,
                    intent_conflict=conflict)
  self._write(dict(op='check',name=name,decision=q,goalChanged=changed,initial=initial,
                   intent_conflict=conflict))
 def _conflict(self,name,t,current):
  p=current['source']
  if p is None:return None
  if t['above_plane']:
   plane=(self._world or {}).get('plane_z_m')
   if plane is None:return 'missing_reference_plane'
   if p[2]+current['sigma']<plane:return 'below_reference_plane'
  if t['goal'] is None or current['goal'] is None:return None
  other=self._parts[t['goal']]
  if other['info'].get('intent_conflict'):return 'destination_conflict'
  if np.linalg.norm(arr(p)-arr(current['goal']))<=current['sigma']+other['info']['sigma']:
   return 'unresolved_points'
  a,b=t['parent'],other['parent']
  if self._rigid_current(t) and self._rigid_current(other) and a==b:
   return 'same_rigid_group'
  if t['transfer']:
   if not all(v and v.strip() for v in (a,b)):return 'missing_object_hypothesis'
   if a.strip()==b.strip() or name==b or a==t['goal']:return 'same_object_hypothesis'
   if any(z['parent_version']!=self._parts.get(z['parent'],{}).get('generation') for z in (t,other)):
    return 'changed_object_hypothesis'
  return None
 def _rigid_current(self,t):
  # A parent can be just a group name (no bound version). Binding or
  # replacing it starts a new identity. Old points remain readable, but
  # only explicit bindings can associate them with a different parent.
  return t['rigid'] and t['parent_version']==self._parts.get(t['parent'],{}).get('generation')
 def _rigid_groups(self,before,now):
  # Snapshot each member BEFORE the goal dependency passes mutate src.
  # Only measured anchors on two consecutive frames can *disprove*
  # common motion. A name, inferred relation or old estimate cannot.
  if now.step!=before.step+1 or self._ended(now):return {}
  groups={}
  for name,t in sorted(self._parts.items()):
   q=t.get('info')
   if (not self._rigid_current(t) or t['src'] is None or t.get('occluded') or not q
       or q['step']!=before.step or q['source'] is None or q['branch'] in ('stop','rebind')
       or 'surface' not in q['views'].values() or q.get('hold')=='possible'):continue
   groups.setdefault(t['parent'],[]).append(name)
  by_name={}
  for names in groups.values():
   if len(names)<2:continue
   group={}
   for name in names:
    t=self._parts[name]
    try:group[name]=self._evidence(before,now,t['src'],None,t['arm'],True)
    except (ValueError,KeyError,OSError):continue
   if len(group)>1:by_name.update(dict.fromkeys(group,group))
  return by_name
 @_timed('scene_python')
 def _sync(self,now,motion=None,result=None):
  before=self._observed
  if not self._parts or before is None:return
  if now.step==before.step and motion is None and not self._ended(now):return
  # Destinations before their dependents; independent part tracks never
  # inherit a parent pose, missing parent or visibility classification.
  groups=self._rigid_groups(before,now)
  pending=set(self._parts)
  while pending:
   ready=[name for name in sorted(pending) if self._parts[name]['goal'] not in pending]
   if not ready:
    for name in pending:self._parts[name]['info']=self._empty(name,now,'rebind','cyclic_goal')
    break
   jobs=[]
   for name in ready:
    t=self._parts[name]
    t['lost']=None
    try:
     if t.get('parent_version')!=self._parts.get(t.get('parent'),{}).get('generation') or (t.get('info') or {}).get('reason')=='parent_changed':
      t['info']=self._empty(name,now,'rebind','parent_changed');t['src']=None
     elif now.step<before.step or (now.step==before.step and motion and getattr(result,'planned',True)):
      t['info']=self._empty(name,now,'stop','stale');t['src']=None
     elif now.step==before.step and motion and not getattr(result,'planned',True):
      # A failed plan can leave the simulator untouched, not a fresh image.
      t['info']=self._empty(name,now,'recover','plan_failed')
     else:
      frame=self._update(name,before,now,motion=motion,result=result,group=groups.get(name))
      if frame is not None:jobs.append((name,frame))
    except (ValueError,KeyError,OSError,subprocess.SubprocessError) as err:
     t['src']=None;t['info']=self._empty(name,now,'rebind','scene_error')
     self._write(dict(op='scene_error',name=name,error=type(err).__name__))
    pending.remove(name)
   if jobs:
    try:
     batch=self._evaluate([f for _,f in jobs],[k for k,_ in jobs])
     with self._timing('lean_table'):
      replies=[_checked(q) for q in batch]
     if len(replies)!=len(jobs):raise ValueError('missing evidence')
     for (name,frame),q in zip(jobs,replies):self._apply(name,now,q,frame)
    except (ValueError,KeyError,OSError,subprocess.SubprocessError) as err:
     for name,_ in jobs:
      t=self._parts[name];t['src']=None;t['lost']=None;t['info']=self._empty(name,now,'rebind','scene_error')
      self._write(dict(op='scene_error',name=name,error=type(err).__name__))
  self._observed=now
 @_timed('scene_python')
 def resolve(self,name):
  """Never reuse geometry without matching it to the live step."""
  now=self._read()
  if self._ended(now):return self._empty(name,now,'stop','native_end')
  self._sync(now)
  if name not in self._parts:return self._empty(name,now,'rebind','unbound')
  q=self._parts[name]['info']
  if not q or q['step']!=now.step:return self._empty(name,now,'stop','stale')
  self._write(dict(op='resolve',name=name,step=q['step'],branch=q['branch'],reason=q['reason']))
  return json.loads(json.dumps(q,allow_nan=False))
 @_timed('scene_python')
 def relocate(self,name):
  """Recover a small displaced feature only with a two-view change witness.

  Pose at the new site must be corroborated. Similar appearance alone cannot
  disambiguate repeated objects or tell us if the task meant this feature.
  """
  info=self.resolve(name)
  if info['reason']!='rebind_displaced_target':return info
  t=self._parts[name];lost=t.get('lost')
  if lost is None:return info
  frame,src=lost;p,color,sigma,noise=src
  prev,prior=self._prior;now=self._epoch
  if prev!=frame['before'] or now!=frame['now'] or info['step']!=now:return info
  candidates=[];ambiguous=False
  # A candidate is the medoid-like pixel of a compact 3D colour patch.
  # Reject spread and repeated patches rather than picking the nearest.
  chroma=noise+np.linalg.norm(color)*.15
  for cam,view in self._cache.items():
   xyz,rgb,k,e=view
   valid=np.square(xyz-p).sum(-1)<=(8*sigma)**2
   yy,xx=np.where(valid)
   good=np.linalg.norm(rgb[yy,xx].astype(float)-color,axis=-1)<=chroma
   yy,xx=yy[good],xx[good]
   if len(yy)<5:continue
   points=xyz[yy,xx];center=np.median(points,axis=0)
   distances=np.linalg.norm(points-center,axis=1)
   if distances.max()>3*sigma:
    ambiguous=True;break
   idx=distances.argmin();pixel=[int(xx[idx]),int(yy[idx])]
   trial=sample(pixel,view)
   if trial is None or np.linalg.norm(trial[1]-color)>chroma:continue
   candidates.append(dict(camera=cam,uv=pixel,xyz=trial[0].tolist()))
  pos=arr(candidates[0]['xyz']) if candidates else p
  def rays_at(views):
   return [measure(pos,views[cam],color,sigma,noise) if cam in views else {} for cam in CAMERAS]
  try:
   result=self._evaluate(dict(relocation=True,p=p.tolist(),sigma=sigma,now=now,before=prev,
                     old=frame['views']['fixed'],was=rays_at(prior),candidates=candidates,
                     ambiguous=ambiguous,**{'is':rays_at(self._cache)}),[name])
  except (ValueError,OSError,subprocess.SubprocessError):
   result=dict(ok=False,reason='scene_error')
  self._write(dict(op='relocate',name=name,step=now,result=result,candidates=candidates))
  if not result['ok']:return dict(info,relocation=result['reason'])
  first=candidates[0]
  others={c['camera']:c['uv'] for c in candidates[1:]}
  return self.observe(name,first['uv'][::-1],camera=first['camera'],parent=t['parent'],
                      goal=t['goal'],arm=t['arm'],witnesses={k:v[::-1] for k,v in others.items()},
                      rigid=self._rigid_current(t),expected_tone=t.get('expected_tone'),
                      transfer=t['transfer'],above_plane=t['above_plane'])
 @_timed('scene_python')
 def choose(self,name,*,approach=None,carry=None,rebind=None,inspect=None,recover=None,native=None):
  """Invoke at most one author-supplied alternative. No default robot move."""
  q=self.resolve(name);branch=q['branch']
  if branch=='stop':return q
  choices=dict(approach=approach,carry=carry,rebind=rebind,inspect=inspect,recover=recover)
  fn=choices[branch];fallback=fn is None and native is not None
  if fallback:fn=native
  if fn is not None and not callable(fn):raise TypeError('supply a callable, not a motion result')
  self._branch_id+=1
  record=dict(op='choose',id=self._branch_id,branch=branch,reason=q['reason'],step=q['step'],name=name,
              supplied=[k for k,v in choices.items() if v is not None],fallback=fallback,invoked=fn is not None)
  self._write(record)
  if fn is None:return q
  previous=self._chosen
  self._chosen=self._branch_id
  try:
   with self._timing('author'):return fn(q)
  finally:self._chosen=previous
 def _watch(self):
  # Observe the original public motion calls; do not intercept execution,
  # edit arguments, or replace the controller's return values.
  def summary(fn,args,kw):
   try:
    params=inspect.signature(fn).bind(*args,**kw)
    params.apply_defaults()
    allowed={'arm','xyz','quat','gripper','substeps','delta_yaw_deg','val','steps'}
    return {k:np.asarray(v).tolist() for k,v in params.arguments.items() if k in allowed}
   except (TypeError,ValueError):return None
  def wrap(method,fn):
   def observed(*args,**kw):
    if not self._turn:return execute(*args,**kw)
    with self._timing('scene_python'):
     previous=self._times
     self._times=Counter()
     motion=self._motion_id+1
     try:return execute(*args,**kw)
     finally:
      now=time.perf_counter_ns()
      self._times[self._layer]+=now-self._start_ns
      self._start_ns=now
      self._buckets[motion]=dict(self._times)
      self._times=previous
   def execute(*args,**kw):
    self._motion_id+=1
    seen=self._state_cache or self._observed
    before=seen.step if seen is not None else None
    self._state_cache=None
    record=dict(op='motion',id=self._motion_id,method=method,branch_id=self._chosen,
                bound=len(self._parts),before=before,command=summary(fn,args,kw))
    # Equality records an association, never a counterfactual effect.
    pending,self._pending=self._pending,None
    cmd=record['command'] or {}
    matched=(pending is not None and method=='move_to' and pending[1]==before and
             pending[2]==cmd.get('arm') and cmd.get('quat') is None and
             np.array_equal(pending[3],cmd.get('xyz')))
    record['equal_target_id']=pending[0] if matched else None
    try:
     with self._timing('native_motion'):result=fn(*args,**kw)
    except Exception as err:
     self._write(dict(record,error=type(err).__name__,step=None))
     raise
    step=getattr(result,'step',None)
    if self._parts:
     now=self._read()
     step=now.step
     self._sync(now,method,result)
    # Unbound calls remain native: no extra state reads solely for logs.
    # Match to the native motion ledger by id when step is unavailable.
    self._write(dict(record,step=step,stop=getattr(result,'stop_reason',None),
                     used=getattr(result,'actions_used',None)))
    return result
   return observed
  for name in ('move_to','rotate_wrist','release','set_gripper','render'):
   if hasattr(self._r,name):setattr(self._r,name,wrap(name,getattr(self._r,name)))

def toolkit(original,log):
 # A fresh class is scoped to each installed context. No mutable process-wide
 # prompt or facts. More than one robot in this context is an integration error.
 instances=[]
 class WithScene(original):
  @staticmethod
  def initial_prompt(images):
   if len(instances)!=1:raise RuntimeError('exactly one active robot is required')
   return instances[0]._initial_prompt(images)
  def __init__(self,robo,*a,**kw):
   super().__init__(robo,*a,**kw)
   scene=self._scene=Scene(robo,log)
   instances.append(scene)
   scene._watch()
   self._globals['scene']=scene
   if self.arm=='program':self._builtins['scene']=scene
  def _with_scene(self,operation,payload):
   scene=self._scene
   scene._pending=None;scene._turn=True;scene._state_cache=None
   scene._program+=1;scene._times.clear();scene._buckets={}
   first=scene._motion_id
   try:
    with scene._timing('program_other'):return operation(payload)
   finally:
    scene._turn=False;scene._state_cache=None
    # Sum outside_motion_ns and each by_motion_ns once for total_ns.
    # Sole additive record for the program. No nested event durations to
    # double-count. This excludes emission of the timing record itself.
    if scene._parts or scene._motion_id!=first or getattr(self.robo,'_primitives',None)=='no-vla':
     total=sum(scene._times.values())+sum(sum(b.values()) for b in scene._buckets.values())
     scene._write(dict(op='timing',outside_motion_ns=dict(scene._times),by_motion_ns=scene._buckets,total_ns=total,
                       from_motion_exclusive=first,through_motion=scene._motion_id))
  def _run_program(self,args):
   return self._with_scene(super()._run_program,args)
  def _python(self,code):
   return self._with_scene(super()._python,code)
 return WithScene
