"""Live, advisory geometry for a single episode. No command is issued here."""
import itertools
import numpy as np
from .evidence import _view, _ray
from .shared_v3 import geometry, rot

GUIDE = """
Optional scene annotations in run(robo), no robot commands:
scene.add(name,[row,col],camera='head',obstacle=False) names a measured
surface in the CURRENT image. Set obstacle=True only for an actual keep-out
surface. scene.touch(arm,name) marks an intended contact for this arm at
this step. scene.hold(arm,name) asks to track an intended grasp. It cannot
assert attachment. Check the returned status. Refresh names and contact
after motion. scene.drop(name) forgets a label. scene.release(arm) only
forgets tracking. Use robo.release(arm) for a physical opening. Surface boxes
are partial scene evidence, not whole objects, safe paths or contact proofs.
"""

ARMS = ("left","right")
CAMS = ("head","left_wrist","right_wrist")
ERRORS = (KeyError,IndexError,TypeError,ValueError,OSError,RuntimeError,
          FloatingPointError,np.linalg.LinAlgError)


def _hand(state,arm):
    q=state.arm(arm)
    p,e=np.asarray(q.tcp_pos,float),np.asarray(q.eef_pos,float)
    reach=float(np.linalg.norm(p-e))
    g=float(q.gripper)
    if (p.shape!=(3,) or e.shape!=(3,) or not np.isfinite([*p,*e,g,reach]).all()
            or not 0<=g<=1 or reach<=0):
        raise ValueError("invalid arm")
    return p,e,reach,rot(q.tcp_quat),g


def _gap(p,item):
    return float(np.linalg.norm(np.maximum(0.,np.abs(p-item["p"])-item["half"])))


def _body(item,hand):
    # Public tool geometry only. The proximal links have no segmentation mask.
    p,e,r,_,_=hand
    near=e+np.clip((item["p"]-e)@(p-e)/(r*r),-1.,1.)*(p-e)
    return _gap(near,item)<=r/2+item["s"]


def _same(a,b):
    # Exclude competing labels and spatially indistinguishable nearby patches.
    return np.linalg.norm(a["p"]-b["p"]) <= a["s"]+b["s"]


def _similar(a,b):
    x,y=a["rgb"],b["rgb"]
    return np.linalg.norm(x-y)<=3*np.sqrt(np.sum(x+y)+1)


def _rays(p,views,s):
    return {k:_ray(p,v,s/3) for k,v in views.items()}


def _empty_at(p,views,s):
    votes=_rays(p,views,s).values()
    return "depth_match" not in votes and sum(v=="free" for v in votes)>=2


def _common_face(p,half,views,centers,cams,s):
    """Require the same independent camera pair over a 3x3 face lattice.
    Avoid using a different pair for every sample, or treating a single ray
    through an opening as support for the surrounding bounding rectangle.
    """
    axes=np.argsort(-half)[:2]
    common=set(cams)
    for a,b in itertools.product((-1,0,1),repeat=2):
        q=p.copy()
        q[axes]+=half[axes]*np.asarray([a,b])*.72
        rays=_rays(q,views,s)
        if "free" in rays.values():
            return False
        common.intersection_update(k for k in cams if rays[k]=="depth_match")
        if len(common)<2:
            return False
    return any(np.linalg.norm(centers[a]-centers[b])>2*s
               for a,b in itertools.combinations(common,2))


def _regions(frames,step):
    # A plane is needed only to separate compact measured layers. Never extend
    # a face to the ground or fill in an empty container.
    raw,z=geometry(frames,step)
    views={k:_view(f) for k,f in frames.items()}
    centers={k:-v["e"][:,:3].T@v["e"][:,3] for k,v in views.items()}
    pieces=[]
    for q in raw.values():
        if not q["consistent"] or q["clipped"] or q["layer"]!="above":
            continue
        s=q["scale"]
        lo,hi=np.asarray(q["lo"]),np.asarray(q["hi"])
        p=(lo+hi)/2
        if s<=0 or not np.isfinite([*lo,*hi,s]).all() or z is None:
            continue
        # Reject boxes around hollow shapes and surfaces spanning different
        # layers. Reproject the centre and require another independent camera.
        rays=_rays(p,views,s)
        cams=[k for k in CAMS if rays[k]=="depth_match"]
        if q["camera"] not in cams or "free" in rays.values():
            continue
        independent=any(np.linalg.norm(centers[a]-centers[b])>2*s
                        for a,b in itertools.combinations(cams,2))
        if not independent:
            continue
        half=np.maximum((hi-lo)/2,s/6)
        # Do not require two independently fragmented views to have identical
        # masks. Instead, a fixed camera pair must support the entire lattice.
        strong=False
        if q["kind"]!="rim_candidate" and q["area"]>=25:
            # Keep only the inner face actually supported by both views.
            for fraction in (1.,.75,.5):
                inner=np.maximum(half*fraction,s/6)
                if np.sort(inner)[1]<s:
                    break
                if _common_face(p,inner,views,centers,cams,s):
                    half=inner
                    strong=True
                    break
        pieces.append(dict(p=p,half=half,s=s,rgb=np.asarray(q["rgb"],float),
                           strong=bool(strong),cams=cams,raw=[q]))
    # Merge only unambiguous matches, rejecting disagreement about colour.
    merged=[]
    for a in sorted(pieces,key=lambda p:(not p["strong"],-p["raw"][0]["area"])):
        match=[b for b in merged if _same(a,b)]
        if match:
            for m in match:
                m["raw"].extend(a["raw"])
                if len(match)>1 or not _similar(a,m):
                    m["strong"]=False
            continue
        merged.append(a)
    for i,a in enumerate(merged):
        a["key"]=f"surface:{step}:{i}"
        if any(b is not a and np.all(np.abs(a["p"]-b["p"])<=a["half"]+b["half"]+a["s"]+b["s"])
               for b in merged):
            a["strong"]=False
    return views,merged


class Registry:
    """Step-local names and per-hand measured tracks. Always call after on a transition."""
    def __init__(self,scene):
        self.scene=scene
        self.step=None
        self.views={}
        self.items=[]
        self.tracks={}
        self.names={}
        self.labels={}
        self.contacts=set()
        self.intent={}
        self.removed=set()
        self.status="empty"
        for name in ("add","touch","hold","release","drop"):
            setattr(scene,name,getattr(self,name))

    def _reset(self):
        self.views={}
        self.items=[]
        self.names.clear()
        self.labels.clear()
        self.contacts.clear()
        self.intent.clear()
        self.removed.clear()

    def _load(self,state):
        n=state.step
        if self.step is not None and n<self.step:
            return False
        if state.terminated or state.truncated:
            self._reset()
            self.tracks.clear()
            self.status="terminal"
            self.step=n
            return False
        if self.step==n:
            return self.status=="current"
        self._reset()
        self.tracks={}
        self.step=n
        try:
            frames={cam:self.scene._view(n,cam) for cam in CAMS}
            self.views,self.items=_regions(frames,n)
            self.status="current"
            return True
        except ERRORS:
            self.status="unavailable"
            self.tracks.clear()
            return False

    def _live(self):
        state=self.scene._read()
        return state if self._load(state) else None

    def add(self,name,rc,camera="head",*,obstacle=False):
        if (not isinstance(name,str) or not name.strip() or name.startswith("surface:")
                or type(obstacle) is not bool or camera not in CAMS):
            raise ValueError("expected a name, camera and boolean obstacle flag")
        if self._live() is None:
            return {"status":"unknown"}
        self.drop(name)
        pixel=np.asarray(rc)
        if pixel.shape!=(2,) or pixel.dtype.kind not in "iu":
            raise ValueError("expected [row,col]")
        y,x=map(int,pixel)
        v=self.views[camera]
        if not (0<=y<v["valid"].shape[0] and 0<=x<v["valid"].shape[1] and v["valid"][y,x]):
            return {"status":"unknown"}
        found=[a for a in self.items if _gap(v["w"][y,x],a)<=a["s"] and camera in a["cams"]]
        if len(found)!=1 or found[0]["key"] in self.labels:
            return {"status":"unknown"}
        a=found[0]
        self.removed.discard(a["key"])
        self.names[name]=a
        self.labels[a["key"]]=(name,obstacle)
        return dict(status="registered",step=self.step,center=a["p"].tolist(),identity_verified=False)

    def _item(self,name):
        if name in self.names:
            return self.names[name]
        return next((a for a in self.items if a["key"]==name and name not in self.removed),None)

    def touch(self,arm,name):
        if arm not in ARMS:
            raise ValueError("arm required")
        a=self._item(name) if self._live() is not None else None
        if a is None:
            return {"status":"unknown"}
        self.contacts.add((arm,a["key"]))
        return {"status":"contact_intent","step":self.step}

    def hold(self,arm,name):
        out=self.touch(arm,name)
        if out["status"]=="unknown":
            return out
        self.intent[arm]=self._item(name)["key"]
        return dict(status="hypothesis",measured=False,step=self.step)

    def release(self,arm):
        if arm not in ARMS:
            raise ValueError("arm required")
        self.tracks.pop(arm,None)
        self.intent.pop(arm,None)
        self.contacts={v for v in self.contacts if v[0]!=arm}
        return {"status":"forgotten"}

    def drop(self,name):
        a=self._item(name)
        if a is not None:
            key=a["key"]
            self.removed.add(key)
            label=self.labels.pop(key,None)
            if label:self.names.pop(label[0],None)
            self.contacts={v for v in self.contacts if v[1]!=key}
            self.intent={k:v for k,v in self.intent.items() if v!=key}
        for arm,t in list(self.tracks.items()):
            if t["name"]==name:
                self.release(arm)
        return {"status":"forgotten"}

    def _close(self,arm,old_items,old_hands,hands,label,intent):
        p,e,r,R,_=hands[arm]
        other=hands[ARMS[1-ARMS.index(arm)]]
        near=[a for a in old_items if _gap(old_hands[arm][0],a)<=r/2+a["s"]]
        if len(near)!=1:
            return None
        a=near[0]
        if intent and intent!=a["key"]:
            return None
        choices=[b for b in self.items if _same(a,b) and _similar(a,b)]
        if len(choices)!=1 or _body(a,other):
            return None
        b=choices[0]
        if _gap(p,b)>r/2+b["s"] or _body(b,other) or not a["strong"] or not b["strong"]:
            return None
        # Closure is only a tentative hypothesis. A preceding stationary
        # observation with the hand away separates an item from the gripper.
        return dict(name=label.get(a["key"],(a["key"],False))[0],
                    item=b,offset=R.T@(b["p"]-p),size=2*np.abs(R.T)@b["half"],
                    measured=False,independent=a.get("independent",False))

    def _advance(self,arm,prior,old_views,hands):
        p,e,r,R,_=hands[arm]
        a=prior["item"]
        pred=p+R@prior["offset"]
        other=hands[ARMS[1-ARMS.index(arm)]]
        nearby=[b for b in self.items if np.linalg.norm(b["p"]-pred)<=b["s"]+a["s"]]
        if len(nearby)!=1:
            return None
        b=nearby[0]
        if not b["strong"] or not _similar(a,b) or _body(b,other) or _gap(p,b)>r/2+b["s"]:
            return None
        tol=b["s"]+a["s"]
        moved=np.linalg.norm(b["p"]-a["p"])
        if np.linalg.norm(b["p"]-pred)>max(a["s"],b["s"]):
            return None
        if moved>tol:
            if not (_empty_at(a["p"],self.views,a["s"]) and _empty_at(b["p"],old_views,b["s"])):
                return None
            prior["measured"]=bool(prior["independent"] and b["strong"])
        elif moved>tol/2 or not _same(a,b):
            return None
        prior["item"]=b
        return prior

    def after(self,old,new,arm):
        # State observations, not the requested primitive, determine opening.
        if new.step==old.step and not (new.terminated or new.truncated):
            return
        ok=(old.step==self.step and new.step==old.step+1 and self.status=="current")
        prior,items,views,labels,intent=self.tracks,self.items,self.views,self.labels.copy(),self.intent.copy()
        dropped=self.removed.copy()
        self.tracks={}
        if not self._load(new) or not ok:
            return
        try:
            before={k:_hand(old,k) for k in ARMS}
            hands={k:_hand(new,k) for k in ARMS}
            old_items=[a for a in items if a["key"] not in dropped]
            for b in self.items:
                same=[a for a in old_items if _same(a,b) and _similar(a,b)]
                b["independent"]=len(same)==1 and bool(same[0].get("independent",False) or
                    (same[0]["strong"] and all(not _body(same[0],h) for h in before.values())))
            for k in ARMS:
                if hands[k][4]>=.5:
                    continue
                if before[k][4]>=.5:
                    track=self._close(k,old_items,before,hands,labels,intent.get(k))
                elif k in prior:
                    track=self._advance(k,prior[k],views,hands)
                else:
                    track=None
                if track is not None:
                    self.tracks[k]=track
        except ERRORS:
            self.tracks.clear()
            self.status="unavailable"

    def snapshot(self,state,arm):
        if arm not in ARMS:
            raise ValueError("arm required")
        out=dict(step=state.step,held=None,touch=[],obstacles=[],status="unknown")
        if not self._load(state):
            return out
        try:
            hands={k:_hand(state,k) for k in ARMS}
        except ERRORS:
            return out
        out["status"]="current"
        t=self.tracks.get(arm)
        if t and t["measured"] and hands[arm][4]<.5:
            out["held"]=dict(name=t["name"],size=t["size"].tolist(),offset=t["offset"].tolist(),
                measured=True,evidence="observed co-motion",identity_verified=False)
        occupied={t["item"]["key"] for t in self.tracks.values()}
        for a in self.items:
            key=a["key"]
            if key in self.removed or key in occupied:
                continue
            name,avoid=self.labels.get(key,(key,False))
            contact=(arm,key) in self.contacts
            if contact:
                out["touch"].append(name)
            if any(_body(a,h) for h in hands.values()):
                continue
            manual=key in self.labels
            hard=bool(a["strong"] and not contact and (avoid or not manual))
            out["obstacles"].append(dict(name=name,center=a["p"].tolist(),size=(2*a["half"]).tolist(),
                evidence="coincident depth: "+",".join(a["cams"]),hard=hard,
                hard_source="explicit" if manual else "auto"))
        return out
