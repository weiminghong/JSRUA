"""Post-release evidence for measured loads, not a stability or task score.

Separate the opening from subsequent pose checks as in WorldRUA
rsr/skills/placement/gate.py. Only pre-existing, public observations.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import numpy as np
from scipy import ndimage
from binding7 import carry6 as rgbd
import jsrua.scene.entity as entity10
from jsrua.perception.association import _independent
from jsrua.planning.path import CLEARANCE


def _fingerprint(frames):
    h=sha256()
    for cam in sorted(frames):
        for a in frames[cam][:2]:
            h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.digest()


def _unknown(reason, **info):
    return dict(status='unknown',action='inspect',reason=reason,**info)


def _observed_surface(frames,h,tcp,rot):
    """Save public measurements near the load, without claiming object identity."""
    center=np.asarray(h['center'])
    radius=np.linalg.norm(h['size'])*.5+h['sigma']
    for camera,frame in sorted(frames.items(),key=lambda p:p[0]!='head'):
        xyz,rgb,_,_=frame
        row,col=np.where(np.isfinite(xyz).all(2)&np.any(xyz!=0,axis=2)
                        &(np.linalg.norm(xyz-center,axis=2)<=radius))
        if len(row)<4:continue
        x,c=xyz[row,col].astype(float),rgb[row,col].astype(float)
        uv,z,unit=rgbd._project(x,frame)
        ok=(rgbd._similar(c,np.asarray(h['color'],float))&(z>0)&(unit>0)
            &(abs(uv[:,0]-col)<=1.5)&(abs(uv[:,1]-row)<=1.5))
        if ok.sum()<4:continue
        x,c=x[ok],c[ok]
        pixel=float(np.median(unit[ok]))
        if not rgbd._span(x,pixel):continue
        if len(x)>512:
            keep=np.linspace(0,len(x)-1,512,dtype=int)
            x,c=x[keep],c[keep]
        return dict(x=x,local=(x-tcp)@rot,color=c,pixel=pixel,camera=camera)
    return None


def _surface_test(scene,w,tcp,rot):
    points=w.get('points')
    if not points:return _unknown('no usable pre-opening surface',relation='ambiguous')
    x,col,scale=points['x'],points['color'],points['pixel']
    pred=points['local']@rot.T+tcp
    def inspect(y):
        hit,empty,bad,by=rgbd._rays(y,col,scale,scene.frames)
        valid=hit&~bad&~empty
        gone=empty&~bad&~hit
        return (valid.sum()>len(x)/2 and rgbd._span(y[valid],scale),
                gone.sum()>len(x)/2 and rgbd._span(y[gone],scale),
                dict(hit=int(valid.sum()),empty=int(gone.sum()),conflict=int(bad.sum()),
                     views=[k for k,v in by.items() if (v&valid).sum()>=3]))
    fixed,vacant,a=inspect(x)
    moved,clear,b=inspect(pred)
    sep=float(np.median(np.linalg.norm(x-pred,axis=1)))
    evidence=dict(samples=len(x),fixed=a,following=b,shift_m=sep,source=points['camera'])
    out=_unknown('grip and prior surface unresolved',relation='ambiguous',evidence=evidence)
    # A missing/occluded surface is not free space. No branch asserts success.
    if sep>max(6*scale,2*w['load']['sigma']):
        if fixed and clear:
            out.update(relation='remains_at_prior_site',reason='surface supported at prior site, no destination verified')
        elif vacant and moved:
            out.update(relation='follows_hand',action='inspect_gripper',reason='surface still tracks the hand')
    if vacant and out['relation']=='ambiguous':
        out.update(relation='prior_site_vacated',action='relocalize',reason='former measured surface now free, check new location')
    return out


def capture(scene,arm,*,precheck=None,passive=False):
    """Save sites BEFORE release, while identity and support still exist."""
    name=scene.requested.get(arm)
    h=scene.payload(arm)
    target=scene.get(name) if name else None
    if not h or not scene.frames or h.get('last_seen')!=scene.st.step:return None
    if scene.st.arm(arm).gripper>=.5 or not h.get('measured'):return None
    if not passive:
        if not target or h['id']==target['id'] or target.get('last_seen')!=scene.st.step:return None
        pre=scene.preview('release',arm=arm) if precheck is None else precheck
        if pre.get('status')!='aligned':return None
        current=scene._current_support(name,target)
        if 'evidence' in pre and pre['evidence'].get('status')=='observed':
            previous=getattr(scene,'_seat_witness',{}).get(arm)
            if not previous:return None
            site,radius=previous['sample'],pre['evidence']['radius']
        elif current:
            top=current['upper_face']
            site,radius=top['sample'],top.get('clearance_xy')
        else:return None
        if radius is None or radius<=0:return None
    else:
        # Without a named destination, compare to the measured pre-open pose
        # only. A nearby surface is NOT an inferred intended recipient.
        name=target=None
        site=np.asarray(h['center'])-[0,0,h['size'][2]/2]
        radius=np.linalg.norm(h['size'])
    tcp,rot,_=rgbd._hand(scene.st,arm)
    offset=np.asarray(h['center'])-tcp
    if np.linalg.norm(offset-h['offset'])>2*h['sigma']:return None
    first=_fingerprint(scene.frames)
    return dict(start=scene.st.step,step=scene.st.step,arm=arm,name=name,
                last_digest=first,last_hand=(tcp.copy(),rot.copy()),
                load=deepcopy(h),support=deepcopy(target),origin=tcp.copy(),
                local=rot.T@offset,site=np.asarray(site,float),radius=float(radius),
                digests={first},previous=None,
                points=_observed_surface(scene.frames,h,tcp,rot) if passive else None,
                verdict=_unknown('need observations after opening'))


def _patches(frame,w,handcenter):
    """Fit observable compact horizontal tops without assuming a landing site."""
    h=w['load']
    size=np.asarray(h['size'])
    color=np.asarray(h['color'],float)
    old=np.asarray(h['center'])
    xyz,rgb,K,E=frame
    tol=min(float(h['sigma']),CLEARANCE)
    margin=np.linalg.norm(size)+w['radius']
    close=np.minimum(np.linalg.norm(xyz-old,axis=2),np.linalg.norm(xyz-handcenter,axis=2))
    r,c=np.where((close<=margin)&np.isfinite(xyz).all(2)&np.any(xyz!=0,axis=2))
    if len(r)<4:return []
    uv,z,unit=rgbd._project(xyz[r,c],frame)
    ok=((z>0)&(np.abs(uv[:,0]-c)<=1.5)&(np.abs(uv[:,1]-r)<=1.5)
        &rgbd._similar(rgb[r,c].astype(float),color))
    mask=np.zeros(xyz.shape[:2],bool)
    mask[r[ok],c[ok]]=True
    labels,count=ndimage.label(mask)
    eye=-E[:,:3].T@E[:,3]
    candidates=[]
    for idx,slc in enumerate(ndimage.find_objects(labels),1):
        if not slc:continue
        pts=xyz[slc][labels[slc]==idx].astype(float)
        if len(pts)<4:continue
        highest=float(np.quantile(pts[:,2],.98))
        if eye[2]<=highest+tol:continue
        top=pts[abs(pts[:,2]-highest)<=tol]
        if len(top)<4:continue
        px=float(rgbd._project(top,frame)[2].max())
        span=np.ptp(top[:,:2],axis=0)
        if min(span)<=2*px or np.any(abs(span-size[:2])>2*(tol+px)):continue
        center=(top.min(0)+top.max(0))*.5
        center[2]=highest-size[2]/2
        candidates.append((center,px))
    return candidates


def _seen(scene,w,hand):
    candidates={k:_patches(f,w,hand) for k,f in scene.frames.items()}
    if any(len(v)>1 for v in candidates.values()):return None
    views=[k for k,v in candidates.items() if v]
    if len(views)<2:return None
    centers=np.array([candidates[k][0][0] for k in views])
    px=max(candidates[k][0][1] for k in views)
    eps=px+min(float(w['load']['sigma']),CLEARANCE)
    if np.linalg.norm(np.ptp(centers,axis=0))>2*eps:return None
    if not any(_independent(scene.frames[a],scene.frames[b],px) for a,b in combinations(views,2)):
        return None
    center=np.mean(centers,axis=0)
    half=np.asarray(w['load']['size'])/2
    uv=np.array([[0.,0.,1.],[.5,.5,1.],[-.5,.5,1.],[.5,-.5,1.],[-.5,-.5,1.]])
    color=np.tile(np.asarray(w['load']['color'],float),(len(uv),1))
    hit,empty,bad,src=rgbd._rays(center+uv*half,color,eps/2,scene.frames)
    if empty.any() or bad.any() or not hit.all():return None
    return center,views,eps


def _vacant(scene,w,eps):
    h=w['load']
    half=np.asarray(h['size'])/2
    c=np.asarray(h['center'])+[0.,0.,half[2]]
    reads=[]
    for cam,frame in scene.frames.items():
        uv,z,_=rgbd._project(c,frame)
        if not np.isfinite(uv).all() or z<=0:continue
        x,y=np.rint(uv).astype(int)
        if x<1 or y<1 or x>=frame[0].shape[1]-1 or y>=frame[0].shape[0]-1:continue
        patch=frame[0][y-1:y+2,x-1:x+2].reshape(-1,3)
        px,dep,_=rgbd._project(patch,frame)
        valid=np.isfinite(patch).all(1)&np.any(patch!=0.,axis=1)&(np.abs(px-[x,y])<=1.5).all(1)
        # Occlusion abstains. Observed old depth vetoes vacancy.
        if (valid&(abs(dep-z)<=eps)).sum()>=3:return False
        if (valid&(dep>z+eps)).sum()>=5:reads.append(cam)
    return any(_independent(scene.frames[a],scene.frames[b],eps) for a,b in combinations(reads,2))


def valid_target(scene,w):
    if w['name'] is None:return True
    q=scene.get(w['name'])
    before=w['support']
    if not q or q['id']!=before['id'] or w['name'] in scene.failures:return False
    if (q['state']!='visible' or q.get('last_seen')!=scene.st.step
            or q['status'] not in ('unverified','corroborated') or not scene.bindarm(w['name'],w['arm'])):return False
    eps=min(float(before['sigma']),float(q['sigma']),CLEARANCE)
    return all(np.linalg.norm(np.asarray(q[k])-before[k])<=eps for k in ('center','anchor'))


def _sight(center,views,frames):
    out={}
    for cam in views:
        f=frames[cam]
        e=f[3]
        eye=-e[:,:3].T@e[:,3]
        _,_,unit=rgbd._project(center,f)
        out[cam]=(eye,unit)
    return out


def _new_view(previous,now):
    # Reject unrelated RGB changes and duplicates. Require a different
    # viewing position from a camera that actually sees the measured load.
    for name in previous.keys() & now.keys():
        origin,unit=previous[name]
        eye,pixel=now[name]
        if np.linalg.norm(origin-eye)>2*max(unit,pixel):return True
    return False


def _surround(scene,w,center):
    # Re-test the visible surround with a current object fit. The hand
    # has let go, so no manipulation/attachment claims are made here.
    obj=dict(w['load'],center=center.tolist())
    target=scene.get(w['name'])
    if not target or target['id']!=w['support']['id'] or target['state']!='visible':return False
    if target['last_seen']!=scene.st.step or w['name'] in scene.failures:return False
    tol=min(float(target['sigma']),CLEARANCE)
    if np.linalg.norm(np.asarray(target['center'])-w['support']['center'])>tol:return False
    need=np.linalg.norm(center[:2]-w['site'][:2])+np.linalg.norm(obj['size'][:2])/2+tol
    candidates=[]
    for f in scene.frames.values():
        view=entity10._support_view(f,w['site'],w['radius'],tol,np.asarray(target['color'],float),payload=obj)
        if not view:continue
        rad,eye,u,veto,ring=view
        if veto<=need:return False
        if ring and rad>max(need,ring+2*u):candidates.append((eye,u))
    return any(np.linalg.norm(a-b)>4*max(u,v) for (a,u),(b,v) in combinations(candidates,2))


def check(scene,w):
    """Two fresh post-opening measurements. Read-only for robot and scene."""
    if w is None:return _unknown('no measured payload and destination')
    step=scene.st.step
    def finish(value,prior=None):
        w.update(previous=prior,step=step,verdict=dict(value,observed_step=step))
        return deepcopy(w['verdict'])
    if step<w['step']:return _unknown('older observation')
    if scene.st.terminated or scene.st.truncated:return finish(_unknown('terminal'))
    if not valid_target(scene,w):return finish(_unknown('check destination binding or visibility',fresh=False))
    if step==w['step']:return deepcopy(w['verdict'])
    tcp,rot,g=rgbd._hand(scene.st,w['arm'])
    if g<.5:return finish(_unknown('hand has not opened or has closed again'))
    if not scene.frames:return finish(_unknown('missing views'))
    digest=_fingerprint(scene.frames)
    same=digest==w['last_digest']
    unchanged=all(np.allclose(x,y,rtol=0,atol=1.e-7) for x,y in zip((tcp,rot),w['last_hand']))
    w.update(last_digest=digest,last_hand=(tcp.copy(),rot.copy()))
    if step>w['step']+1:return finish(_unknown('observation gap',fresh=False))
    if same and unchanged:
        # Same observation, keep its timestamp and abstain from new permission.
        out=dict(w['verdict'],fresh=False)
        if out['action']=='continue':out['action']='inspect'
        w.update(step=step,verdict=out)
        return deepcopy(out)
    if digest in w['digests'] or not getattr(scene,'_fresh',False):
        return finish(_unknown('repeated observation or inconsistent pose',fresh=False))
    w['digests'].add(digest)
    h=w['load']
    hand=tcp+rot@w['local']
    if w['name'] is None:return finish(_surface_test(scene,w,tcp,rot))
    match=_seen(scene,w,hand)
    if match is None:return finish(_unknown('need unique matching load in independent views'))
    center,views,eps=match
    old=np.asarray(h['center'])
    same=np.linalg.norm(center-old)<=2*eps
    follows=np.linalg.norm(center-hand)<=2*eps
    info=dict(location=center.tolist(),views=views,destination=w['name'],load=h['id'])
    if np.linalg.norm(hand-old)<np.linalg.norm(h['size'])*.5+eps:
        return finish(_unknown('hand and intended location not separated',**info))
    if same:
        if not _surround(scene,w,center):return finish(_unknown('check support and surrounding area',**info))
        kind='consistent'
    elif not _vacant(scene,w,eps):
        return finish(_unknown('earlier position not confirmed empty',**info))
    elif follows:kind='retained'
    else:kind='displaced'
    prev=w.get('previous')
    note=dict(kind=kind,center=center,hand=hand,eps=eps,sight=_sight(center,views,scene.frames))
    if not prev or prev['kind']!=kind:
        return finish(_unknown('check '+kind+' hypothesis on a new view',**info),note)
    if not _new_view(prev['sight'],note['sight']):
        return finish(_unknown('need another viewing position',fresh=False,**info),prev)
    shift=np.linalg.norm(center-prev['center'])
    if (kind=='retained' and np.linalg.norm(hand-prev['hand'])<=eps+prev['eps']) or (
        kind!='retained' and shift>eps+prev['eps']):
        return finish(_unknown('inconclusive motion history',**info),note)
    action,reason={
      'consistent':('continue','observed at intended location after withdrawal'),
      'retained':('inspect_gripper','observations still follow the hand'),
      'displaced':('relocalize','observed away from the pre-opening site')
    }[kind]
    return finish(dict(status=kind,action=action,reason=reason,**info),note)

