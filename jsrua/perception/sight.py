"""Rank two existing open-hand views by unresolved local surface coverage.

A nearby return is not an object label. All projected visibility is predictive
only. This module neither plans nor changes contact, motion or binding rights.
"""
import numpy as np
from scipy.spatial import cKDTree

from binding7 import carry6 as rgbd, clip
import jsrua.planning.front_layer as grasp10
import jsrua.perception.visibility as view
from jsrua.memory.observations import anchor_pixel

_REGIONS = ('link7', 'link8', 'shaft')


def _regions(scene, row, source, basis, fingers, known):
    """Fixed nominal closure at the measured site, for both camera choices.

    Sample single-view returns outside the supported patch, not the blank
    pixels behind them. No interpolation, label transfer or back-face fit.
    """
    opened, closed, radii, _ = fingers
    anchor = np.asarray(row['anchor'])
    sigma = float(row['sigma'])
    frame = scene.frames[source]
    xyz, rgb, _, _ = frame
    radius = np.linalg.norm(opened, axis=1).max()+radii.max()+grasp10.CLEARANCE
    loc = xyz-anchor
    keep = np.isfinite(xyz).all(2) & np.any(xyz != 0., axis=2)
    keep &= np.sum(loc*loc, axis=2) <= radius**2
    v, u = np.where(keep)
    if len(v) < 4:
        return {}
    pts = xyz[v,u].astype(float)
    uv, z, scale = rgbd._project(pts, frame)
    live = (rgbd.visible(z, 0) & (abs(uv-np.c_[u,v]).max(1) <= 1.5)
            & (cKDTree(known).query(pts)[0] > sigma))
    # A distinct registered patch is a competing explanation, not a hole
    # in the selected object's geometry. Keep its ownership independent.
    for t in getattr(getattr(scene, 'mem', None), '_tracks', {}).values():
        samples = getattr(t, 'surface_samples', ())
        if not samples or t.row.get('state') not in ('visible','held','occluded'):
            continue
        if len(samples[0]):
            live &= cKDTree(samples[0]).query(pts)[0] > max(sigma, t.row['sigma'])
    # Point to swept sphere distances, in the fixed orientation of the
    # original proposal. No search over different contact sites or grasps.
    rel = (pts-anchor) @ basis
    delta = closed-opened
    q = rel[:,None]-opened
    t = np.clip(np.sum(q*delta, axis=2)/np.maximum(np.sum(delta**2, axis=1), 1.e-12), 0., 1.)
    gap = np.linalg.norm(q-t[:,:,None]*delta, axis=2)-radii
    out = {}
    for label, block in zip(_REGIONS, (gap[:,:2], gap[:,2:4], gap[:,4:])):
        ix = np.flatnonzero(live & (block.min(1) < grasp10.CLEARANCE))
        if len(ix) < 4:
            continue
        # One representative per half-resolution cell, cap CPU work per
        # region without limiting the complete cloud used for occlusion.
        ix = ix[np.unique(np.floor(pts[ix]/(.5*sigma)),axis=0,return_index=True)[1]]
        if len(ix) > 96:
            ix = ix[np.linspace(0,len(ix)-1,96,dtype=int)]
        colors = rgb[v[ix],u[ix]].astype(float)
        unit = float(np.median(scale[ix]))
        hit, free, bad, src = rgbd._rays(pts[ix], colors, unit, scene.frames)
        single = hit & ~free & ~bad & src[source]
        for cam, votes in src.items():
            if cam != source:
                single &= ~votes
        same = rgbd._similar(colors, np.asarray(row['color']))[single]
        ix = ix[single]
        if len(ix) >= 4 and rgbd._span(pts[ix],unit):
            out[label] = (pts[ix], np.c_[v[ix],u[ix]], unit, int(same.sum()))
    return out


def _projector(frame, hand, goal, basis, fingers, scene, sigma):
    """Project current returns and the hypothetical open finger envelopes."""
    xyz,K,E = view._frame(frame)
    h,w = xyz.shape[:2]
    W = E[:,:3] @ view._basis(hand.tcp_quat) @ basis.T
    P = np.column_stack((W,E[:,:3]@hand.tcp_pos+E[:,3]-W@goal))
    eye = view._eye(P)
    fingers_xyz = goal+fingers[0]@basis.T-eye
    def project(x):
        uv,z = view._project(x,K,P)
        u,v = np.rint(uv).astype(int).T
        inside = clip.visible(z,0.)&(u>=0)&(u<w)&(v>=0)&(v<h)
        return inside,u,v,z
    depth = np.full((h,w),np.inf)
    for f in scene.frames.values():
        x = f[0].reshape(-1,3)
        depth0=x@f[3][2,:3]+f[3][2,3]
        x = x[np.isfinite(x).all(1)&np.any(x!=0.,axis=1)&clip.visible(depth0,0.)]
        _,u,v,z = project(x)
        # An obstacle observed by another eye may obstruct within the clip.
        ok=(z>0)&(u>=0)&(u<w)&(v>=0)&(v<h)
        np.minimum.at(depth, (v[ok],u[ok]), z[ok])
    def clear(x):
        inside,u,v,z = project(x)
        foreground = inside & (depth[v.clip(0,h-1),u.clip(0,w-1)] < z-sigma)
        rays = x-eye
        length = np.linalg.norm(rays,axis=1)
        rays /= np.maximum(length[:,None],1.e-12)
        along = rays @ fingers_xyz.T
        gap = np.linalg.norm(fingers_xyz[None]-along[:,:,None]*rays[:,None],axis=2)
        shadow = ((along>0.)&(along<length[:,None])&(gap<fingers[2])).any(1)
        return inside & ~foreground & ~shadow, inside, foreground, shadow
    # A point barely outside the image can move by one measurement
    # uncertainty. Do not trade away regions clearly beyond that border.
    def outside(x):
        uv,z = view._project(x,K,P)
        dist = np.maximum(-uv,uv-[w-1,h-1])*z[:,None]/[K[0,0],K[1,1]]
        return ~clip.visible(z,0.)|(dist.max(1)>sigma)
    return eye, clear, outside


def _support(pts,unit):
    return len(pts)>=4 and bool(rgbd._span(pts,unit))


def compare(scene, arm, row, goal, quats, *, frames=None):
    """Prefer index 1 only for a supported new patch, preserving index 0 on doubt.

    The caller supplies two otherwise eligible poses for *one* open overhead
    inspection. Optional frames are the corresponding visibility10.framing
    reports at this same TCP. No plan, route or prepare call is made here.
    """
    out = dict(preferred=0, predicted_only=True, reason='insufficient evidence',
               regions={}, candidates=[{},{}])
    def keep(why):
        out['reason'] = why
        return out
    try:
        st = scene.st
        if (arm not in ('left','right') or st.terminated or st.truncated
            or not row or row.get('state')!='visible' or row.get('last_seen')!=st.step
            or row.get('step',st.step)!=st.step or row.get('branch')=='rebind'
            or row.get('status') not in ('unverified','corroborated')):
            return keep('need current unladen inspection')
        hand = st.arm(arm)
        if (not .5<=hand.gripper<=1. or
            (hasattr(scene,'mem') and scene.mem.held(arm) is not None)):
            return keep('need open free hand')
        goal = view._array(goal,(3,))
        a,c,size = (view._array(row[k],(3,)) for k in ('anchor','center','size'))
        s = float(row['sigma'])
        if (not 0<s<np.inf or (size<=0).any() or goal[2]<=c[2]+size[2]/2+2*s
            or (abs(goal[:2]-c[:2])>size[:2]/2+s).any() or len(quats)!=2):
            return keep('not an overhead inspection')
        rot = [view._basis(q) for q in quats]
        if rot[0][2,0]>=-1.+1.e-3 or not np.allclose(rot[0]@np.diag([1,-1,-1]),rot[1],atol=1.e-5):
            return keep('not a symmetric wrist pair')
        if frames is None:
            frames = [view.framing(scene,arm,row,goal,q) for q in quats]
        if len(frames)!=2 or any(not f or not f.get('in_frame') or not f.get('distinct_ray')
                                or not np.allclose(goal,f['tcp'],atol=1.e-7,rtol=0)
                                or not .5<=f['coverage']<=1. or f.get('occluder_views')
                                or (f.get('facing') or {}).get('side') not in ('front','edge')
                                for f in frames):
            return keep('preserve anchor visibility')
        if (frames[0]['facing']['side']=='front' and frames[1]['facing']['side']!='front'):
            return keep('preserve front view')
        if len(frames[0]['anchor_views'])!=1:
            return keep('no unresolved common source')
        source, = frames[0]['anchor_views']
        if frames[1]['anchor_views']!=[source] or source not in row['views']:
            return keep('no unresolved common source')
        observed = view._frame(scene.frames[source])
        color = view._array(row['color'],(3,))
        unit = float(row.get('scale',s/3))
        if not 0<unit<=s or anchor_pixel(a,color,s,unit,scene.frames[source]) is None:
            return keep('need source centre pixel')
        hit,_,_,src = rgbd._rays(a[None],color[None],unit,scene.frames)
        if not hit[0] or not src[source][0] or any(v[0] for k,v in src.items() if k!=source):
            return keep('no unresolved common source')
        known = view._points(observed,c,size,a,s)
        if known is None:
            return out
        fingers = grasp10._fingers(arm,hand.gripper)
        regions = _regions(scene,row,source,rot[0],fingers,known)
        if not regions:
            return keep('no supported single-view finger region')
        cameras = [_projector(scene.frames[arm+'_wrist'],hand,goal,b,fingers,scene,s)
                   for b in rot]
        for f,(eye,test,_) in zip(frames,cameras):
            if (not np.allclose(eye,f['eye'],rtol=0,atol=1.e-6) or not test(a[None])[0][0]):
                return keep('stale or obstructed anchor projection')
        if (cameras[0][1](known)[1]&cameras[1][2](known)).any():
            return keep('preserve current target coverage')
        gained = []
        loss = False
        for label,(pts,rc,unit,same) in regions.items():
            out['regions'][label] = dict(samples=len(pts),source=source,similar_color=same,
                                         ownership='unknown')
            masks = []
            faces = [view.facing(scene.frames[source],p,cameras[0][0],s) for p in pts]
            for j,(eye,test,_) in enumerate(cameras):
                clear,inside,occ,shadow = test(pts)
                rays = eye-pts
                rays /= np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1.e-12)
                front = np.array([bool(f) and ray@f['normal']>f['band']
                                  for ray,f in zip(rays,faces)])
                good = clear & front
                masks.append(good)
                out['candidates'][j][label] = dict(front_clear=int(good.sum()),
                    in_frame=int(inside.sum()),foreground=int(occ.sum()),
                    finger_shadow=int((shadow&inside).sum()))
            plus = masks[1]&~masks[0]
            minus = masks[0]&~masks[1]
            loss |= _support(pts[minus],unit)
            if (_support(pts[plus],unit) and plus.sum()>minus.sum()
                and (plus.sum()-minus.sum())/len(pts)>frames[0]['coverage']-frames[1]['coverage']):
                gained.append(label)
                out['regions'][label]['check_rc'] = rc[plus][0].tolist()
        if gained and not loss:
            out.update(preferred=1,reason='additional unresolved surface in view',gain=gained)
        else:
            out['reason']='no unambiguous local gain'
        return out
    except (ValueError,TypeError,AttributeError,KeyError,IndexError,np.linalg.LinAlgError):
        return keep('incomplete inspection evidence')

def preserve_section(scene,arm,goal,quats,record):
    """The same measured crest must not lose any predicted clear samples."""
    out=dict(preserved=False,counts=[],lost=None)
    try:
        h=record['hint']
        if (h['step']!=scene.st.step or h['arm']!=arm or len(quats)!=2 or
                not h['inspect_only'] or h['ownership']!='unknown'):return out
        hand=scene.st.arm(arm)
        g=view._array(goal,(3,))
        x=np.asarray(record['x'],float)
        if not _support(x,record['unit']) or not np.isfinite(x).all():return out
        fingers=grasp10._fingers(arm,hand.gripper)
        masks=[]
        for q in quats:
            _,project,_=_projector(scene.frames[arm+'_wrist'],hand,g,
                      view._basis(q),fingers,scene,record['band'])
            clear=project(x)[0]
            masks.append(clear)
            out['counts'].append(int(clear.sum()))
        lost=int((masks[0]&~masks[1]).sum())
        out.update(preserved=lost==0,lost=lost)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,np.linalg.LinAlgError):
        pass
    return out


def _outside_votes(frames,pts,sigma):
    """Probe depth *past* the candidate edge. Unknown stays unknown."""
    free=np.zeros(len(pts),bool)
    hit=np.zeros_like(free)
    for frame in frames.values():
        uv,z,_=rgbd._project(pts,frame)
        u,v=np.rint(uv).astype(int).T
        xyz,_,_,E=frame
        valid=clip.visible(z,0.)&(u>=0)&(u<xyz.shape[1])&(v>=0)&(v<xyz.shape[0])
        if not valid.any():continue
        p=xyz[v[valid],u[valid]]
        depth=p@E[2,:3]+E[2,3]
        observed,_,pitch=rgbd._project(p,frame)
        live=(np.isfinite(p).all(1)&np.any(p!=0,axis=1)&clip.visible(depth,0.)
              &(abs(observed-np.c_[u[valid],v[valid]]).max(1)<=.5))
        margin=np.maximum(sigma,pitch)
        free[valid]|=live&(depth>z[valid]+margin)
        hit[valid]|=live&(abs(depth-z[valid])<=margin)
    return free&~hit


def _head_keeps(scene,x,model,sig):
    f=scene.frames.get('head')
    if f is None:return False
    uv,z,_=rgbd._project(x,f)
    u,v=np.rint(uv).astype(int).T
    if not (clip.visible(z,0.)&(u>=0)&(u<f[0].shape[1])&(v>=0)&(v<f[0].shape[0])).all():return False
    actual=f[0][v,u]
    if not (np.linalg.norm(actual-x,axis=1)<=sig).all():return False
    # Visibility of these target pixels from the fixed eye after moving.
    centers,radii=model
    eye=view._eye(f[3])
    ray=x-eye
    depth=np.linalg.norm(ray,axis=1)
    ray/=depth[:,None]
    d=centers-eye
    t=np.minimum(np.maximum(ray@d.T,0.),depth[:,None])
    return bool((np.linalg.norm(d[None]-t[:,:,None]*ray[:,None],axis=2)>radii+sig).all())


def side_rank(scene,arm,row,current,report,pairs,unknown,section):
    """An observation objective, never a register of free or occupied voxels."""
    hand=scene.st.arm(arm)
    wrist=scene.frames[arm+'_wrist']
    fingers=grasp10._fingers(arm,hand.gripper)
    anchor=np.asarray(row['anchor'])
    sig=float(row['sigma'])
    info=current['inspection']
    old=current.get('framing') or {}
    path=np.asarray(current['end'])
    pixels=np.vstack((anchor,np.asarray(pairs).reshape(-1,3),np.asarray(unknown).reshape(-1,3)))
    def camera(g,q):
        return _projector(wrist,hand,g,view._basis(q),fingers,scene,sig)[:2]
    before,test=camera(path,current['quat'])
    keep=test(pixels)[0]
    if not keep[0]:return None
    diagnostics=report['guidance']=dict(changed=False,model='predicted_visibility_only')
    # Probe a pad-size neighbourhood just outside each trial contact,
    # following WorldRUA grasp.py. Rays must pass beyond the test depth.
    # Hands move, so never turn a blocked ray into a permanent wall.
    if pairs:
        ends=np.asarray(pairs[0])
        y=np.asarray(report['jaw_axis'])
        r=max(sig,float(min(fingers[2][:4])))
        side=np.cross(y,[0.,0.,1.])
        grid=np.array([i*side+[0.,0.,j] for i in (-.5,0.,.5) for j in (-.5,0.,.5)])
        probes=ends[:,None,:]+np.array([1.,-1.])[:,None,None]*y*(r+sig)+grid*r
        vote=_outside_votes(scene.frames,probes.reshape(-1,3),sig).reshape(2,-1).sum(1)
        diagnostics.update(outer_free_votes=vote.tolist(),total_per_side=len(grid))
        if np.min(vote)*2>len(grid) and not unknown:return None
    side_needed=bool(pairs and np.min(vote)*2<=len(grid))
    if side_needed:
        # Ties: request the side least exposed from the actual source eyes.
        prior=[view._eye(scene.frames[k][3]) for k in row['views']]
        directions=[y,-y]
        def exposure(eye,i):
            vec=eye-ends[i]
            return float(vec@directions[i]/max(1.e-9,np.linalg.norm(vec)))
        idx=min(range(2),key=lambda i:(vote[i],max(exposure(e,i) for e in prior)))
        aim=ends[idx]
        diagnostics.update(pad=('link7','link8')[idx],axis=directions[idx].tolist(),
                           objective='outer_exposure',require_blockers=len(unknown))
        def quality(eye):return exposure(eye,idx)
        def required(clear):
            ok=clear(probes[idx])[0]
            return ok.sum()>len(grid)//2 and clear(ends)[0][idx]
    elif unknown:
        # No viable opposing pair. Separate the shaft/surface witnesses
        # in the image instead of looking along the contested distance.
        aim=np.asarray(unknown[0])
        line=aim-(np.asarray(unknown[1]) if len(unknown)>1 else anchor)
        span=np.linalg.norm(line)
        if span<=2*sig:return None
        line/=span
        diagnostics.update(separate_witness=True,objective='separate_witness',require_blockers=len(unknown))
        def quality(eye):
            vec=eye-aim
            return float(np.linalg.norm(np.cross(vec,line))/max(np.linalg.norm(vec),1.e-9))
        def required(clear):return clear(np.asarray(unknown))[0].all()
    else:return None
    # Require an improvement larger than direction uncertainty, preserve
    # visible points, aperture and already prioritized section evidence.
    start=quality(before)
    diagnostics.update(baseline_score=start)
    def rank(f,g,q,model=None):
        eye=np.asarray(f['eye'])
        gain=quality(eye)
        if (gain<=max(0.,start)+sig*(1./np.linalg.norm(before-aim)+1./np.linalg.norm(eye-aim))
                or g[2]<path[2]-1.e-9 or f['coverage']<old.get('coverage',info.get('coverage',0.))
                or (old.get('facing') or {}).get('side')=='front' and (f.get('facing') or {}).get('side')!='front'
                or view._same_ray(aim,before,eye,sig)):return None
        _,clear=camera(g,q)
        visible=clear(pixels)[0]
        if not visible[0] or not required(clear) or not visible[1+2*len(pairs):].all():return None
        lost=keep&~visible
        # Only provisional contact endpoints may rely on the stationary
        # head camera. Retain all blockers, the anchor and the blind side
        # in the wrist. No assumption that a future receipt will agree.
        if lost.any():
            if not pairs or lost[1+2*len(pairs):].any() or model is None:return None
            if not _head_keeps(scene,pixels[lost],model,sig):return None
        if section:
            x=np.asarray(section['x'])
            if np.any(test(x)[0]&~clear(x)[0]):return None
        return gain
    if side_needed:rank.aim=(aim,directions[idx])
    return rank
