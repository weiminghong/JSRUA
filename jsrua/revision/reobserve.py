"""Read-only search hints when local remeasurement cannot recover a named site.

Only calibrated RGB-D and the public hand poses enter the search. A changed,
similarly coloured surface may instead be a distractor, a shadow or newly
visible background. Return pixel pairs to inspect, never a pose or binding.
"""
import numpy as np
import jsrua.scene.compiler as compiler9
import jsrua.planning.views as decision10
import jsrua.memory.observations as memory9
from binding7 import carry6 as rgbd


def _changed(prior,point,color,unit):
    """Difference relative to the registration frame in the same world ray.

    Reproject into each original camera. Require local spatial support,
    not a changed pixel, and abstain outside the old view. A nearer surface in
    the reference is only an appearance change, never evidence of displacement.
    """
    if prior is None:return 0,0
    w,image,_,_=prior
    uv,z,u=rgbd._project(point,prior)
    if not np.isfinite(uv).all() or not rgbd.visible(z,0.):return 0,0
    c,r=np.rint(uv).astype(int)
    if not (1<=r<len(w)-1 and 1<=c<w.shape[1]-1):return 0,0
    sl=np.s_[r-1:r+2,c-1:c+2]
    v,d,_=rgbd._project(w[sl],prior)
    expected=np.indices((3,3))[::-1].transpose(1,2,0)+[c-1,r-1]
    ok=(np.isfinite(v).all(-1)&rgbd.visible(d,0.)&np.any(w[sl]!=0.,axis=-1)&
        (np.abs(v-expected).max(-1)<.5))
    contrast=ok&~compiler9._appearance(image[sl],color)
    changed=ok&((np.abs(d-z)>3*max(u,unit))|contrast)
    return int(changed[1,1] and changed.sum()>=5),int(contrast[1,1] and contrast.sum()>=5)


def _same_surface(frame,point,color,unit):
    uv,z,u=rgbd._project(point,frame)
    if not np.isfinite(uv).all() or not rgbd.visible(z,0.):return False
    col,row=np.rint(uv).astype(int)
    x,image,_,_=frame
    if not (0<=row<len(x) and 0<=col<x.shape[1]):return False
    q=x[row,col]
    if not np.isfinite(q).all() or not q.any():return False
    pixel,d,_=rgbd._project(q,frame)
    return bool(rgbd.visible(d,0.) and np.max(abs(pixel-[col,row]))<.5 and
                np.linalg.norm(q-point)<=3*max(u,unit) and
                compiler9._appearance(image[row,col],color))


def _hints(scene,name,retired=None,previous=None):
    st=scene.st
    mem=scene.mem
    if (not scene._fresh or st.terminated or st.truncated or mem._ended
            or st.step!=mem._step or name in scene.failures):return {}
    uid=scene.labels.get(name)
    if not uid or uid in mem._pending.values():return {}
    row=scene.get(name)
    track=mem._tracks.get(uid)
    if (not row or row['id']!=uid or row['step']!=st.step or not track
            or row['state'] not in ('unknown','occluded','contradicted')
            or row['arm'] or track.contact):return {}
    reference=track.initial or (retired if row['state']=='contradicted' and
            row.get('reason')=='observed_free_space' else None)
    if not reference:return {}
    # Use the selected part's observed appearance when present, not its parent.
    ref=scene.features.get(name,row)
    if ref['id']!=uid:return {}
    color=np.asarray(ref['color'],float)
    anchor=np.asarray(ref['anchor'],float)
    if (color.shape!=(3,) or not np.isfinite(color).all() or not color.any()
            or anchor.shape!=(3,) or not np.isfinite(anchor).all()):return {}
    frames=scene.frames
    if len(frames)<2 or set(frames)-set(compiler9.depth.CAMS):return {}
    # Reject malformed arrays. A missing or clipped view must not count.
    if any(len(f)!=4 or len(f[0].shape)!=3 for f in frames.values()):return {}
    if any(min(f[0].shape[:2])<3 for f in frames.values()):return {}
    views={cam:compiler9._view(frame) for cam,frame in frames.items()}
    for view in views.values():
        R=view['e'][:,:3]
        if np.linalg.det(R)<=0 or not np.allclose(R.T@R,np.eye(3),atol=1.e-5):return {}
    if not all(view['valid'].any() for view in views.values()):
        # A missing third camera is not evidence against a valid stereo pair.
        views={cam:v for cam,v in views.items() if v['valid'].any()}
        if len(views)<2:return {}
        frames={cam:frames[cam] for cam in views}
    sites,_=compiler9._sites(frames,views)
    hands={arm:rgbd._hand(st,arm) for arm in ('left','right')}
    options=[]
    for k,(camera,rc) in enumerate(sites):
        pos=tuple(rc)
        if not views[camera]['valid'][pos]:continue
        point=np.asarray(frames[camera][0][pos],float)
        rgb=np.asarray(frames[camera][1][pos],float)
        unit=float(views[camera]['scale'][pos])
        if (np.linalg.norm(point-anchor)<=max(ref['sigma'],3*unit)
                or not compiler9._appearance(rgb,color)):continue
        # We can exclude wrist, palm and finger sweeps, not all robot geometry.
        if not all(memory9._external(((point-x)@R)[None],arm,unit)[0]
                   for arm,(x,R,_) in hands.items()):continue
        probe=dict(state='visible',step=st.step,last_seen=st.step,anchor=point,
                   color=rgb,scale=unit,sigma=3*unit)
        evidence=decision10.site_evidence(scene,probe)
        pairs=[p for p in evidence['pairs'] if camera in p]
        if not pairs:continue
        measured={v['camera']:v for v in evidence['sites']}
        for pair in pairs:
            peer=next(i for i in pair if i!=camera)
            check=measured[peer]
            pixel=tuple(check['rc'])
            other=frames[peer]
            if not views[peer]['valid'][pixel] or not compiler9._appearance(other[1][pixel],color):continue
            if not all(memory9._external(((other[0][pixel]-x)@R)[None],arm,unit)[0]
                       for arm,(x,R,_) in hands.items()):continue
            # A depth change alone may be another face of an existing
            # distractor. Require some fresh appearance support too.
            changes=[_changed(reference.get(cam),point,color,unit) for cam in pair]
            changed,contrast=map(sum,zip(*changes))
            if not contrast:continue
            # A distractor absent at registration but already present
            # before this motion is not a new lead. Check the same world
            # point in the previous cameras, even if the wrist moved.
            if previous is not None:
                latest=[_changed(previous.get(cam),point,color,unit) for cam in pair]
                changed,contrast=map(sum,zip(*latest))
                if not contrast:continue
                if any(_same_surface(f,point,rgb,unit) for f in previous.values()):continue
            gap=np.linalg.norm(point-other[0][pixel])
            item=dict(camera=camera,rc=list(map(int,rc)),paired_camera=peer,
                      paired_rc=list(map(int,pixel)),gap_mm=round(1000*float(gap),2),
                      changed_views=changed)
            # This is a ranking for observation only. Never choose by fitted
            # similarity alone or infer an old id from a new pixel.
            chroma=np.linalg.norm(rgb/max(16.,np.linalg.norm(rgb))-color/max(16.,np.linalg.norm(color)))
            options.append(((-changed,-contrast,chroma,k,gap),point,item))
    chosen=[]
    span=max(float(np.linalg.norm(row['size'])),float(ref['sigma']))
    for _,point,item in sorted(options,key=lambda x:x[0]):
        if any(np.linalg.norm(point-other)<=span for other,_ in chosen):continue
        chosen.append((point,item))
        if len(chosen)>=2:break
    if not chosen:return {}
    return dict(step=int(st.step),action='inspect',identity='unknown',
                candidates=[it for _,it in chosen])


def suggestions(scene,name,*,retired=None,previous=None):
    """After a failed local refresh. The caller retains the original failure."""
    try:
        return _hints(scene,name,retired,previous)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,FloatingPointError):
        return {}

