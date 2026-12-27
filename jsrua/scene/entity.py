"""Current operational view from the one shared scene. No scene semantics from a scorer."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import jsrua.planning.geometry as geometry8
from rsr.perception import features as fit
from binding7 import carry6 as rgbd
from binding7.routine import ARMS
import jsrua.planning.views as decision10
import jsrua.planning.path as path9
if geometry8._UPSTREAM not in Path(fit.__file__).resolve().parents:
    raise ImportError('WorldRUA feature version mismatch')

def changed(a,b):
    return a.keys()!=b.keys() or any(
        not np.array_equal(a[k][j],b[k][j],equal_nan=True) for k in a for j in (0,1,3))

def _locations(track,frames):
    if not frames or not hasattr(track,'xyz'):return {}
    hits,empty,bad,by,points,_=rgbd._rays(track.xyz,track.colors,track.unit,frames,measure=True)
    pts=points[hits&~empty&~bad]
    if len(pts)<4 or not rgbd._span(pts,track.unit):return {}
    ob=fit.obb(pts)
    axis=np.asarray(ob['long_axis'])
    proj=pts@axis
    xyz=lambda p:[round(float(x),6) for x in p]
    center=pts[np.linalg.norm(pts-pts.mean(0),axis=1).argmin()]
    sites={'surface':xyz(center)}
    width,length=ob['size'][1],ob['size'][0]
    if length>width+2*track.row['sigma']:
        sites.update(end_a=xyz(pts[proj.argmin()]),end_b=xyz(pts[proj.argmax()]))
    v=pts-pts.mean(0)
    _,_,basis=np.linalg.svd(v,full_matrices=False)
    n=basis[-1]
    err=float(np.sqrt(np.mean((v@n)**2)))
    if n[2]<0:n=-n
    return dict(locations=sites,axis=ob['long_axis'],extent=ob['size'],
                normal=xyz(n) if err<=track.unit else None,plane_rms_mm=round(err*1000,2),samples=len(pts))

def _cavity(frames,item):
    # No free column or empty-space claim from an unobserved region.
    if (not frames or not item.get('normal') or item['normal'][2]<.95 or
        min(item['extent'][:2])<.04):return None
    p=np.asarray(item['locations']['surface'])
    axis=np.asarray(item['axis'])
    floor=dict(center=p.tolist(),u_dir=axis,v_dir=np.cross([0.,0.,1.],axis),
               extent_u=item['extent'][0],extent_v=item['extent'][1])
    chunks=[]
    for xyz,*_ in frames.values():
        dist=np.linalg.norm(xyz[:,:,:2]-p[:2],axis=2)
        valid=(dist<np.linalg.norm(item['extent'][:2])*.5+.04)&np.isfinite(xyz).all(2)&(xyz[:,:,2]>p[2])
        chunks.append(xyz[valid])
    around=np.concatenate(chunks)
    if len(around)<40:return None
    c=fit.cavity(around,floor)
    if not c:return None
    return dict(mouth=c['open_top_center'],depth=c['depth'],walls=c['walls_seen'],
                state='inspect_only',clear_column='unknown')

def _payload_pixels(eye,points,colors,payload,valid):
    """Require current RGB and depth at the *front* of the carried proxy."""
    c=np.asarray(payload['center'],float)
    half=np.asarray(payload['size'],float)/2
    tol=min(float(payload['sigma']),path9.CLEARANCE)
    keep=np.zeros(len(points),bool)
    idx=np.flatnonzero(valid)
    if not len(idx):return keep
    xyz=points[idx]
    rays=xyz-eye
    length=np.linalg.norm(rays,axis=1)
    rays/=np.maximum(length[:,None],1.e-12)
    parallel=np.abs(rays)<1.e-12
    inv=1./np.where(parallel,1.,rays)
    near=(c-half-eye)*inv
    far=(c+half-eye)*inv
    outside=(np.abs(eye-c)>half+tol)
    first=np.where(parallel,-np.inf,np.minimum(near,far)).max(axis=1)
    last=np.where(parallel,np.inf,np.maximum(near,far)).min(axis=1)
    match=rgbd._similar(colors[idx],np.asarray(payload['color'],float))
    keep[idx]=(match&~np.any(parallel&outside,axis=1)&(first>0.)&(last>=first-1.e-9)&
               (np.abs(length-first)<=tol)&(np.abs(xyz-c)<=half+tol).all(1))
    return keep


def _support_view(frame,p,limit,tolerance,color,*,payload=None):
    """Lower bound on the visible disk about the *original* XY sample.

    Reproject the disk's bounding square. Each invalid pixel footprint
    cuts the radius, including the image boundary and interior holes. A
    missing/foreground pixel cannot certify any surface hidden behind it.
    """
    xyz,rgb,K,E=frame
    eye=-E[:,:3].T@E[:,3]
    if eye[2]<=p[2]+tolerance:return None
    h,w=xyz.shape[:2]
    square=p+limit*np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])
    uv,z,unit=rgbd._project(square,frame)
    if not np.isfinite(uv).all() or not rgbd.visible(z,tolerance).all():return None
    # The centre must lie on the sensor. Include one off-image pixel on
    # each edge so clipping bounds the measured radius instead of filling it.
    mid=rgbd._project(p,frame)[0]
    if not (0<=mid[0]<=w-1 and 0<=mid[1]<=h-1):return None
    x0,y0=np.maximum(-1,np.floor(uv.min(axis=0)).astype(int))
    x1,y1=np.minimum([w,h],np.ceil(uv.max(axis=0)).astype(int))
    if x1<x0 or y1<y0:return None
    # Inverse project pixel corners onto the reference horizontal plane.
    # Reject grazing views with a horizon in the queried window.
    v,u=np.mgrid[y0:y1+2,x0:x1+2]
    rays=np.stack((u-.5,v-.5,np.ones_like(u)),axis=2)@np.linalg.inv(K).T@E[:,:3]
    if (rays[...,2]>=-1e-8).any():return None
    xy=eye[:2]-p[:2]+rays[...,:2]*((p[2]-eye[2])/rays[...,2,None])
    corners=(xy[1:,1:],xy[:-1,1:],xy[1:,:-1],xy[:-1,:-1])
    # The axis-aligned enclosing rectangle underestimates the distance
    # to the quadrilateral. Thus a missing pixel shrinks the disk early.
    lo,hi=np.minimum.reduce(corners),np.maximum.reduce(corners)
    distances=np.linalg.norm(np.maximum(np.maximum(lo,-hi),0.),axis=2)
    near=distances<limit
    if not near.any():return None
    u,v=u[:-1,:-1][near],v[:-1,:-1][near]
    holes=distances[near]
    inside=(u>=0)&(u<w)&(v>=0)&(v<h)
    ix=(v.clip(0,h-1),u.clip(0,w-1))
    pts=xyz[ix].astype(float)
    px,depth,_=rgbd._project(pts,frame)
    valid=(inside&np.isfinite(pts).all(1)&np.any(pts!=0.,axis=1)&
           rgbd.visible(depth,0)&(np.abs(px[:,0]-u)<=1.5)&(np.abs(px[:,1]-v)<=1.5))
    same_plane=np.abs(pts[:,2]-p[2])<=tolerance
    # A ray through the plane is evidence against support. A nearer
    # observation may be a mere occluder; veto only where the measured
    # point itself overhangs this footprint. An unrelated foreground
    # occlusion can still be resolved by two other unobstructed views.
    through=valid&(pts[:,2]<p[2]-tolerance)
    above=valid&(pts[:,2]>p[2]+tolerance)
    carried=np.zeros(len(pts),bool)
    if payload is not None:
        carried=_payload_pixels(eye,pts,rgb[ix].astype(float),payload,valid)
        above &= ~carried
    obstruction=np.linalg.norm(pts[above,:2]-p[:2],axis=1)
    veto=min(float(holes[through].min(initial=limit)),
             float(np.maximum(0.,obstruction-unit.max()).min(initial=limit)))
    valid &= same_plane&rgbd._similar(rgb[ix].astype(float),color)
    radius=float(holes[~(valid|carried)].min(initial=limit))
    if payload is not None:
        # The mask needs real extent and a completely observed annulus.
        # Never inpaint a projected bounding box.
        ring=None
        if carried.sum()>=4 and rgbd._span(pts[carried],float(unit.max())):
            outer=np.linalg.norm(np.maximum(abs(lo[near]),abs(hi[near])),axis=1)
            boundary=float(outer[carried].max())
            band=valid&~carried&(holes>=boundary)&(outer<=radius)
            xy=pts[band,:2]-p[:2]
            sectors=np.floor(np.arctan2(xy[:,1],xy[:,0])*(4/np.pi)).astype(int)%8
            if len(np.unique(sectors))==8:ring=boundary
        return radius,eye,float(unit.max()),veto,ring
    return radius,eye,float(unit.max()),veto


def _current_disk(track,frames):
    """Revalidate the old site's footprint using two separated, current views.

    The spatial support is bounded by compiler9._upper_face, which already
    accounts for the original mesh boundaries and holes. Never move a site
    to a larger patch. No claim about weight capacity or unseen geometry.
    """
    q=track.row
    top=q.get('upper_face')
    if not top or q.get('status')!='corroborated':return None
    p=np.asarray(top['sample'],float)
    limit=float(top.get('clearance_xy') or 0.)
    tol=min(float(q['sigma']),path9.CLEARANCE)
    if (p.shape!=(3,) or not np.isfinite(p).all() or not np.isfinite(limit) or
            not limit>tol>0.):return None
    candidates=[]
    veto=limit
    for name,frame in frames.items():
        current=_support_view(frame,p,limit,tol,np.asarray(q['color'],float))
        if current is None:continue
        radius,eye,unit,hole=current
        veto=min(veto,hole)
        if radius>max(tol,unit):candidates.append((name,radius,eye,unit))
    best=0.
    pair=None
    for j,(a,ra,ea,ua) in enumerate(candidates):
        for b,rb,eb,ub in candidates[:j]:
            if np.linalg.norm(ea-eb)<=4*max(track.unit,ua,ub):continue
            width=min(ra,rb,veto)
            if width>max(best,tol,ua,ub):
                best=width
                pair=[a,b]
    return (best,pair) if pair else None


def check_seat(scene,witness,target,payload):
    """Re-use a single pre-seat footprint behind a verified carried mask.

    Verify the visible ring in two independent current views. Holes and
    unexpected foreground truncate it. This routine does not certify the
    now-hidden area, stability, or whether an opening is authorized.
    """
    def stop(reason):
        return dict(status='unknown',reason=reason,radius=0.,views=[])
    try:
        step=scene.st.step
        if (not witness or step!=witness['step']+1 or witness['arm']!=payload['arm']
            or witness['target_id']!=target['id'] or witness['load_id']!=payload['id']
            or payload['id']==target['id'] or payload['state']!='held'
            or payload.get('measured') is not True or target['state']!='visible'
            or any(t['last_seen']!=step for t in (target,payload))
            or len(set(witness['views']))<2):
            return stop('need_current_target_and_verified_load')
        def vector(x):
            v=np.asarray(x,float)
            if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('invalid site')
            return v
        p=vector(witness['sample'])
        c=vector(payload['center'])
        size=vector(payload['size'])
        tol=min(float(target['sigma']),path9.CLEARANCE)
        eps=tol+min(float(payload['sigma']),path9.CLEARANCE)
        limit=float(witness['radius'])
        if (not np.isfinite(limit) or not limit>eps>tol>0 or np.any(size<=0)
            or np.linalg.norm(vector(target['center'])-vector(witness['center']))>tol
            or np.linalg.norm(vector(payload['offset'])-vector(witness['offset']))>2*float(payload['sigma'])
            or np.linalg.norm(size-vector(witness['load_size']))>2*float(payload['sigma'])):
            return stop('changed_geometry')
        top=target.get('upper_face')
        if top and np.linalg.norm(vector(top['sample'])-p)>tol:
            return stop('changed_support_site')
        if abs(c[2]-size[2]/2-p[2])>eps:return stop('not_at_support_height')
        needed=np.linalg.norm(c[:2]-p[:2])+np.linalg.norm(size[:2])/2+eps
        if needed>=limit:return stop('footprint_outside_prior_support')
        candidates=[]
        veto=limit
        for camera,frame in scene.frames.items():
            view=_support_view(frame,p,limit,tol,vector(target['color']),payload=payload)
            if view is None:continue
            radius,eye,unit,hole,ring=view
            veto=min(veto,hole)
            if ring and radius>needed:
                candidates.append((camera,radius,eye,unit,ring))
        if veto<=needed:return stop('contradictory_depth_at_seat')
        best=needed
        pair=[]
        for j,(a,ra,ea,ua,ma) in enumerate(candidates):
            for b,rb,eb,ub,mb in candidates[:j]:
                if np.linalg.norm(ea-eb)<=4*max(ua,ub):continue
                width=min(ra,rb,veto)
                if width>best and width>max(ma,mb)+2*max(ua,ub):
                    best=width
                    pair=[a,b]
        if not pair:return stop('need_visible_surround_and_verified_occlusion')
        return dict(status='observed',reason='current_ring_and_load_over_prior_support',
                    radius=float(best),views=pair)
    except (KeyError,TypeError,ValueError,IndexError,OverflowError,np.linalg.LinAlgError):
        return stop('invalid_support_evidence')


def catalog(scene):
    out={}
    for uid,t in scene.mem._tracks.items():
        q=t.row
        k=q['state']
        active=k in ('visible','held') and q['last_seen']==scene.st.step
        labels=[n for n,u in scene.labels.items() if u==uid]
        d=dict(step=scene.st.step,id=uid,version=q['version'],state=k,aliases=labels,views=q['views'],
               status=q['status'],scale_mm=round(1000*q['sigma'],2),
               role={n:scene.intent.get(n,{}) for n in labels},reason=q.get('reason'))
        d['color']=str(fit.color_names([q['color']])[0])
        d['parts']=[n for n,it in scene.intent.items() if it.get('parent') in labels]
        d['limits']=dict(visible_only=True,hidden_volume='unknown',other_arm_protected=True,
                         obstacle_margin_mm=1000*path9.CLEARANCE)
        d['actions']=['inspect']
        d['locations']={}
        if active and k=='visible':
            geo=_locations(t,scene.frames)
            d.update(geo)
            d['locations']['anchor']=q['anchor']
            if q.get('upper_face') and geo:
                disk=_current_disk(t,scene.frames)
                if disk:
                    d['locations']['upper']=q['upper_face']['sample']
                    d['limits'].update(visible_support_radius_m=disk[0],support_views=disk[1])
            if geo:
                cav=_cavity(scene.frames,d)
                if cav:d['possible_opening']=cav
            d['actions']+=['approach']
            if geo and q.get('status')=='corroborated':d['actions']+=['assess_contact']
            if 'upper' in d['locations']:d['actions']+=['assess_support']
            d['bounds_center']=q['center']
            d['extent_world']=q['size']
        elif active and k=='held':
            d['locations']['held_center']=q['center']
            d['holder']=q['arm']
            d['offset']=q.get('offset')
            if scene.payload(q['arm']):d['actions']+=['assess_transfer']
        d['check']=decision10.views(scene,q['anchor'])[:2]
        out[uid]=d
    return out

def refresh(scene,reason,*,fresh):
    data=catalog(scene)
    scene._entities=data
    scene._write(dict(op='scene_state',step=scene.st.step,reason=reason,fresh=fresh,
               entities=data,versions={k:r['version'] for k,r in data.items()}))
    return data

def available_site(scene,row):
    """Return a different observed pixel for inspection, never a new target.

    A tracked surface may have lost its centre. Require direct evidence at
    an actual neighbouring mesh sample and exclude the gripper sweep. Do
    not permit colour, pixel proximity or an estimated centre to rebind it.
    """
    import jsrua.memory.observations as memory9
    t=scene.mem._tracks.get(row['id'])
    if (not t or not hasattr(t,'xyz') or t.contact or row.get('arm')
            or row['state']!='visible' or scene.st.terminated or scene.st.truncated
            or t.row['last_seen']!=scene.st.step or t.row['step']!=scene.st.step
            or row['id'] in scene.mem._pending.values() or not scene.frames):return
    x=t.xyz
    live,free,bad,by=rgbd._rays(x,t.colors,t.unit,scene.frames)
    idx=np.flatnonzero(live&~free&~bad&(np.linalg.norm(x-row['anchor'],axis=1)>3*t.unit))
    if not len(idx):return
    external=np.ones(len(idx),bool)
    for arm in ARMS:
        pos,R,_=rgbd._hand(scene.st,arm)
        external&=memory9._external((x[idx]-pos)@R,arm,t.unit)
    idx=idx[external]
    if not len(idx):return
    # Prefer a previously observed sample visible in independent views.
    rank=sum(m.astype(int) for m in by.values())
    order=np.lexsort((np.linalg.norm(x[idx]-row['anchor'],axis=1),-rank[idx]))
    for j in idx[order[:8]]:
        probe=dict(row,anchor=x[j],color=t.colors[j],scale=t.unit)
        ev=decision10.site_evidence(scene,probe)
        for hit in ev['sites']:
            cam=hit['camera']
            pt=scene.frames[cam][0][tuple(hit['rc'])]
            if not all(memory9._external(((pt-p)@R)[None],arm,t.unit)[0] for arm in ARMS
                       for p,R,_ in [rgbd._hand(scene.st,arm)]):continue
            return dict(camera=cam,rc=hit['rc'],step=scene.st.step,stereo=ev['stereo'],
                        ownership='unknown',contact=False)
    return None

def describe(scene,label):
    row=scene.get(label)
    if not row:return dict(status='unknown',actions=['inspect'],locations={})
    data=getattr(scene,'_entities',None)
    if (not data or row['id'] not in data or data[row['id']]['version']!=row['version']
            or data[row['id']].get('step')!=scene.st.step):
        data=catalog(scene)
    card=deepcopy(data[row['id']])
    loc=scene.where(label)
    if label in scene.features:
        detail=loc.get('selected_site')
        card.update(views=row.get('views',[]),status=row.get('status'),reason=row.get('reason'),
                    check=[],entity_color=card['color'])
        if detail:
            measured={v['camera'] for v in detail['sites']}
            card['selected_site']=detail
            if row.get('state')=='visible':card['color']=str(fit.color_names([detail['rgb']])[0])
            if row.get('state') in ('visible','occluded','unknown'):
                card['check']=[dict(v,predicted_only=True) for v in decision10.views(
                    scene,scene.features[label]['anchor']) if v['camera'] not in measured][:2]
            if not detail['stereo'] and 'assess_contact' in card['actions']:
                card['actions'].remove('assess_contact')
    if loc.get('anchor_review'):
        review=card['anchor_review']=deepcopy(loc['anchor_review'])
        body=scene.mem.get(row['id'])
        site=available_site(scene,body)
        if site:review['inspect_surface']=site
        card['tracked_surface']=body['state']
        card['actions']=['inspect']
        card['locations'].pop('anchor',None)
        if label not in scene.features and body['state']=='visible' and label not in scene.failures:
            # A measured disk, bounds and a currently observed surface are
            # independent of our missing default ray. Never publish a substitute
            # anchor or convert the alternate inspection into a grasp.
            card['check']=[dict(v,predicted_only=True) for v in card.get('check',[])]
            card.pop('possible_opening',None)
            if 'surface' in card['locations']:card['actions'].append('review_surface')
            if 'upper' in card['locations']:card['actions'].append('assess_support')
    if loc.get('xyz') is None and not (loc.get('anchor_review') and
            label not in scene.features and row['state']=='visible' and label not in scene.failures):
        card['check']=[dict(v,predicted_only=True) for v in card.get('check',[])]
        paired=scene._search(label) if hasattr(scene,'_search') else {}
        if paired:card['search']=paired
        card.pop('possible_opening',None)
        card['limits'].pop('visible_support_radius_m',None)
        card.update(state='unknown' if card['state']=='visible' else card['state'],locations={},actions=['inspect'])
    elif card['state']=='visible' and loc.get('xyz') is not None:
        card['locations']['anchor']=loc['xyz']
        t=scene.mem._tracks.get(row['id'])
        if row.get('status')=='corroborated' and getattr(t,'surface_samples',()):
            pts=scene.mem.surface(row['id'],scene.frames,scene.st.step)
            layer=decision10.upper_patch(t,pts)
            if layer:card['layers']=layer
    card.update(step=scene.st.step,aliases=[n for n,u in scene.labels.items() if u==row['id']],
                role=deepcopy(scene.intent.get(label,{})),parts=[n for n,v in scene.intent.items() if v.get('parent')==label])
    return card

def understand(scene,focus=None,goal=None):
    names=[focus] if focus else list(scene.labels) or list(scene.mem._tracks)
    if goal and goal not in names:names.append(goal)
    entities={n:describe(scene,n) for n in names}
    rel={}
    for a,n in enumerate(names):
        for m in names[a+1:]:
            if scene.where(n)['xyz'] is None or scene.where(m)['xyz'] is None:
                rel[n+'->'+m]=dict(status='unknown')
            else:rel[n+'->'+m]=scene.relation(n,m)
    return dict(step=scene.st.step,entities=entities,relations=rel,
                placements={a:scene.placement(a) for a in getattr(scene,"_placements",{})},
                intents={a:scene.transfer(a) for a in getattr(scene,"_transfers",{})},
                surface_motion={a:r for a in ARMS if hasattr(scene,"motion_evidence") and (r:=scene.motion_evidence(a))},
                hands={a:scene.carry_state(a) for a in ARMS},alerts=scene.alerts(),
                by_arm=deepcopy(getattr(scene,'_by_arm',{})),last=deepcopy(getattr(scene,'_feedback',None)))

def brief(scene):
    return {u:dict(color=v['color'],loc=list(v['locations']),ops=v['actions'],
            **({'axis':v['axis']} if 'end_a' in v['locations'] else {}),
            **({'opening':v['possible_opening']} if v.get('possible_opening') else {}))
            for u,row in scene._entities.items() if row['state']=='visible' for v in [describe(scene,u)]}


def propose_repair(scene,arm,prior):
    """Select current pixels to re-fit, NOT an identity transfer.

    A forecast can direct a look but has no direct path to bind or authorize
    a grasp. No movement or extra model call is made here.
    """
    if not scene._fresh or not scene.labels:return []
    requests={}
    for name,uid in scene.labels.items():
        row=scene.get(name)
        if not row or row['state'] in ('released','held','pending'):continue
        before=prior.get(uid,{})
        if before.get('state') not in ('visible','held','occluded','pending'):continue
        if row['state']=='visible' and name not in scene.failures:continue
        local=scene.features.get(name)
        anchor=local if local and local['id']==uid else before
        old=np.asarray(anchor['anchor'])
        hypotheses=[('last_observed',old)]
        tr=scene.mem._tracks[uid]
        if arm in ARMS and tr.contact and row.get('arm')==arm:
            h=scene.mem._hands[arm]
            hypotheses.insert(0,('carried_hypothesis',h[0]+h[1]@tr.contact['anchor']))
        for kind,pos in hypotheses:
            for v in decision10.views(scene,pos):
                cam=v['camera'];rc=tuple(v['rc'])
                prior_color=np.asarray(anchor['color'],float)
                now=np.asarray(scene.frames[cam][1][rc],float)
                if not rgbd._similar(now,prior_color):continue
                # A foreground occluder is not the target. Reject a projected
                # site whose depth no longer has local support.
                if abs(v['depth_gap_mm'])>1000*row['sigma']:continue
                requests.setdefault((cam,rc),[]).append(dict(name=name,prior=uid,kind=kind))
                break
    if not requests:return []
    keys=list(requests)[:scene_query_budget()]
    answers=scene.compile(keys)
    results=[]
    for site,(idx,patch) in zip(keys,answers,strict=True):
        results.append(dict(camera=site[0],rc=list(site[1]),for_labels=requests[site],candidate=idx,
                            evidence=patch['status'],reassigned=False))
    scene._write(dict(op='targeted_refresh',step=scene.st.step,proposals=results))
    return results

def scene_query_budget():
    from jsrua.scene.compiler import QUERY_LIMIT
    return QUERY_LIMIT
