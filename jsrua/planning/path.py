"""Sampled FK checks for the frozen Aloha adapter. SI units, world axes.

Motion4 supplies the native path and checked path hashes. Contact permission
belongs to one surface and one terminal approach or explicit jaw closure. It does not exempt a
whole body or a whole trajectory. This is a sampled geometric model, not a
continuous collision or physical grasp guarantee.
"""
import numpy as np
from binding7 import motion4 as m

CLEARANCE=.003      # same clearance as the source adapter
NOISE=.0005         # same allowance for FK jitter


def _box(item):
    size=np.asarray(item['size'],float)
    center=np.asarray(item['center'],float)
    if (size.shape!=(3,) or center.shape!=(3,) or not np.isfinite(size).all()
            or not np.isfinite(center).all() or np.any(size<=0)):
        raise ValueError('invalid registered box')
    return center,size/2


def _moving_box_gap(origin,rot,extent,center,half):
    """Separating-axis margin of a transported OBB vs world AABB.

    Test both sets of face normals and all nondegenerate edge cross-products.
    A negative result means intersecting solids. Positive values are lower
    bounds on clearance, not exact Euclidean distances.
    """
    vectors=rot.transpose(0,2,1)
    axes=np.broadcast_to(np.eye(3),vectors.shape)
    cross=np.cross(vectors[:,:,None,:],axes[:,None,:,:]).reshape(len(rot),9,3)
    lengths=np.linalg.norm(cross,axis=2)
    cross/=np.maximum(lengths[:,:,None],1.e-8)
    normals=np.concatenate([vectors,axes,cross],axis=1)
    d=np.abs(np.einsum('nkd,nd->nk',normals,origin-center))
    d-=np.abs(normals)@half
    d-=np.abs(normals@rot)@extent
    d[:,6:][lengths<=1.e-8]=-np.inf
    return d.max(axis=1)


def _start_mask(gap,xyz):
    """Per-body exception for withdrawing from an initial overlap.

    Once clear, no part of this exception survives. Ignore unmoving bodies
    while another link moves. No tangential translation inside an obstacle.
    """
    allowed=np.zeros(len(gap),bool)
    if gap[0]>=CLEARANCE:
        return allowed
    end=int(np.flatnonzero(np.r_[gap>=CLEARANCE,True])[0])
    initial=gap[:end]
    # Compare against best separation reached so far, not only sample 0.
    best=np.maximum.accumulate(initial)
    monotone=initial>=best-NOISE
    travelled=np.linalg.norm(xyz[:end]-xyz[0],axis=1)
    progress=initial-initial[0]
    withdrawing=(travelled<=NOISE)|(progress>0)
    # A tiny positive gap change followed by sliding along a wall is not
    # withdrawal. Test displacement since the last resolvable gain, so that
    # an earlier gain cannot buy an arbitrary later sweep by a finger root.
    since=np.searchsorted(best,best-NOISE,side='left')
    stalled=np.linalg.norm(xyz[:end]-xyz[since],axis=1)>CLEARANCE
    allowed[:end]=np.logical_and.accumulate(monotone & withdrawing & ~stalled)
    return allowed


def _terminal(gap,xyz,mode,radius,seat_gap=None):
    """Only a near-end, shallow and contiguous approach, never a crossing."""
    allowed=np.zeros(len(gap),bool)
    if gap[-1]>=CLEARANCE:
        return allowed
    # Last contiguous contact run. Fixed samples are harmless but cannot
    # create a contact permission for an earlier excursion.
    begin=int(np.flatnonzero(np.r_[True,gap>=CLEARANCE])[-1])
    if (gap[:begin]<CLEARANCE).any():return allowed
    tail=gap[begin:]
    # A long sweep ending at a regular contact is not a terminal segment.
    travelled=float(np.linalg.norm(np.diff(xyz[begin:],axis=0),axis=1).sum())
    if mode=='grasp':
        # Distal spheres approximate the pads. Limit the allowed overlap
        # to one radius and forbid trajectories through the contact surface.
        if tail.min() < -radius-NOISE:
            return allowed
        if travelled > radius+CLEARANCE:
            return allowed
    elif mode=='seat':
        # Only bottom touching the measured top. Lateral entry and side
        # contact with the supporting object do not count.
        vertical=seat_gap[begin:]
        if travelled>3*CLEARANCE or vertical[-1] > CLEARANCE or vertical.min() < -CLEARANCE:
            return allowed
        if np.max(np.linalg.norm(xyz[begin:,:2]-xyz[-1,:2],axis=1))>CLEARANCE:
            return allowed
        if np.any(vertical-np.minimum.accumulate(vertical)>NOISE):
            return allowed
    else:
        return allowed
    if np.any(tail-np.minimum.accumulate(tail)>NOISE):
        return allowed
    allowed[begin:]=True
    return allowed


def _samples(arm,path,grip,scene):
    """Optional start/end jaw observations replace motion4's max-open proxy."""
    g0=float(scene.get('grip_start',grip))
    g1=float(scene.get('grip_end',grip))
    p=m.sample(arm,path,g0)
    if g1!=g0:
        other=m.sample(arm,path,g1)
        alpha=np.linspace(0,1,len(path))[:,None,None]
        p['centers']+=(other['centers']-p['centers'])*alpha
    return p


def _closure(arm,path,p,tips,scene):
    """Jaw-only commands hold one arm setpoint. Bound initial settling too.

    Measured q can differ slightly from that setpoint. Require all fixed link
    samples, including the TCP, to stay inside one distal radius minus the
    clearance. This bound is a proxy assumption, not a contact estimate.
    """
    if (scene.get('method')!='set_gripper' or scene.get('arm')!=arm or
        scene.get('held') is not None or scene.get('coupled') is not None or
        scene.get('contact_mode')!='grasp' or not tips or
        not 0<=scene.get('grip_end',1)<scene.get('grip_start',0)<=1 or
        not np.all(path==path[0])):
        return False
    fixed=[i for i,n in enumerate(p['names']) if not n.endswith(('link7','link8'))]
    sites=np.concatenate([p['centers'][:,fixed],p['tcp'][:,None,:]],axis=1)
    bound=min(p['radii'][i] for i in tips)-CLEARANCE
    return bool(np.linalg.norm(sites-sites[:1],axis=2).max()<=bound)


def _counter(n):
    return isinstance(n,(int,np.integer)) and not isinstance(n,(bool,np.bool_)) and n>=0


def _fresh(item,scene):
    """Current observations and the exact dispatch identity are required."""
    step=scene.get('step')
    version=item.get('version')
    versions=scene.get('versions')
    views=item.get('views')
    return (_counter(step) and _counter(item.get('last_seen')) and item['last_seen']==step and
            isinstance(versions,dict) and _counter(version) and
            _counter(versions.get(item['name'])) and versions[item['name']]==version and
            item.get('state')=='visible' and item.get('status')=='corroborated' and
            isinstance(views,(list,tuple)) and all(isinstance(v,str) and v for v in views) and
            len(set(views))>=2 and not item.get('other_arm') and
            item.get('hard_source') in ('auto','explicit'))


def _inside_jaws(center,p,tips,dist):
    # Refuse an off-side target even if one finger could sweep across it.
    axis=p['rot'][0,:,1]
    origin=p['tcp'][0]
    y=(p['centers'][0,sorted(tips)]-origin)@axis
    if not min(y)<=float((center-origin)@axis)<=max(y):
        return False
    return all(any(p['names'][i].endswith(s) and np.min(dist[:,i])<CLEARANCE
                   for i in tips) for s in ('link7','link8'))


def _local_patch(arm,scene,obs,item,tip_radius):
    """Allow only a directly witnessed overlap, never a group of aliases.

    The caller is responsible for obtaining association10's independent
    camera test on actual frames. Recheck the evidence against the exact
    live snapshot. Malformed metadata cannot create a contact exception.
    """
    try:
        touch=scene.get('touch',())
        if (len(touch)!=1 or scene.get('contact_mode')!='grasp' or
            scene.get('arm')!=arm or scene.get('held') is not None or
            scene.get('coupled') is not None or
            scene.get('method') not in ('move_to','set_gripper')):
            return None
        a,b=next(iter(touch)),item['name']
        if a==b:return None
        ev=scene.get('local_overlap',{}).get(b)
        if (not isinstance(ev,dict) or ev.get('ids')!=[a,b] or
            not _counter(ev.get('step')) or ev['step']!=scene.get('step') or
            ev.get('confirmed',True) is not True):
            return None
        primary,=[o for o in obs if o['name']==a]
        secondary,=[o for o in obs if o['name']==b]
        if secondary is not item:return None
        if any(not _fresh(o,scene) or o.get('hard_source')!='auto'
               for o in (primary,secondary)):
            return None
        versions=ev.get('versions')
        if (not isinstance(versions,dict) or not all(map(_counter,versions.values()))
                or versions!={a:primary['version'],b:secondary['version']}):return None
        shared=set(primary['views'])&set(secondary['views'])
        if len(shared)<2:return None
        sites=np.asarray(ev['sites'],float)
        radius=float(ev['radius_m'])
        if (not 0<radius<=tip_radius or sites.ndim!=2 or sites.shape[1]!=3
            or not 6<=len(sites)<=1024 or not np.isfinite(sites).all()):
            return None
        if not _counter(ev.get('pairs')) or ev['pairs']!=len(sites):return None
        votes=ev['matched_views']
        if not isinstance(votes,dict):return None
        counts=[votes.get(v,0) for v in shared]
        if (any(type(n) is not int or not 0<=n<=len(sites) for n in counts)
                or sum(n>0 for n in counts)<2 or max(counts)<4):
            return None
        if not 0<=ev.get('bias_m',0)<=radius/2:return None
        # A measurement radius is not permission to bridge separate boxes.
        # A seam alone has no shared interior, even if both boxes are near.
        centers,halves=map(np.asarray,zip(_box(primary),_box(secondary)))
        shared_extent=halves.sum(axis=0)-abs(centers[0]-centers[1])
        if np.any(shared_extent<=np.finfo(float).eps):return None
        for c,h in zip(centers,halves):
            if np.any(np.abs(sites-c)>h+radius):return None
        # Preserve the transverse support requirement of association10.
        spread=np.linalg.svd(sites-sites.mean(0),compute_uv=False)
        if spread[1]<=np.sqrt(len(sites))*radius/3:return None
        sources=ev.get('site_views',[])
        if not isinstance(sources,list) or len(sources)!=len(sites):return None
        observed=[isinstance(pair,list) and len(pair)==2 and len(set(pair))==2
                  and set(pair)<=shared for pair in sources]
        if not any(observed):return None
        for camera in shared:
            if sum(ok and camera in pair for ok,pair in zip(observed,sources))>votes.get(camera,0):return None
        # Recheck transverse support on the actual two-view subset. The
        # remaining single-view pairs cannot turn a lone pixel into a patch.
        measured=np.unique(sites[observed],axis=0)
        if len(measured)<4:return None
        spread=np.linalg.svd(measured-measured.mean(0),compute_uv=False)
        if spread[1]<=np.sqrt(len(measured))*radius/3:return None
        return primary,measured,radius
    except (AttributeError,KeyError,ValueError,TypeError,OverflowError,np.linalg.LinAlgError):
        return None


def _point_mask(x,first,second,sites,radius):
    """Every allowed sample needs the same witness at both nearest points."""
    a,b=first
    c,d=second
    p=np.clip(x,a-b,a+b)
    q=np.clip(x,c-d,c+d)
    # Batch to avoid a large path x mesh allocation.
    ok=np.zeros(len(x),bool)
    for j in range(0,len(x),64):
        z=slice(j,j+64)
        u=np.sum((p[z,None]-sites)**2,axis=2)
        v=np.sum((q[z,None]-sites)**2,axis=2)
        ok[z]=np.any(np.maximum(u,v)<=radius**2,axis=1)
    return ok


def _signed(xyz,center,half,radius):
    gap=np.abs(xyz-center)-half
    return np.linalg.norm(np.maximum(gap,0),axis=2)+np.minimum(gap.max(axis=2),0)-radius


def check_path(arm,start,path,grip,scene):
    path=np.asarray(path,float)
    if (arm not in m.ARMS or path.ndim!=2 or not len(path) or path.shape[1]!=6
            or np.shape(start)!=(6,) or not np.isfinite(path).all() or not np.isfinite(start).all()):
        raise ValueError('invalid command path')
    held=scene.get('held')
    mode=scene.get('contact_mode')
    if mode not in (None,'grasp','seat'):
        raise ValueError('unknown contact mode')
    touch=set(scene.get('touch',()))
    # Only suppress an explicit duplicate of our own held geometry. A second
    # arm remains protected even if a caller accidentally reuses a name.
    obs=[x for x in scene['obstacles'] if held is None or x['name']!=held['name']
         or x.get('hard_source') not in (None,'auto','explicit') or x.get('other_arm')]
    q=m.lattice(start,path)
    result=dict(nodes=len(path),samples=len(q),sha=m.fingerprint(path),obstacles=len(obs),
                verdict='clear_sampled' if obs else 'unchecked',issues=[],rejected=False,
                exceptions=[],contact_mode=mode)
    if not obs:return result
    p=_samples(arm,q,grip,scene)
    xyz,radius,names=p['centers'],p['radii'],p['names']
    tips=set()
    for suffix in ('link7','link8'):
        idx=[i for i,n in enumerate(names) if n.endswith(suffix)]
        axial=(xyz[0,idx]-p['eef'][0])@p['rot'][0,:,0]
        # Distal phalanx only, using the final two collision spheres per pad.
        tips.update(idx[i] for i in np.argsort(axial)[-2:])
    closing=_closure(arm,path,p,tips,scene)
    lo=(xyz.min(axis=0)-radius[:,None]).min(axis=0)
    hi=(xyz.max(axis=0)+radius[:,None]).max(axis=0)
    if held:
        offset,extent=_box(dict(center=held['offset'],size=held['size']))
        origin=p['tcp']+p['rot']@offset
        cover=np.abs(p['rot'])@extent
        lo=np.minimum(lo,(origin-cover).min(axis=0))
        hi=np.maximum(hi,(origin+cover).max(axis=0))

    for item in obs:
        center,half=_box(item)
        if np.any(center+half<lo-CLEARANCE) or np.any(center-half>hi+CLEARANCE):
            continue
        # Legacy dispatch downgraded ALL links when one sphere happened to
        # touch the target at the start. Restore only its explicit flag.
        foreign=bool(item.get('other_arm')) or item.get('hard_source') in ('other_arm','other_held')
        hard=foreign or bool(item.get('hard',False)) or (item.get('hard_source')=='auto' and
              item.get('filter') in ('robot_overlap','bound_contact_candidate'))
        declared=(touch=={item['name']} and len(scene['touch'])==1
                  and sum(o['name']==item['name'] for o in obs)==1
                  and item.get('hard_source') in (None,'auto','explicit')
                  and not item.get('other_arm') and item.get('state')!='held')
        dist=_signed(xyz,center,half,radius)
        patch=_local_patch(arm,scene,obs,item,min(radius[i] for i in tips)) if tips else None
        if patch is not None:
            primary,sites,extent_m=patch
            a,b=_box(primary)
            original_dist=_signed(xyz,a,b,radius)
            primary_close=closing and _inside_jaws(a,p,tips,original_dist)
        pad_contact=(closing and declared and _fresh(item,scene)
                     and _inside_jaws(center,p,tips,dist))
        def inspect(name,x,d,firm,permission=None,r=0.,vertical=None,index=None):
            near=d<CLEARANCE
            if not near.any():return
            escape=_start_mask(d,x)
            contact=_terminal(d,x,permission,r,vertical) if permission else np.zeros(len(d),bool)
            # The finger joint command can go past first contact. Do not
            # equate the resulting nominal interpenetration to motion of
            # the palm. Keep checking all other links, bodies and objects.
            if permission=='jaw_close':
                contact=near
            if patch is not None and permission:
                # Same finger, same pose, same directly measured locus.
                # The primary permission must itself be active here.
                ref=original_dist[:,index]
                active=(ref<CLEARANCE if permission=='jaw_close' else
                        _terminal(ref,x,permission,r))
                contact=contact & active
                if contact.any():
                    contact[contact]=_point_mask(x[contact],(a,b),(center,half),sites,extent_m)
            if contact.any():
                # Report disjoint runs separately, including any rejected gap.
                edges=np.flatnonzero(np.diff(np.r_[False,contact,False]))
                for beg,end in edges.reshape(-1,2):
                    entry=dict(name=item['name'],body=name,sphere=index,mode=permission,
                               begin=int(beg),end=int(end)-1)
                    if patch is not None:
                        entry.update(primary=primary['name'],local_overlap=True,
                                     radius_m=extent_m,step=scene['step'])
                    result['exceptions'].append(entry)
            indices=np.flatnonzero(near & ~(escape|contact))
            if not len(indices):return
            j=int(indices[0])
            result['issues'].append(dict(name=item['name'],body=name,sphere=index,sample=j,
                 progress=round(j/(len(d)-1),5),point=x[j].round(5).tolist(),
                 gap_mm=round(float(d[j])*1000,3),required_mm=round(1000*CLEARANCE,3),
                 hard=bool(firm)))
        for i in np.flatnonzero((dist<CLEARANCE).any(axis=0)):
            permission=None
            if declared and mode=='grasp' and not held and i in tips:
                if pad_contact:
                    permission='jaw_close'
                elif scene.get('grip_end',grip)==scene.get('grip_start',grip):
                    # Preserve legacy API for stand-alone terminal checks.
                    # Live dispatch requires current identity and arm even
                    # in a separate approach, and never grants it on opening.
                    if 'method' not in scene or (
                            scene['method']=='move_to' and scene.get('arm')==arm and
                            not scene.get('coupled') and _fresh(item,scene)):
                        permission='grasp'
            elif patch is not None and i in tips:
                if primary_close:
                    permission='jaw_close'
                elif (scene['method']=='move_to' and
                      scene.get('grip_end',grip)==scene.get('grip_start',grip)):
                    permission='grasp'
            inspect(names[i],xyz[:,i],dist[:,i],hard,permission,float(radius[i]),index=int(i))
        if held:
            measured=held.get('measured') is True
            over_top=bool((np.abs(origin[-1,:2]-center[:2])<=half[:2]).all())
            permission='seat' if declared and mode=='seat' and measured and over_top else None
            dz=origin[:,2]-cover[:,2]-(center[2]+half[2])
            boxgap=_moving_box_gap(origin,p['rot'],extent,center,half)
            inspect('held:'+held['name'],origin,boxgap,hard and measured,permission,vertical=dz)
    if result['issues']:
        result['issues'].sort(key=lambda x:(not x['hard'],x['sample']))
        result['rejected']=result['issues'][0]['hard']
        result['verdict']='replan' if result['rejected'] else 'advisory'
    return result

