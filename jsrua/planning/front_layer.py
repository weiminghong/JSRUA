"""Observed overhead pinches for the stock Aloha parallel jaws.

Ideas from WorldRUA d22db31, rsr/primitives/grasps.py (part and whole
options, opposite rolls) and motion/judge.py (surface witnesses). Independent
implementation for the public RUA adapter. Proposals only. Never establishes
identity, hidden thickness, force closure, IK or collision-free motion.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from binding7 import kin4
from jsrua.planning.path import CLEARANCE, _signed


def _fingers(arm, opening):
    """Recover the fixed TCP-local finger model, including left/right asymmetry."""
    # A dummy chain pose cancels in TCP coordinates. No measured joints.
    def model(g):
        p = kin4.sample(arm, np.zeros((1, 6)), g)
        x = (p['centers'][0] - p['tcp'][0]) @ p['rot'][0]
        return p, x

    p, start = model(opening)
    _, end = model(0.)
    pads, rest = [], []
    for suffix in ('link7', 'link8'):
        ids = [i for i, name in enumerate(p['names']) if name.endswith(suffix)]
        ids.sort(key=lambda i: -start[i, 0])
        pads.extend(ids[:2])                    # same distal subset as path9
        rest.extend(ids[2:])
    idx = pads + rest
    return start[idx], end[idx], p['radii'][idx], idx


def _seeds(pts, c, anchor, sigma, radius):
    """Use the width in a local section. Also try separate raised edges."""
    # Bound proposal generation only. Collision queries retain the full cloud.
    if len(pts) > 4096:
        pts = pts[np.linspace(0, len(pts)-1, 4096).astype(int)]
    band = max(.6*radius, min(sigma, radius))
    down = np.array([0., 0., -1.])
    # The local +Y axis joins the two jaws. Both half-turns matter with
    # asymmetric pads. The scan does not assume alignment with a camera.
    for az in np.arange(12)*np.pi/12:
        y = np.array([-np.sin(az), np.cos(az), 0.])
        z = np.cross(down, y)
        side = (pts-c) @ z
        extend = (pts-c) @ y
        slices = [0.]
        along = (anchor-c) @ z
        if abs(along) > band:
            slices.append(along)
        for dist in slices:
            sel = np.abs(side-dist) <= band
            if sel.sum() < 6:
                continue
            levels, offsets = pts[sel, 2], extend[sel]
            low, top = np.quantile(levels, [.05, .97])
            lo, hi = np.quantile(offsets, [.02, .98])
            if hi-lo < CLEARANCE:
                continue
            options = [('whole' if not dist else 'part', (lo+hi)/2, top)]
            # On an open section, the centre can be empty. Fit offsets on
            # the measured high portions, without inventing wall thickness.
            if top-low > band:
                for sign in (-1, 1):
                    region = (levels >= top-band) & (offsets*sign > band)
                    if region.sum() < 4:
                        continue
                    off = np.median(offsets[region])
                    if abs(off-(lo+hi)/2) > band:
                        options.append(('part', off, np.quantile(levels[region], .95)))
            for kind, off, height in options:
                xy = c + off*y + dist*z
                for roll in (-1, 1):
                    basis = np.column_stack((down, roll*y, roll*z))
                    for shift in (0., .6, 1.25, 2.):
                        site = np.array([xy[0], xy[1], height+shift*radius])
                        yield kind, site, basis


def _lanes(pts,c,anchor,sigma,radius):
    """Open-hand front layer adapted from WorldRUA d22db31 grasp.py.
    Retain our overhead execution model, gap units and all collision tests.
    """
    if len(pts)>4096:pts=pts[np.linspace(0,len(pts)-1,4096).astype(int)]
    # Limit lateral search to the registered hand workspace.
    from jsrua.memory.observations import _REACH
    pts=pts[np.linalg.norm(pts-anchor,axis=1)<=np.linalg.norm(c-anchor)+_REACH]
    if len(pts)<6:return
    yaws=np.arange(12)*np.pi/12
    pad=radius
    for angle in yaws:
        y=np.array([-np.sin(angle),np.cos(angle),0.])
        z=np.array([y[1],-y[0],0.])
        across=(pts-c)@z
        along=(pts-c)@y
        for off in np.unique(np.round(across/pad))*pad:
            use=np.abs(across-off)<=pad
            if use.sum()<6:continue
            tops=-np.sort(-pts[use,2])
            jumps=np.flatnonzero(-np.diff(tops)>max(sigma,CLEARANCE))
            front=tops[:jumps[0]+1] if len(jumps) else tops
            if len(front)<6:continue
            ids=use & (pts[:,2]>=front[-1]) & (pts[:,2]>=front[0]-2*pad)
            if ids.sum()<6:continue
            bot,top=np.quantile(along[ids],[.05,.95])
            if top-bot<=2*CLEARANCE:continue
            xy=c+(bot+top)*.5*y+off*z
            for roll in (-1,1):
                basis=np.column_stack(([0.,0.,-1.],roll*y,roll*z))
                for shift in (.5,1.,1.5,2.,2.5,3.):
                    yield 'lane',np.r_[xy[:2],front[0]+shift*pad],basis

def _points(data):
    x = np.asarray(data, float)
    if x.size == 0:
        return np.empty((0, 3))
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError('expected world points (N,3)')
    return x[np.isfinite(x).all(axis=1) & np.any(x != 0., axis=1)]


def _query(tree, paths, radii, cap):
    # A capped clearance suffices for ranking. No infinite scores on empty rays.
    bound = float(radii.max() + cap)
    d, idx = tree.query(paths, distance_upper_bound=bound)
    return np.minimum(d-radii, cap), idx


def candidates(arm, hand, row, points, cloud, *, height=.08, required=False, part_radius=None, stats=None, local=False):
    """Rank open hover/site pairs in world metres and wxyz quaternions.

    points must be current surface measurements for the selected entity.
    cloud is the complete current scene, including obstacles and possible
    robot returns. No masking by appearance or by a guessed hand pose.
    [] means no supported proposal. A returned option requires fresh checks
    of authorization, identity, reach and the actual full commanded path.
    """
    if arm not in ('left', 'right') or not np.isfinite(height) or height <= 0:
        raise ValueError('arm and positive hover height required')
    # Successive counts, not a safety certificate or a per-point classifier.
    if stats is None: stats = {}
    stats.clear()
    stats.update(required_part=bool(required), remaining={})
    radius = float(row['sigma'] if part_radius is None else part_radius)
    if required:
        if not 0. < radius < np.inf: raise ValueError('invalid selected part radius')
        stats.update(part_radius_mm=1000*radius)
    def mark(stage,count):
        stats['remaining'][stage]=int(count)
        if not count:
            stats.setdefault('blocked_at',stage)
    grip = float(hand.gripper)
    mark('open_hand', .5 <= grip <= 1.)
    if not .5 <= grip <= 1.:
        return []
    c, size, anchor = (np.asarray(row[k], float) for k in ('center', 'size', 'anchor'))
    pos, quat = np.asarray(hand.tcp_pos, float), np.asarray(hand.tcp_quat, float)
    sigma = float(row['sigma'])
    if (any(x.shape != (3,) or not np.isfinite(x).all() for x in (c, size, anchor, pos))
            or not (size > 0).all() or not 0 < sigma < np.inf or quat.shape != (4,)
            or not np.isclose(np.linalg.norm(quat), 1., atol=.001)):
        mark('pose',0)
        return []
    pts, raw = _points(points), _points(cloud)
    mark('measurements',min(len(pts), len(raw)) >= 6)
    if min(len(pts), len(raw)) < 6:
        return []
    opened, closed, radii, ids = _fingers(arm, grip)
    pad = float(radii[:4].min())
    tol = min(CLEARANCE, sigma)
    # Keep only measurements witnessed in this observation. Do not let
    # repeated copies of a single pixel stand in for a surface.
    scene = cKDTree(raw)
    pts = pts[scene.query(pts, distance_upper_bound=tol)[0] <= tol]
    pts = np.unique(pts, axis=0)
    if len(pts) < 6 or np.linalg.svd(pts-pts.mean(0), compute_uv=False)[1] < tol:
        mark('surface_span',0)
        return []
    target = cKDTree(pts)
    seeds = list((_lanes if local else _seeds)(pts, c, anchor, sigma, pad))
    if local:
        # Tilt and roll for measured front sections. New hypotheses go
        # through the same two-pad, full cloud and reservation gates.
        from jsrua.planning.candidates import strict_seeds
        extras=list(strict_seeds(pts,anchor,min(sigma,radius) if required else sigma,opened,radii,required))
        stats['front_section_seeds']=len(extras)
        seeds.extend(extras)
    mark('seeds',len(seeds))
    if not seeds:
        return []
    kind, site, R = (np.array(x) for x in zip(*seeds))
    # A target must fit between the open fingers under the dispatcher's
    # centre test. Require both distal pads to reach the registered proxy.
    lateral = np.einsum('ni,ni->n', c-site, R[:, :, 1])
    keep = (opened[:4, 1].min() <= lateral) & (lateral <= opened[:4, 1].max())
    # Sample the jaw motion on the fixed TCP. Include both endpoints. This
    # is not the native joint path and gives no permission to skip path9.
    steps = 1+int(np.ceil(np.linalg.norm(opened-closed, axis=1).max()/CLEARANCE))
    local = np.linspace(opened, closed, steps)
    xyz = site[:, None, None] + local @ R.transpose(0, 2, 1)[:, None]
    box = _signed(xyz.reshape(-1, len(ids), 3), c, size/2, radii).reshape(xyz.shape[:-1])
    mark('proxy_center',keep.sum())
    keep &= (box[:, :, 4:].min(axis=(1, 2)) >= CLEARANCE)
    mark('proxy_shaft',keep.sum())
    keep &= (box[:, :, :4].reshape(len(site), steps, 2, 2).min(axis=(1, 3)) < CLEARANCE).all(axis=1)
    mark('proxy_pads',keep.sum())
    inds = np.flatnonzero(keep)
    if not len(inds):
        return []
    # Check the measured finger sweep against *all* returns. A proximal
    # near miss or an already wedged finger is not an authorized pinch.
    cap = 4*pad
    gap, nearest = _query(scene, xyz[inds], radii, cap)
    near = np.minimum(gap[:, :, 4:].min(axis=(1, 2)), box[inds, :, 4:].min(axis=(1, 2)))
    ok = near >= CLEARANCE
    mark('measured_shaft',ok.sum())
    if not ok.any():
        # Identify the observed blocker even for the least obstructed
        # hypothesized sweep. No diagnosis here of who owns the return.
        per=gap[:,:,4:].min(axis=(1,2))
        j=int(per.argmax())
        t,b=np.unravel_index(gap[j,:,4:].argmin(),gap[j,:,4:].shape)
        stats['shaft_witness']=dict(best_mm=round(1000*float(per[j]),3),
            required_mm=1000*CLEARANCE,sphere=int(ids[4+b]),
            point=raw[nearest[j,t,b+4]].tolist(),ownership='unknown')
    ok &= gap[:, 0].min(axis=1) >= CLEARANCE
    mark('open_jaws',ok.sum())
    # First sphere reaching a surface on each opposing pad. Both first
    # contacts must be on this entity, not merely inside its bounding box.
    first = gap[:, :, :4].reshape(len(inds), steps, 2, 2).min(axis=3) <= 0.
    ok &= first.any(axis=1).all(axis=1)
    stats['pad_support']={key:int(n) for key,n in zip(('link7','link8'),
        first[(near>=CLEARANCE)&(gap[:,0].min(axis=1)>=CLEARANCE)].any(axis=1).sum(axis=0))}
    mark('both_pads',ok.sum())
    js = np.flatnonzero(ok)
    if not len(js):
        return []
    # Test a straight, open descent of the fingers. Retain all robot
    # returns, so self occlusion can remove a proposal conservatively.
    count = min(64, 1+int(np.ceil(height/CLEARANCE)))
    descent = xyz[inds[js], 0, None] + np.linspace([0., 0., height], np.zeros(3), count)[None, :, None]
    clearance = _query(scene, descent, radii, cap)[0]
    open_gap = clearance.min(axis=(1, 2))
    near[js] = np.minimum(near[js], clearance[:, :, 4:].min(axis=(1, 2)))
    current = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
    out = []
    mark('descent',(open_gap >= CLEARANCE).sum())
    if not (open_gap >= CLEARANCE).any():
        return out
    # A second surface inside a pad can be hidden by the nearest target
    # return. Test all non-target returns within the possible pad sweep.
    span = xyz[inds[js], :, :4].reshape(-1,3)
    pad_margin = float(radii[:4].max()+CLEARANCE)
    near_raw = raw[((raw >= span.min(axis=0)-pad_margin)&(raw <= span.max(axis=0)+pad_margin)).all(1)]
    foreign = near_raw[target.query(near_raw, distance_upper_bound=tol)[0] > tol]
    other = cKDTree(foreign) if len(foreign) else None
    passed = dict.fromkeys(('target_first','width','patch','prior_contact','swept_unknown','part'),0)
    for m in np.flatnonzero(open_gap >= CLEARANCE):
        j = js[m]
        i = inds[j]
        t = first[j].argmax(axis=0)
        pads = [k+int(gap[j, a, k:k+2].argmin()) for a, k in zip(t, (0, 2))]
        hit = raw[nearest[j, t, pads]]
        errors, refs = target.query(hit)
        if np.any(errors > tol):
            if 'unassigned' not in stats:
                stats['unassigned']=hit[errors>tol].tolist()
            continue
        passed['target_first']+=1
        witnesses = pts[refs]
        width = float((witnesses[0]-witnesses[1]) @ R[i, :, 1])
        if width <= 2*tol:
            stats.setdefault('span_witness',witnesses.tolist())
            continue
        passed['width']+=1
        # Reject isolated returns and incidental interference before contact.
        if (target.query(witnesses, k=3)[0][:, -1] > pad).any():
            continue
        passed['patch']+=1
        # Keep two measured endpoints for *observation planning*. They
        # may fail the remaining swept-volume and ownership checks.
        if not required or min(np.linalg.norm(x-anchor) for x in witnesses)<=radius:
            pool=stats.setdefault('survey_pairs',[])
            if len(pool)<8 and not any(min(np.linalg.norm(witnesses-np.array(p)[::k],axis=1).max()
                    for k in (1,-1))<pad for p in pool):
                pool.append(witnesses.tolist())
                stats.setdefault('survey_axes',[]).append(R[i,:,1].tolist())
        a, b = np.nonzero(gap[j, :, :4] < CLEARANCE)
        before = a <= t[b//2]
        if np.any(target.query(raw[nearest[j, a[before], b[before]]])[0] > tol):
            continue
        passed['prior_contact']+=1
        if other is not None:
            # Include both pads until the slower one reaches the surface.
            stroke = xyz[i, :int(t.max())+1, :4]
            dist,idx=other.query(stroke, distance_upper_bound=pad_margin)
            conflict=dist-radii[:4] < CLEARANCE
            if np.any(conflict):
                if 'sweep_witness' not in stats and (
                        not required or min(np.linalg.norm(x-anchor) for x in witnesses)<=radius):
                    stats['sweep_witness']=foreign[idx[conflict][0]].tolist()
                    stats['sweep_pair']=witnesses.tolist()
                    stats['sweep_axis']=R[i,:,1].tolist()
                continue
        passed['swept_unknown']+=1
        # Select the intended part before global suppression and the eight-
        # pose budget. Other sites on this track cannot exhaust its slots.
        if required and min(np.linalg.norm(x-anchor) for x in witnesses)>radius:
            continue
        passed['part']+=1
        fractions = t/(steps-1)
        skew = abs(fractions[0]-fractions[1])
        hover = site[i] + [0., 0., height]
        turn = Rotation.from_matrix(current.T @ R[i]).magnitude()/np.pi
        travel = np.linalg.norm(hover-pos)
        # Favour similar first-contact times and remaining room. Pose and
        # distance are costs only. Neither gives the model joint state.
        score = (.45*(1.-skew) + .25*min(1., near[j]/(2*pad))
                 + .15*min(1., open_gap[m]/pad) + .1*(1.-turn)
                 + .05*height/(height+travel))
        contacts = {name: dict(fraction=float(fr), point=pt.tolist(), sphere=ids[k])
                    for name, fr, pt, k in zip(('link7', 'link8'), fractions, witnesses, pads)}
        point = pts[target.query(witnesses.mean(axis=0))[1]]
        out.append(dict(kind=str(kind[i]), site=site[i].tolist(), hover=hover.tolist(),
                        point=point.tolist(), quat=np.roll(Rotation.from_matrix(R[i]).as_quat(), 1).tolist(),
                        score=float(score), width_mm=1000*width, width_known=False,
                        first_contact=contacts, proximal_mm=1000*float(near[j]),
                        open_mm=1000*float(open_gap[m]), clearance_cap_mm=1000*cap))
    for stage,n in passed.items():mark(stage,n)
    # Keep distinct places and rolls rather than many depths of one pose.
    chosen = []
    for opt in sorted(out, key=lambda v: -v['score']):
        if any(np.linalg.norm(np.subtract(opt['site'], p['site'])) < pad and
               abs(np.dot(opt['quat'], p['quat'])) > .98 for p in chosen):
            continue
        chosen.append(opt)
        if len(chosen) == 8:
            break
    mark('shortlist',len(chosen))
    return chosen


def contact_window(arm,hand,row,frames,feature=None):
    """Necessary local evidence for an explicit named closure.

    The association neighbourhood is not a pad. Reproject a connected
    patch at the selected feature, reject contradictory depth and ask
    whether either distal pad can reach the patch during a full closure.
    One view can support this question but grants no collision exemption,
    ownership, second-pad or grasp guarantee. A prepared pinch still needs
    its separate two-pad, two-view checks. Camera count alone never suffices.
    """
    from binding7 import carry6 as rgbd
    def unknown(why,**kw):
        return dict(status='unknown',reason=why,**kw)
    if (not row or not frames or row.get('state')!='visible'
            or row.get('status') not in ('corroborated','unverified')
            or not set(row.get('views',()))&set(frames)):
        return unknown('no current part observation')
    selected=feature or row
    if selected.get('id')!=row['id']:return unknown('selected part changed')
    target=np.asarray(selected['anchor'],float)
    color=np.asarray(selected['color'],float)
    sigma=float(selected['sigma'])
    if not np.isfinite(sigma) or sigma<=0 or not .5<=float(hand.gripper)<=1.:
        return unknown('invalid jaw or part')
    pos=np.asarray(hand.tcp_pos,float)
    rot=Rotation.from_quat(np.roll(hand.tcp_quat,-1)).as_matrix()
    start,end,r,_=_fingers(arm,float(hand.gripper))
    a=start[:4]
    d=end[:4]-a
    radius=2.*min(sigma,float(r[:4].min()))
    tolerance=min(sigma,CLEARANCE)
    views={k:rgbd._frame(v) for k,v in frames.items()}
    best=None
    for cam in sorted(set(row['views'])&set(views)):
        f=views[cam]
        patch=rgbd._crop(target,f,radius)
        if not patch:continue
        unit,pts,colors=patch
        ok,free,bad,refs=rgbd._rays(pts,colors,unit,views)
        active=ok&~free&~bad&refs[cam]&rgbd._similar(colors,color)
        pts=pts[active]
        if len(pts)<4 or not rgbd._span(pts,unit):continue
        local=(pts-pos)@rot
        # Ignore possible returns on the currently open pads themselves.
        u=local[:,None,:]-a
        keep=(np.linalg.norm(u,axis=2)-r[:4]>0.).all(1)
        if not rgbd._span(pts[keep],unit):continue
        u=u[keep]
        t=np.clip((u*d).sum(2)/np.maximum((d*d).sum(1),1.e-12),0.,1.)
        gap=np.linalg.norm(u-t[:,:,None]*d,axis=2)-r[:4]
        j,pad=np.unravel_index(gap.argmin(),gap.shape)
        value=float(gap[j,pad])
        support=pts[keep][np.linalg.norm(pts[keep]-pts[keep][j],axis=1)<=r[pad]]
        if len(support)<3 or not rgbd._span(support,unit):continue
        if best is None or value<best[0]:
            best=(value,dict(camera=cam,points=len(support),pad='link7' if pad<2 else 'link8',
                  gap_mm=round(1000*value,3),limit_mm=round(1000*tolerance,3),
                  witness=pts[keep][j].tolist()))
    if best is None:return unknown('no coherent live patch at selected site')
    if best[0]>tolerance:return unknown('no visible site in distal pad sweep',**best[1])
    return dict(status='supported',reason='local surface within pad sweep',**best[1])



def open_pad_interference(arm,hand,goal,track,frames):
    # Compare the same visible points at both open-jaw endpoints.
    # This informs a choice, never certifies a path or denies explicit motion.
    from binding7 import carry6 as rgbd
    samples=getattr(track,'surface_samples',())
    if not samples or not frames or getattr(track,'contact',None) or getattr(track,'ambiguous',False):return None
    pts,colors=samples
    views={k:rgbd._frame(v) for k,v in frames.items()}
    start,_,r,_=_fingers(arm,float(hand.gripper))
    rot=Rotation.from_quat(np.roll(hand.tcp_quat,-1)).as_matrix()
    open_pads=start[:4]@rot.T
    positions=open_pads+np.asarray(goal)
    radii=r[:4]
    # Ignore distant mesh points; test only independent current returns.
    near=cKDTree(positions).query(pts)[0]<=radii.max()+track.row['sigma']
    if np.sum(near)<4:return None
    hit,free,bad,_,xyz,_=rgbd._rays(pts[near],colors[near],track.unit,views,measure=True)
    surface=np.unique(xyz[hit&~free&~bad],axis=0)
    if len(surface)<4:return None
    def gap(centers):
        return np.linalg.norm(surface[:,None]-centers,axis=2)-radii
    before=gap(open_pads+np.asarray(hand.tcp_pos))
    after=gap(positions)
    # Ask for review only for a new intersection on one pad with a
    # noncollinear patch and at least one overlap deeper than pixel scale.
    for i in range(4):
        enters=(before.min(1)>CLEARANCE)&(after[:,i]<0.)
        if (enters.sum()<4 or after[enters,i].min()>=-track.unit or
                not rgbd._span(surface[enters],track.unit)):continue
        return dict(pad='link7' if i<2 else 'link8',points=int(enters.sum()),
                    current_gap_mm=round(1000*float(before[enters].min()),3),
                    predicted_gap_mm=round(1000*float(after[enters,i].min()),3),
                    kind='sampled open-pad endpoint, not physical contact')
    return None


def _jaw_patch(f, target, color, sigma, unit, center, size, tcp, rot, a, d, r):
    """RGB-D connected to the selected current pixel. No synthesized back face."""
    from binding7 import carry6 as rgbd
    from jsrua.memory.observations import anchor_pixel, _robot_hulls
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    hit = anchor_pixel(target, color, sigma, unit, f)
    if hit is None:
        return
    v, u = hit[1]['rc']
    _, _, pitch = rgbd._project(target, f)
    extent = np.linalg.norm(a[:4],axis=1).max()+max(r[:4])
    if not np.isfinite(pitch) or pitch <= 0 or np.linalg.norm(target-tcp)>extent:
        return
    width = min(int(np.ceil(2*extent/pitch))+1,180)
    y, x = max(0,v-width), max(0,u-width)
    xyz, rgb = (t[y:v+width+1,x:u+width+1] for t in f[:2])
    keep = (np.isfinite(xyz).all(2) & (xyz!=0).any(2)
            & (abs(xyz-center)<=size/2+min(sigma,min(r[:4]))).all(2)
            & (np.linalg.norm(xyz-target,axis=2)<=min(np.linalg.norm(size),extent))
            & rgbd._similar(rgb.astype(float),color))
    rc = np.argwhere(keep)
    if len(rc)<4:
        return
    p = xyz[keep].astype(float)
    local = (p-tcp)@rot
    uv,z,_ = rgbd._project(p,f)
    valid = (rgbd.visible(z,0.) & (abs(uv-rc[:,::-1]-[x,y])<.5).all(1)
             & (np.linalg.norm(local[:,None]-a,axis=2)-r>2*pitch).all(1))
    # Visual mesh envelopes include the entire slide. Shrink only the inner
    # edge to the measured current slider coordinate. Never modify the cache.
    for j,(lo,hi,*_) in enumerate(_robot_hulls()):
        lo,hi = lo.copy(),hi.copy()
        if j==1: lo[1]+=abs(d[0,1])
        if j==2: hi[1]-=abs(d[2,1])
        valid &= ~((local>=lo-2*pitch)&(local<=hi+2*pitch)).all(1)
    index = np.full(keep.shape,-1,int)
    index[tuple(rc[valid].T)] = np.flatnonzero(valid)
    root = index[v-y,u-x]
    if root<0:
        return
    i = np.r_[index[:-1].ravel(),index[:,:-1].ravel()]
    j = np.r_[index[1:].ravel(),index[:,1:].ravel()]
    live = (i>=0)&(j>=0)
    i,j = i[live],j[live]
    live = np.linalg.norm(p[i]-p[j],axis=1)<=3*pitch
    graph = csr_matrix((np.ones(live.sum()),(i[live],j[live])),shape=(len(p),len(p)))
    _,labels = connected_components(graph,directed=False)
    index[labels[index]!=labels[root]]=-1
    # Only measured interiors with a local normal can support a face. A
    # contour, a single near sample or a repeated view cannot prove opposition.
    src = index[1:-1,1:-1]
    around = np.stack([index[:-2,1:-1],index[2:,1:-1],
                       index[1:-1,:-2],index[1:-1,2:]],axis=-1)
    ok = (src>=0)&(around>=0).all(2)
    ids = src[ok]
    diff = p[around[ok]]-p[ids,None]
    normal = np.cross(diff[:,1]-diff[:,0],diff[:,3]-diff[:,2])
    norm = np.linalg.norm(normal,axis=1)
    ok = (norm>pitch**2)&(np.linalg.norm(diff,axis=2)<=3*pitch).all(1)
    if ok.sum()<4:
        return
    normal,ids = normal[ok]/norm[ok,None],ids[ok]
    eye = -f[3][:,:3].T@f[3][:,3]
    normal *= np.sign(np.sum(normal*(eye-p[ids]),axis=1))[:,None]
    return (p[ids],local[ids],normal@rot,rc[ids]+[y,x],
            rgb[keep][ids].astype(float),float(pitch))


def _jaw_side(cam, views, patch, pad, a, d, r, end):
    """First reliable patch intersecting this pad before its URDF limit."""
    from binding7 import carry6 as rgbd
    from jsrua.memory.observations import _sees_through_surface
    p,local,normal,rc,colors,unit = patch
    sign = 1 if pad==0 else -1
    # Opposite half-spaces separated by a two-pixel exclusion strip per side.
    use = (sign*local[:,1]>2*unit)&(sign*normal[:,1]>.5)
    options=[]
    for k in (2*pad,2*pad+1):
        delta = local-a[k]
        speed2 = d[k]@d[k]
        mid = delta@d[k]/speed2
        gap = (r[k]**2-((delta-mid[:,None]*d[k])**2).sum(1))/speed2
        ts = np.sqrt(np.maximum(gap,0.))
        first,last = mid-ts,mid+ts
        rows = np.flatnonzero(use & (gap>=0.) & (first>0.) & (first<=end))
        if len(rows)<4:
            continue
        i=rows[first[rows].argmin()]
        dist = np.linalg.norm(local[rows]-local[i],axis=1)
        ids = rows[(dist<=r[k]) & ((first[rows]-first[i])*np.sqrt(speed2)<=2*unit)]
        if len(ids)<4:
            continue
        if len(ids)>256:
            ids=ids[np.argsort(first[ids])[:256]]
        pts = p[ids]
        if not rgbd._span(pts,unit):
            continue
        seen,empty,bad,refs = rgbd._rays(pts,colors[ids],unit,views)
        if empty.any() or bad.any() or any(_sees_through_surface(pts,unit,f) for f in views.values()):
            continue
        ids=ids[seen & refs[cam]]
        if len(ids)<4 or not rgbd._span(p[ids],unit):
            continue
        lo,hi=float(max(first[ids])),float(min(end,min(last[ids])))
        if lo>hi:
            continue
        i=ids[first[ids].argmin()]
        options.append(dict(status='observed',camera=cam,rc=rc[i].tolist(),
                            point=p[i].tolist(),normal_tcp=normal[i].tolist(),
                            samples=int(len(ids)),sphere=k,pitch=unit,
                            predicted_entry=float(first[i]),supported_from=lo,supported_until=hi))
    return min(options,key=lambda x:x['predicted_entry'],default=None)


def jaw_evidence(arm,hand,row,frames,feature=None):
    """Times are fractions of commanded closure. Opposed does not certify
    physical contact, identity, successful holding or safety.
    """
    from binding7 import carry6 as rgbd
    from jsrua.scene.compiler import center_free
    pads=('link7','link8')
    def unknown(reason):
        return dict(status='unknown',reason=reason,check=[],
                    sides={k:dict(status='unknown') for k in pads})
    try:
        if (arm not in ('left','right') or not frames or not row
                or row.get('state')!='visible'
                or row.get('status') not in ('corroborated','unverified')
                or row.get('last_seen',row.get('step'))!=row.get('step',row.get('last_seen'))):
            return unknown('no current observation')
        sources=sorted(set(row.get('views',()))&set(frames))
        selected=row if feature is None else feature
        if not sources or selected.get('id')!=row['id']:
            return unknown('no current part')
        g=float(hand.gripper)
        target,color=map(rgbd._xyz,(selected['anchor'],selected['color']))
        center,size=map(rgbd._xyz,(row['center'],row['size']))
        sigma=float(selected['sigma'])
        tcp=rgbd._xyz(hand.tcp_pos)
        if (not .5<=g<=1. or not 0<sigma<np.inf or np.any(size<=0)
                or not np.isclose(np.linalg.norm(hand.tcp_quat),1.,atol=1e-3)):
            return unknown('invalid hand or part')
        rot=Rotation.from_quat(np.roll(hand.tcp_quat,-1)).as_matrix()
        views={k:rgbd._frame(v) for k,v in frames.items()}
        # The evidence starts at one sampled ray. A zoomed-in wrist,
        # especially one outside its FOV, cannot retroactively turn the
        # source camera into a submillimetre measuring device.
        from types import SimpleNamespace
        from jsrua.planning.views import _site_resolution
        resolution=_site_resolution(SimpleNamespace(frames=views),dict(row,anchor=target),feature)
        if resolution is None:return unknown('invalid source resolution')
        unit=resolution[0]
        if any(center_free(target,unit,f) for f in views.values()):
            return unknown('anchor contradicted')
        ok,_,_,_=rgbd._rays(target[None],color[None],unit,views)
        if not ok[0]:
            return unknown('unconfirmed anchor')
        a,b,r,_=_fingers(arm,g)
        d=b-a
        # Aloha commands at g=0 drive beyond the physical zero limit.
        lower,upper=kin4._GRIP
        end=float(1.+lower/((upper-lower)*g))
        result=unknown('no supported pad')
        result['limit_fraction']=end
        sides=result['sides']
        for cam in sources:
            patch=_jaw_patch(views[cam],target,color,sigma,unit,center,size,tcp,rot,a,d,r)
            if patch is None:
                continue
            for j,key in enumerate(pads):
                hit=_jaw_side(cam,views,patch,j,a,d,r,end)
                if hit and hit['predicted_entry']<sides[key].get('predicted_entry',np.inf):
                    sides[key]=hit
        missing=[k for k in pads if sides[k]['status']=='unknown']
        if not missing:
            one,two=(sides[k] for k in pads)
            sep=(np.asarray(one['point'])-two['point'])@rot
            result['separation_mm']=round(float(sep[1])*1000,2)
            onset=abs(one['predicted_entry']-two['predicted_entry'])*np.linalg.norm(d[0])
            result['onset_difference_mm']=round(float(onset)*1000,2)
            result.update(status='partial',reason='incompatible surface evidence')
            if (sep[1]>2*max(one['pitch'],two['pitch'],min(sigma,min(r[:4])))
                    and np.linalg.norm(sep[[0,2]])<=2*min(r[:4])
                    and np.dot(one['normal_tcp'],two['normal_tcp'])<-.5
                    and max(one['supported_from'],two['supported_from'])
                        <=min(one['supported_until'],two['supported_until'])
                    and onset<=min(r[:4])):
                prior=_jaw_prior(views,sides,tcp,rot,a,d,r,end,color)
                if prior:
                    result.update(status='partial',reason=prior['kind'],prior=prior)
                else:
                    result.update(status='opposed',reason='opposed visible patches only')
            return result
        if len(missing)==1:
            result.update(status='partial',reason='missing '+missing[0])
        for key in missing:
            k=2*pads.index(key)
            peer=sides[pads[1-k//2]]
            t=peer.get('predicted_entry',np.clip(((target-tcp)@rot[:,1]-a[k,1])/d[k,1],0.,end))
            point=tcp+rot@(a[k]+d[k]*t+r[k]*d[k]/np.linalg.norm(d[k]))
            for cam in sorted(views,key=lambda c:(c!=arm+'_wrist',c)):
                f=views[cam]
                uv,z,_=rgbd._project(point,f)
                if not np.isfinite(uv).all() or not rgbd.visible(z,0.):
                    continue
                col,v=map(int,np.rint(uv))
                if 0<=v<f[0].shape[0] and 0<=col<f[0].shape[1]:
                    result['check'].append(dict(pad=key,camera=cam,rc=[v,col],predicted_only=True))
                    break
        return result
    except (TypeError,ValueError,KeyError,IndexError,AttributeError,np.linalg.LinAlgError):
        return unknown('invalid measurement')

def _sweep_returns(f,tcp,rot,a,d,r,end):
    """Calibrated raw returns inside a box enclosing both finger strokes.

    Projecting the corners only narrows the pixel loop. No semantics, RGB,
    segmentation, registration, identity or target extent filter is applied.
    """
    from binding7 import carry6 as rgbd
    from itertools import product
    lo=(np.minimum(a,a+d*end)-r[:,None]).min(0)
    hi=(np.maximum(a,a+d*end)+r[:,None]).max(0)
    xyz=f[0]
    h,w=xyz.shape[:2]
    corners=np.array(list(product(*zip(lo,hi))))@rot.T+tcp
    uv,z,_=rgbd._project(corners,f)
    if (z>0).all() and np.isfinite(uv).all():
        left,top=np.maximum(np.floor(uv.min(0))-2,0).astype(int)
        right,bottom=np.minimum(np.ceil(uv.max(0))+3,[w,h]).astype(int)
        if top>=bottom or left>=right:
            return
        crop=xyz[top:bottom,left:right]
    else:
        top=left=0
        crop=xyz
    rc=np.argwhere(np.isfinite(crop).all(2)&(crop!=0).any(2))+[top,left]
    if not len(rc):return
    p=xyz[tuple(rc.T)].astype(float)
    local=(p-tcp)@rot
    keep=((local>=lo)&(local<=hi)).all(1)
    if not keep.any():return
    p,rc,local=p[keep],rc[keep],local[keep]
    uv,z,pitch=rgbd._project(p,f)
    keep=rgbd.visible(z,0.)&(abs(uv-rc[:,::-1])<.5).all(1)
    if keep.any():
        return rc[keep],local[keep],z[keep],pitch[keep]


def _early_return(cam,cloud,sides,a,d,r,end):
    """A visible point can defeat a proposal without proving obstacle identity."""
    from jsrua.memory.observations import _robot_hulls
    rc,p,_,pitch=cloud
    # At g=0 the controller requests 10 mm beyond mechanical zero.
    # Translate only the inner visual envelope to the current drive target.
    # A possible return on the hand itself is not a new obstacle witness.
    keep=np.ones(len(p),bool)
    for j,(lo,hi,*_) in enumerate(_robot_hulls()):
        lo,hi=lo.copy(),hi.copy()
        if j==1:lo[1]+=abs(d[0,1])
        if j==2:hi[1]-=abs(d[2,1])
        keep &= ~((p>=lo)&(p<=hi)).all(1)
    found=[]
    for k in range(len(a)):
        key='link7' if d[k,1]<0 else 'link8'
        target=sides[key]
        speed=np.linalg.norm(d[k])
        # Swept-sphere test for each sampled finger, including the proximal
        # portion. Report only an entry resolved earlier than the target.
        delta=p-a[k]
        mid=delta@d[k]/speed**2
        gap=(r[k]**2-((delta-mid[:,None]*d[k])**2).sum(1))/speed**2
        spread=np.sqrt(np.maximum(gap,0.))
        entry=np.maximum(mid-spread,0.)
        lead=(target['predicted_entry']-entry)*speed
        ids=np.flatnonzero(keep & (gap>=0.) & (mid+spread>=0.) & (entry<=end)
                           & (lead>pitch+target['pitch']))
        if not len(ids):continue
        i=ids[entry[ids].argmin()]
        found.append(dict(kind='earlier_unassigned_return',camera=cam,pad=key,
                          rc=rc[i].tolist(),sphere=k,possible_entry=float(entry[i]),
                          proposed_entry=target['predicted_entry'],lead_mm=round(float(lead[i])*1000,3),
                          samples=int(len(ids))))
    return min(found,key=lambda q:q['possible_entry'],default=None)


def _surface_groove(cam,f,cloud,sides,tcp,rot,r,color):
    """A coherent measured recess between the faces breaks the single-skin
    hypothesis. It could also be a groove on one object. Missing rays and
    unresolved flush seams provide no proof either way.
    """
    from binding7 import carry6 as rgbd
    from scipy.ndimage import label
    rc,p,z,pitch=cloud
    plus,minus=(sides[k] for k in ('link7','link8'))
    high,low=(np.asarray(s['point']) for s in (plus,minus))
    line=(np.stack((low,high))-tcp)@rot
    # Examine only the interior of the proposed grasp, not outside edges.
    inside=((p[:,1]>line[0,1]+2*pitch)&(p[:,1]<line[1,1]-2*pitch)
            &(abs(p[:,[0,2]]-line.mean(0)[[0,2]])<=2*min(r[:4])).all(1))
    if inside.sum()<4:return
    # Screen neighbouring rays for a local depth dip. Inverse depth is
    # affine along a pinhole view of a plane, even for oblique incidence.
    off=rc.min(0)
    grid=np.full(tuple(rc.max(0)-off+3),-1,int)
    grid[tuple((rc-off+1).T)]=np.arange(len(rc))
    colours=f[1][tuple(rc.T)].astype(float)
    same=rgbd._similar(colours,color)
    src=np.flatnonzero(inside)
    for axis in (0,1):
        delta=np.eye(2,dtype=int)[axis]
        near=grid[tuple((rc[src]-off+1-delta).T)]
        far=grid[tuple((rc[src]-off+1+delta).T)]
        ok=(near>=0)&(far>=0)&same[near]&same[far]
        # The samples on either side must actually span the jaw axis.
        ok &= abs(p[far,1]-p[near,1])>=np.minimum(pitch[near],pitch[far])
        residual=z[src]-2/(1/z[near]+1/z[far])
        chosen=src[ok & (residual>pitch[src])]
        if len(chosen)<4:continue
        mask=np.zeros_like(grid,bool)
        rows=tuple((rc[chosen]-off+1).T)
        mask[rows]=True
        groups,_=label(mask,structure=np.ones((3,3),int))
        labels=groups[rows]
        group=int(np.bincount(labels).argmax())
        hit=chosen[labels==group]
        if len(hit)<4:continue
        i=hit[len(hit)//2]
        key='link7' if p[i,1]>=line[:,1].mean() else 'link8'
        return dict(kind='visible_surface_break',camera=cam,pad=key,
                    rc=rc[i].tolist(),samples=int(len(hit)),
                    recess_mm=round(float(residual[np.searchsorted(src,i)])*1000,3))


def _jaw_prior(views,sides,tcp,rot,a,d,r,end,color):
    early=[]
    split=None
    for cam,f in views.items():
        cloud=_sweep_returns(f,tcp,rot,a,d,r,end)
        if cloud is None:continue
        prior=_early_return(cam,cloud,sides,a,d,r,end)
        if prior:early.append(prior)
        if not early and not split:
            split=_surface_groove(cam,f,cloud,sides,tcp,rot,r,color)
    return min(early,key=lambda q:q['possible_entry'],default=split)
