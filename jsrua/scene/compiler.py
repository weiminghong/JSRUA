"""World9 pre-control RGB-D compiler. No task inputs, robot commands or simulator state.

Each hypothesis is a *visible surface*, possibly belonging to a gripper or
background. Size is an observed extent, not a solid or hidden thickness. The
mesh is the executable numeric scene for the trusted Blender worker. Camera
observations, in contrast to renders, can provide independent depth evidence.
All lengths are world metres. Pixel coordinates are (row,column).
"""
import json
import time
import hashlib
import numpy as np
import cv2
import jsrua.backends.blender.depth as depth
import jsrua.perception.fit as fit
from binding7.evidence import _view
from binding7.shared_v3 import geometry


AUTO_LIMIT = 12        # batches share one initial and bounded revision passes
QUERY_LIMIT = 24
USABLE = ('corroborated', 'unverified')


def _appearance(rgb, sample):
    """Shading-tolerant single-surface prior, never a semantic identity test.

    Normalize RGB rays with an intensity floor to avoid dark-pixel blowup.
    This can split multicoloured objects, which should remain separate parts.
    """
    rgb, sample = np.asarray(rgb, float), np.asarray(sample, float)
    l = np.linalg.norm(rgb, axis=-1)
    s = np.linalg.norm(sample)
    unit = rgb / np.maximum(l[..., None], 16.)
    contrast = np.linalg.norm(unit - sample/max(s, 16.), axis=-1)
    return (contrast <= .20) & (np.abs(np.log((l+8)/(s+8))) <= np.log(2.))


def _packed(m):
    """Always strip abandoned vertices so bounds match the surviving faces."""
    ids, new = np.unique(np.asarray(m['faces'], int).ravel(), return_inverse=True)
    return dict(m, vertices=np.asarray(m['vertices'])[ids].tolist(),
                faces=new.reshape(-1, 3).tolist())


def _colour_disputes(mesh, rgb, view):
    pts = np.asarray(mesh['vertices'])
    pix = (pts @ view['e'][:, :3].T + view['e'][:, 3]) @ view['k'].T
    uv = np.rint(pix[:, :2] / pix[:, 2:3]).astype(int)
    c, r = uv.T
    ok = (r >= 0) & (r < rgb.shape[0]) & (c >= 0) & (c < rgb.shape[1])
    idx = np.where(ok)[0]
    ok[idx] = _appearance(rgb[r[idx], c[idx]], mesh['rgb'])
    return set(np.flatnonzero(~ok[np.asarray(mesh['faces'])].all(axis=1)).tolist())


def _sites(frames, views):
    # Keep both positive and negative relief. Where no support plane can be
    # recovered, use connected boundaries in RGB-D instead of returning empty.
    proposals, plane = geometry(frames, 0) if 'head' in frames else ({}, None)
    entries = list(proposals.values())
    if not entries or plane is None:
        for cam, v in views.items():
            ok, scale, z = v['valid'], v['scale'], v['depth']
            image = frames[cam][1]
            kernel = np.ones((3,3), np.uint8)
            d = np.where(ok, z, 0.)
            smooth = ok & ((cv2.dilate(d,kernel)-cv2.erode(d,kernel)) <= 6*scale)
            gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
            smooth &= cv2.Canny(gray, 35, 90) == 0
            _, labels, stats, _ = cv2.connectedComponentsWithStats(smooth.astype('uint8'))
            for i in np.argsort(-stats[1:,4])[:AUTO_LIMIT]+1:
                x, y, b, h, area = map(int, stats[i])
                if area < 9:
                    continue
                mask = labels[y:y+h,x:x+b] == i
                dist = cv2.distanceTransform(np.pad(mask.astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
                r,c = np.unravel_index(dist.argmax(), dist.shape)
                entries.append(dict(camera=cam, rc=[int(y+r),int(x+c)], area=area,
                                    clipped=min(x,y,ok.shape[0]-y-h,ok.shape[1]-x-b)==0,
                                    layer='unknown', bbox=[y,x,y+h,x+b]))
    ranked = []
    # The support-plane partition is just an index. Sample interior points for
    # independent visibility. Choose evidence BEFORE the renderer, never tune
    # an explicitly requested pixel to improve its evidence.
    def rank(entry):
        return (entry['clipped'], -entry['area'], entry['camera'], entry['rc'])
    entries.sort(key=rank)
    subset = []
    for cam in sorted(views):
        for layer in ('above', 'below', 'unknown'):
            subset += [e for e in entries if e['camera']==cam and e['layer']==layer][:AUTO_LIMIT]
    for entry in subset:
        cam = entry['camera']
        v, rgb = views[cam], frames[cam][1]
        row, col = entry['rc']
        y,x,h,b = entry['bbox']
        interior = max(0,min(row-y,h-row-1,col-x,b-col-1))
        samples = [(row,col,0)] + [(row+dy*rad,col+dx*rad,rad)
                         for rad in (interior//4, interior//2)
                         for dy,dx in ((1,0),(-1,0),(0,1),(0,-1))]
        best = None
        for r,c,radius in dict.fromkeys(samples):
            pos = (r,c)
            if not v['valid'][pos] or not _appearance(rgb[pos], rgb[row,col]):
                continue
            unit = float(v['scale'][pos])
            p = v['w'][pos]
            if np.linalg.norm(p-v['w'][row,col]) > 3*unit*(radius+1):
                continue
            probe = dict(scale=unit, anchor=p)
            votes = [depth.anchor_vote(probe, u) for name,u in views.items()
                     if name!=cam and np.linalg.norm(depth.center(v)-depth.center(u))>4*unit]
            if 'contradicts' in votes:
                continue
            n = votes.count('agrees')
            if best is None or best[0]<n:
                best = n, pos, p, unit
            if n:
                break
        if best is not None:
            support, rc, p, scale = best
            ranked.append(dict(entry, rc=rc, p=p, unit=scale, support=support))
    def priority(e):
        y,x,h,b = e['bbox']
        # Favor complete and well-sampled regions before small edge fragments;
        # do not treat projected area as measured physical object size.
        aspect = min(h-y,b-x)/max(h-y,b-x)
        return (e['clipped'], -e['support'], aspect<.2, e['camera']!='head',
                -e['area']*aspect, e['rc'])
    ranked.sort(key=priority)
    chosen = []
    def add(e):
        if not any(np.linalg.norm(k['p']-e['p'])<=3*(k['unit']+e['unit']) for k in chosen):
            chosen.append(e)
    # Reserve spatial coverage on both sides of the reference plane and
    # across cameras. Never assign semantics based on this partition.
    for axis in ('camera','layer'):
        for value in sorted({e[axis] for e in ranked}):
            add(next(e for e in ranked if e[axis]==value))
    for e in ranked:
        if len(chosen)>=AUTO_LIMIT:
            break
        add(e)
    out = [(e['camera'],e['rc']) for e in chosen[:AUTO_LIMIT]]
    return out,dict(segments=len(entries), scanned=len(subset), proposed=len(out), plane_z=plane)


def _upper_face(pts, faces, scale):
    """Find a *measured* site inside a connected upward-facing patch.

    Distance to the nearest projected boundary edge gives a disk radius for
    the measured triangulation. Count interior holes as boundaries. Do not
    fill a convex hull, bridge components, or infer load-bearing.
    """
    if len(faces)<8:
        return None
    neighbours={}
    for i,t in enumerate(faces.tolist()):
        for x,y in zip(t,t[1:]+t[:1]):
            neighbours.setdefault(tuple(sorted((x,y))),[]).append(i)
    if any(len(ids)>2 for ids in neighbours.values()):
        return None
    links=[set() for _ in faces]
    for ids in neighbours.values():
        if len(ids)==2:
            a,b=ids
            links[a].add(b)
            links[b].add(a)
    best=None
    visited=set()
    for i in range(len(faces)):
        if i in visited:
            continue
        ids=set()
        todo=[i]
        while todo:
            j=todo.pop()
            if j in ids:
                continue
            ids.add(j)
            todo.extend(links[j]-ids)
        visited.update(ids)
        if len(ids)<8:
            continue
        edges=[e for e,fs in neighbours.items() if len(fs)==1 and fs[0] in ids]
        if not edges:
            continue
        surface=pts[np.unique(faces[sorted(ids)])]
        a,b=pts[np.asarray(edges),:2].transpose(1,0,2)
        v=b-a
        lengths=np.sum(v*v,axis=1)
        if lengths.min()<=1e-18:
            continue
        d=surface[:,None,:2]-a[None,:,:]
        t=np.clip(np.sum(d*v,axis=-1)/lengths,0,1)
        radii=np.linalg.norm(d-t[...,None]*v,axis=-1).min(axis=1)
        idx=radii.argmax()
        if radii[idx]<=scale or (best and radii[idx]<=best['clearance_xy']):
            continue
        best=dict(sample=surface[idx].tolist(),span=np.ptp(surface,axis=0).tolist(),
                  vertices=len(surface),coverage='partial_observed',clearance_xy=float(radii[idx]),
                  z_range_m=float(np.ptp(surface[:,2])))
    return best


def _depth_quality(mesh, score, render, views, usable):
    """Summarize the last Blender fit. Keep the original all-ray report.

    A nearer return occludes a rendered triangle. Its residual is not an
    estimate of the position error of the site behind it. Do not pool
    cameras or let lower resolution views widen the source pixel gate.
    """
    result = {}
    for cam, pixels in render.items():
        info = score['views'][cam]
        n = int(info['n'])
        hits = int(info.get('hit',0))
        free = int(info.get('free',0))
        p90 = None
        if hits:
            # Same valid/clipped ray and agreement criteria as depth.measure.
            rr, cc, z, _ = np.asarray(pixels).T
            here = rr.astype(int), cc.astype(int)
            v = views[cam]
            tol = 3*np.maximum(mesh['scale'], v['scale'][here])
            valid = v['valid'][here] & (z>depth.CLIP[0]+tol) & (z<depth.CLIP[1]-tol)
            residual = np.abs(v['depth'][here]-z)
            agree = valid & (residual<=tol)
            if int(agree.sum())!=hits:
                raise RuntimeError('inconsistent support count from depth measurement')
            p90 = round(float(np.quantile(residual[agree],.9)*1000),3)
        result[cam] = dict(usable=cam in usable, samples=n, hits=hits, free=free,
                           occluded=n-hits-free, raw_p90_mm=info.get('p90_mm'), hit_p90_mm=p90)
    return result


def _frame_key(frames):
    """Bind an optional failed-site retry to exactly these observations."""
    h = hashlib.sha256()
    for name,frame in sorted(frames.items()):
        h.update(name.encode('utf8'))
        for value in frame:
            buf = np.ascontiguousarray(value)
            h.update(str((buf.dtype.str,buf.shape)).encode('ascii'))
            h.update(memoryview(buf).cast('B'))
    return h.hexdigest()


def _surface(row, mesh, report, render, views):
    pts = np.asarray(mesh['vertices'])
    lo, hi = pts.min(0), pts.max(0)
    # Fit the normal from local neighbours around the anchor, never a
    # whole-object PCA spanning a right-angle bend. Also retain a measured
    # sample on the highest supported horizontal face when one is visible.
    delta = pts - mesh['anchor']
    closest = np.argsort(np.linalg.norm(delta,axis=1))[:12]
    _, axes = np.linalg.eigh(np.cov(pts[closest].T))
    normal = axes[:,0]
    tris = pts[np.asarray(mesh['faces'])]
    n = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0])
    upward = n[:,2] > np.cos(np.deg2rad(20))*np.linalg.norm(n,axis=1)
    upper = (tris[:,:,2] >= hi[2]-3*mesh['scale']).all(1)
    faces = np.asarray(mesh['faces'])[upper & upward]
    top = _upper_face(pts,faces,mesh['scale'])
    if normal @ row.pop('_eye_direction') < 0:
        normal = -normal
    # Pixel resolution is the source sampling pitch. sigma is the same
    # three-pixel geometric gate used at construction, not a calibrated
    # standard deviation. Occluders cannot enlarge the association radius.
    sigma = 3*mesh['scale']
    row['resolution_m']=float(mesh['scale'])
    row['depth_quality']=_depth_quality(mesh,report,render,views,[row['camera'],*row['support']])
    row.update(anchor=mesh['anchor'], color=mesh['rgb'], center=((lo+hi)/2).tolist(),
               bounds=[lo.tolist(),hi.tolist()], size=(hi-lo).tolist(),
               normal=normal.tolist(), scale=mesh['scale'], sigma=float(sigma),
               views=[row['camera'], *row['support']], mesh=mesh,
               upper_face=top,geometry='partial_surface', thickness='unknown')


def compile_scene(frames, hints=None):
    """Construct, reproject and revise. Invalid hints keep their index.

    Accepted statuses are 'corroborated' and 'unverified'. The former supports
    measured local geometry only. Even in this case visibility is NOT identity.
    sigma is a source resolution gate, not calibrated coverage or a raw residual.
    """
    start = time.perf_counter()
    if not frames or set(frames)-set(depth.CAMS):
        raise ValueError('expected a non-empty set of public camera frames')
    views = {k:_view(frames[k]) for k in sorted(frames)}
    if hints is None:
        requests, audit = _sites(frames, views)
    else:
        requests, audit = list(hints), {}
    objects, jobs, receipts = [], [], []
    for i,(cam,rc) in enumerate(requests):
        if (cam not in views or len(rc)!=2 or
                any(isinstance(x,bool) or not isinstance(x,(int,np.integer)) for x in rc)):
            raise ValueError('expected camera and integer row,column')
        pos = tuple(map(int,rc))
        row = dict(camera=cam,rc=list(pos),identity_verified=False,status='unknown',
                   support=[],views=[],reports={},revised=False)
        objects.append(row)
        if i>=QUERY_LIMIT:
            row['reason']='request_budget'
            continue
        h,w = views[cam]['valid'].shape
        if not (0<=pos[0]<h and 0<=pos[1]<w and views[cam]['valid'][pos]):
            row['reason']='invalid_ray'
            continue
        mesh = fit.build(frames[cam],pos)
        if mesh is None:
            row['reason']='insufficient_surface'
            continue
        jobs.append((i,cam,mesh))
    for phase in ('initial','revised','rechecked','final'):
        if not jobs:
            break
        t=time.perf_counter()
        rays, receipt = depth.cast(frames,[j[2] for j in jobs])
        receipts.append(dict(receipt,phase=phase,objects=len(jobs),elapsed_s=time.perf_counter()-t))
        pending = []
        for (i,cam,m),render in zip(jobs,rays,strict=True):
            row = objects[i]
            score, bad = depth.measure(m,cam,render,views)
            color_bad = _colour_disputes(m,frames[cam][1],views[cam])
            # Independently check contradicted surface coverage even if the
            # *anchor* itself falls outside a second view.
            incompatible = [k for k,v in score['views'].items()
                            if v['independent'] and v['status']=='contradicts']
            row['reports'][phase]=dict(score,triangles=len(m['faces']),free=len(bad),
                                        appearance=len(color_bad))
            if score['status'] in ('source_mismatch','conflict'):
                row.update(status=score['status'],reason='inconsistent_depth')
                continue
            if bad or color_bad:
                if phase!='final':
                    fixed=depth.trim(m,bad|color_bad)
                    if fixed:
                        row['revised']=True
                        pending.append((i,cam,_packed(fixed)))
                        continue
                row.update(status='conflict',reason='unresolved_triangle')
                continue
            if incompatible:
                row.update(status='conflict',reason='inconsistent_visible_patch')
                continue
            # Revising against a camera cannot manufacture a new witness.
            support=sorted(set.intersection(*(set(x['support']) for x in row['reports'].values())))
            row.update(status='corroborated' if support else 'unverified', support=support)
            row['_eye_direction'] = depth.center(views[cam])-np.asarray(m['anchor'])
            _surface(row,m,score,render,views)
        jobs=pending
    # Keep failed fits auditable without publishing a location as verified.
    nonce=None
    for row in objects:
        if row.get('reason') in ('unresolved_triangle','inconsistent_depth'):
            if nonce is None:nonce=_frame_key(frames)
            row['frame_sha']=nonce
            row['request_sha']=_request_key(row)
    digest = hashlib.sha256(json.dumps([o.get('mesh') for o in objects],allow_nan=False,
                                       sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result = dict(objects=objects,receipt=dict(renders=receipts, elapsed_s=time.perf_counter()-start,
                  meshes_sha=digest,requested=len(requests),automatic=hints is None,
                  accepted=sum(o['status'] in USABLE for o in objects),
                  revised=sum(o['revised'] for o in objects),**audit))
    json.dumps(result,allow_nan=False)
    return result


def _request_key(row):
    # Detect retargeting a receipt to another pixel of the same frame.
    fields = {k:row[k] for k in ('camera','rc','reason','status','reports','frame_sha')}
    return hashlib.sha256(json.dumps(fields,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _clean_fit(row):
    """Never recover a geometric contradiction as a colour disagreement."""
    reports = row['reports']
    if not reports or not reports['initial']['support']:
        return False
    for report in reports.values():
        if report['conflicts'] or report['free']:
            return False
        if any(r.get('free',0) or 'contradicts' in (r['anchor'],r['status'])
               for r in report['views'].values()):
            return False
    return True


def center_free(point, unit, frame):
    """An attributed centre ray sees through the hypothesized point.

    Neighbours cannot vote away this contradiction. A closer surface only
    occludes. A missing sample, a projection on the boundary between pixels
    or a 3-D return from a different pixel is not a negative measurement.
    """
    from binding7 import carry6 as rgbd
    uv,z,pixel=rgbd._project(np.asarray(point,float),frame)
    if not np.isfinite(uv).all() or not rgbd.visible(z,0.) or not 0<unit<np.inf:
        return False
    col,row=map(int,np.rint(uv))
    xyz=frame[0]
    if not (0<=row<xyz.shape[0] and 0<=col<xyz.shape[1]):
        return False
    # A binary tie at a pixel boundary has no unique owner. Allow for
    # sub-pixel rounding from float32 world maps (not a depth tolerance).
    limit=.5-4*np.finfo(np.float32).eps*max(xyz.shape[:2])
    if np.max(np.abs(uv-[col,row]))>=limit:
        return False
    sample=xyz[row,col]
    if not np.isfinite(sample).all() or not sample.any():
        return False
    actual,depth_m,_=rgbd._project(np.asarray(sample,float),frame)
    if (not rgbd.visible(depth_m,0.) or not np.isfinite(actual).all() or
            np.max(np.abs(actual-[col,row]))>=limit):
        return False
    return bool(depth_m-z>3*max(pixel,unit))


def _reciprocal_sites(frames, views, camera, pos):
    """Own raw ray, 3x3 consensus and centre-pixel witnesses in all views."""
    from binding7 import carry6 as rgbd
    from jsrua.memory.observations import anchor_pixel
    src = views[camera]
    if not src['valid'][pos]:
        return {}
    p = src['w'][pos]
    unit = float(src['scale'][pos])
    color = np.asarray(frames[camera][1][pos],float)
    if not np.isfinite(color).all() or not color.any():
        return {}
    hit, empty, conflict, votes = rgbd._rays(p[None],color[None],unit,frames)
    if not hit[0] or empty[0] or conflict[0]:
        return {}
    probe = dict(anchor=p,scale=unit)
    sites = {}
    for k,f in frames.items():
        v = views[k]
        vote = depth.anchor_vote(probe,v)
        if vote=='contradicts':
            return {}
        uv,z,pixel = rgbd._project(p,f)
        if not rgbd.visible(z,0.):
            continue
        c,r = map(int,np.rint(uv))
        h,w = v['valid'].shape
        if not (0<=r<h and 0<=c<w and v['valid'][r,c]):
            continue
        if center_free(p,unit,f):
            return {}   # do not let a nearby ray hide observed free space
        if not votes[k][0] or vote!='agrees':
            continue
        if not _appearance(f[1][r,c],color):
            continue
        if anchor_pixel(p,color,3*unit,unit,f) is not None:
            sites[k]=(r,c)
    return sites if sites.get(camera)==pos else {}


def same_site(frames, failed):
    """Suggest one alternate fit of the SAME measured point. No registration.

    Only appearance-pruned failed surfaces with independent depth support
    qualify. The original pixel must survive a round trip, and both fittings
    must agree without contrary depth. No nearest-entity substitution,
    neighbour search, action, identity claim or recursive retry.
    """
    from binding7 import carry6 as rgbd
    try:
        if (not isinstance(failed,dict) or failed.get('status') not in ('conflict','source_mismatch')
                or failed.get('reason') not in ('unresolved_triangle','inconsistent_depth')
                or not _clean_fit(failed) or not failed['reports']['initial']['appearance']
                or not set(frames)<=set(depth.CAMS) or len(frames)<2):
            return None
        src = failed['camera']
        r,c = failed['rc']
        if src not in frames or any(type(j) is not int or j<0 for j in (r,c)):
            return None
        if failed.get('request_sha')!=_request_key(failed) or failed.get('frame_sha')!=_frame_key(frames):
            return None
        frames = {k:rgbd._frame(f) for k,f in frames.items()}
        for _,_,K,E in frames.values():
            R=E[:,:3]
            if (np.linalg.det(R)<=0 or not np.allclose(R.T@R,np.eye(3),atol=1.e-5)
                    or K[0,1] or K[1,0] or not np.allclose(K[2],[0,0,1])):
                return None
        views={k:_view(f) for k,f in frames.items()}
        pos=(r,c)
        sites=_reciprocal_sites(frames,views,src,pos)
        p=views[src]['w'][pos]
        unit=float(views[src]['scale'][pos])
        choices=[]
        for name,other in sites.items():
            if name==src or name not in failed['reports']['initial']['support']:
                continue
            u=float(views[name]['scale'][other])
            if np.linalg.norm(depth.center(views[src])-depth.center(views[name]))<=4*max(unit,u):
                continue
            if _reciprocal_sites(frames,views,name,other).get(src)!=pos:
                continue
            q=views[name]['w'][other]
            choices.append((float(np.linalg.norm(q-p)),u,name,other))
    except (KeyError,IndexError,ValueError,TypeError,AttributeError,OverflowError):
        return None
    if not choices:
        return None
    # Select before fitting. A rejected fit cannot trigger further retries.
    distance,_,name,other=min(choices)
    batch=compile_scene(frames,[(name,other)])
    obj,=batch['objects']
    if (obj['status']!='corroborated' or src not in obj['support'] or not _clean_fit(obj)
            or obj['camera']!=name or tuple(obj['rc'])!=other
            or not np.array_equal(obj['anchor'],views[name]['w'][other])):
        return None
    return dict(camera=name,rc=list(other),source_camera=src,source_rc=list(pos),
                source_point=p.tolist(),source_color=frames[src][1][pos].tolist(),
                source_scale=unit,new_point=list(obj['anchor']),distance_m=distance,
                object=obj,receipt=batch['receipt'])
