"""A public RGB-D inspection hint for an unresolved raised edge.

Adapt the first-layer versus lower-surface distinction in WorldRUA d22db31
(rsr/primitives/grasp.py). No object classification or backside completion.
The centre is a real sample on a connected contour, never a grasp pose.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from binding7 import carry6 as rgbd
from binding7.routine import ARMS, CAMERAS
from jsrua.scene.compiler import center_free
from jsrua.memory.observations import anchor_pixel


def _component(frame,anchor,center,size,unit):
    """Follow continuous, calibrated neighbouring returns from the anchor."""
    xyz=frame[0]
    radius=np.linalg.norm(size[:2])
    floor=min(anchor[2],center[2]-size[2]/2)-unit
    keep=(np.isfinite(xyz).all(2) & (np.abs(xyz[...,0]-anchor[0])<=radius)
          & (np.abs(xyz[...,1]-anchor[1])<=radius) & (xyz[...,2]>=floor)
          & (xyz[...,2]<=anchor[2]+radius) & np.any(xyz!=0.,axis=2))
    rc=np.argwhere(keep)
    p=xyz[keep].astype(float)
    if not len(p):return
    uv,z,_=rgbd._project(p,frame)
    hit=((np.linalg.norm(p[:,:2]-anchor[:2],axis=1)<=radius)
         & rgbd.visible(z,0.) & (np.max(abs(uv-rc[:,::-1]),axis=1)<.5))
    p,rc=p[hit],rc[hit]
    if len(p)<6:return
    source=np.linalg.norm(p-anchor,axis=1).argmin()
    if np.linalg.norm(p[source]-anchor)>unit:return
    grid=np.full(keep.shape,-1)
    grid[tuple(rc.T)]=np.arange(len(p))
    edges=[]
    r,c=rc.T
    for dc,dr in ((1,0),(0,1),(1,1),(1,-1)):
        live=((c+dc<keep.shape[1]) & (r+dr>=0) & (r+dr<keep.shape[0]))
        j=grid[r[live]+dr,c[live]+dc]
        i=np.flatnonzero(live)
        d=np.linalg.norm(p[i]-p[j],axis=1)
        ok=(j>=0)&(d>0)&(d<=3*unit*np.hypot(dc,dr))
        edges.append((i[ok],j[ok],d[ok]))
    u,v,d=(np.concatenate(x) for x in zip(*edges))
    graph=csr_matrix((d,(u,v)),shape=(len(p),len(p)))
    graph=graph+graph.T
    _,label=connected_components(graph,directed=False)
    ind=np.flatnonzero(label==label[source])
    return p[ind],rc[ind],graph[ind][:,ind]


def _section(p,rc,graph,anchor,band):
    """Locate a long, locally narrow crest with a measured lower layer."""
    top=p[:,2].max()
    if top-anchor[2]<=2*band:return
    high=np.flatnonzero(p[:,2]>=top-band)
    g=graph[high][:,high]
    _,labels=connected_components(g,directed=False)
    counts=np.bincount(labels)
    order=np.argsort(-counts)
    if counts[order[0]]<6 or (len(order)>1 and counts[order[1]]*2>=counts[order[0]]):return
    selected=np.flatnonzero(labels==order[0])
    g=g[selected][:,selected]
    ids=high[selected]
    # Two sweeps approximate the ends. Their shortest-path midpoint stays
    # on the measured layer even for open curves and straight segments.
    start=dijkstra(g,indices=0).argmax()
    da=dijkstra(g,indices=start)
    if da.max()<4*band:return
    db=dijkstra(g,indices=da.argmax())
    mid=ids[np.argmin(np.maximum(da,db)+(top-p[ids,2])/2)]
    q=p[mid]
    offsets=p[ids,:2]-q[:2]
    nearby=np.linalg.norm(offsets,axis=1)<3*band
    local=offsets[nearby]
    if len(local)<6:return
    _,s,axes=np.linalg.svd(local-local.mean(0),full_matrices=False)
    tangent=axes[0]
    if tangent[np.abs(tangent).argmax()]<0:tangent=-tangent
    along=local@tangent
    if s[0]<3*s[1] or along.min()>-band or along.max()<band:return
    # Only use lower returns in this transverse section. They do not
    # become part of the edge or evidence of an empty gap underneath.
    d=p[:,:2]-q[:2]
    low=(np.abs(d@tangent)<band)&(p[:,2]<q[2]-2*band)&(np.linalg.norm(d,axis=1)<4*band)
    if low.sum()<3:return
    return q,rc[mid],tangent,dict(contour=len(ids),local=len(local),lower=int(low.sum())),ids,ids[nearby]


def _evidence(point,color,unit,frames,source):
    """Reject contradictions. Missing or occluded rays never corroborate."""
    if any(center_free(point,unit,f) for f in frames.values()):return
    hit,empty,bad,votes=rgbd._rays(point[None],color[None],unit,frames)
    if not hit[0] or not votes[source][0] or empty[0] or bad[0]:return
    def eye(f):
        e=f[3]
        return -e[:,:3].T@e[:,3]
    origin=eye(frames[source])
    hidden=0
    for name,f in frames.items():
        if name==source:continue
        uv,z,pixel=rgbd._project(point,f)
        xyz,rgb=f[:2]
        if not rgbd.visible(z,0.) or not np.isfinite(uv).all():continue
        col,row=map(int,np.rint(uv))
        if not (0<=row<xyz.shape[0] and 0<=col<xyz.shape[1]):continue
        sample=xyz[row,col]
        if not np.isfinite(sample).all() or not sample.any():continue
        actual,depth,_=rgbd._project(sample.astype(float),f)
        limit=.5-4*np.finfo(np.float32).eps*max(xyz.shape[:2])
        if (not rgbd.visible(depth,0.) or np.max(abs(uv-[col,row]))>=limit
                or np.max(abs(actual-[col,row]))>=limit):continue
        if depth<z-3*max(pixel,unit):
            hidden+=1
            continue
        if not rgbd._similar(rgb[row,col].astype(float),color):return
        if (votes[name][0] and np.linalg.norm(sample-point)<=3*unit
                and np.linalg.norm(eye(f)-origin)>4*max(unit,pixel)):
            return  # this point already has independent direct evidence
    return hidden


def probe(scene,row,arm):
    """Suggest one unresolved optical site. Never move or mutate scene."""
    try:
        st=scene.st
        if (arm not in ARMS or st.terminated or st.truncated or not row
                or row['state']!='visible' or row['status'] not in ('unverified','corroborated')
                or row['step']!=st.step or row['last_seen']!=st.step):return
        source=row['camera']
        frames={k:rgbd._frame(f) for k,f in scene.frames.items() if k in CAMERAS}
        f=frames[source]
        a,c,size,color=(rgbd._xyz(row[k]) for k in ('anchor','center','size','color'))
        if np.any(size<0) or not np.isfinite(size).all():return
        _,z,pitch=rgbd._project(a,f)
        reported=row.get('scale',pitch)
        sigma=float(row['sigma'])
        if (not rgbd.visible(z,0.) or isinstance(reported,(bool,np.bool_))
                or not 0<float(reported)<=sigma<np.inf):return
        unit=min(float(reported),pitch)
        band=min(sigma,3*unit)
        site=anchor_pixel(a,color,band,unit,f)
        if (not site or site[1]['rc']!=list(row['rc'])
                or any(center_free(a,unit,x) for x in frames.values())):return
        _,empty,bad,_=rgbd._rays(a[None],color[None],unit,frames)
        if empty[0] or bad[0]:return
        component=_component(f,a,c,size,unit)
        if not component:return
        section=_section(*component,a,band)
        if not section:return
        point,rc,tangent,support,_,_=section
        # Require an in-frame 3x3 neighbourhood. A clipped image boundary
        # is not a measured crest even if neighbouring edge pixels agree.
        if np.any(rc<1) or np.any(rc+1>=f[0].shape[:2]):return
        color=f[1][tuple(rc)].astype(float)
        if not np.isfinite(color).all() or not color.any():return
        hidden=_evidence(point,color,unit,frames,source)
        if hidden is None:return
        support.update(views=1,occluded=hidden)
        return dict(step=int(st.step),arm=arm,camera=source,rc=rc.tolist(),
                    point=point.tolist(),tangent_xy=tangent.tolist(),support=support,
                    confidence='low',reason='single-view raised contour above a lower return',
                    ownership='unknown',inspect_only=True)
    except (KeyError,ValueError,TypeError,AttributeError,IndexError,OverflowError,np.linalg.LinAlgError):
        return None


def watch(scene,row,arm,*,part=None):
    """Freeze only measured ridge samples for the next frame. No contact rights."""
    if not row:return
    if part:
        if part.get('id')!=row.get('id') or not np.array_equal(part.get('anchor'),row['anchor']):return
        row=dict(row,color=part['color'],scale=part['scale'],sigma=min(row['sigma'],part['sigma']))
    result=probe(scene,row,arm)
    if not result:return
    f=scene.frames[result['camera']]
    site=np.array(result['point'])
    a=np.asarray(row['anchor'],float)
    _,_,pitch=rgbd._project(a,f)
    unit=min(float(row.get('scale',pitch)),pitch)
    band=min(float(row['sigma']),3*unit)
    p,rc,g=_component(f,a,np.asarray(row['center']),np.asarray(row['size']),unit)
    # Freeze the specific crest component. A second nearby crest can
    # share the same low layer, but cannot stand in for this one.
    chosen=_section(p,rc,g,a,band)
    if not chosen or not np.array_equal(chosen[0],site):return
    neighborhood=chosen[-1]
    x=p[neighborhood]
    c=f[1][tuple(rc[neighborhood].T)].astype(float)
    if len(x)<6 or not np.isfinite(c).all():return
    from jsrua.scene.compiler import _frame_key
    d=p[:,:2]-site[:2]
    lower=(np.abs(d@np.asarray(result['tangent_xy']))<band)&(p[:,2]<site[2]-2*band)&(np.linalg.norm(d,axis=1)<4*band)
    return dict(hint=result,x=x,c=c,unit=unit,band=band,uid=row['id'],version=row.get('version'),
                lower=p[lower],crest=p[chosen[-2]],witnesses=p,anchor=a.copy(),
                frame=_frame_key(scene.frames))


def brief(record):
    if not record:return None
    h=record['hint']
    return {k:h[k] for k in ('step','arm','camera','rc','support','inspect_only','ownership','confidence')}


def verify(scene,record):
    """Remeasure the same world patch. Never snap it to the closest return.

    A subset of the ridge can be seen even when the central ray has no
    reliable depth. Return only pixels on an independently seen subset.
    Do not restore a lost identity, infer motion or approve a grasp.
    """
    if (not record or scene.st.terminated or scene.st.truncated or not scene._fresh
            or record['hint']['step']+1!=scene.st.step):return
    arm=record['hint']['arm']
    src=record['hint']['camera']
    wrist=arm+'_wrist'
    result=dict(step=scene.st.step,arm=arm,ownership='unknown',inspect_only=True,
                action='inspect',reason='no_independent_return',check=[])
    try:
        frames={k:rgbd._frame(f) for k,f in scene.frames.items() if k in CAMERAS}
        if wrist not in frames or len(frames)<2:return result
        x,c,unit,band=(record[k] for k in ('x','c','unit','band'))
        hit,empty,bad,votes=rgbd._rays(x,c,unit,frames)
        allowed=hit&~empty&~bad&votes[wrist]
        result.update(samples=len(x),free=int(empty.sum()),conflict=int(bad.sum()))
        def eye(k):
            e=frames[k][3]
            return -e[:,:3].T@e[:,3]
        best=[]
        for k in sorted(frames,key=lambda k:k!=src):
            if k==wrist or np.linalg.norm(eye(k)-eye(wrist))<=4*unit:continue
            shared=[]
            for i in np.flatnonzero(allowed&votes[k]):
                p=x[i]
                if any(center_free(p,unit,f) for f in frames.values()):continue
                pair=[anchor_pixel(p,c[i],band,unit,frames[z]) for z in (wrist,k)]
                if not all(pair) or np.linalg.norm(pair[0][0]-pair[1][0])>band:continue
                # The same physical pixel pair may be nearest to many samples.
                sight=[dict(camera=z,rc=tuple(px[1]['rc'])) for z,px in zip((wrist,k),pair)]
                if any(a in prev[1] for a in sight for prev in shared):continue
                shared.append((i,sight))
            if len(shared)>len(best) and np.ptp(x[[q[0] for q in shared]],axis=0).max()>2*unit:
                best=shared
        result['independent']=len(best)
        if len(best)>=3:
            i,sight=min(best,key=lambda e:np.linalg.norm(x[e[0]]-record['hint']['point']))
            result.update(reason='inspect_measured_edge',check=[dict(camera=d['camera'],rc=list(d['rc'])) for d in sight])
        return result
    except (KeyError,ValueError,TypeError,AttributeError,IndexError,OverflowError):
        return dict(result,reason='invalid_measurement',check=[])


# Compare views on the very same measured samples and receiver pixels.
def _projection(scene,arm,row,goal,basis,fingers,points):
    import jsrua.perception.sight as sight
    import jsrua.perception.visibility as view
    f=scene.frames[arm+'_wrist']
    hand=scene.st.arm(arm)
    eye,test,_=sight._projector(f,hand,goal,basis,fingers,scene,row['sigma'])
    visible,inside,_,_=test(points)
    R=f[3][:,:3]@view._basis(hand.tcp_quat)@basis.T
    P=np.column_stack((R,-R@eye))
    uv,_,_=rgbd._project(points,(None,None,f[2],P))
    # Foreground and the moving finger envelope are both occluders.
    return dict(eye=eye,clear=visible,inside=inside,uv=uv)


def _measure(proj,record,groups,origin):
    high,low,known,regions=groups
    ok=proj['clear']
    uv=proj['uv']
    eye=proj['eye']
    hint=record['hint']
    if not ok[0] or not ok[1]:return
    def sites(part):
        return {tuple(v) for v in np.rint(uv[part][ok[part]]).astype(int)}
    upper=sites(high)
    lower=sites(low)-upper
    if len(upper)<3 or len(lower)<3:return
    # The two witness sets remain separate. The silhouette does not
    # supply a depth for the unobserved back of a thin object.
    a,b=uv[high][ok[high]],uv[low][ok[low]]
    gap=np.linalg.norm(a[:,None]-b[None,:],axis=2).min(axis=0)
    edge=np.asarray(hint['point'])
    normal=np.cross(np.r_[hint['tangent_xy'],0.],[0.,0.,1.])
    r=eye-edge
    distance=np.linalg.norm(r)
    if distance<=2*record['band']:return
    r=r/distance
    # Area swept by the two viewing directions projected onto the
    # transverse section. Motion parallel to the crest has no value here.
    cross=abs((origin@normal)*r[2]-(r@normal)*origin[2])
    return dict(upper_pixels=len(upper),lower_pixels=len(lower),surface_pixels=len(sites(known)),
                near_pad_pixels=len(sites(regions)),gap_px=float(gap.min()),
                median_gap_px=float(np.median(gap)),transverse_sine=float(cross),
                range_m=float(distance),eye=eye.tolist())


def _gain(record,points,groups,prior,trial,before,after,frames):
    # Reject pointwise loss, including the existing clear view of either
    # finger. A higher count elsewhere cannot buy back a lost witness.
    if (after is None or np.any(prior['clear']&~trial['clear'])
            or np.any(prior['inside']&~trial['inside'])):return
    for key in ('upper_pixels','lower_pixels','surface_pixels','near_pad_pixels',
                'gap_px','median_gap_px'):
        if after[key]<before[key]:return
    # Require a camera direction change larger than the observation band.
    bound=record['band']/min(before['range_m'],after['range_m'])
    if after['transverse_sine']-before['transverse_sine']<=bound:return
    new=trial['clear']&~prior['clear']
    new[groups[3]]=False  # unrelated swept returns cannot justify this tilt
    ids=np.flatnonzero(new)
    if len(ids)<4:return
    # Gains must belong to this depth-connected component, not a background
    # return behind its AABB. Count distinct new rays on the proposed sensor.
    from scipy.spatial import cKDTree
    import jsrua.perception.visibility as view
    source=frames[record['hint']['camera']]
    allowed=cKDTree(record['witnesses']).query(points[ids])[0]<=1.e-9
    # Only count patches of the selected crest or a measured lower
    # return beside it. A far extension of the support plane is irrelevant.
    crest=record['crest']
    on_top=cKDTree(crest).query(points[ids])[0]<=1.e-9
    dt=cKDTree(crest[:,:2]).query(points[ids,:2])[0]
    adjacent=(dt<4*record['band'])&(points[ids,2]<record['hint']['point'][2]-2*record['band'])
    ids=ids[allowed&(on_top|adjacent)]
    pixels=np.rint(trial['uv']).astype(int)
    seen={tuple(x) for x in pixels[prior['clear']]}
    keep=[]
    for i in ids:
        key=tuple(pixels[i])
        if key in seen:continue
        point=points[i]
        face=view.facing(source,point,trial['eye'],record['band'])
        if not face or face['side']!='front':continue
        if any(center_free(point,record['unit'],f) for f in frames.values()):continue
        keep.append(i)
        seen.add(key)
    if len(keep)<4 or not rgbd._span(points[keep],record['unit']):return
    # No loss of a near-pad patch that faced the selected wrist.
    for x in points[groups[3]][prior['clear'][groups[3]]]:
        face=view.facing(source,x,prior['eye'],record['band'])
        if not face or face['side']!='front':continue
        ray=trial['eye']-x
        if ray@face['normal']<=face['band']*np.linalg.norm(ray):return
    near=np.isin(keep,np.arange(groups[0].start,groups[1].stop))
    return dict(new_pixels=len(keep),midpoint_pixels=int(near.sum()),angular_band=float(bound))


def _angles(arm,scene,goal,quat,anchor,edge,sigma,mount,obstacles):
    """Use only the same-position tilts of the public camera planner."""
    from itertools import takewhile
    import jsrua.planning.viewpoint as vp
    import jsrua.planning.reach as ik
    from binding7 import kin4 as kin
    other=vp._opposite(scene,arm)
    if other is None:return
    hand=scene.st.arm(arm)
    _,offset,B=mount
    proposals=vp._poses(anchor,np.array(hand.tcp_pos),goal[2],offset,B,[quat])
    poses=list(takewhile(lambda x:x[2]=='same_xy',proposals))
    if not poses or not all(np.allclose(x[0],goal,atol=1.e-9,rtol=0.) for x in poses):return
    R=np.stack([x[1] for x in poses])
    G=np.repeat(goal[None],len(R),axis=0)
    seeds=ik._seeds(arm,G,R)
    n=len(seeds)//len(R)
    q,error=ik._solve(arm,seeds,G.repeat(n,axis=0),R.repeat(n,axis=0),18)
    residual=np.max(error/[ik.POS,ik.ANGLE],axis=1)
    ix=np.flatnonzero(residual<=1.)
    if not len(ix):return
    model=kin.sample(arm,q[ix],hand.gripper)
    for j,M in enumerate(R):
        eye=goal+M@offset
        found=False
        for i in np.flatnonzero(ix//n==j):
            if not all(vp._clear(model,i,obstacles,eye,p,sigma,other) for p in (anchor,edge)):continue
            found=True
            yield j,M,error[ix[i]]
            break
        if not j and not found:return


def refine(scene,arm,row,record,choice):
    """Review a first observation only. No TCP movement or contact authority."""
    if not record or not row or arm not in ARMS:return
    from scipy.spatial.transform import Rotation
    import jsrua.perception.visibility as view
    import jsrua.planning.viewpoint as vp
    import jsrua.perception.sight as sight
    import jsrua.planning.front_layer as grasp10
    from jsrua.scene.compiler import _frame_key
    try:
        st=scene.st
        c=choice
        name=c['name']
        info=c['inspection']
        hint=record['hint']
        hand=st.arm(arm)
        if (not info['inspect'] or not info['limited'] or info['camera']!=arm+'_wrist' or info['reason']!='inspect_then_remeasure'
            or c['status']!='candidate' or not c['pose_fit'] or c['feature']!='anchor'
            or not c['orientation'].startswith('overhead_') or c['mode']!='measured'
            or c.get('touch') or c.get('seat') or c.get('load') or c.get('destination_id')
            or row.get('branch')=='rebind' or c['judgment']['status']=='infeasible' or st.terminated or st.truncated
            or hint['arm']!=arm or hint['camera']!=row['camera'] or hint['camera']==arm+'_wrist'
            or not (hint['step']==row['step']==row['last_seen']==st.step==c['step'])
            or not (record['uid']==c['id']==row['id']==scene.labels.get(name))
            or record['version']!=row['version'] or row['state']!='visible'
            or scene.intent.get(name,{}).get('role','object') not in ('object','part')
            or not scene.bindarm(name,arm) or not .5<=hand.gripper<=1.
            or scene.mem.held(arm) or scene.lines.get(arm)
            or arm in getattr(scene,'_await_touch',{}) or arm in getattr(scene,'_unanswered_hover',{})
            or vp._again(scene,arm,row) or view.unresolved(scene,arm,row)
            or _frame_key(scene.frames)!=record['frame']):return
        live=scene.get(name)
        if (not live or live['version']!=record['version'] or live['id']!=record['uid']
                or live['state']!='visible' or live['last_seen']!=st.step):return
        anchor=np.asarray(row['anchor'],float)
        goal=np.asarray(c['end'],float)
        prior=view._basis(c['quat'])
        site=c['site_evidence']
        if (not np.array_equal(anchor,c['origin']) or not np.array_equal(anchor,record['anchor'])
            or not np.array_equal(anchor,live['anchor']) or not np.array_equal(goal,info['hover'])
            or not np.array_equal(goal[:2],anchor[:2]) or goal[2]<hand.tcp_pos[2]-1.e-9
            or goal[2]<=row['center'][2]+row['size'][2]/2+2*row['sigma']
            or prior[2,0]>=-1.+1.e-3 or site['views']!=[hint['camera']]
            or not any(b['fit'] and np.allclose(view._basis(b['quat']),prior,atol=1.e-8,rtol=0.) for b in c['pairs'])):return
        mount=vp.mount(scene,arm)
        if mount is None:return
        snap=scene.snapshot(st,arm)
        if (snap['step']!=st.step or snap['held'] or snap['coupled'] or snap['touch']
                or snap['contact_mode']):return
        source=scene.frames[hint['camera']]
        edge=np.array(hint['point'])
        origin=view._eye(source[3])-edge
        origin/=np.linalg.norm(origin)
        known=view._points(view._frame(source),np.array(row['center']),np.array(row['size']),anchor,row['sigma'])
        if known is None or len(record['witnesses'])>view._LIMIT:return
        fingers=grasp10._fingers(arm,hand.gripper)
        # Preserve the pre-existing local comparison including whichever
        # jaw was first in its original order.
        regions=[np.empty((0,3))]
        for M in (prior,prior@np.diag([1.,-1.,-1.])):
            regions.extend(v[0] for v in sight._regions(scene,row,hint['camera'],M,fingers,known).values())
        # Keep every sample of the selected depth-connected component,
        # including the upper contour outside the fitted partial box.
        known=np.unique(np.concatenate((known,record['witnesses'])),axis=0)
        blocks=[record['x'],record['lower'],known,np.unique(np.vstack(regions),axis=0)]
        split=np.cumsum([2]+list(map(len,blocks)))
        groups=[slice(i,j) for i,j in zip(split[:-1],split[1:])]
        pts=np.vstack([anchor,edge]+blocks)
        options=[]
        baseline=None
        for j,M,err in _angles(arm,scene,goal,c['quat'],anchor,edge,row['sigma'],mount,snap['obstacles']):
            if j and baseline is None:return
            quat=np.roll(Rotation.from_matrix(M).as_quat(),1).tolist()
            if view.failed(scene,view.failed_key(scene,arm,row,goal,quat)):continue
            fr=view.framing(scene,arm,row,goal,quat,evidence=site)
            if (not fr or not fr['in_frame'] or fr['coverage']<.5 or not fr['distinct_ray']
                    or fr['occluder_views'] or not fr['facing'] or fr['facing']['side']=='back'):continue
            if not j:
                if (not np.allclose(fr['eye'],c['framing']['eye'],atol=1.e-7,rtol=0.)
                    or not np.allclose(fr['tcp'],c['framing']['tcp'],atol=1.e-7,rtol=0.)):return
                base_frame=fr
            elif (fr['coverage']<base_frame['coverage'] or fr['parallax_sin']<base_frame['parallax_sin']
                  or (base_frame['facing']['side']=='front' and fr['facing']['side']!='front')):continue
            projection=_projection(scene,arm,row,goal,M,fingers,pts)
            measured=_measure(projection,record,groups,origin)
            if not measured:continue
            measured.update(coverage=fr['coverage'],parallax_sin=fr['parallax_sin'])
            if not j:
                baseline,before=projection,measured
                continue
            gain=_gain(record,pts,groups,baseline,projection,before,measured,scene.frames)
            if not gain:continue
            if not vp.separate(scene,arm,goal,quat):continue
            tilt=float(np.rad2deg(Rotation.from_matrix(M@prior.T).magnitude()))
            ev=dict(step=st.step,arm=arm,uid=row['id'],version=row['version'],
                    reason='additional front-facing samples near the measured crest and improved transverse view',
                    inspect_only=True,predicted_only=True,ownership='unknown',
                    contact_authorized=False,descent_authorized=False,requires_new_observation=True,
                    camera=arm+'_wrist',tilt_deg=tilt,before=before,after=measured,
                    endpoint_mm=float(err[0]*1000),endpoint_degrees=float(np.rad2deg(err[1])),
                    transit='requires native planning',**gain)
            options.append(((gain['new_pixels'],measured['transverse_sine'],-tilt),
                            dict(orientation=quat,evidence=ev)))
        if options:return max(options,key=lambda pair:pair[0])[1]
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,OverflowError,np.linalg.LinAlgError):
        return None
