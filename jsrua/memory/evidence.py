"""Separate measured rays, estimated geometry and authored claims."""
import numpy as np
import jsrua.planning.views as decision10
import jsrua.memory.observations as memory9

def identity(m,name,q):
    if not q or q.get('id')!=m.labels.get(name):return False
    t=m.mem._tracks.get(q['id'])
    part=m.features.get(name)
    return bool(t and not t.ambiguous and t.row['version']==q['version']
                and (not part or part['id']==q['id']))

def rays(m,q,part):
    ev=decision10.site_evidence(m,q,part)
    if not ev['sites']:return ev
    unit,gate=decision10._site_resolution(m,q,part)
    good=[]
    for hit in ev['sites']:
        f=m.frames[hit['camera']]
        if not memory9._visual_hit(m.st,f,hit['rc'],unit,True):good.append(hit)
    cameras=[v['camera'] for v in good]
    pairs=[p for p in ev['pairs'] if set(p)<=set(cameras)]
    return dict(views=cameras,sites=good,pairs=pairs,stereo=bool(pairs))


def describe(s,name,*,point_m=None,tolerance_mm=None):
    if (point_m is None)!=(tolerance_mm is None):raise ValueError('point and tolerance together')
    if point_m is not None:
        p=np.asarray(point_m)
        if (p.shape!=(3,) or p.dtype.kind not in 'iuf' or not np.isfinite(p).all()
            or type(tolerance_mm) not in (float,int) or not 0<tolerance_mm<np.inf):
            raise ValueError('finite point and positive tolerance required')
    m=s._m
    r=s.where(name)
    spec=s._live.get(name,{})
    h=dict(label=name,role=spec.get('role'),parent=spec.get('parent'))
    ans=dict(step=m.st.step,revision=s._revision,uid=r.get('id'),version=r.get('version'),
             observations={},estimate={},hypothesis=h,unknown=['semantic_identity','hidden_extent','contact'],
             use='check_rgb_or_relocate',contact_authorized=False)
    if point_m is not None:
        ans['comparison']=dict(status='unknown',point_m=p.tolist(),tolerance_mm=tolerance_mm)
    if m.mem._step!=m.st.step or getattr(m,'_measurement_step',m.st.step)!=m.st.step:
        return dict(ans,reason='no_new_frame')
    if r.get('xyz') is None:
        ans.update(reason=r.get('reason') or r.get('status','no current measurement'))
        return ans
    q=m.get(name)
    if not identity(m,name,q) or q['id']!=ans['uid'] or q['version']!=ans['version']:
        return dict(ans,reason='identity mismatch')
    if q.get('state')=='held':
        h.update(carried_center_m=list(r['xyz']),model='attached_to_hand')
        ans.update(use='check_load_and_slip',reason='propagated pose')
        return ans
    if r.get('geometry_hypothesis'):
        h['shape_model']={k:spec[k] for k in ('shape','position','size','rotation') if k in spec}
    part=m.features.get(name)
    ev=rays(m,q,part)
    if not ev['sites']:return dict(ans,reason='no clear target ray')
    unit,gate=decision10._site_resolution(m,q,part)
    pts=[]
    for v in ev['sites']:
        cam,rc=v['camera'],v['rc']
        xyz,rgb,K,E=m.frames[cam]
        x=xyz[tuple(rc)]
        pts.append(x)
        ans['observations'][cam]=dict(rc=list(map(int,rc)),rgb=np.asarray(rgb[tuple(rc)]).tolist(),
            optical_depth_m=round(float(E[2,:3]@x+E[2,3]),7))
    pts=np.asarray(pts,float)
    spread=float(np.linalg.norm(pts[:,None]-pts[None],axis=-1).max())
    support=bool(ev['stereo'] and spread<=gate)
    ans['estimate']=dict(surface_anchor_m=list(q['anchor']),visible_patch_span_m=list(q['size']),
        paired_views=ev['pairs'],unmatched_views=sorted(set(m.frames)-ans['observations'].keys()),
        gate_mm=1000*gate,spread_mm=round(1000*spread,4) if ev['stereo'] else None,
        scope='visible patch only; gate is a matching tolerance')
    ans['use']='compare_surface_only' if support else 'inspect_another_view'
    if point_m is not None:
        err=1000*np.linalg.norm(pts-p.astype(float),axis=1)
        status='unknown'
        if support:
            if err.min()>tolerance_mm+1000*gate:status='disagrees'
            elif err.max()+1000*gate<=tolerance_mm:status='consistent_with_samples'
        ans['comparison'].update(status=status,residual_mm=np.round(err,3).tolist())
        if status!='consistent_with_samples':
            ans['use']='revise_site_or_identity' if status=='disagrees' else 'inspect_at_finer_scale'
    return ans

