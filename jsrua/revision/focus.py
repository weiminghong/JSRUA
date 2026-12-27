"""Task-independent current measurement, identity and decision routing.

A tool-facing label chooses a site. Only an existing verified projection may
supplement the very same site. A new focus is not a transfer of ownership.
"""
import numpy as np
import jsrua.planning.views as decision10
import jsrua.memory.observations as memory9
from binding7 import carry6 as rgbd

def focus(s,name,arm=None,height=.08):
    s._focus=(name,arm,height)
    s._focus_uid=s._m.labels.get(name)

def committed(s,names):
    """Record an explicit observation only after the *whole* edit commits."""
    for name in names:
        spec=s._live[name]
        spec['revision']=s._revision
    active=[n for n in names if s._live[n]['role'] in ('object','part')]
    if len(active)!=1:return
    name=active[0]
    prior=getattr(s,'_focus',None)
    chosen=s._m.intent.get(name,{}).get('arm')
    same=prior and prior[0]==name
    focus(s,name,chosen or (prior[1] if same else None),prior[2] if same else .08)

def select(s):
    """Only feedback may follow a refreshed free-body site; never retarget an action."""
    m=s._m
    f=getattr(s,'_focus',None)
    if not f:
        usable=[n for n,v in s._live.items() if v['role'] in ('object','part') and not s._stale(n)]
        return (usable[0],None,.08) if len(usable)==1 else None
    name,arm,h=f
    uid=m.labels.get(name)
    if (not uid or uid!=getattr(s,'_focus_uid',None) or s._stale(name) or
        s._live.get(name,{}).get('role')!='object' or s._live[name].get('parent')
        or s.where(name).get('xyz') is not None or m.intent.get(name,{}).get('arm')):return f
    # Never promote a sibling part, a separately assigned arm, or an older version.
    q=m.mem.get(uid)
    if not q or q['state']!='visible' or q.get('arm') or q.get('last_seen')!=m.st.step:return f
    aliases=[n for n,v in s._live.items() if n!=name and m.labels.get(n)==uid
             and v['role']=='object' and not v.get('parent') and not m.intent.get(n,{}).get('arm')
             and v.get('checked')==(uid,q['version'],m.st.step) and not s._stale(n)
             and s.where(n).get('xyz') is not None]
    return (aliases[0],None,h) if len(aliases)==1 else f

def supplement(m,obj):
    """One live site, independent camera baseline, exact pixel, current depth.
    Fit size/centre may differ between the close view and the wide view.
    Keep the original identity and keep its immutable contact reference.
    """
    s=getattr(m,'interface',None)
    if not s or not getattr(s,'_draft',None) or len(s._draft)!=1 or m.st.terminated or m.st.truncated:return
    name,spec=next(iter(s._draft.items()))
    uid=m.labels.get(name)
    t=m.mem._tracks.get(uid)
    if (not t or name not in s._live or spec['shape']!='surface'
        or spec.get('role') not in ('object','part') or spec.get('step')!=m.st.step
        or spec.get('require_uid') not in (None,uid) or name in s._unresolved
        or spec.get('arm') not in (None,m.intent.get(name,{}).get('arm'))
        or t.contact or t.ambiguous or m.mem._ended or m.mem._step!=m.st.step
        or m.mem._pending or m.mem._watch or m.lines or m.commitments
        or any(getattr(m,k,{}) for k in ('_pinch','_close_issues','_unconfirmed_loads'))
        or any(not isinstance(r,dict) or not r.get('id') or r['id']==uid or
               r.get('target')==name or m.labels.get(r.get('target'))==uid
               for r in getattr(m,'_await_touch',{}).values())
        or any(m.mem.held(a) or decision10._pending(m,a) for a in decision10.ARMS)):return
    old=m.features.get(name)
    if not old or old['id']!=uid or obj.get('camera')==old['camera']:return
    frames={k:rgbd._frame(f) for k,f in m.frames.items()}
    v=memory9._validate(obj,frames)
    if not v or v['status']!='corroborated' or not v.get('scale'):return
    q=m.get(name)
    if not q or q['state']!='visible' or q['status']!='corroborated' or q['last_seen']!=m.st.step:return
    ev=q.get('_site_evidence',{})
    if not ev.get('stereo') or not any(x['camera']==v['camera'] and list(x['rc'])==v['rc'] for x in ev['sites']):return
    delta=float(np.linalg.norm(np.subtract(old['anchor'],v['anchor'])))
    if delta>min(old['sigma'],v['sigma']):return
    # A competing measured support is ambiguous, even for equal names/colors.
    for other,u in m.mem._tracks.items():
        if other==uid or u.row['state'] in ('released','contradicted'):continue
        if memory9._match(u.row,v) is not None or np.any(
             np.linalg.norm(u.xyz-v['anchor'],axis=1)<=min(old['sigma'],v['sigma'])):return
    # Reproject the new patch. Only points corroborated by independent
    # eyes inside the established envelope can enrich survey geometry.
    dense=[]
    unit,_,_=memory9._patch(v,frames,obj.get('mesh'),dense=dense)
    if not dense:return
    x,c=dense
    hit,free,bad,refs,xyz,_=rgbd._rays(x,c,unit,frames,measure=True)
    use=np.zeros(len(x),bool)
    for a,b in ev['pairs']:
        if v['camera'] in (a,b):use|=refs[a]&refs[b]
    use &= hit&~free&~bad
    use &= np.all(abs(xyz-t.row['center'])<=np.asarray(t.row['size'])/2+t.row['sigma'],axis=1)
    if use.sum()<4 or not rgbd._span(xyz[use],unit):return
    from jsrua.scene.compiler import _frame_key
    pts=xyz[use].copy()
    key=(m.st.step,q['version'],_frame_key(m.frames))
    existing=getattr(t,'survey_patch',None)
    if existing and existing[0]==key:
        pts=np.unique(np.vstack((pts,existing[1])),axis=0)
    t.survey_patch=(key,pts)
    # Signal a single supplementary edit inside the existing transaction.
    # Never substitute the close camera's centre, tolerance, or contact site.
    spec['_survey_only']=(uid,q['version'],m.st.step)
    m._write(dict(op='site_supplement',step=m.st.step,name=name,uid=uid,version=q['version'],
                  cameras=ev['views'],rc=v['rc'],delta_mm=delta*1000,samples=int(use.sum()),
                  contact_authorized=False))
    return uid
