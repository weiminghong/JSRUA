"""Auditable, generated Python snapshot of the measured scene.

The only variable source is typed literal data; all executable operations are
fixed and deterministic. No generated code is eval'ed by this module. The
same relation expression operates on full rows and compact scene records.
"""
import math
import re

_UID = re.compile(r'e[0-9]+')
_LABEL = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}')
_ACTIVE = ('visible', 'held')
_SUPPORTED = ('corroborated','unverified')
_CAMERA = ('head','left_wrist','right_wrist')


def _vec(value):
    if not isinstance(value,(tuple,list)) or len(value)!=3:
        raise ValueError('expected xyz')
    v=[float(x) for x in value]
    if not all(math.isfinite(x) for x in v):
        raise ValueError('non-finite vector')
    return [round(x,6) for x in v]


def _sample(row, step):
    if (not isinstance(row,dict) or row.get('status') not in _SUPPORTED
            or row.get('state') not in _ACTIVE or row.get('branch')=='rebind'
            or step is None or row.get('last_seen')!=step or row.get('step',step)!=step):
        return None
    try:
        size=_vec(row['size'])
        center=_vec(row['center'])
        err=round(float(row['sigma']),6)
        if min(size)<0 or not math.isfinite(err) or err<=0:
            return None
        if row['state']=='held' and (row.get('arm') not in ('left','right')
                                    or not row.get('measured',True) or _vec(row['offset']) is None):
            return None
    except (ValueError,TypeError,OverflowError,KeyError):
        return None
    return dict(center=center, size=size, sigma=err)


def _rel(a,b):
    # Positive gap means separated visible bounds along that world axis.
    delta=[round(y-x,6) for x,y in zip(a['center'],b['center'])]
    e=round(a['sigma']+b['sigma'],6)
    gap=[round(abs(d)-(s+t)/2,6) for d,s,t in zip(delta,a['size'],b['size'])]
    order=[1 if d>e else -1 if d < -e else 0 for d in delta]
    return dict(delta=delta,gap=gap,order=order,scale=e)


def relation(a,b):
    """World XYZ from a to b. No inference of contact, grasp or reachability."""
    if not isinstance(a,dict) or not isinstance(b,dict):
        return dict(status='unknown',reason='missing_entity')
    step=a.get('last_seen')
    x,y=_sample(a,step),_sample(b,step)
    if not x or not y:
        return dict(status='unknown',reason='stale_or_unobserved')
    status='corroborated' if a['status']==b['status']=='corroborated' else 'unverified'
    return dict(status=status,step=step,**_rel(x,y))


def describe(step,world,labels):
    """Standalone Python scene snapshot. Every relation is evaluated after data."""
    step=int(step)
    lines=[
        '# Measured surface program, metres. Re-query after motion. No solids inferred.',
        '# c=center s=visible span p=anchor u=upper sample e=error scale, not a bound.',
        '# source=(original camera, row, col), views=current support. multi=now, prior=at build.',
        '# disk_xy=radius to measured mesh boundary in XY, no support guarantee.',
        '# H=observed co-motion offset. lifted is evidence, not a grasp guarantee. Missing entries unavailable.',
        'step='+str(step), 'S={}', 'inactive={}',
    ]
    samples={}
    for key,r in world.items():
        if not isinstance(key,str) or not _UID.fullmatch(key) or r.get('id')!=key:
            raise ValueError('invalid entity id')
        q=_sample(r,step)
        if q is None:
            state=r.get('state')
            state=state if state in ('pending','occluded','contradicted','unknown','released') else 'unknown'
            lines.append(f'inactive[{key!r}]={state!r}')
            continue
        samples[key]=q
        cam=r['camera']
        if cam not in _CAMERA:
            raise ValueError('unknown source camera')
        source=(cam,*[int(v) for v in r['rc']])
        views=[v for v in r.get('views',[]) if v in _CAMERA]
        props=dict(c=q['center'],s=q['size'],e=q['sigma'],p=_vec(r['anchor']) if r.get('anchor') is not None else None,
                   multi=int(r['status']=='corroborated'),prior=int(r.get('at_build')=='corroborated'),source=source,
                   rgb=[int(v) for v in _vec(r['color'])],views=views,
                   version=int(r.get('version',0)))
        if r.get('anchor_review'):
            props['check_point']=r['anchor_review']['status']
        if r['state']=='held':
            props.update(arm=r['arm'],lifted=bool(r.get('lift_observed')),H=_vec(r['offset']))
        elif r.get('upper_face'):
            props['u']=_vec(r['upper_face']['sample'])
            clearance=r['upper_face'].get('clearance_xy')
            if clearance is not None and math.isfinite(float(clearance)):
                props['disk_xy']=round(float(clearance),6)
        fields=','.join(f'{k}={v!r}' for k,v in props.items())
        lines.append(f'S[{key!r}]=dict({fields})')
    aliases={str(k):str(v) for k,v in labels.items() if isinstance(k,str) and _LABEL.fullmatch(k)
             and isinstance(v,str) and v in samples}
    lines.append('aliases='+repr(aliases))
    lines.extend([
        '# rel(i,j) gives center delta j-i, visible box gaps, ordering and scale.',
        '# Positive gap = axis separation. Zero order = ambiguous. No contact guarantee.',
        'def rel(i,j):',
        '    a,b=S[i],S[j]',
        "    d=[round(y-x,6) for x,y in zip(a['c'],b['c'])]",
        "    e=round(a['e']+b['e'],6)",
        "    g=[round(abs(v)-(s+t)/2,6) for v,s,t in zip(d,a['s'],b['s'])]",
        '    return dict(delta=d,gap=g,order=[1 if v>e else -1 if v < -e else 0 for v in d],scale=e)',
        'pairs={}',
    ])
    # Annotate nearest distinct neighbours only, using the same compact values.
    seen=set()
    for k,a in samples.items():
        if len(samples)<2:
            break
        _,b=min((math.dist(a['center'],v['center']),j) for j,v in samples.items() if k!=j)
        if (b,k) in seen:
            continue
        seen.add((k,b))
        d=_rel(a,samples[b])['delta']
        lines.append(f'pairs[{k!r},{b!r}]=rel({k!r},{b!r})  # delta={d}')
    return '\n'+'\n'.join(lines)+'\n'

