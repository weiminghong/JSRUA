"""Trusted Blender worker. Receives validated numeric geometry only via stdin.
Produce per-part, separate sparse depth renders. Never fill a hole or infer backs.
Use metres, K in pixel centres and CV extrinsic. No arbitrary scene source.
"""
import sys, json, math
import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

def camera(key,spec):
    width,height,k,e=spec
    fx,fy,cx,cy=k[0][0],k[1][1],k[0][2],k[1][2]
    cam=bpy.data.cameras.new(key)
    ob=bpy.data.objects.new(key,cam)
    bpy.context.scene.collection.objects.link(ob)
    cam.type='PERSP'
    cam.sensor_fit='HORIZONTAL'
    cam.sensor_width=36
    cam.lens=fx*36/width
    cam.shift_x=(width/2-cx-.5)/width
    cam.shift_y=(cy+.5-height/2)*fx/fy/width
    cam.clip_start,cam.clip_end=data["clip"]
    ob.matrix_world=Matrix(e+[[0.,0.,0.,1.]]).inverted() @ Matrix.Diagonal((1,-1,-1,1))
    bpy.context.view_layer.update()
    proj=ob.calc_matrix_camera(bpy.context.evaluated_depsgraph_get(),x=width,y=height,scale_x=1,scale_y=fx/fy)
    return width,height,proj,ob.matrix_world.copy()

def emit(mesh,index):
    m=bpy.data.meshes.new('local'+str(index))
    m.from_pydata(mesh['vertices'],[],mesh['faces'])
    m.update()
    o=bpy.data.objects.new(m.name,m)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    return o,BVHTree.FromObject(o,bpy.context.evaluated_depsgraph_get())

def render(o,tree,cal):
    w,h,p,M=cal
    C=M.inverted()
    P=p@C
    pixels=[]
    # Abstain on cross-clip patches rather than letting an invisible
    # triangle hide a visible one or clipping projected bounds incorrectly.
    if any(not data['clip'][0]<-(C@v.co).z<data['clip'][1] for v in o.data.vertices):return []
    for v in o.data.vertices:
        q=P@v.co.to_4d()
        if q.w<=1.e-5:continue
        pixels.append(((q.x/q.w+1)*w/2-.5,(1-q.y/q.w)*h/2-.5))
    if not pixels:return []
    x,y=zip(*pixels)
    a,b=max(0,math.floor(min(x))),min(w,math.ceil(max(x))+1)
    c,d=max(0,math.floor(min(y))),min(h,math.ceil(max(y))+1)
    if b<=a or d<=c:return []
    # Keep native pixel centres; no interpolation across depth discontinuities.
    stride=max(1,math.ceil(math.sqrt((b-a)*(d-c)/2500)))
    eye=M.translation
    R=M.to_3x3()
    rows=[]
    for r in range(c,d,stride):
        for u in range(a,b,stride):
            vec=R@Vector(((2*(u+.5)/w-1+p[0][2])/p[0][0],
                          (1-2*(r+.5)/h+p[1][2])/p[1][1],-1))
            hit,normal,f,dist=tree.ray_cast(eye,vec.normalized(),100.)
            if hit is not None:
                z=-(C@hit).z
                if data["clip"][0]<z<data["clip"][1]:rows.append([r,u,z,f])
    return rows

bpy.ops.wm.read_factory_settings(use_empty=True)
data=json.load(sys.stdin)
cameras={k:camera(k,v) for k,v in data['cameras'].items()}
objects=[emit(m,i) for i,m in enumerate(data['patches'])]
depth=[{k:render(o,tree,c) for k,c in cameras.items()} for o,tree in objects]
print('DEPTH7 '+json.dumps(dict(version=bpy.app.version_string,rays=depth),allow_nan=False,separators=(',',':')),flush=True)

