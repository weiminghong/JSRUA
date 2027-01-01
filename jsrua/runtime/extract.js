// Single local pixel, metric optical-axis depth, CV extrinsics and zero-based RC.
function unproject(crop, row, col) {
    const z = crop.depth[row]?.[col]
    if (!(z > 0)) return null
    const k = new THREE.Matrix3().set(...crop.K.flat()).invert()
    const pose = new THREE.Matrix4().set(...crop.E.flat(), 0, 0, 0, 1).invert()
    return new THREE.Vector3(col + crop.rc[1], row + crop.rc[0], 1)
        .applyMatrix3(k).multiplyScalar(z).applyMatrix4(pose)
}

// Fit a single model-matched landmark from independent calibrated pixel rays.
// Each ray is a measurement, never a mesh vertex or a simulator correspondence.
function fitSite(matches) {
    if (!Array.isArray(matches) || matches.length < 2 || matches.length > 3) return null
    const rays = [], cameras = new Set()
    const A = new THREE.Matrix3().set(0,0,0, 0,0,0, 0,0,0)
    const b = new THREE.Vector3()
    for (const [crop, row, col] of matches) {
        if (cameras.has(crop.camera) || !Number.isInteger(row) || !Number.isInteger(col)
            || crop.depth[row]?.[col] === undefined) return null
        cameras.add(crop.camera)
        const pixel = new THREE.Vector3(col + crop.rc[1], row + crop.rc[0], 1)
        const K = new THREE.Matrix3().set(...crop.K.flat())
        const E = new THREE.Matrix4().set(...crop.E.flat(), 0, 0, 0, 1)
        const pose = E.clone().invert()
        const origin = new THREE.Vector3().setFromMatrixPosition(pose)
        const d = pixel.clone().applyMatrix3(K.clone().invert()).transformDirection(pose)
        const {x,y,z} = d
        const P = new THREE.Matrix3().set(1-x*x,-x*y,-x*z, -y*x,1-y*y,-y*z, -z*x,-z*y,1-z*z)
        for (let i=0; i<9; i++) A.elements[i] += P.elements[i]
        b.add(origin.clone().applyMatrix3(P))
        rays.push({pixel,K,E,origin,d})
    }
    const determinant = A.determinant()
    if (!(determinant > 1e-10)) return null
    const point = b.applyMatrix3(A.invert())
    const error_px = [], gap_m = []
    for (const {pixel,K,E,origin,d} of rays) {
        const q = point.clone().applyMatrix4(E)
        if (!(q.z > 0)) return null
        q.applyMatrix3(K).divideScalar(q.z)
        error_px.push(q.distanceTo(pixel))
        gap_m.push(point.clone().sub(origin).cross(d).length())
    }
    return {point, error_px, gap_m, determinant}
}

// Fit a bounded node-local offset to arbitrary JS costs without robot callbacks.
function solveLocal(initial, radius, cost, iterations=12) {
    if (!Array.isArray(initial) || initial.length!==3 || !initial.every(Number.isFinite) ||
        !(radius>0) || !Number.isFinite(radius) || !Number.isInteger(iterations) ||
        iterations<1 || iterations>32) throw Error("local search bounds")
    const score = x => {
        const v = cost(x.slice())
        if (!Number.isFinite(v)) throw Error("nonfinite cost")
        return v
    }
    let offset=initial.slice(), value=score(offset), step=radius
    for (let k=0; k<iterations; ++k) {
        let improved=false
        for (let i=0; i<3; ++i) for (const sign of [-1,1]) {
            const trial=offset.slice()
            trial[i]+=step*sign
            if (Math.abs(trial[i]-initial[i])>radius) continue
            const next=score(trial)
            if (next<value) { value=next; offset=trial; improved=true }
        }
        if (!improved) step*=.5
    }
    return {offset,value}
}

// Image-space measurements retain support even when their centroid is plausible.
function trackPixels(crop, accept) {
    let row=0, col=0, count=0, clipped=false
    const h=crop.rgb.length, w=crop.rgb[0].length
    for (let r=0;r<h;r++) for (let c=0;c<w;c++) {
        if (!accept(crop.rgb[r][c],crop.depth[r][c],r,c)) continue
        row+=r; col+=c; count++
        if (r===0 || c===0 || r===h-1 || c===w-1) clipped=true
    }
    return {row:count?crop.rc[0]+row/count:null, col:count?crop.rc[1]+col/count:null,
            count, clipped}
}

function projectSite(crop, xyz) {
    const p=new THREE.Vector3(...xyz).applyMatrix4(new THREE.Matrix4().set(...crop.E.flat(),0,0,0,1))
    if (!(p.z>0)) return null
    const depth=p.z
    p.applyMatrix3(new THREE.Matrix3().set(...crop.K.flat()))
    const row=p.y/p.z-crop.rc[0], col=p.x/p.z-crop.rc[1]
    return {row,col,depth,inside:row>=0 && col>=0 && row<crop.depth.length && col<crop.depth[0].length}
}

// Rectify the connected visible footprint on an author-specified plane.
// The fit is in two dimensions. No background completion or contact inference.
function surfaceFrame(crop, row, col, normal, band) {
    if (!Number.isInteger(row) || !Number.isInteger(col) || !Number.isFinite(band) ||
        band<=0 || !Array.isArray(normal) || normal.length!==3 || !normal.every(Number.isFinite))
        return null
    const seed=unproject(crop,row,col)
    const n=new THREE.Vector3(...normal).normalize()
    if (!seed || !n.lengthSq()) return null
    const u=new THREE.Vector3(Math.abs(n.x)<.9 ? 1:0, Math.abs(n.x)<.9 ? 0:1, 0)
    u.addScaledVector(n,-n.dot(u)).normalize()
    const v=n.clone().cross(u)
    const E=new THREE.Matrix4().set(...crop.E.flat(),0,0,0,1)
    const K=new THREE.Matrix3().set(...crop.K.flat())
    const H=new THREE.Matrix3().setFromMatrix4(E)
    const a=u.clone().applyMatrix3(H), b=v.clone().applyMatrix3(H)
    const s=seed.clone().applyMatrix4(E)
    // [metric u, metric v, 1] -> depth * [global column, global row, 1]
    H.set(a.x,b.x,s.x,a.y,b.y,s.y,a.z,b.z,s.z).premultiply(K)
    if (Math.abs(H.determinant())<1e-9) return null
    H.invert()
    const rows=crop.depth.length, cols=crop.depth[0].length
    const seen=new Uint8Array(rows*cols), queue=[row*cols+col], points=[]
    let clipped=false
    while (queue.length) {
        const i=queue.pop()
        if (seen[i]) continue
        seen[i]=1
        const r=Math.floor(i/cols), c=i%cols, depth=crop.depth[r][c]
        if (!(depth>0)) continue
        const p=new THREE.Vector3(c+crop.rc[1],r+crop.rc[0],1).applyMatrix3(H)
        if (!(p.z>0) || Math.abs(depth-1/p.z)>band) continue
        points.push([p.x/p.z,p.y/p.z])
        if (!r || !c || r===rows-1 || c===cols-1) clipped=true
        if (r) queue.push(i-cols)
        if (c) queue.push(i-1)
        if (r+1<rows) queue.push(i+cols)
        if (c+1<cols) queue.push(i+1)
    }
    if (points.length<3) return null
    const box=minimumBox(points)
    if (!box) return null
    const center=seed.clone().addScaledVector(u,box.x).addScaledVector(v,box.y)
    const shortAxis=u.clone().multiplyScalar(box.dx).addScaledVector(v,box.dy)
    return {center:center.toArray(),shortAxis:shortAxis.toArray(),
            longAxis:n.clone().cross(shortAxis).toArray(),spans:box.spans,
            count:points.length,clipped}
}

// A measurement starts with a correspondence, never a commanded world pose.
// Called by the host in a fresh context without the authored script.
function measureAnchors(crops, bindings) {
    const out = Object.create(null)
    for (const [name, spec] of Object.entries(bindings)) {
        out[name] = null
        if (!spec) continue
        const {view,rc,normal,band} = spec
        const crop = crops[view], [r,c] = rc
        const samples = [[r,c],[r-1,c],[r+1,c],[r,c-1],[r,c+1]]
        const depths = samples.map(([i,j])=>crop.depth[i]?.[j])
        if (!depths.every(d=>d>0)) continue
        if (!normal) {
            if (Math.max(...depths)-Math.min(...depths)>band) continue
            const mid = depths.slice().sort((x,y)=>x-y)[2]
            const xyz = unproject(crop,r,c)
            const eye = new THREE.Matrix4().set(...crop.E.flat(),0,0,0,1).invert()
            const origin = new THREE.Vector3().setFromMatrixPosition(eye)
            out[name] = origin.lerp(xyz,mid/depths[0]).toArray()
            continue
        }
        const fits = [1,0.75,1.25].map(k=>surfaceFrame(crop,r,c,normal,k*band))
        if (fits.some(f=>!f || f.clipped || f.count<samples.length)) continue
        const center = new THREE.Vector3(...fits[0].center)
        if (fits.some(f=>center.distanceTo(new THREE.Vector3(...f.center))>band)) continue
        out[name] = fits[0].center
    }
    return out
}

// A minimum-area enclosing rectangle has a side parallel to a hull edge.
function minimumBox(points) {
    function turn(a,b,c) {
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    }
    function chain(seq) {
        const out=[]
        for (const p of seq) {
            while (out.length>1 && turn(out[out.length-2],out[out.length-1],p)<=0) out.pop()
            out.push(p)
        }
        out.pop()
        return out
    }
    points.sort((p,q)=>p[0]-q[0] || p[1]-q[1])
    const hull=chain(points).concat(chain(points.reverse()))
    if (hull.length<3) return null
    let best=null
    for (let i=0;i<hull.length;i++) {
        const a=hull[i], b=hull[(i+1)%hull.length]
        const len=Math.hypot(b[0]-a[0],b[1]-a[1])
        const dx=(b[0]-a[0])/len,dy=(b[1]-a[1])/len
        let lo=Infinity,hi=-Infinity,bottom=Infinity,top=-Infinity
        for (const [x,y] of hull) {
            const u=x*dx+y*dy, v=y*dx-x*dy
            lo=Math.min(lo,u); hi=Math.max(hi,u)
            bottom=Math.min(bottom,v); top=Math.max(top,v)
        }
        const w=hi-lo,h=top-bottom
        if (best && w*h>=best.area) continue
        best={area:w*h, spans:[Math.min(w,h),Math.max(w,h)],
              dx:w<=h ? dx:-dy,dy:w<=h ? dy:dx,
              x:((lo+hi)*dx-(bottom+top)*dy)/2,y:((lo+hi)*dy+(bottom+top)*dx)/2}
    }
    return best && best.spans[0]>1e-9 ? best:null
}

// Executed in the disposable JS context. All results are untrusted data.
function extract(scene, graph) {
    const primary = components(scene, graph)
    const alternatives = scene.alternatives ?? []
    if (!Array.isArray(alternatives) || alternatives.length > 2) throw Error("alternatives")
    primary.alternatives = alternatives.map(candidate => {
        const {nodes, readout} = components(candidate, graph)
        return {nodes, readout, memory:{}}
    })
    return primary
}

function component(object, parent) {
    let bounds = null
    if (object.isMesh) {
        object.geometry.computeBoundingBox()
        const box = object.geometry.boundingBox
        bounds = [box.min.toArray(), box.max.toArray()]
    }
    return {parent, matrix: object.matrixWorld.toArray(), bounds,
            site: object.userData.site === true || object.site === true}
}

function graphNode(node) {
    // A standalone transform is a value. Trees belong to the program condition.
    if (node instanceof THREE.Object3D) {
        if (node.parent || node.children.length) throw Error("expected detached node")
        node.updateMatrixWorld(true)
        return component(node, null)
    }
    if (Array.isArray(node)) node = {xyz:node}
    const {parent=null, site=false, bounds=null, xyz, matrix, local, ...extra} = node
    if (local !== undefined) {
        if (Object.keys(extra).length || !parent || matrix!==undefined || xyz!==undefined)
            throw Error("ambiguous local node")
        return {parent,site,bounds,local}
    }
    if (Object.keys(extra).length || (matrix === undefined) === (xyz === undefined))
        throw Error("expected xyz or matrix")
    if (matrix !== undefined) return {parent,site,bounds,matrix}
    if (!Array.isArray(xyz) || xyz.length !== 3 || !xyz.every(Number.isFinite))
        throw Error("invalid xyz")
    return {parent,site,bounds,matrix:new THREE.Matrix4().makeTranslation(...xyz).toArray()}
}

function components(scene, graph) {
    const { root, nodes, readout, memory = {}, windows } = scene
    if (graph) {
        if (!nodes || Array.isArray(nodes)) throw Error("expected node dictionary")
        const out = Object.create(null)
        const localNodes = Object.create(null)
        for (const [key, node] of Object.entries(nodes)) out[key] = graphNode(node)
        // Flat graphs can express identical parent-relative transforms.
        const active=new Set()
        function world(id) {
            const n=out[id]
            if (!n || active.has(id)) throw Error("invalid parent chain")
            if (!n.matrix) {
                active.add(id)
                const v=n.local
                localNodes[id]=v
                if (!Array.isArray(v) || ![3,16].includes(v.length) || !v.every(Number.isFinite))
                    throw Error("invalid local transform")
                const local=v.length===3 ? new THREE.Matrix4().makeTranslation(...v)
                                         : new THREE.Matrix4().fromArray(v)
                n.matrix=world(n.parent).multiply(local).toArray()
                delete n.local
                active.delete(id)
            }
            return new THREE.Matrix4().fromArray(n.matrix)
        }
        for (const id of Object.keys(out)) if (out[id].local!==undefined) world(id)
        return {nodes:out, localNodes, readout, memory, windows}
    }
    if (!(root instanceof THREE.Object3D)) throw Error("expected Three.js root")
    root.updateMatrixWorld(true)
    const out = Object.create(null)
    let count = 0
    function visit(object, parent) {
        if (++count > 128) throw Error("oversize hierarchy")
        const id = object.name
        if (id) {
            if (id in out) throw Error("duplicate component")
            out[id] = component(object, parent)
        }
        for (const child of object.children) visit(child, id || parent)
    }
    visit(root, null)
    return { nodes: out, readout, memory, windows }
}
