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
    const {parent=null, site=false, bounds=null, xyz, matrix, ...extra} = node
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
        for (const [key, node] of Object.entries(nodes)) out[key] = graphNode(node)
        return {nodes:out, readout, memory, windows}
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
