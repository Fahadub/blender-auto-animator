"""Auto Animator - read a heavy GLB directly with numpy and make a light copy of its mesh.

Reading a 150 MB model through Blender's importer takes about a minute; here the binary
is parsed in a couple of seconds. The mesh is thinned by vertex clustering (vertices that
fall in the same small cell are merged), keeping UVs per face corner so texture seams
stay exactly where they were. Pure numpy, no bpy.
"""
import json, struct
import numpy as np

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _node_matrix(n):
    if "matrix" in n: return np.array(n["matrix"], float).reshape(4, 4).T
    M = np.eye(4)
    M[:3, :3] = _quat_mat(n.get("rotation", [0, 0, 0, 1])) * np.array(n.get("scale", [1, 1, 1]), float)[None, :]
    M[:3, 3] = n.get("translation", [0, 0, 0])
    return M


class Packed(ValueError):
    """the mesh is stored in a compressed form that is not read here"""


def info(path):
    """what is in a GLB, from its header alone: triangles, joints, clips, extensions"""
    with open(path, "rb") as f:
        magic, ver, length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF": raise ValueError("not a GLB file")
        if ver != 2: raise ValueError(f"glTF version {ver} is not supported (only version 2)")
        clen, _ = struct.unpack("<II", f.read(8)); js = json.loads(f.read(clen).decode("utf-8"))
    acc = js.get("accessors", []); tris = 0
    for m in js.get("meshes", []):
        for pr in m.get("primitives", []):
            if pr.get("mode", 4) != 4: continue
            i = pr["indices"] if "indices" in pr else pr["attributes"]["POSITION"]
            tris += acc[i]["count"] // 3
    return dict(tris=tris, joints=sum(len(s["joints"]) for s in js.get("skins", [])),
                clips=[a.get("name") or f"clip {i + 1}" for i, a in enumerate(js.get("animations", []))],
                needs=js.get("extensionsRequired", []))


def upright(path, heads):
    """A rigged GLB may be saved in the middle of a clip (a jump, a fall). Its mesh is still stored the way it was
    modelled, but Blender then shows it turned like the hips of that moment. heads: {bone: its place in Blender at
    rest} -> the 4x4 move (Blender axes) that puts the model the way it was made, or None if nothing is to be done"""
    with open(path, "rb") as f: data = f.read()
    n = struct.unpack_from("<I", data, 12)[0]; js = json.loads(data[20:20 + n].decode("utf-8")); start = 20 + n + 8; nodes = js.get("nodes", [])
    skins = [s for s in js.get("skins", []) if "inverseBindMatrices" in s]
    if not skins: return None
    skin = max(skins, key=lambda s: len(s["joints"])); a = js["accessors"][skin["inverseBindMatrices"]]
    if a.get("componentType") != 5126 or "bufferView" not in a: return None
    bv = js["bufferViews"][a["bufferView"]]; ibm = np.frombuffer(data, np.float32, a["count"] * 16, start + bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    world = {}; up = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    def at(i):
        if i not in world: world[i] = (at(up[i]) if i in up else np.eye(4)) @ _node_matrix(nodes[i])
        return world[i]
    M = np.array([at(j) @ b for j, b in zip(skin["joints"], ibm)]); size = np.cbrt(np.abs(np.linalg.det(M[:, :3, :3]))); R = M[:, :3, :3] / np.maximum(size, 1e-12)[:, None, None]
    mid = R.mean(0); u, _, vt = np.linalg.svd(mid); mid = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    off = np.degrees(np.arccos(np.clip((np.einsum("nij,ij->n", R, mid) - 1) / 2, -1, 1)))
    if off.max() < 3.0: return None                            # shown as it was made
    # The mesh was laid out in the space of the scene or in that of the node that holds the skeleton. Whichever
    # comes nearer to what the joints show now was it; if neither does, the nearest way to lie along the axes.
    root = next((j for j in skin["joints"] if up.get(j) not in skin["joints"]), None); A = at(up[root])[:3, :3] if root in up else np.eye(3); A = A / np.cbrt(max(abs(np.linalg.det(A)), 1e-30))
    near = lambda Q: float(np.trace(Q.T @ mid)); best = max((np.eye(3), A), key=near)
    if near(best) < 1.5:                                       # more than 75 degrees away
        import itertools
        for p in itertools.permutations(range(3)):
            for g in itertools.product((1, -1), repeat=3):
                Q = np.zeros((3, 3)); Q[range(3), p] = g
                if np.linalg.det(Q) > 0 and near(Q) > near(best): best = Q
    C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]); k = float(np.median(size)); names = [nodes[j].get("name") for j in skin["joints"]]
    pairs = [(np.asarray(heads[m], float), k * (C @ best @ np.linalg.inv(b)[:3, 3])) for m, b in zip(names, ibm) if m in heads]
    if len(pairs) < 4: return None
    X, Y = np.array([p for p, _ in pairs]), np.array([q for _, q in pairs]); x0, y0 = X.mean(0), Y.mean(0); u, s_, vt = np.linalg.svd((Y - y0).T @ (X - x0)); D = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    T = u @ D @ vt; c = float((s_ * np.diag(D)).sum() / max(((X - x0) ** 2).sum(), 1e-12)); err = np.linalg.norm((X - x0) @ T.T * c + y0 - Y, axis=1).max()
    if err > 0.03 * np.ptp(Y, 0).max(): return None            # not the same skeleton after all
    out = np.eye(4); out[:3, :3] = T * c; out[:3, 3] = y0 - c * T @ x0; return out


def annotate(path, change):
    """Rewrite the description part (JSON) of a GLB in place: change(js) edits it, the
    meshes and pictures stay as they are."""
    with open(path, "rb") as f: data = f.read()
    clen, ctype = struct.unpack_from("<II", data, 12)
    js = json.loads(data[20:20 + clen].decode("utf-8")); change(js)
    body = json.dumps(js, separators=(",", ":"), ensure_ascii=False).encode("utf-8"); body += b" " * (-len(body) % 4)
    rest = data[20 + clen:]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 20 + len(body) + len(rest)) + struct.pack("<II", len(body), ctype) + body + rest)


def densify(V, F, N, UV, M, n, seed=7):
    """n more points on the surface with everything a point knows: place, direction, spot in
    the picture, material -> (V, N, UV, M, the first corner of the triangle each point lies on)"""
    rng = np.random.default_rng(seed)
    a, b, c = (V[F[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).astype(np.float64); total = float(area.sum())
    t = np.searchsorted(np.cumsum(area) / max(total, 1e-30), rng.random(n)).clip(0, len(F) - 1)
    r1 = np.sqrt(rng.random(n, np.float32))[:, None]; r2 = rng.random(n, np.float32)[:, None]
    w = (1 - r1, r1 * (1 - r2), r1 * r2); f = F[t]
    mix = lambda X: (w[0] * X[f[:, 0]] + w[1] * X[f[:, 1]] + w[2] * X[f[:, 2]]).astype(np.float32)
    return mix(V), mix(N), mix(UV), M[f[:, 0]], f[:, 0]


def read_glb(path):
    """-> dict(V, N, UV, F in Blender axes (Z up), images {role: (mime, bytes)}, factors)"""
    with open(path, "rb") as f: data = f.read()
    magic, ver, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF": raise ValueError("not a GLB file")
    off = 12; chunks = []
    while off < length:
        clen, ctype = struct.unpack_from("<II", data, off); off += 8
        chunks.append((ctype, off, clen)); off += clen
    js = json.loads(data[chunks[0][1]:chunks[0][1] + chunks[0][2]].decode("utf-8"))
    bin_off = chunks[1][1] if len(chunks) > 1 else 0

    def acc(i):
        a = js["accessors"][i]; bv = js["bufferViews"][a["bufferView"]]
        comp = np.dtype(_COMP[a["componentType"]]); nc = _NCOMP[a["type"]]
        start = bin_off + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or comp.itemsize * nc
        if stride == comp.itemsize * nc:
            arr = np.frombuffer(data, comp, a["count"] * nc, start).reshape(a["count"], nc)
        else:
            arr = np.ndarray((a["count"], nc), comp, data, start, (stride, comp.itemsize))
        if a.get("normalized") and comp.kind in "ui":
            arr = arr.astype(np.float32) / np.iinfo(comp).max
        return arr

    nodes = js.get("nodes", [])
    world = {}
    def walk(i, M):
        W = M @ _node_matrix(nodes[i]); world[i] = W
        for c in nodes[i].get("children", []): walk(c, W)
    scene = js["scenes"][js.get("scene", 0)]
    for r in scene["nodes"]: walk(r, np.eye(4))

    need = set(js.get("extensionsRequired", [])) & {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_mesh_quantization"}
    if need: raise Packed(", ".join(sorted(need)))
    Vs, Ns, UVs, Fs, Ms, Cs, mat_ids = [], [], [], [], [], [], set()
    base = 0
    for i, n in enumerate(nodes):
        if "mesh" not in n or i not in world: continue
        W = world[i]; R = W[:3, :3]; Rn = np.linalg.inv(R).T
        for pr in js["meshes"][n["mesh"]]["primitives"]:
            if pr.get("mode", 4) != 4: continue
            at = pr["attributes"]
            v = acc(at["POSITION"]).astype(np.float64) @ R.T + W[:3, 3]
            nm = (acc(at["NORMAL"]).astype(np.float64) @ Rn.T) if "NORMAL" in at else np.zeros_like(v)
            uv = acc(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else np.zeros((len(v), 2), np.float32)
            f = (acc(pr["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in pr
                 else np.arange(len(v), dtype=np.int64).reshape(-1, 3))
            Vs.append(v); Ns.append(nm); UVs.append(uv); Fs.append(f + base); base += len(v)
            mi = pr.get("material"); mat_ids.add(mi); Ms.append(np.full(len(v), -1 if mi is None else mi, np.int32))
            Cs.append(acc(at["COLOR_0"])[:, :3].astype(np.float32) if "COLOR_0" in at else None)
    if not Vs: raise ValueError("no triangles in this file")
    V = np.concatenate(Vs); N = np.concatenate(Ns); UV = np.concatenate(UVs); F = np.concatenate(Fs)
    # glTF (Y up, -Z forward) -> Blender (Z up): (x, y, z) -> (x, -z, y)
    V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1).astype(np.float32)
    N = np.stack([N[:, 0], -N[:, 2], N[:, 1]], 1).astype(np.float32)

    def image(tex):
        if tex is None: return None
        src = js["textures"][tex["index"]].get("source")
        if src is None: return None
        im = js["images"][src]
        if "bufferView" not in im: return None
        bv = js["bufferViews"][im["bufferView"]]
        s = bin_off + bv.get("byteOffset", 0)
        return im.get("mimeType", "image/png"), bytes(data[s:s + bv["byteLength"]])

    images = {}; factors = {}
    mats = [js["materials"][m] for m in sorted(m for m in mat_ids if m is not None)] if js.get("materials") else []
    each = {}
    for i in sorted(m for m in mat_ids if m is not None):
        pbr = js["materials"][i].get("pbrMetallicRoughness", {})
        each[i] = dict(base=image(pbr.get("baseColorTexture")), factor=pbr.get("baseColorFactor", [1, 1, 1, 1]))
    tint = None
    if any(c is not None for c in Cs):
        tint = np.concatenate([c if c is not None else np.ones((len(v), 3), np.float32) for c, v in zip(Cs, Vs)])
    if mats:
        m = mats[0]; pbr = m.get("pbrMetallicRoughness", {})
        images["base"] = image(pbr.get("baseColorTexture"))
        images["normal"] = image(m.get("normalTexture"))
        images["orm"] = image(pbr.get("metallicRoughnessTexture"))
        factors = dict(base=pbr.get("baseColorFactor", [1, 1, 1, 1]), alpha=m.get("alphaMode", "OPAQUE"),
                       n_materials=len(mats))
    return dict(V=V, N=N, UV=UV, F=F, images={k: v for k, v in images.items() if v}, factors=factors,
                M=np.concatenate(Ms), materials=each, tint=tint)


def _keys(V, cell, N=None):
    key = np.floor((V - V.min(0)) / cell).astype(np.int64)
    dims = key.max(0) + 1
    k = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    if N is not None:
        # the two sides of a thin part (a strap, a finger, a leaf) share cells but face
        # opposite ways: keeping them apart stops them from being welded into one skin
        k = k * 8 + ((N[:, 0] > 0).astype(np.int64) + 2 * (N[:, 1] > 0) + 4 * (N[:, 2] > 0))
    return k


def cluster(V, F, cell, N=None):
    """merge the vertices of every grid cell (that face the same way) into their centre of mass
    -> (positions of the merged vertices, faces on them, merged vertex of every original one)"""
    uniq, inv = np.unique(_keys(V, cell, N), return_inverse=True)
    k = len(uniq)
    cnt = np.bincount(inv, minlength=k).astype(np.float64)
    pos = (np.stack([np.bincount(inv, V[:, i], k) for i in range(3)], 1) / cnt[:, None]).astype(np.float32)
    Fi = inv[F]
    ok = (Fi[:, 0] != Fi[:, 1]) & (Fi[:, 1] != Fi[:, 2]) & (Fi[:, 0] != Fi[:, 2])
    Fi = Fi[ok]
    s = np.sort(Fi, 1)
    _, ui = np.unique((s[:, 0] * k + s[:, 1]) * k + s[:, 2], return_index=True)
    ui.sort()
    return pos, Fi[ui], inv


def surface_area(V, F, sample=300000, seed=2):
    f = F if len(F) <= sample else F[np.random.default_rng(seed).choice(len(F), sample, replace=False)]
    a, b, c = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()) * len(F) / len(f)


def surface_sample(V, F, n, seed=1, dense=100000):
    """n points spread evenly over the surface. A mesh with many vertices is its own sample;
    a low-poly one has too few to show its shape, there the points are laid on its triangles."""
    rng = np.random.default_rng(seed)
    if len(V) >= dense or len(F) == 0:
        return V if len(V) <= n else V[rng.choice(len(V), n, replace=False)]
    a, b, c = (V[F[:, k]].astype(np.float64) for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1); total = float(area.sum())
    if not total > 0: return V
    t = np.searchsorted(np.cumsum(area) / total, rng.random(n)).clip(0, len(F) - 1)
    r1 = np.sqrt(rng.random(n))[:, None]; r2 = rng.random(n)[:, None]
    return ((1 - r1) * a[t] + r1 * (1 - r2) * b[t] + r1 * r2 * c[t]).astype(np.float32)


def directions(V, F, n=60000, seed=1):
    """where a surface looks, at n places spread evenly over it"""
    if not len(F): return np.zeros((0, 3))
    a, b, c = (V[F[:, k]].astype(np.float64) for k in range(3)); N = np.cross(b - a, c - a); size = np.linalg.norm(N, axis=1); total = float(size.sum())
    if not total > 0: return np.zeros((0, 3))
    t = np.searchsorted(np.cumsum(size) / total, np.random.default_rng(seed).random(n)).clip(0, len(F) - 1); return N[t] / np.maximum(size[t], 1e-300)[:, None]


def thin(V, F, target_faces, N=None):
    """thin a dense mesh to roughly target_faces triangles (N: vertex normals, keeps the
    two sides of thin parts apart)
    -> (positions, faces, cell size, for every original vertex the thinned vertex it became)"""
    if len(F) <= target_faces * 1.2:
        return V, F, 0.0, np.arange(len(V))
    cell = float(np.sqrt(1.4 * surface_area(V, F) / max(target_faces / 2.0, 1.0)))
    for _ in range(3):
        r = 2.0 * len(np.unique(_keys(V, cell, N))) / target_faces
        if 0.75 < r < 1.35: break
        cell *= float(np.clip(np.sqrt(r), 0.6, 1.7))
    pos, Fi, inv = cluster(V, F, cell, N)
    return pos, Fi, cell, inv


def weld(V, F, eps=2e-6):
    """join the vertices that a file keeps apart along its texture seams
    -> (positions, faces, for every original vertex its welded vertex)"""
    key = np.round(V.astype(np.float64) / eps).astype(np.int64)
    key -= key.min(0)
    d = key.max(0) + 1
    k1 = (key[:, 0] * d[1] + key[:, 1]) * d[2] + key[:, 2]
    _, first, inv = np.unique(k1, return_index=True, return_inverse=True)
    return V[first], inv[F].astype(np.int32), inv
