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

    Vs, Ns, UVs, Fs, mat_ids = [], [], [], [], set()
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
            mat_ids.add(pr.get("material"))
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
    mats = [js["materials"][m] for m in mat_ids if m is not None] if js.get("materials") else []
    if mats:
        m = mats[0]; pbr = m.get("pbrMetallicRoughness", {})
        images["base"] = image(pbr.get("baseColorTexture"))
        images["normal"] = image(m.get("normalTexture"))
        images["orm"] = image(pbr.get("metallicRoughnessTexture"))
        factors = dict(base=pbr.get("baseColorFactor", [1, 1, 1, 1]), alpha=m.get("alphaMode", "OPAQUE"),
                       n_materials=len(mats))
    return dict(V=V, N=N, UV=UV, F=F, images={k: v for k, v in images.items() if v}, factors=factors)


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
