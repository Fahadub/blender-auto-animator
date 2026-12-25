"""Auto Animator - carry the look of the full-detail model over to its light copy.

The light copy gets a fresh, tidy texture layout. Every point of the original surface
drops onto the nearest spot of the light mesh and paints its colour there, and its
surface direction into a normal map: the fine relief of the original comes back on
the simpler shape. Pure numpy, no bpy.
"""
import numpy as np


def sample_image(pix, UV):
    """colour of an image (h,w,C float, row 0 = bottom) at glTF UVs (v runs downwards)"""
    h, w = pix.shape[:2]
    x = np.clip(((UV[:, 0] % 1.0) * w).astype(np.int64), 0, w - 1)
    y = np.clip(((1.0 - (UV[:, 1] % 1.0)) * h).astype(np.int64), 0, h - 1)
    return pix[y, x, :3]


def closest_bary(Q, A, B, C):
    """barycentric weights of the point of triangle ABC closest to Q (clamped projection)"""
    v0 = B - A; v1 = C - A; v2 = Q - A
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    v = np.clip((d11 * d20 - d01 * d21) / den, 0, 1); w = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    u = np.clip(1 - v - w, 0, 1)
    s = np.maximum(u + v + w, 1e-9)
    return np.stack([u / s, v / s, w / s], 1)


class TriGrid:
    """finds the nearest triangle of a light mesh for millions of points at once:
    triangles are filed in a grid of cells, a point only looks at its own cell"""

    def __init__(self, P, tris, cell=None):
        self.P = P.astype(np.float32); self.tris = tris
        A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
        tmin = np.minimum(np.minimum(A, B), C); tmax = np.maximum(np.maximum(A, B), C)
        if cell is None: cell = 1.0 * float(np.median((tmax - tmin).max(1)))
        self.cell = cell
        # a tight first pass (each point meets only a handful of triangles), a wide one for the rest
        self.levels = [self._level(tmin, tmax, cell, cell * 0.3), self._level(tmin, tmax, cell * 4, cell * 2)]

    def _level(self, tmin, tmax, cell, margin):
        lo = self.P.min(0) - 2 * cell - margin
        i0 = np.floor((tmin - margin - lo) / cell).astype(np.int64)
        i1 = np.floor((tmax + margin - lo) / cell).astype(np.int64)
        span = i1 - i0 + 1
        counts = span.prod(1)
        rep = np.repeat(np.arange(len(tmin)), counts)
        offs = np.arange(len(rep)) - np.repeat(np.cumsum(counts) - counts, counts)
        sy, sz = span[rep, 1], span[rep, 2]
        cz = i0[rep, 2] + offs % sz; cy = i0[rep, 1] + (offs // sz) % sy; cx = i0[rep, 0] + offs // (sz * sy)
        dims = i1.max(0) + 2
        lin = (cx * dims[1] + cy) * dims[2] + cz
        order = np.argsort(lin, kind="stable")
        return lo, cell, dims, lin[order], rep[order]

    def nearest(self, Q, kmax=64):
        P, tris = self.P, self.tris
        best = np.full(len(Q), -1, np.int64); bestd = np.full(len(Q), np.inf, np.float32)
        todo = np.arange(len(Q))
        for lo, cell, dims, lin_s, tri_s in self.levels:
            if len(todo) == 0: break
            q = Q[todo]
            key = np.floor((q - lo) / cell).astype(np.int64)
            ok = ((key >= 0) & (key < dims)).all(1)
            ql = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
            s = np.searchsorted(lin_s, ql, "left"); e = np.searchsorted(lin_s, ql, "right")
            cnt = np.where(ok, e - s, 0)
            for k in range(int(min(cnt.max() if len(cnt) else 0, kmax))):
                m = np.nonzero(cnt > k)[0]
                if len(m) == 0: break
                t = tri_s[s[m] + k]; tv = tris[t]; qq = q[m]
                w = closest_bary(qq, P[tv[:, 0]], P[tv[:, 1]], P[tv[:, 2]])
                c = P[tv[:, 0]] * w[:, 0:1] + P[tv[:, 1]] * w[:, 1:2] + P[tv[:, 2]] * w[:, 2:3]
                d = ((qq - c) ** 2).sum(1)
                gi = todo[m]
                better = d < bestd[gi]
                bestd[gi[better]] = d[better]; best[gi[better]] = t[better]
            todo = todo[best[todo] < 0]
        if len(todo):                                   # very far points: nearest by triangle centre
            cen = (P[tris[:, 0]] + P[tris[:, 1]] + P[tris[:, 2]]) / 3
            for i in range(0, len(todo), 2000):
                g = todo[i:i + 2000]
                best[g] = ((Q[g][:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        return best


def tri_frames(P, tris, uvs):
    """tangent + bitangent of every triangle of the light mesh (texture u = +X, v up = +Y)"""
    p0, p1, p2 = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    d1 = uvs[:, 1] - uvs[:, 0]; d2 = uvs[:, 2] - uvs[:, 0]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    r = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1, det), 0.0)[:, None]
    T = ((p1 - p0) * d2[:, 1:2] - (p2 - p0) * d1[:, 1:2]) * r
    B = ((p2 - p0) * d1[:, 0:1] - (p1 - p0) * d2[:, 0:1]) * r
    return T, B


def push_pull(img, mask):
    """fill the unpainted texels from their painted surroundings (coarse-to-fine)"""
    levels = [(img * mask[..., None], mask.astype(np.float32))]
    while min(levels[-1][1].shape) > 1:
        a, m = levels[-1]
        h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
        a2 = a[0:h:2, 0:w:2] + a[1:h:2, 0:w:2] + a[0:h:2, 1:w:2] + a[1:h:2, 1:w:2]
        m2 = m[0:h:2, 0:w:2] + m[1:h:2, 0:w:2] + m[0:h:2, 1:w:2] + m[1:h:2, 1:w:2]
        levels.append((a2, m2))
    a, m = levels[-1]
    cur = a / np.maximum(m, 1e-6)[..., None]
    for a, m in reversed(levels[:-1]):
        up = np.repeat(np.repeat(cur, 2, 0), 2, 1)
        if up.shape[0] < a.shape[0] or up.shape[1] < a.shape[1]:
            up = np.pad(up, ((0, a.shape[0] - up.shape[0]), (0, a.shape[1] - up.shape[1]), (0, 0)), mode="edge")
        up = up[:a.shape[0], :a.shape[1]]
        cur = np.where((m > 0)[..., None], a / np.maximum(m, 1e-6)[..., None], up)
    return cur.astype(np.float32)


def spread(img, mask, rounds=8):
    """Painted texels hand their colour to the unpainted ones next to them, one ring at
    a time: every piece of the layout gets a border of its own colours, so nothing
    foreign shows on a seam when the picture is scaled down in a game."""
    m = mask.copy()
    img = np.where(m[..., None], img, 0).astype(np.float32)
    for _ in range(rounds):
        acc = np.zeros_like(img); cnt = np.zeros(m.shape, np.float32)
        mf = m.astype(np.float32)
        acc[1:] += img[:-1]; cnt[1:] += mf[:-1]
        acc[:-1] += img[1:]; cnt[:-1] += mf[1:]
        acc[:, 1:] += img[:, :-1]; cnt[:, 1:] += mf[:, :-1]
        acc[:, :-1] += img[:, 1:]; cnt[:, :-1] += mf[:, 1:]
        new = (~m) & (cnt > 0)
        if not new.any(): break
        img[new] = acc[new] / cnt[new][:, None]
        m |= new
    return img, m


class Splat:
    """paints points into a texture (each point is shared by the 4 texels around it)"""

    def __init__(self, size, channels):
        self.size = size
        self.acc = np.zeros((size * size, channels), np.float64)
        self.w = np.zeros(size * size, np.float64)

    def add(self, uv, vals, weight=None):
        s = self.size
        x = uv[:, 0].astype(np.float64) * s - 0.5; y = uv[:, 1].astype(np.float64) * s - 0.5
        x0 = np.floor(x); y0 = np.floor(y); fx = x - x0; fy = y - y0
        xa = np.clip(x0, 0, s - 1).astype(np.int64); xb = np.clip(x0 + 1, 0, s - 1).astype(np.int64)
        ya = np.clip(y0, 0, s - 1).astype(np.int64) * s; yb = np.clip(y0 + 1, 0, s - 1).astype(np.int64) * s
        lin = np.concatenate([ya + xa, ya + xb, yb + xa, yb + xb])
        w = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        if weight is not None: w *= np.tile(weight, 4)
        self.w += np.bincount(lin, w, s * s)
        for ch in range(self.acc.shape[1]):
            self.acc[:, ch] += np.bincount(lin, w * np.tile(vals[:, ch], 4), s * s)

    def image(self, default, unit=False):
        s = self.size
        mask = self.w > 0.02          # a texel needs real paint, not a trace from one stray point
        img = np.zeros((s * s, self.acc.shape[1]), np.float32)
        img[mask] = (self.acc[mask] / self.w[mask][:, None]).astype(np.float32)
        img = img.reshape(s, s, -1); mask = mask.reshape(s, s)
        if not mask.any():
            img[:] = default; return img
        img, mask = spread(img, mask)
        out = push_pull(img, mask)
        if unit:
            ln = np.linalg.norm(out, axis=2)
            out = np.where((ln > 1e-6)[..., None], out / np.maximum(ln, 1e-6)[..., None], np.array(default, np.float32))
        return out


def edge_neighbours(tris):
    """for every triangle the 3 triangles across its edges (-1 where there is none)"""
    nt = len(tris)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    e.sort(1)
    key = e[:, 0] * (int(tris.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable"); ks = key[order]
    tri_of = order % nt; slot = order // nt
    nbr = np.full((nt, 3), -1, np.int64)
    same = ks[1:] == ks[:-1]
    a = np.nonzero(same)[0]
    nbr[tri_of[a], slot[a]] = tri_of[a + 1]
    nbr[tri_of[a + 1], slot[a + 1]] = tri_of[a]
    return nbr


def _dist2(Q, t, P, tris):
    tv = tris[t]
    A, B, C = P[tv[:, 0]], P[tv[:, 1]], P[tv[:, 2]]
    w = closest_bary(Q, A, B, C)
    c = A * w[:, 0:1] + B * w[:, 1:2] + C * w[:, 2:3]
    return ((Q - c) ** 2).sum(1)


def _bary_raw(Q, A, B, C):
    """barycentric weights of the projection of Q onto the plane of ABC (not clamped)"""
    v0 = B - A; v1 = C - A; v2 = Q - A
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-20, 1e-20, den)
    v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    return 1 - v - w, v, w


def walk_nearest(Q, start, P, tris, nbr, steps=4):
    """Improve a first guess of the nearest triangle. A point that drops inside its
    triangle is settled; one that drops beyond an edge tries the triangle across that
    edge, and goes on from there while that brings it closer."""
    best = start.astype(np.int64).copy()
    active = np.arange(len(Q))
    for _ in range(steps):
        if len(active) == 0: break
        t = tris[best[active]]
        u, v, w = _bary_raw(Q[active], P[t[:, 0]], P[t[:, 1]], P[t[:, 2]])
        mn = np.minimum(np.minimum(u, v), w)
        out = mn < -1e-3
        if not out.any(): break
        act = active[out]
        # the edge it left by lies opposite the most negative corner: edges are (0,1), (1,2), (2,0)
        slot = np.where(u[out] <= mn[out], 1, np.where(v[out] <= mn[out], 2, 0))
        cand = nbr[best[act], slot]
        ok = cand >= 0
        act = act[ok]; cand = cand[ok]
        if len(act) == 0: break
        better = _dist2(Q[act], cand, P, tris) < _dist2(Q[act], best[act], P, tris)
        best[act[better]] = cand[better]
        active = act[better]
    return best


def transfer(V, Nh, C, P, Nv, tris, uvs, size, nsize=None, anchor=None, chunk=500000):
    """Colour texture (size²) and normal map (nsize²) of the light mesh (P, Nv, tris, uvs
    with v up) painted from the dense original surface (V, Nh, C).
    -> colour, normal map (images (s,s,3) in 0..1, row 0 = bottom), and better vertex
    normals for the light mesh: the average direction of the original surface around
    each of its vertices (the thinned shape alone gives restless shading).
    anchor: for every point of V a first guess of its nearest light triangle (fast)"""
    P = P.astype(np.float32)
    grid = TriGrid(P, tris)
    nbr = edge_neighbours(tris) if anchor is not None else None
    col = Splat(size, 3); nrm = Splat(nsize, 3) if nsize else None
    depth = 0.35 * grid.cell
    # pass 1: where every original point lands; the surface direction gathered per vertex
    hits = []
    acc = np.zeros((len(P), 3), np.float64)
    for i in range(0, len(V), chunk):
        Q = V[i:i + chunk].astype(np.float32)
        idx = walk_nearest(Q, anchor[i:i + chunk], P, tris, nbr) if anchor is not None else grid.nearest(Q)
        t = tris[idx]
        A, B_, C_ = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
        w = closest_bary(Q, A, B_, C_).astype(np.float32)
        nh = Nh[i:i + chunk]
        nh = (nh / np.maximum(np.linalg.norm(nh, axis=1), 1e-9)[:, None]).astype(np.float32)
        ng = (Nv[t] * w[:, :, None]).sum(1)
        below = -((Q - (A * w[:, 0:1] + B_ * w[:, 1:2] + C_ * w[:, 2:3])) * ng).sum(1) / np.maximum(np.linalg.norm(ng, axis=1), 1e-9)
        same = ((nh * ng).sum(1) > 0.15) & (below < 2.0 * depth)        # same side of the shape, not deep inside
        for k in range(3):
            wk = np.where(same, w[:, k], 0.0)
            for ax in range(3):
                acc[:, ax] += np.bincount(t[:, k], wk * nh[:, ax], len(P))
        hits.append((idx, w, nh))
    ln = np.linalg.norm(acc, axis=1)
    Nv2 = np.where((ln > 1e-6)[:, None], acc / np.maximum(ln, 1e-9)[:, None], Nv).astype(np.float32)
    weak = (Nv2 * Nv).sum(1) < -0.2           # a vertex seen from the back only keeps its own direction
    Nv2[weak] = Nv[weak]
    # pass 2: paint
    for j, i in enumerate(range(0, len(V), chunk)):
        idx, w, nh = hits[j]
        Q = V[i:i + chunk].astype(np.float32)
        t = tris[idx]
        A, B_, C_ = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
        uv = (uvs[idx] * w[:, :, None]).sum(1)
        nl = (Nv2[t] * w[:, :, None]).sum(1)
        nl /= np.maximum(np.linalg.norm(nl, axis=1), 1e-9)[:, None]
        facing = (nh * nl).sum(1)
        # Points down in a crease that the light shape has closed over (they carry the
        # dark crease colour) and points facing away from the light surface count little.
        below = -((Q - (A * w[:, 0:1] + B_ * w[:, 1:2] + C_ * w[:, 2:3])) * nl).sum(1)
        wt = np.clip(facing / 0.5, 0.0, 1.0) * np.exp(-(np.maximum(below, 0) / depth) ** 2)
        keep = wt > 0.02
        col.add(uv[keep], C[i:i + chunk][keep], wt[keep])
        if nrm is not None:
            # The surface direction is written in the frame a renderer builds when a model
            # carries no tangents (three.js, and so the game): its two in-surface axes are
            # the directions in which texture u and v grow, at one common scale.
            e1 = B_ - A; e2 = C_ - A
            uu = uvs[idx]
            du1 = (uu[:, 1, 0] - uu[:, 0, 0])[:, None]; du2 = (uu[:, 2, 0] - uu[:, 0, 0])[:, None]
            dv1 = (uu[:, 1, 1] - uu[:, 0, 1])[:, None]; dv2 = (uu[:, 2, 1] - uu[:, 0, 1])[:, None]
            c1 = np.cross(e2, nl); c2 = np.cross(nl, e1)
            T = c1 * du1 + c2 * du2
            Bp = c1 * dv1 + c2 * dv2
            sc = np.sqrt(np.maximum(np.maximum((T * T).sum(1), (Bp * Bp).sum(1)), 1e-30))[:, None]
            T = T / sc; Bp = Bp / sc
            bxn = np.cross(Bp, nl); nxt = np.cross(nl, T); txb = np.cross(T, Bp)
            det = (T * bxn).sum(1)
            ok = keep & (np.abs(det) > 1e-4) & (facing > 0.1)
            inv = 1.0 / np.where(np.abs(det) > 1e-4, det, 1.0)
            cx = (nh * bxn).sum(1) * inv; cy = (nh * nxt).sum(1) * inv; cz = (nh * txb).sum(1) * inv
            cz = np.maximum(cz, 0.05)
            ln = np.sqrt(cx * cx + cy * cy + cz * cz)
            nrm.add(uv[ok], (np.stack([cx, cy, cz], 1) / ln[:, None])[ok], wt[ok])
        hits[j] = None
    color = np.clip(col.image((0.5, 0.5, 0.5)), 0, 1)
    normal = (nrm.image((0.0, 0.0, 1.0), unit=True) * 0.5 + 0.5) if nrm is not None else None
    return color, normal, Nv2


def paint_lids(color, normal, tris, uvs, new, n_verts):
    """Faces that the original has no surface for (new: a mask; the inner side of a sleeve that was freed from the
    jacket) take the colours of their rim, and no bumps. The pictures are changed in place."""
    size = len(color); old = np.flatnonzero(~new); q = 0.75 * uvs[old] + 0.25 * uvs[old].mean(1, keepdims=True)
    px = np.clip((q * size).astype(int), 0, size - 1); c = color[px[..., 1], px[..., 0]].reshape(-1, 3); at = tris[old].ravel(); n = np.maximum(np.bincount(at, minlength=n_verts), 1)
    rim = np.stack([np.bincount(at, c[:, k], n_verts) / n for k in range(3)], 1)
    for picture, paint in ((color, rim), (normal, None)):
        if picture is None: continue
        m = len(picture)
        for f in np.flatnonzero(new):
            uv = uvs[f] * m; lo = np.maximum(np.floor(uv.min(0)).astype(int) - 1, 0); hi = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, m); area = float(np.cross(uv[1] - uv[0], uv[2] - uv[0]))
            if abs(area) < 1e-9 or (hi <= lo).any(): continue
            X, Y = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5); w = np.stack([((uv[(k + 1) % 3][0] - X) * (uv[(k + 2) % 3][1] - Y) - (uv[(k + 2) % 3][0] - X) * (uv[(k + 1) % 3][1] - Y)) / area for k in range(3)], -1)
            edge = np.array([np.linalg.norm(uv[(k + 1) % 3] - uv[(k + 2) % 3]) for k in range(3)]) / abs(area); inside = (w > -1.0 * edge).all(-1)      # and one pixel around it
            if paint is None: picture[lo[1]:hi[1], lo[0]:hi[0]][inside] = (0.5, 0.5, 1.0); continue
            w = np.maximum(w, 0); w /= w.sum(-1, keepdims=True); picture[lo[1]:hi[1], lo[0]:hi[0]][inside] = (w @ paint[tris[f]])[inside]
