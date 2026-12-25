"""Auto Animator - texture layout for a light mesh (pure numpy, no bpy).

The light copy of a generated model has untidy connections (parts that touch are
welded here and there), and the usual unwrapping tools cut such a mesh into thousands
of crumbs: colours then bleed between crumbs and seams show on a face.

Here the surface is laid out like photographs of the model taken from a few sides.
Every triangle goes to the side it faces most; where one part hides another on the
same side (a hand in front of a hip) the hidden part goes to a second "photograph".
The result is a small number of large pieces that keep their natural shape.
"""
import numpy as np

_AXES6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)


def _basis(d):
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ref, d); u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _neighbours(tris):
    """(m,3) triangle across each edge, -1 if none"""
    m = len(tris)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(1)
    key = e[:, 0].astype(np.int64) * (int(tris.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable"); ks = key[order]
    same_next = np.zeros(len(ks), bool); same_next[:-1] = ks[1:] == ks[:-1]
    same_prev = np.zeros(len(ks), bool); same_prev[1:] = same_next[:-1]
    mate = np.full(len(ks), -1, np.int64)
    i = np.nonzero(same_next)[0]
    mate[order[i]] = order[i + 1] % m
    j = np.nonzero(same_prev & ~same_next)[0]
    mate[order[j]] = order[j - 1] % m
    return mate.reshape(3, m).T


def _samples(n_per):
    """barycentric sample sets with 1, 3, 6, 10 ... points"""
    out = {}
    for k in range(1, 7):
        pts = []
        for i in range(k):
            for j in range(k - i):
                a = (i + 1 / 3) / k; b = (j + 1 / 3) / k
                pts.append((a, b, 1 - a - b))
        out[k] = np.array(pts, np.float64)
    return out


def _label(mask):
    """connected pieces of a 2D mask (8 neighbours) by spreading the largest label"""
    lab = np.where(mask, np.arange(1, mask.size + 1, dtype=np.int64).reshape(mask.shape), 0)
    for _ in range(4 * max(mask.shape)):
        m = lab.copy()
        m[1:, :] = np.maximum(m[1:, :], lab[:-1, :]); m[:-1, :] = np.maximum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.maximum(m[:, 1:], lab[:, :-1]); m[:, :-1] = np.maximum(m[:, :-1], lab[:, 1:])
        m[1:, 1:] = np.maximum(m[1:, 1:], lab[:-1, :-1]); m[:-1, :-1] = np.maximum(m[:-1, :-1], lab[1:, 1:])
        m[1:, :-1] = np.maximum(m[1:, :-1], lab[:-1, 1:]); m[:-1, 1:] = np.maximum(m[:-1, 1:], lab[1:, :-1])
        m[~mask] = 0
        # jump: every cell takes the label its label-cell now has (speeds long shapes up)
        flat = m.ravel(); nz = flat > 0
        flat[nz] = flat[flat[nz] - 1]
        m = flat.reshape(mask.shape)
        if (m == lab).all(): break
        lab = m
    return lab


def _pack(w, h, size, pad):
    """shelf packing of rectangles (pixels, pad included) into a square -> x, y or None"""
    order = np.argsort(-h, kind="stable")
    x = np.zeros(len(w)); y = np.zeros(len(w))
    cx = cy = 0.0; row = 0.0
    for i in order:
        if w[i] > size: return None
        if cx + w[i] > size:
            cx = 0.0; cy += row; row = 0.0
        if cy + h[i] > size: return None
        x[i], y[i] = cx, cy
        cx += w[i]; row = max(row, h[i])
    return x, y


def layout(P, tris, Nf, size_px=2048, pad_px=3, grid=224, min_visible=0.8, max_layers=10):
    """P (n,3) vertices, tris (m,3), Nf (m,3) face directions used to choose a side
    (those of a smoothed copy of the shape work best) -> uv (m,3,2) in 0..1, info"""
    P = np.asarray(P, np.float64); m = len(tris)
    D = _AXES6
    side = np.argmax(Nf @ D.T, 1)
    nb = _neighbours(tris)
    for _ in range(4):                                    # a lone triangle joins the side of its neighbours
        votes = np.zeros((m, len(D)), np.float32)
        votes[np.arange(m), side] += 1.4
        for c in range(3):
            ok = nb[:, c] >= 0
            votes[np.nonzero(ok)[0], side[nb[ok, c]]] += 1.0
        side = votes.argmax(1)
    lo = P.min(0); ext = float((P.max(0) - lo).max()); cell = ext / grid
    tol = 2.0 * cell
    A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    samp = _samples(6)
    isl_of = np.full(m, -1, np.int64); isl_side = []; n_isl = 0
    for k, d in enumerate(D):
        u, v = _basis(d)
        T = np.nonzero(side == k)[0]
        if len(T) == 0: continue
        a2, b2, c2 = [np.stack([X[T] @ u, X[T] @ v], 1) for X in (A, B, C)]
        dz = [X[T] @ d for X in (A, B, C)]
        area = 0.5 * np.abs((b2[:, 0] - a2[:, 0]) * (c2[:, 1] - a2[:, 1]) - (c2[:, 0] - a2[:, 0]) * (b2[:, 1] - a2[:, 1]))
        lvl = np.clip(np.ceil(np.sqrt(2.0 * area) / cell).astype(int), 1, 6)        # more samples on big triangles
        o2 = np.array([(P @ u).min(), (P @ v).min()]) - cell
        shape = (int(np.ceil(((P @ u).max() - o2[0]) / cell)) + 2, int(np.ceil(((P @ v).max() - o2[1]) / cell)) + 2)
        s_tri, s_cell, s_dep = [], [], []
        for L in range(1, 7):
            sel = np.nonzero(lvl == L)[0]
            if len(sel) == 0: continue
            w = samp[L]
            q = a2[sel][:, None] * w[None, :, 0:1] + b2[sel][:, None] * w[None, :, 1:2] + c2[sel][:, None] * w[None, :, 2:3]
            dep = dz[0][sel][:, None] * w[None, :, 0] + dz[1][sel][:, None] * w[None, :, 1] + dz[2][sel][:, None] * w[None, :, 2]
            ij = np.floor((q - o2) / cell).astype(np.int64)
            s_tri.append(np.repeat(sel, len(w))); s_cell.append((ij[..., 0] * shape[1] + ij[..., 1]).ravel()); s_dep.append(dep.ravel())
        s_tri = np.concatenate(s_tri); s_cell = np.concatenate(s_cell); s_dep = np.concatenate(s_dep)
        n_s = np.bincount(s_tri, minlength=len(T)).astype(np.float64)
        left = np.ones(len(T), bool); layer = np.full(len(T), -1)
        for ly in range(max_layers):
            act = left[s_tri]
            if not act.any(): break
            zmax = np.full(shape[0] * shape[1], -np.inf)
            np.maximum.at(zmax, s_cell[act], s_dep[act])
            vis = act & (s_dep >= zmax[s_cell] - tol)
            frac = np.bincount(s_tri[vis], minlength=len(T)) / np.maximum(n_s, 1)
            take = left & (frac >= min_visible)
            if not take.any(): take = left & (frac >= frac[left].max() - 1e-9)
            layer[take] = ly; left &= ~take
        layer[left] = max_layers
        for ly in np.unique(layer):
            Tl = np.nonzero(layer == ly)[0]
            in_l = np.zeros(len(T), bool); in_l[Tl] = True
            ms = in_l[s_tri]
            mask = np.zeros(shape[0] * shape[1], bool); mask[s_cell[ms]] = True
            lab = _label(mask.reshape(shape)).ravel()
            # the island of a triangle: the label under its first sample
            first = np.full(len(T), -1, np.int64)
            idx = np.nonzero(ms)[0]
            first[s_tri[idx[::-1]]] = idx[::-1]
            tl = lab[s_cell[first[Tl]]]
            uq, inv = np.unique(tl, return_inverse=True)
            isl_of[T[Tl]] = n_isl + inv
            isl_side += [k] * len(uq); n_isl += len(uq)
    # rectangles of the islands, all at the same scale
    isl_side = np.array(isl_side)
    U = np.zeros((m, 3, 2))
    for k, d in enumerate(D):
        u, v = _basis(d); T = np.nonzero(side == k)[0]
        for c, X in enumerate((A, B, C)):
            U[T, c, 0] = X[T] @ u; U[T, c, 1] = X[T] @ v
    umin = np.full((n_isl, 2), np.inf); umax = np.full((n_isl, 2), -np.inf)
    for c in range(3):
        np.minimum.at(umin, isl_of, U[:, c]); np.maximum.at(umax, isl_of, U[:, c])
    wh = np.maximum(umax - umin, 1e-9)
    lo_s, hi_s = 0.0, size_px / max(float(wh.max()), 1e-9)
    best = None
    for _ in range(28):
        s = 0.5 * (lo_s + hi_s)
        res = _pack(wh[:, 0] * s + 2 * pad_px, wh[:, 1] * s + 2 * pad_px, size_px, pad_px)
        if res is None: hi_s = s
        else: best = (s, res); lo_s = s
    if best is None:
        s = lo_s if lo_s > 0 else hi_s * 0.5
        best = (s, _pack(wh[:, 0] * s * 0.5 + 2 * pad_px, wh[:, 1] * s * 0.5 + 2 * pad_px, size_px * 4, pad_px)); s *= 0.5
    s, (x, y) = best
    uv = (U - umin[isl_of][:, None, :]) * s + pad_px
    uv[..., 0] += x[isl_of][:, None]; uv[..., 1] += y[isl_of][:, None]
    uv /= size_px
    used = float(((wh[:, 0] * s) * (wh[:, 1] * s)).sum() / size_px ** 2)
    return uv.astype(np.float32), dict(islands=int(n_isl), px_per_unit=float(s), rect_fill=used,
                                       sides=np.bincount(side, minlength=len(D)).tolist())
