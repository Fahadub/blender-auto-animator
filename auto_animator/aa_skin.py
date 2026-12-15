"""Auto Animator - skin weights from a voxel model of the body (pure numpy, no bpy).

Generated meshes are one fused surface: a hand is welded to the hip, a basket to the
hand, a braid to the head. Weights that only look at straight-line distance tie a part
to whatever bone happens to be near (the basket to the leg) and the mesh tears.

Here every bone grows a region *through the solid body*, so each part belongs to the
bone it is really attached to. Regions are then blended, so the weights are continuous
everywhere on the surface: nothing can tear, and no face is ever deleted.
"""
import numpy as np

_O6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
_O12 = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
        if abs(dx) + abs(dy) + abs(dz) == 2]


# ----------------------------------------------------------------------------- geometry helpers
def seg_dist(Q, segs):
    """distance from points (m,3) to segments (B,2,3) -> d (m,B), t (m,B)"""
    A = segs[:, 0][None]; D = (segs[:, 1] - segs[:, 0])[None]
    L2 = np.maximum((D ** 2).sum(-1), 1e-12)
    t = np.clip(((Q[:, None] - A) * D).sum(-1) / L2, 0, 1)
    d = np.sqrt(((Q[:, None] - (A + t[..., None] * D)) ** 2).sum(-1))
    return d, t


def bone_radii(grid, segs, names, parents, H, n_dir=12, blobs=()):
    """Thickness of the body around every bone: rays are cast from the bone, at right
    angles to it, through the solid until they leave the body. Tapered end radii make
    two bones of one chain meet fairly at their joint."""
    origin, s, solid = grid["origin"], grid["s"], grid["solid"]
    dims = np.array(solid.shape)
    B = len(segs)
    r = np.zeros(B, np.float32); found = np.zeros(B, bool)
    nstep = max(4, int(0.4 * H / (0.5 * s)))
    steps = np.arange(1, nstep + 1) * 0.5 * s
    ang = np.linspace(0, 2 * np.pi, n_dir, endpoint=False)
    for b in range(B):
        h, t = segs[b].astype(np.float64); ax = t - h; L = np.linalg.norm(ax)
        if L < 1e-9: continue
        ax /= L
        ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
        e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        dirs = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2
        m = max(3, int(L / (1.5 * s)) + 1)
        pts = h[None] + np.linspace(0.1, 0.9, m)[:, None] * ax[None] * L
        c0 = np.clip(np.floor((pts - origin) / s).astype(int), 0, dims - 1)
        inside0 = solid[c0[:, 0], c0[:, 1], c0[:, 2]]
        if not inside0.any(): continue
        Q = pts[:, None, None, :] + dirs[None, :, None, :] * steps[None, None, :, None]
        ijk = np.clip(np.floor((Q - origin) / s).astype(int), 0, dims - 1)
        out = ~solid[ijk[..., 0], ijk[..., 1], ijk[..., 2]]
        first = np.where(out.any(-1), out.argmax(-1), nstep)
        d = (first * 0.5 * s)[inside0].ravel()
        # a head is a ball, not a tube: its size is taken from where it is wide
        r[b] = np.clip(np.quantile(d, 0.7 if b in blobs else 0.4), 0.8 * s, 0.3 * H); found[b] = True
    r[~found] = max(0.8 * s, 0.5 * float(r[found].min())) if found.any() else 0.03 * H
    rh = r.copy(); rt = r.copy()
    idx = {n: i for i, n in enumerate(names)}
    kids = {n: [] for n in names}
    for n, p in zip(names, parents):
        if p in kids: kids[p].append(n)
    for n, p in zip(names, parents):
        if p in idx and len(kids[p]) == 1:
            c, q = idx[n], idx[p]
            if np.linalg.norm(segs[c, 0] - segs[q, 1]) < 0.02 * H:
                rj = float(np.sqrt(r[c] * r[q])); rh[c] = rj; rt[q] = rj
    return r, rh, rt


# ----------------------------------------------------------------------------- voxel model
def voxelize(P, budget=450000):
    """Solid voxel model of the body from points that cover its surface."""
    lo = P.min(0).astype(np.float64); hi = P.max(0).astype(np.float64)
    ext = np.maximum(hi - lo, 1e-6)
    s = float((ext.prod() / budget) ** (1.0 / 3.0))
    s = max(s, float(ext.max()) / 240.0)
    origin = lo - 2.0 * s
    shape = np.ceil((hi - origin) / s).astype(int) + 3
    idx = np.floor((P - origin) / s).astype(np.int32)
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    # inside = shut in by the surface along all six axis directions
    blocked = np.zeros(shape, np.int8)
    for ax in range(3):
        blocked += np.logical_or.accumulate(occ, axis=ax)
        blocked += np.flip(np.logical_or.accumulate(np.flip(occ, ax), axis=ax), ax)
    solid = occ | (blocked == 6)
    return dict(origin=origin.astype(np.float32), s=s, occ=occ, solid=solid)


def _snap(solid, c, rad):
    i, j, k = c; X, Y, Z = solid.shape
    lo = (max(i - rad, 0), max(j - rad, 0), max(k - rad, 0))
    hi = (min(i + rad + 1, X), min(j + rad + 1, Y), min(k + rad + 1, Z))
    sub = solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    if not sub.any(): return None
    q = np.argwhere(sub) + np.array(lo)
    return tuple(int(v) for v in q[np.argmin(((q - np.array(c)) ** 2).sum(1))])


def seed_cells(grid, segs, r, rh, rt):
    """voxels every bone passes through (snapped onto the body if the bone misses it)"""
    origin, s, solid = grid["origin"], grid["s"], grid["solid"]
    shape = np.array(solid.shape)
    out = {}; missing = []
    for b in range(len(segs)):
        h, t = segs[b].astype(np.float64)
        n = max(2, int(np.ceil(np.linalg.norm(t - h) / (0.5 * s))) + 1)
        u = np.linspace(0, 1, n)
        pts = h[None] + u[:, None] * (t - h)[None]
        rr = np.where(u < 0.5, rh[b] + (r[b] - rh[b]) * 2 * u, r[b] + (rt[b] - r[b]) * (2 * u - 1))
        ijk = np.clip(np.floor((pts - origin) / s).astype(int), 1, shape - 2)
        got = 0
        for c, rv in zip(map(tuple, ijk), rr):
            c = tuple(int(v) for v in c)
            if not solid[c]:
                c = _snap(solid, c, 3)
                if c is None: continue
            prev = out.get(c)
            if prev is None or rv > prev[1] * 1.001: out[c] = (b, float(rv))
            got += 1
        if got == 0: missing.append(b)
    return out, missing


def grow_regions(solid, seeds, s, r0, head=None):
    """Every bone claims the body around it, growing only through solid voxels.
    Inside its own thickness a bone grows at a speed proportional to that thickness
    (so a thin arm does not steal the side of a thick torso); beyond it all regions
    grow at the same speed (so a far part goes to the body part it is attached to).
    head = (beyond, is_trunk, is_head): past the base of the head the thick trunk loses
    that head start and the head has it alone, so a face is never split between the two."""
    shape = solid.shape
    T = np.full(shape, np.inf, np.float32)
    lab = np.full(shape, -1, np.int16)
    dist = np.zeros(shape, np.float32)
    rs = np.ones(shape, np.float32)
    for c, (b, rv) in seeds.items():
        T[c] = 0.0; lab[c] = b; rs[c] = rv
    offs = [(o, 1.0, None) for o in _O6]
    for o in _O12:
        ax = [a for a in range(3) if o[a] != 0]
        v1 = [0, 0, 0]; v1[ax[0]] = o[ax[0]]; v2 = [0, 0, 0]; v2[ax[1]] = o[ax[1]]
        offs.append((o, 1.41421356, (tuple(v1), tuple(v2))))
    lo = np.array([1, 1, 1]); hi = np.array(shape) - 1
    blo, bhi = lo.copy(), hi.copy()
    for _ in range(8 * int(max(shape))):
        dsl = tuple(slice(blo[a], bhi[a]) for a in range(3))
        sol_d = solid[dsl]
        chg = np.zeros(sol_d.shape, bool)
        for o, w, via in offs:
            ssl = tuple(slice(blo[a] - o[a], bhi[a] - o[a]) for a in range(3))
            ok = sol_d
            if via is not None:      # a diagonal step may only cut a corner of a face-connected path
                m1 = solid[tuple(slice(blo[a] - via[0][a], bhi[a] - via[0][a]) for a in range(3))]
                m2 = solid[tuple(slice(blo[a] - via[1][a], bhi[a] - via[1][a]) for a in range(3))]
                ok = ok & (m1 | m2)
            rsrc = rs[ssl]; dsrc = dist[ssl]
            step = w * s
            quick = dsrc < rsrc
            if head is not None:
                lsrc = lab[ssl]; bey = head[0][dsl]
                quick = quick & ~((head[1][lsrc] & bey) | (head[2][lsrc] & ~bey))
            cand = T[ssl] + step / np.where(quick, rsrc, r0)
            upd = ok & (cand < T[dsl] - 1e-6)
            if not upd.any(): continue
            T[dsl][upd] = cand[upd]
            lab[dsl][upd] = lab[ssl][upd]
            rs[dsl][upd] = rsrc[upd]
            dist[dsl][upd] = dsrc[upd] + step
            chg |= upd
        if not chg.any(): break
        ii = np.flatnonzero(chg.any(axis=(1, 2))); jj = np.flatnonzero(chg.any(axis=(0, 2)))
        kk = np.flatnonzero(chg.any(axis=(0, 1)))
        nlo = blo + np.array([ii[0], jj[0], kk[0]]) - 1
        nhi = blo + np.array([ii[-1], jj[-1], kk[-1]]) + 2
        blo = np.maximum(nlo, lo); bhi = np.minimum(nhi, hi)
    return lab


def blend_labels(lab, B, iters):
    """soften the region borders by diffusion that stays inside the body"""
    assigned = lab >= 0
    X, Y, Z = lab.shape
    W = np.zeros((X, Y, Z, B), np.float32)
    ii = np.nonzero(assigned)
    W[ii[0], ii[1], ii[2], lab[ii]] = 1.0
    M = assigned.astype(np.float32)
    for _ in range(iters):
        acc = W * 2.0; cnt = M * 2.0
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3
            a[ax] = slice(1, None); b[ax] = slice(None, -1)
            a, b = tuple(a), tuple(b)
            acc[a] += W[b]; cnt[a] += M[b]
            acc[b] += W[a]; cnt[b] += M[a]
        W = acc / np.maximum(cnt, 1e-6)[..., None]
        W *= M[..., None]
    return W, assigned


def fill_unassigned(W, have, need, max_iter=400):
    """Body voxels no bone could reach (loose floating bits) copy the weights of the
    nearest part that has them, across empty space if necessary."""
    have = have.copy()
    for _ in range(max_iter):
        if not (need & ~have).any(): break
        acc = np.zeros_like(W); cnt = np.zeros(have.shape, np.float32)
        Hf = have.astype(np.float32)
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3
            a[ax] = slice(1, None); b[ax] = slice(None, -1)
            a, b = tuple(a), tuple(b)
            acc[a] += W[b]; cnt[a] += Hf[b]
            acc[b] += W[a]; cnt[b] += Hf[a]
        new = (~have) & (cnt > 0)
        if not new.any(): break
        W[new] = acc[new] / cnt[new][:, None]
        have |= new
    return have


def sample_weights(P, model, chunk=200000, keep=4):
    """weights (n,B) as uint8 (0..255) for points P: smooth interpolation of the voxel
    weights, so coincident vertices always get identical weights (no cracks)."""
    origin, s = model["grid"]["origin"], model["grid"]["s"]
    W, have = model["W"], model["have"]
    X, Y, Z, B = W.shape
    Wf = W.reshape(-1, B); Hf = have.reshape(-1).astype(np.float32)
    out = np.zeros((len(P), B), np.uint8)
    dims = np.array([X, Y, Z])
    for i in range(0, len(P), chunk):
        Q = P[i:i + chunk]
        g = (Q - origin) / s - 0.5
        g0 = np.floor(g).astype(np.int64)
        f = (g - g0).astype(np.float32)
        g0 = np.clip(g0, 0, dims - 2)
        acc = np.zeros((len(Q), B), np.float32); tot = np.zeros(len(Q), np.float32)
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    lin = ((g0[:, 0] + dx) * Y + (g0[:, 1] + dy)) * Z + (g0[:, 2] + dz)
                    c = wx * wy * wz * Hf[lin]
                    acc += c[:, None] * Wf[lin]; tot += c
        bad = tot < 1e-5
        if bad.any():
            c0 = np.clip(np.floor((Q[bad] - origin) / s).astype(np.int64), 0, dims - 1)
            lin = (c0[:, 0] * Y + c0[:, 1]) * Z + c0[:, 2]
            acc[bad] = Wf[lin]; tot[bad] = 1.0
        acc /= np.maximum(tot, 1e-6)[:, None]
        if B > keep:
            thr = np.partition(acc, B - keep, axis=1)[:, B - keep]
            acc[acc < thr[:, None]] = 0
        acc[acc < 0.02] = 0
        sm = acc.sum(1)
        none = sm < 1e-6
        if none.any(): acc[none, 0] = 1.0; sm[none] = 1.0
        acc /= sm[:, None]
        out[i:i + chunk] = np.round(acc * 255).astype(np.uint8)
    return out


def build(surface_pts, rig, budget=450000, blend_iters=14, seed=3):
    """voxel skin model for a rig: call sample_weights(points, model) afterwards"""
    names = [b[0] for b in rig["bones"]]
    parents = [b[3] for b in rig["bones"]]
    segs = np.array([[b[1], b[2]] for b in rig["bones"]], np.float32)
    H = float(rig["H"]); B = len(names)
    P = np.asarray(surface_pts, np.float32)
    grid = voxelize(P, budget)
    heads = [i for i, b in enumerate(rig["bones"]) if b[4] == "head"]
    r, rh, rt = bone_radii(grid, segs, names, parents, H, blobs=heads)
    seeds, missing = seed_cells(grid, segs, r, rh, rt)
    head = None; off_duty = []
    hp = rig.get("head_plane")
    if hp is not None and heads:
        # The head is one rigid piece. Its border with the neck is put a little before
        # its base, so the soft blend between the two lies wholly in the neck.
        p0 = np.asarray(hp[0], np.float64); n = np.asarray(hp[1], np.float64)
        n /= max(np.linalg.norm(n), 1e-9)
        shape = grid["solid"].shape
        ax = [grid["origin"][a] + (np.arange(shape[a]) + 0.5) * grid["s"] for a in range(3)]
        sd = ((ax[0] - p0[0]) * n[0])[:, None, None] + ((ax[1] - p0[1]) * n[1])[None, :, None] \
            + ((ax[2] - p0[2]) * n[2])[None, None, :]
        beyond = sd > -3.5 * grid["s"]
        idx = {nm: i for i, nm in enumerate(names)}
        is_head = np.zeros(B + 1, bool); is_trunk = np.zeros(B + 1, bool)
        is_head[heads] = True
        q = parents[heads[0]]
        while q in idx:
            is_trunk[idx[q]] = True; q = parents[idx[q]]
        for c in [c for c, (b, rv) in seeds.items() if is_trunk[b] and beyond[c]]:
            del seeds[c]
        live = {b for b, rv in seeds.values()}
        off_duty = [b for b in missing if is_trunk[b]] + [b for b in range(B) if is_trunk[b] and b not in live and b not in missing]
        missing = [b for b in missing if b not in off_duty]
        head = (beyond, is_trunk, is_head)
    lab = grow_regions(grid["solid"], seeds, grid["s"], float(np.median(r)), head=head)
    W, assigned = blend_labels(lab, B, blend_iters)
    have = fill_unassigned(W, assigned, grid["solid"])
    return dict(grid=grid, W=W, have=have, lab=lab, names=names, radii=r,
                missing=[names[b] for b in missing],
                stats=dict(voxel=grid["s"] / H, cells=int(grid["solid"].size), solid=int(grid["solid"].sum()),
                           reached=int(assigned.sum())))


# ----------------------------------------------------------------------------- quality checks (no cutting)
def lbs(V, Wd, mats):
    """linear blend skinning: V (m,3), Wd (m,B) float weights, mats (B,4,4)"""
    out = np.zeros_like(V); tot = np.zeros(len(V), np.float32)
    for b in range(Wd.shape[1]):
        w = Wd[:, b]; nz = w > 0
        if not nz.any(): continue
        M = mats[b]
        out[nz] += w[nz, None] * (V[nz] @ M[:3, :3].T + M[:3, 3])
        tot[nz] += w[nz]
    return out / np.maximum(tot, 1e-6)[:, None]


def lbs_normals(N, Wd, mats):
    out = np.zeros_like(N)
    for b in range(Wd.shape[1]):
        w = Wd[:, b]; nz = w > 0
        if not nz.any(): continue
        out[nz] += w[nz, None] * (N[nz] @ mats[b][:3, :3].T)
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]


def _edges(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L = np.stack([np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1)], 1)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return L, area


def facing_pairs(P, N, d0, cos_min=0.35):
    """pairs of surface samples that look at each other across an empty gap < d0"""
    key = np.floor((P - P.min(0)) / d0).astype(np.int64) + 1
    dims = key.max(0) + 2
    h = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    order = np.argsort(h, kind="stable"); hs = h[order]
    I = []; J = []
    half = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if (dx, dy, dz) > (0, 0, 0)] + [(0, 0, 0)]
    for dx, dy, dz in half:
        tgt = h + (dx * dims[1] + dy) * dims[2] + dz
        lo = np.searchsorted(hs, tgt, "left"); hi = np.searchsorted(hs, tgt, "right")
        cnt = hi - lo
        src = np.repeat(np.arange(len(P)), cnt)
        if len(src) == 0: continue
        start = np.repeat(lo, cnt)
        within = np.arange(len(src)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        dst = order[start + within]
        if (dx, dy, dz) == (0, 0, 0):
            m = src < dst; src, dst = src[m], dst[m]
        v = P[dst] - P[src]; g = np.linalg.norm(v, axis=1)
        ok = (g < d0) & (g > 1e-6)
        src, dst, v, g = src[ok], dst[ok], v[ok], g[ok]
        ci = (v * N[src]).sum(1) / g; cj = -(v * N[dst]).sum(1) / g
        ok = (ci > cos_min) & (cj > cos_min)
        I.append(src[ok]); J.append(dst[ok])
    if not I: return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(I), np.concatenate(J)


class Checker:
    """Plays a pose on a sample of the mesh and measures what would look wrong:
    skin stretched into webs, and parts pushed into each other."""

    def __init__(self, V, F, Wu8, Nrm, H, n_faces=150000, n_pts=20000, seed=5):
        rng = np.random.default_rng(seed)
        self.H = H
        f = F if len(F) <= n_faces else F[rng.choice(len(F), n_faces, replace=False)]
        uv, inv = np.unique(f.reshape(-1), return_inverse=True)
        self.FV = V[uv].astype(np.float32); self.FF = inv.reshape(-1, 3)
        self.FW = Wu8[uv].astype(np.float32) / 255.0
        self.L0, self.A0 = _edges(self.FV, self.FF)
        self.L0 = np.maximum(self.L0, 1e-7)
        pi = rng.choice(len(V), min(n_pts, len(V)), replace=False)
        self.PV = V[pi].astype(np.float32); self.PN = Nrm[pi].astype(np.float32)
        self.PW = Wu8[pi].astype(np.float32) / 255.0
        self.I, self.J = facing_pairs(self.PV, self.PN, 0.05 * H)
        v = self.PV[self.J] - self.PV[self.I]
        self.gap0 = (v * self.PN[self.I]).sum(1)
        self.gap0j = -(v * self.PN[self.J]).sum(1)

    def measure(self, mats, detail=False):
        """-> (stretched area fraction, fraction of samples that collide)
        stretched: faces whose edges grew to more than 2.5x, by posed area;
        collide: two surfaces that faced each other across a gap have closed that gap
        (or passed through each other) while still being next to each other."""
        Vp = lbs(self.FV, self.FW, mats)
        L, A = _edges(Vp, self.FF)
        ratio = (L / self.L0).max(1)
        web = float(A[ratio > 2.5].sum() / max(self.A0.sum(), 1e-12))
        hit = 0.0; pairs = None
        if len(self.I):
            Pp = lbs(self.PV, self.PW, mats); Np = lbs_normals(self.PN, self.PW, mats)
            v = Pp[self.J] - Pp[self.I]
            gi = (v * Np[self.I]).sum(1); gj = -(v * Np[self.J]).sum(1)
            # seen from both surfaces the gap must be gone (one side only = sliding past)
            bad = (gi < 0.2 * self.gap0) & (gj < 0.2 * self.gap0j) & (np.linalg.norm(v, axis=1) < 0.06 * self.H)
            if bad.any():
                pts = np.unique(np.concatenate([self.I[bad], self.J[bad]]))
                hit = float(len(pts) / len(self.PV))
                if detail: pairs = (self.PW[self.I[bad]].argmax(1), self.PW[self.J[bad]].argmax(1))
        return (web, hit, pairs) if detail else (web, hit)
