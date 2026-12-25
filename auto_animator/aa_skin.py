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


def grow_regions(solid, seeds, s, r0, head=None, air=None):
    """Every bone claims the body around it, growing only through solid voxels.
    Inside its own thickness a bone grows at a speed proportional to that thickness
    (so a thin arm does not steal the side of a thick torso); beyond it all regions
    grow at the same speed (so a far part goes to the body part it is attached to).
    head = (beyond, is_trunk, is_head): past the base of the head the thick trunk loses
    that head start and the head has it alone, so a face is never split between the two.
    air = (cells, is_arm): cells between parts that only touch; an arm gets across them eight times slower, so
    that a hand does not take the pocket beside it along. (A skirt that hangs around the legs shall go with them.)"""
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
            cand = T[ssl] + step / np.where(quick, rsrc, r0) * (1.0 if air is None else np.where(air[0][dsl] & air[1][lab[ssl]], 8.0, 1.0))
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


def arms_of(rig, radii):
    """The arms of a rig -> [(its bones, the shoulder, direction and length of the upper arm, how far down it the
    armpit lies)]: above the armpit an arm and the trunk are one piece, below it they only touch"""
    by = {b[0]: i for i, b in enumerate(rig["bones"])}; out = []
    for side in "LR":
        if f"upperarm.{side}" not in by or f"forearm.{side}" not in by: continue
        u = by[f"upperarm.{side}"]; h, t = (np.asarray(p, float) for p in rig["bones"][u][1:3]); n = max(float(np.linalg.norm(t - h)), 1e-9)
        out.append(([u, by[f"forearm.{side}"]], h, (t - h) / n, n, min(max(0.38 * n, 1.15 * float(radii[u])), 0.8 * n)))
    return out


def foreign(lab, grid, arms, H):
    """Where an arm touches what it does not grow from (a hand on a pocket, an elbow at the waist): for every
    axis a mask of the steps from a cell to the next one that lead from an arm into something else, away
    from its shoulder"""
    if not arms: return None
    arm = np.full(int(lab.max()) + 2, -1)
    for k, (bones, *_) in enumerate(arms): arm[[b for b in bones if b < len(arm)]] = k
    part = arm[lab]; o, s = np.asarray(grid["origin"], float), grid["s"]; ax = [o[k] + (np.arange(lab.shape[k]) + 0.5) * s for k in range(3)]; near = np.zeros(lab.shape, bool)
    for k, (_, c, d, n, deep) in enumerate(arms):
        x, y, z = (ax[i] - c[i] for i in range(3)); r = max(0.55 * n, 0.06 * H)
        near |= ((x ** 2)[:, None, None] + (y ** 2)[None, :, None] + (z ** 2)[None, None, :] < r * r) & ((x * d[0])[:, None, None] + (y * d[1])[None, :, None] + (z * d[2])[None, None, :] < deep) & ((part == k) | (part < 0))
    out = []
    for k in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3; a[k] = slice(1, None); b[k] = slice(None, -1); a, b = tuple(a), tuple(b)
        out.append((part[a] != part[b]) & ~near[a] & ~near[b] & (lab[a] >= 0) & (lab[b] >= 0))
    return out


def blend_labels(lab, B, iters, closed=None):
    """soften the region borders by diffusion that stays inside the body; closed: steps that are not taken,
    from foreign()"""
    assigned = lab >= 0
    X, Y, Z = lab.shape
    W = np.zeros((X, Y, Z, B), np.float32)
    ii = np.nonzero(assigned)
    W[ii[0], ii[1], ii[2], lab[ii]] = 1.0
    M = assigned.astype(np.float32); open_ = None if closed is None else [(~c).astype(np.float32) for c in closed]
    for _ in range(iters):
        acc = W * 2.0; cnt = M * 2.0
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3
            a[ax] = slice(1, None); b[ax] = slice(None, -1)
            a, b = tuple(a), tuple(b)
            if open_ is None:
                acc[a] += W[b]; cnt[a] += M[b]
                acc[b] += W[a]; cnt[b] += M[a]
            else:
                q = open_[ax]; acc[a] += W[b] * q[..., None]; cnt[a] += M[b] * q
                acc[b] += W[a] * q[..., None]; cnt[b] += M[a] * q
        W = acc / np.maximum(cnt, 1e-6)[..., None]
        W *= M[..., None]
    return W, assigned


def soften_between_legs(W, assigned, left, right, iters=60):
    """A skirt or a robe spans from one leg to the other: there the border between the two legs is made much
    wider, so that the cloth swings with both instead of tearing in the middle. left, right: numbers of the bones"""
    both = np.minimum(W[..., left].sum(-1), W[..., right].sum(-1)) > 0.01
    if not both.any(): return W
    r = iters // 3; lo = np.maximum(np.argwhere(both).min(0) - r, 0); hi = np.minimum(np.argwhere(both).max(0) + r + 1, both.shape); box = tuple(slice(a, b) for a, b in zip(lo, hi))
    w = W[box]; M = assigned[box].astype(np.float32); q = np.stack([w[..., left].sum(-1), w[..., right].sum(-1)], -1); q0 = q.copy()
    for _ in range(iters):
        acc = q * 2.0; cnt = M * 2.0
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3; a[ax] = slice(1, None); b[ax] = slice(None, -1); a, b = tuple(a), tuple(b)
            acc[a] += q[b]; cnt[a] += M[b]; acc[b] += q[a]; cnt[b] += M[a]
        q = acc / np.maximum(cnt, 1e-6)[..., None] * M[..., None]
    # only where both legs reach: there the two shares are exchanged for the softer ones, bone by bone
    k = np.clip(8.0 * np.minimum(q[..., 0], q[..., 1]), 0, 1)[..., None]; q = q0 + (q - q0) * k; total = q0.sum(-1); q *= (total / np.maximum(q.sum(-1), 1e-6))[..., None]
    pairs = list(zip(left, right))
    for i, (l, m) in enumerate(pairs):                         # the share of thigh and shin at this height is that of the leg that was here
        a, b = w[..., l].copy(), w[..., m].copy(); part = (a + b) / np.maximum(total, 1e-6); w[..., l], w[..., m] = q[..., 0] * part, q[..., 1] * part
    W[box] = w; return W


def firm_feet(W, grid, rig, names):
    """A foot is one stiff piece that ends at the ankle (its toes: at the ball), however short the leg above it
    is: otherwise the sole would bend with the shin and slip on the floor."""
    by = {b[0]: b for b in rig["bones"]}; H = float(rig["H"]); s, o = grid["s"], np.asarray(grid["origin"], float)
    legs = [(f"thigh.{k}", f"shin.{k}", f"foot.{k}", f"toes.{k}") for k in "LR"] + [(n[:-2] + "_a", n, n[:-2] + "_c", "") for n in names if n.endswith("_b")]
    for n, hip in (rig.get("pegs") or {}).items():             # a leg without joints: stiff up to the middle of what is seen of it
        bone = f"foot.{n}" if n in ("L", "R") else n + "_c"; c = names.index(bone); foot = np.asarray(by[bone][2], float); high = float(hip[2]) - float(foot[2]); z = (o[2] + (np.arange(W.shape[2]) + 0.5) * s - foot[2]) / max(high, 1e-9)
        x, y = (o[k] + (np.arange(W.shape[k]) + 0.5) * s - foot[k] for k in (0, 1)); near = (x[:, None] ** 2 + y[None, :] ** 2)[:, :, None] < (0.2 * H) ** 2
        q = np.clip((0.95 - z) / 0.55, 0, 1); q = (q * q * (3 - 2 * q))[None, None, :] * near * (W[..., c] > 0.3); others = np.ones(W.shape[-1], bool); others[c] = False
        W[..., c] = np.maximum(W[..., c], q) * np.where(z[None, None, :] > 1.25, 0.0, 1.0); left = W[..., others].sum(-1); W[..., others] *= (np.maximum(1 - W[..., c], 0) / np.maximum(left, 1e-6))[..., None]
    for a, b, c, t in legs:
        if not (a in by and b in by and c in by): continue      # a stiff leg: done above
        K, A, T = (np.asarray(p, float) for p in (by[b][1], by[c][1], by[t][2] if t in by else by[c][2])); up = K - A; up /= max(np.linalg.norm(up), 1e-9); fo = T - A; fo /= max(np.linalg.norm(fo), 1e-9)
        sole = (rig.get("soles") or {}).get(c[5:] if c.startswith("foot.") else c[:-2]); flat = np.array([1.0, 1.0, 0.0])
        behind = sole is None or float((np.asarray(sole["at"][0]) - A) @ (fo * flat)) < 0.0                      # a heel behind the ankle: a flat foot; none: the heel is the ankle
        n = up if behind else up - fo; n = n / max(np.linalg.norm(n), 1e-9); shin = float(np.linalg.norm(K - A)); h = min(0.022 * H, 0.22 * shin)
        r = np.linalg.norm(T - A) + 0.12 * H; lo = np.maximum(np.floor((A - r - o) / s).astype(int), 0); hi = np.minimum(np.ceil((A + r - o) / s).astype(int) + 1, W.shape[:3]); box = tuple(slice(x, y) for x, y in zip(lo, hi))
        ax = [o[k] + (np.arange(lo[k], hi[k]) + 0.5) * s - A[k] for k in range(3)]
        d = ax[0][:, None, None] * n[0] + ax[1][None, :, None] * n[1] + ax[2][None, None, :] * n[2]; ids = [names.index(x) for x in (a, b, c, t) if x in by]; w = W[box]; total = w[..., ids].sum(-1)
        low = np.clip(0.5 - d / (2 * h), 0, 1); low = low * low * (3 - 2 * low) * (total > 0.35)                 # 1: below the ankle
        keep = w[..., ids[:2]].sum(-1); foot = low * total; rest = total - foot; k = rest / np.maximum(keep, 1e-6)
        for i in ids[:2]: w[..., i] = np.where(low > 0, np.where(keep > 1e-3, w[..., i] * k, rest if i == ids[1] else 0.0), w[..., i])
        old = w[..., ids[2:]].sum(-1); foot = np.where(low > 0, foot, old)
        gone = low * (1.0 - total); others = np.ones(W.shape[-1], bool); others[ids] = False        # nothing but the foot down there
        w[..., others] *= (1.0 - low)[..., None]; foot = foot + gone
        if t in by:
            B = np.asarray(by[t][1], float) - A; f = fo * flat; f /= max(np.linalg.norm(f), 1e-9); e = (ax[0][:, None, None] - B[0]) * f[0] + (ax[1][None, :, None] - B[1]) * f[1] + np.zeros_like(d)
            q = np.clip(0.5 + e / (0.036 * H), 0, 1); q = q * q * (3 - 2 * q); w[..., ids[2]] = np.where(low > 0, foot * (1 - q), w[..., ids[2]]); w[..., ids[3]] = np.where(low > 0, foot * q, w[..., ids[3]])
        else: w[..., ids[2]] = foot
        W[box] = w
    return W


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


def gaps(P, N, grid, n=220000, seed=9):
    """Cells that hold the air between two parts which nearly touch (a hand beside a pocket, an arm along the
    chest): two pieces of skin look at each other across less than a cell or two. -> mask"""
    rng = np.random.default_rng(seed); k = rng.choice(len(P), min(n, len(P)), replace=False); p, q = P[k], N[k]; s = grid["s"]; out = np.zeros(grid["solid"].shape, bool)
    I, J = facing_pairs(p, q, 1.7 * s, cos_min=0.5)
    if len(I):
        c = np.floor((0.5 * (p[I] + p[J]) - grid["origin"]) / s).astype(int); c = c[((c >= 0) & (c < out.shape)).all(1)]
        flat = np.bincount(np.ravel_multi_index(c.T, out.shape), minlength=out.size).reshape(out.shape); out = flat >= 2
    return out


def build(surface_pts, rig, budget=450000, blend_iters=14, seed=3, normals=None):
    """voxel skin model for a rig: call sample_weights(points, model) afterwards.
    normals: directions of the skin at the points, to tell parts that touch from parts that belong together"""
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
    air = None
    if normals is not None:
        air = gaps(P, np.asarray(normals, np.float32), grid) & grid["solid"]
        for c in seeds: air[c] = False                         # never where a bone runs
        if not air.any() or air.sum() > 0.15 * grid["solid"].sum(): air = None
    is_arm = np.array([b[4] == "arm" for b in rig["bones"]] + [False])
    if not is_arm.any(): air = None
    lab = grow_regions(grid["solid"], seeds, grid["s"], float(np.median(r)), head=head, air=None if air is None else (air, is_arm))
    arms = arms_of(rig, r); W, assigned = blend_labels(lab, B, blend_iters, foreign(lab, grid, arms, H))
    legs = [(names.index(f"{n}.L"), names.index(f"{n}.R")) for n in ("thigh", "shin", "foot", "toes") if f"{n}.L" in names and f"{n}.R" in names]
    if legs: W = soften_between_legs(W, assigned, [a for a, _ in legs], [b for _, b in legs])
    W = firm_feet(W, grid, rig, names)
    have = fill_unassigned(W, assigned, grid["solid"])
    return dict(grid=grid, W=W, have=have, lab=lab, names=names, radii=r, arms=arms, H=H,
                missing=[names[b] for b in missing],
                stats=dict(voxel=grid["s"] / H, gaps=0 if air is None else int(air.sum()), cells=int(grid["solid"].size), solid=int(grid["solid"].sum()),
                           reached=int(assigned.sum())))


def pieces(V, F, eps=2e-6):
    """which loose piece of a mesh every vertex belongs to (vertices at the same place are one) -> numbers 0..n-1"""
    try: from . import aa_glb
    except ImportError: import aa_glb
    pos, Fw, inv = aa_glb.weld(V, F, eps * max(float(np.ptp(V, 0).max()), 1e-9)); lab = np.arange(len(pos))
    for _ in range(200):
        low = lab[Fw].min(1); new = lab.copy()
        for k in range(3): np.minimum.at(new, Fw[:, k], low)
        new = new[new]; new = new[new]
        if np.array_equal(new, lab): break
        lab = new
    return np.unique(lab, return_inverse=True)[1][inv]


def steady_parts(V, F, W, H, size=0.13, most=3000):
    """Small loose pieces (a buckle, a letter on a belt, an eye) are not bent: each one moves with the bone that
    holds most of it. V, F: mesh, W: its weights (n,B uint8), changed in place -> how many pieces"""
    if len(F) == 0 or len(F) > 1500000: return 0
    p = pieces(V, F); n = int(p.max()) + 1
    if n < 2 or n > most: return 0
    lo = np.full((n, 3), np.inf); hi = -lo
    for k in range(3): np.minimum.at(lo[:, k], p, V[:, k]); np.maximum.at(hi[:, k], p, V[:, k])
    done = 0; order = np.argsort(p, kind="stable"); ends = np.searchsorted(p[order], np.arange(n + 1))
    for i in np.flatnonzero((hi - lo).max(1) < size * H):
        at = order[ends[i]:ends[i + 1]]; w = W[at].astype(np.float32); b = int(w.sum(0).argmax()); own = w[w.argmax(1) == b]
        if not len(own) or np.ptp(w, 0).max() < 8: continue
        m = own.mean(0); m[m < 0.02 * m.sum()] = 0; W[at] = np.round(m / max(m.sum(), 1e-6) * 255).astype(np.uint8); done += 1
    return done


def arms_apart(V, W, model):
    """Below its armpit the skin belongs to an arm or it does not: no pocket follows the hand beside it by a
    tenth. V: places, W: weights (n,B uint8), changed in place"""
    for bones, c, d, n, deep in model["arms"]:
        a = W[:, bones].astype(np.int32).sum(1); mixed = np.flatnonzero((a > 0) & (a < 250))
        if not len(mixed): continue
        v = V[mixed] - c; r = max(0.60 * n, 0.065 * model["H"]); far = np.maximum((np.linalg.norm(v, axis=1) - r) / (0.35 * r), (v @ d - deep) / (0.20 * n)); far = np.clip(far, 0, 1)
        mixed, far = mixed[far > 0], far[far > 0]; w = W[mixed].astype(np.float32); own = np.zeros(W.shape[1], bool); own[bones] = True
        arm = w[:, own].sum(1) >= 0.5 * w.sum(1); drop = np.where(arm[:, None], ~own[None], own[None]); w *= 1.0 - drop * far[:, None]; W[mixed] = np.round(w / np.maximum(w.sum(1, keepdims=True), 1e-6) * 255).astype(np.uint8)
    return W


def grown_together(V, F, W, model):
    """Faces of a light copy that tie an arm to something it only touches. The border between an arm and the
    rest of the body is a ring around the shoulder; every other ring is such a place, and so is the part of
    the ring that runs down from the armpit (a sleeve that has grown into the jacket).
    -> (mask of the faces, per vertex: the number of its arm or -1)"""
    top = W.argmax(1); cut = np.zeros(len(F), bool); arm = np.full(len(V), -1)
    for k, (bones, sh, d, n, deep) in enumerate(model["arms"]):
        arm[np.isin(top, bones)] = k; on = np.isin(top, bones)[F]; ring = np.flatnonzero(on.any(1) & ~on.all(1))
        if not len(ring): continue
        lab = np.arange(len(ring)); first = np.full(len(V), len(ring))          # pieces of the border: faces that share a vertex
        for _ in range(300):
            first[:] = len(ring)
            for i in range(3): np.minimum.at(first, F[ring, i], lab)
            new = np.minimum(lab, first[F[ring]].min(1)); new = new[new]
            if np.array_equal(new, lab): break
            lab = new
        mid = V[F[ring]].mean(1) - sh; ids = np.unique(lab)
        far = {i: float(np.linalg.norm(mid[lab == i], axis=1).mean()) for i in ids}; own = min(ids, key=lambda i: far[i] - 0.10 * model["H"] * min((lab == i).sum() / 40.0, 1.0))
        for i in ids:
            at = lab == i
            if i == own: cut[ring[at & (mid @ d > deep)]] = True
            elif far[i] > 0.6 * n: cut[ring[at]] = True
    return cut, arm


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
        # Layers of cloth that lie on each other shift by a hair and nobody sees it; a sleeve that rests on the
        # jacket sinks into it a little when the arm turns, on the side that is hidden
        self.slack = H * (0.004 + 0.014 * np.clip(1.0 - np.linalg.norm(v, axis=1) / (0.02 * H), 0, 1))

    def measure(self, mats, detail=False):
        """-> (stretched area fraction, fraction of samples that collide)
        stretched: faces with an edge that grew to more than 2.5x and by more than a fingertip (cloth and creases
        stretch by a little everywhere, what the eye sees are long threads and sails), by posed area;
        collide: two surfaces that faced each other across a gap have closed that gap
        (or passed through each other) while still being next to each other."""
        Vp = lbs(self.FV, self.FW, mats)
        L, A = _edges(Vp, self.FF)
        web = float(A[((L > 2.5 * self.L0) & (L - self.L0 > 0.03 * self.H)).any(1)].sum() / max(self.A0.sum(), 1e-12))
        hit = 0.0; pairs = None
        if len(self.I):
            Pp = lbs(self.PV, self.PW, mats); Np = lbs_normals(self.PN, self.PW, mats)
            v = Pp[self.J] - Pp[self.I]
            gi = (v * Np[self.I]).sum(1); gj = -(v * Np[self.J]).sum(1)
            # seen from both surfaces the gap must be gone (one side only = sliding past)
            bad = (gi < 0.2 * self.gap0 - self.slack) & (gj < 0.2 * self.gap0j - self.slack) & (np.linalg.norm(v, axis=1) < 0.06 * self.H)
            if bad.any():
                pts = np.unique(np.concatenate([self.I[bad], self.J[bad]]))
                hit = float(len(pts) / len(self.PV))
                if detail: pairs = (self.PW[self.I[bad]].argmax(1), self.PW[self.J[bad]].argmax(1))
        return (web, hit, pairs) if detail else (web, hit)

    def blame(self, mats, bones):
        """how much of what looks wrong in a pose lies on some bones (their numbers), 0..1"""
        on = np.zeros(self.FW.shape[1], bool); on[list(bones)] = True; Vp = lbs(self.FV, self.FW, mats); L, A = _edges(Vp, self.FF)
        bad = ((L > 2.5 * self.L0) & (L - self.L0 > 0.03 * self.H)).any(1); at = (self.FW[:, on].sum(1) > 0.12)[self.FF].any(1); n = A[bad].sum() / max(self.A0.sum(), 1e-12) / 0.008; k = A[bad & at].sum() / max(self.A0.sum(), 1e-12) / 0.008
        pair = self.measure(mats, detail=True)[2]
        if pair is not None: both = on[pair[0]] | on[pair[1]]; n += len(both) / len(self.PV) / 0.0025; k += both.sum() / len(self.PV) / 0.0025
        return float(k / n) if n > 0 else 0.0
