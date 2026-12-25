"""Auto Animator - a body seen from the inside (pure numpy, no bpy).

The body is filled with small cells. From its thickest place the distance to every other
cell is measured through the inside, never across the air between two parts. Whatever
sticks out of the body - a foot, a hand, a tail, the head - is then a place where this
distance is larger than all around it, and the way back from there runs along the middle
of the limb, whatever pose the model was made in.
"""
import numpy as np

STEPS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
_LEN = np.sqrt((STEPS ** 2).sum(1)).astype(np.float32)


def depth_of(solid):
    """how many cells deep every solid cell lies below the skin (1: at the skin)"""
    cur = solid.copy(); depth = np.zeros(solid.shape, np.int16); k = 0
    while cur.any() and k < 200:
        k += 1; depth[cur] = k; nxt = cur.copy()
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3; a[ax] = slice(1, None); b[ax] = slice(None, -1)
            nxt[tuple(a)] &= cur[tuple(b)]; nxt[tuple(b)] &= cur[tuple(a)]
        cur = nxt
    return depth


def distances(solid, seeds):
    """distance (in cells) from the seed cells to every solid cell, through the solid.
    A front moves outwards: only cells next to one that has changed are looked at again."""
    D = np.full(solid.shape, np.inf, np.float32); act = np.asarray(seeds, np.int64).reshape(-1, 3)
    shape = np.array(solid.shape); D[tuple(act.T)] = 0
    while len(act):
        d0 = D[tuple(act.T)]; changed = []
        for o, w in zip(STEPS, _LEN):
            q = act + o; ok = ((q >= 0) & (q < shape)).all(1); q, d = q[ok], d0[ok] + w
            ok = solid[tuple(q.T)]; q, d = q[ok], d[ok]
            ok = d < D[tuple(q.T)] - 1e-4; q, d = q[ok], d[ok]
            if len(q): np.minimum.at(D, tuple(q.T), d); changed.append(q)
        if not changed: break
        q = np.concatenate(changed); act = q[np.unique(np.ravel_multi_index(q.T, solid.shape), return_index=True)[1]]
    return D


def outlying(solid, D, least):
    """The ends of the body: places whose distance is larger than all around them by at least
    `least` cells -> [dict(tip, far, join, into, cells)], the farthest first. join: the distance at
    which this limb meets a longer one, number `into` of the list (-1: the longest of all)"""
    idx = np.argwhere(solid & np.isfinite(D)); d = D[tuple(idx.T)]; order = np.argsort(-d, kind="stable"); idx, d = idx[order], d[order]
    if len(idx) == 0: return []
    num = np.full(solid.shape, -1, np.int32); num[tuple(idx.T)] = np.arange(len(idx)); top = np.array(solid.shape) - 1; near = []
    for o in STEPS:
        q = idx + o; ok = ((q >= 0) & (q <= top)).all(1); n = np.full(len(idx), -1, np.int64); n[ok] = num[tuple(q[ok].T)]; near.append(n)
    near = np.stack(near, 1).tolist(); up = list(range(len(idx))); size = [1] * len(idx); ends = {}
    def root(i):
        r = i
        while up[r] != r: r = up[r]
        while up[i] != r: up[i], i = r, up[i]
        return r
    for i in range(len(idx)):                              # cells are added from the farthest to the nearest
        rs = {root(j) for j in near[i] if 0 <= j < i}
        if not rs: continue
        a = min(rs)                                        # the lowest number is the end that lies farthest out
        for r in rs:
            if r != a:
                if d[r] - d[i] >= least: ends[r] = (float(d[i]), a, size[r])
                up[r] = a; size[a] += size[r]
        up[i] = a; size[a] += 1
    ends[0] = (0.0, -1, size[root(0)]); keys = sorted(ends); at = {k: n for n, k in enumerate(keys)}
    def kept(r):                                           # a limb may join an end that was itself too short to be kept
        while r not in at: r = root(r) if root(r) != r else 0
        return at[r]
    return [dict(tip=idx[k], far=float(d[k]), join=ends[k][0], into=-1 if ends[k][1] < 0 else kept(ends[k][1]), cells=ends[k][2]) for k in keys]


class Inside:
    """voxel model of a body. Places are given in the model's own space, H is its height, z0 its floor."""

    def __init__(self, P, z0, H, budget=170000):
        try: from . import aa_skin
        except ImportError: import aa_skin
        g = aa_skin.voxelize(np.asarray(P, np.float32), budget)
        self.z0, self.H = float(z0), float(H)
        self.solid, self.s, self.origin = g["solid"], float(g["s"]), np.asarray(g["origin"], float)
        self.depth = depth_of(self.solid)

    def core(self):
        """the cell in the middle of the thickest place"""
        deep = np.argwhere(self.depth >= max(int(self.depth.max()) - 1, 1))
        return deep[int(np.linalg.norm(deep - deep.mean(0), axis=1).argmin())]

    def place(self, cell):
        return self.origin + (np.asarray(cell, float) + 0.5) * self.s

    def cell(self, p):
        """the solid cell nearest to a place"""
        c = np.floor((np.asarray(p, float) - self.origin) / self.s).astype(int); r = 2; dims = np.array(self.solid.shape)
        while r < dims.max():
            lo = np.clip(c - r, 0, dims - 1); hi = np.clip(c + r + 1, 1, dims); q = np.argwhere(self.solid[tuple(slice(a, b) for a, b in zip(lo, hi))])
            if len(q): q = q + lo; return q[int(((q - c) ** 2).sum(1).argmin())]
            r *= 2
        return self.core()

    def height(self, p):
        """height above the floor as a share of the body's height"""
        return (np.asarray(p, float)[..., 2] - self.z0) / self.H


class Reach:
    """The distances from some cells of a body (its core, or the place where the legs meet), and
    the ends that stick out by more than `least` heights of the body."""

    def __init__(self, body, seeds=None, least=0.05):
        self.body = body; self.D = distances(body.solid, body.core() if seeds is None else seeds)
        self.k = body.s / body.H                              # cells -> heights of the body
        self.ends = outlying(body.solid, self.D, least / self.k)
        for e in self.ends: e["at"] = body.place(e["tip"])

    def meet(self, i, j):
        """distance (in cells) from the start at which the limbs number i and j come together"""
        level = np.inf
        while i != j:
            a, b = self.ends[i], self.ends[j]
            if a["join"] >= b["join"]: level, i = min(level, a["join"]), a["into"]
            else: level, j = min(level, b["join"]), b["into"]
            if i < 0 or j < 0: return min(level, 0.0)
        return level

    def way(self, tip, stop=0.0):
        """The middle line of a limb, from its tip back until the distance `stop` (cells) from the start:
        -> dict(P places (n,3), d length from the tip, r half thickness, D distance from the start in cells)"""
        B = self.body; D, dims = self.D, np.array(B.solid.shape); c = np.asarray(tip); far = float(D[tuple(c)]); path = [c]
        while D[tuple(c)] > max(stop, 0.5) and len(path) < 2000:
            q = c + STEPS; q = q[((q >= 0) & (q < dims)).all(1)]; dq = D[tuple(q.T)]; k = int(dq.argmin())
            if not dq[k] < D[tuple(c)]: break
            c = q[k]; path.append(c)
        P, r, dd = [], [], []; reach = max(4, int(0.22 / self.k))
        for c in path:
            d = float(D[tuple(c)]); lo = np.maximum(c - reach, 0); hi = np.minimum(c + reach + 1, dims)
            sub = D[tuple(slice(a, b) for a, b in zip(lo, hi))]
            cells = _patch(np.abs(np.where(np.isfinite(sub), sub, 1e9) - d) < 0.9, c - lo) + lo
            P.append(B.place(cells).mean(0)); r.append(np.sqrt(len(cells) / 1.8 / np.pi) * B.s); dd.append(d)
        return dict(P=np.array(P), d=(far - np.array(dd)) * B.s, r=np.array(r), D=np.array(dd))


def _patch(mask, start):
    """the cells of a small mask that hang together with one of them"""
    m = np.zeros(np.array(mask.shape) + 2, bool); m[1:-1, 1:-1, 1:-1] = mask; dims = m.shape; free = m.ravel(); go = STEPS @ np.array([dims[1] * dims[2], dims[2], 1])
    act = np.array([int(np.ravel_multi_index(np.asarray(start) + 1, dims))]); free[act] = False; out = [act]
    while len(act):
        q = (act[:, None] + go).ravel(); q = q[free[q]]; free[q] = False; act = np.unique(q) if len(q) > 1 else q; out.append(act)
    return np.stack(np.unravel_index(np.concatenate(out), dims), 1) - 1


def smooth(X, n=2):
    """a line of places without the steps of the cells"""
    X = np.asarray(X, float)
    for _ in range(n):
        if len(X) > 2: X = np.concatenate([X[:1], 0.25 * X[:-2] + 0.5 * X[1:-1] + 0.25 * X[2:], X[-1:]])
    return X


def along(P, t):
    """places at the lengths t of a line of places"""
    L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return np.stack([np.interp(t, L, P[:, k]) for k in range(3)], -1)
