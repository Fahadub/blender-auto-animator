"""Auto Animator - finds the arms and the neck of an upright body (pure numpy, no bpy).

The outline of a figure only shows arms that hang down at its sides. Game characters are
mostly modelled with the arms held out (T-pose, A-pose), some hold them forward or up.
Here the arms are found from the inside: starting in the chest, the distance to every
other place is measured *through the solid body*. The hands are the places that lie
farthest from the chest on each side, whatever the pose; walking back from a hand along
shrinking distance gives the course of the arm, and the place where it widens into the
trunk is the shoulder.
"""
import numpy as np

_STEPS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


def _shift(a, o, fill):
    """copy of a 3D array moved by o cells"""
    out = np.full_like(a, fill)
    src, dst = [], []
    for k in range(3):
        n = a.shape[k]
        dst.append(slice(max(o[k], 0), n + min(o[k], 0))); src.append(slice(max(-o[k], 0), n + min(-o[k], 0)))
    out[tuple(dst)] = a[tuple(src)]
    return out


def through_body(solid, seed, max_iter=600):
    """distance (in cells) from the seed cells to every solid cell, measured inside the body"""
    D = np.where(seed & solid, 0.0, np.inf).astype(np.float32)
    steps = [(o, float(np.sqrt(o[0] ** 2 + o[1] ** 2 + o[2] ** 2))) for o in _STEPS]
    for _ in range(max_iter):
        old = D.copy()
        for o, w in steps:
            D = np.minimum(D, _shift(D, o, np.inf) + w)
        D[~solid] = np.inf
        if np.array_equal(D, old): break
    return D


def components(mask):
    """connected pieces of a 3D mask (26 neighbours) -> labels, 0 = outside"""
    lab = np.where(mask, np.arange(1, mask.size + 1, dtype=np.int64).reshape(mask.shape), 0)
    for _ in range(4 * max(mask.shape)):
        m = lab.copy()
        for ax in range(3):                                  # three sweeps along the axes cover all 26 neighbours
            o = [0, 0, 0]; o[ax] = 1
            m = np.maximum(m, np.maximum(_shift(m, tuple(o), 0), _shift(m, tuple(-x for x in o), 0)))
        m[~mask] = 0
        flat = m.ravel(); nz = flat > 0
        flat[nz] = flat[flat[nz] - 1]                        # every cell takes the label its label-cell now has
        m = flat.reshape(mask.shape)
        if np.array_equal(m, lab): break
        lab = m
    return lab


class Body:
    """solid voxel model of an upright figure in its own directions: L (left), F (front), U (up)"""

    def __init__(self, P, F, L, ctr, z0, H, budget=170000):
        try: from . import aa_skin
        except ImportError: import aa_skin
        # turned so that the grid runs along the figure's own left / front / up
        self.F, self.L, self.ctr, self.z0, self.H = np.asarray(F, float), np.asarray(L, float), np.asarray(ctr, float), float(z0), float(H)
        q = np.stack([(P[:, :2] - self.ctr) @ self.L[:2], (P[:, :2] - self.ctr) @ self.F[:2], P[:, 2] - self.z0], 1) / self.H
        g = aa_skin.voxelize(q.astype(np.float32), budget)
        self.solid, self.s, self.origin = g["solid"], float(g["s"]), np.asarray(g["origin"], float)
        ax = [self.origin[k] + (np.arange(self.solid.shape[k]) + 0.5) * self.s for k in range(3)]
        self.lat, self.dep, self.up = np.meshgrid(*ax, indexing="ij", sparse=True)
        self.q = q

    def world(self, c):
        """body coordinates (left, front, up; in heights) -> place in the model's space"""
        c = np.asarray(c, float)
        xy = self.ctr + self.H * (c[..., :1] * self.L[:2] + c[..., 1:2] * self.F[:2])
        return np.concatenate([xy, self.z0 + self.H * c[..., 2:3]], -1)

    def cell_pos(self, idx):
        return self.origin + (np.asarray(idx, float) + 0.5) * self.s

    def deep(self, q):
        """how many cells deep places (in the directions of the body) lie in it, 0: outside"""
        if getattr(self, "_deep", None) is None:
            try: from . import aa_body
            except ImportError: import aa_body
            self._deep = aa_body.depth_of(self.solid)
        c = np.floor((np.asarray(q, float) - self.origin) / self.s).astype(int); ok = ((c >= 0) & (c < self.solid.shape)).all(1); out = np.zeros(len(c), int)
        out[ok] = self._deep[c[ok, 0], c[ok, 1], c[ok, 2]]; return out

    def mid_depth(self, x, z):
        """the middle of the body from front to back at one place of its outline"""
        q = self.q[(np.abs(self.q[:, 0] - x) < 0.02) & (np.abs(self.q[:, 2] - z) < 0.02), 1]
        return 0.5 * (np.quantile(q, 0.1) + np.quantile(q, 0.9)) if len(q) > 8 else 0.0

    def inside(self, pts):
        """for places in the model's space: do they lie in the body (or right at its skin)?"""
        d = np.asarray(pts, float) - np.array([*self.ctr, self.z0])
        q = np.stack([d[:, :2] @ self.L[:2], d[:, :2] @ self.F[:2], d[:, 2]], 1) / self.H
        c = np.floor((q - self.origin) / self.s).astype(int); out = np.zeros(len(c), bool)
        for o in _STEPS + [(0, 0, 0)]:
            n = c + o; ok = ((n >= 0) & (n < self.solid.shape)).all(1)
            out[ok] |= self.solid[n[ok, 0], n[ok, 1], n[ok, 2]]
        return out


def slab_profile(q, zs, half=0.008, gap=3):
    """for heights zs: whole width, width and depth of the middle, all in heights of the body.
    gap: how many empty steps of 1/80 of the height end the middle"""
    out = np.full((len(zs), 3), np.nan)
    order = np.argsort(q[:, 2]); z = q[order, 2]
    for i, zc in enumerate(zs):
        a, b = np.searchsorted(z, [zc - half, zc + half])
        s = q[order[a:b]]
        if len(s) < 6: continue
        full = np.ptp(np.quantile(s[:, 0], [0.004, 0.996]))
        mid = np.median(s[np.abs(s[:, 0]) < 0.2, 0]) if (np.abs(s[:, 0]) < 0.2).sum() > 5 else 0.0
        # the run of the outline that holds the middle: gaps split hanging arms off
        bins = np.zeros(161, bool); k = np.clip(np.round((s[:, 0] - mid) / 0.0125).astype(int) + 80, 0, 160); bins[k] = True
        lo = hi = 80
        while lo > 0 and bins[max(lo - gap, 0):lo].any(): lo -= 1
        while hi < 160 and bins[hi + 1:hi + 1 + gap].any(): hi += 1
        c = s[(k >= lo) & (k <= hi)]
        if len(c) < 5: c = s
        out[i] = full, np.ptp(c[:, 0]), np.ptp(c[:, 1])
    return out


def neck_height(body, guess=None, crotch=0.0):
    """Where the neck is, as a share of the height -> (height or None, is the head the biggest part?)

    A neck is a narrow place with a head above it, and a head is all there is above it: a
    waist is narrow too, but the shoulders and arms above it are as wide as anything below.
    Toys and cartoon animals are the exception: their head holds more than the whole rest.
    A hood or a helmet hides the neck: then it is put where the shoulders end.
    guess: the height another method found, kept when it can be a neck.
    crotch: height at which the legs meet."""
    allz = np.arange(0.02, 0.995, 0.01)
    p = slab_profile(body.q, allz)
    ok = ~np.isnan(p[:, 0])
    cells = body.solid.sum((0, 1)).astype(float); up = body.up.ravel()
    def shape(z):
        """-> (nothing but a head above, a head bigger than the body above, how narrow it is here)"""
        i = int(np.argmin(np.abs(allz - z)))
        if not ok[i]: return False, False, 9.0
        above = ok & (allz > z + 0.025); below = ok & (allz < z - 0.03) & (allz > 0.12)
        if above.sum() < 3 or below.sum() < 4: return False, False, 9.0
        size = p[i, 1] * p[i, 2]
        if np.nanmax(p[above, 1] * p[above, 2]) < 1.12 * size: return False, False, size       # nothing bigger above: the crown of a hat
        small = np.nanmax(p[above, 0]) <= 0.62 * np.nanmax(p[below, 0]) and z >= 0.62
        # a big head stays broad almost to the top; shoulders with a hood on them do not
        over = ok & (allz > z + 0.04); hi = ok & (np.abs(allz - (z + 0.75 * (1.0 - z))) < 0.035)
        big = (z > crotch + 0.12 and z < 0.68 and cells[up > z].sum() >= 1.5 * max(cells[up <= z].sum(), 1.0)
               and hi.any() and np.nanmedian(p[hi, 1]) >= 0.62 * np.nanmax(p[over, 1]))
        return bool(small), bool(big), size
    if guess is not None and shape(guess)[0]: return float(guess), False
    rated = [(shape(z), z) for z in np.arange(0.18, 0.945, 0.01)]
    small = [(r[2], z) for r, z in rated if r[0]]
    if small: return float(min(small)[1]), False
    big = [(r[2], z) for r, z in rated if r[1]]
    if big: return float(min(big)[1]), True
    # hidden by a hood or a collar: the shoulders end where the middle of the outline, coming
    # down from the top of the head, first reaches a third of the greatest width of the upper body
    mid = ok & (allz > 0.5) & (allz < 0.9)
    if mid.any():
        widest = float(np.nanmax(p[mid, 0]))
        if widest >= 0.55:
            for i in range(len(allz) - 1, 0, -1):
                if allz[i] < 0.62: break
                if ok[i] and p[i, 1] > 0.36 * widest: return float(min(allz[i] + 0.01, 0.92)), False
    return (float(guess) if guess is not None and guess >= 0.74 else None), False


def head_centre(body, neck):
    """middle of the head (model space): what lies above the neck around the body's own axis"""
    top = body.solid & (body.up > neck + 0.01)
    if not top.any(): return None
    lab = components(top)
    near = np.broadcast_to((np.abs(body.lat) < 0.09) & (body.up > neck + 0.02) & (body.up < neck + 0.08), lab.shape) & (lab > 0)
    ids, cnt = np.unique(lab[near] if near.any() else lab[lab > 0], return_counts=True)
    return body.world(body.cell_pos(np.argwhere(lab == ids[cnt.argmax()])).mean(0))


def middle_at(body, h):
    """the middle of the trunk at a height (a share of H), in the directions of the body"""
    q = body.q[np.abs(body.q[:, 2] - h) < 0.012]; q = q[np.abs(q[:, 0]) < 0.10] if (np.abs(q[:, 0]) < 0.10).sum() > 5 else q
    return np.array([*(0.5 * (np.quantile(q[:, :2], 0.05, axis=0) + np.quantile(q[:, :2], 0.95, axis=0)) if len(q) else (0.0, 0.0)), h])


def find_arms(body, hip, neck, trunk=None, stubby=False, legs=()):
    """The free arms of an upright figure, in any pose. hip, neck: heights (shares of H).
    -> {"L": dict(shoulder, elbow, tip, angle, length, thick), "R": ...} for the sides that have one;
    places in the model's space, angle: degrees away from hanging straight down.
    stubby: a toy with a big head, whose arms are short. legs: [(places on the middle line, half thickness)] of
    legs that do not both stand on the ground"""
    solid, s = body.solid, body.s
    up, lat = body.up, body.lat
    # the legs (or the robe): what stands on the ground below the hips
    low = solid & (up < hip)
    lab = components(low)
    ground = np.unique(lab[np.broadcast_to(up < 0.05, lab.shape) & (lab > 0)])
    leg = np.isin(lab, ground[ground > 0])
    for line, r in legs:                                    # a leg in the air: everything around its middle line
        q = np.stack([(line[:, :2] - body.ctr) @ body.L[:2], (line[:, :2] - body.ctr) @ body.F[:2], line[:, 2] - body.z0], 1) / body.H
        for c in q[::2]: leg = leg | (solid & (((lat - c[0]) ** 2 + (body.dep - c[1]) ** 2 + (up - c[2]) ** 2) < (1.7 * r / body.H) ** 2))
    # the head: what lies over the middle above the neck
    top = solid & (up > neck)
    lab = components(top)
    mid = np.broadcast_to((np.abs(lat) < 0.06) & (up > neck + 0.02), lab.shape) & (lab > 0)
    ids, cnt = np.unique(lab[mid], return_counts=True)
    head = lab == ids[cnt.argmax()] if len(ids) else np.zeros_like(solid)
    room = solid & ~leg & ~head
    if trunk is None:                                       # half width of the trunk where it is slimmest
        w = slab_profile(body.q, np.linspace(hip + 0.02, neck - 0.03, 15), gap=2)
        trunk = 0.5 * float(np.nanquantile(w[:, 1], 0.12)) if not np.isnan(w[:, 1]).all() else 0.1
    if stubby: trunk *= 0.74                                # the short arms of a toy lie close to its body
    trunk = float(np.clip(trunk, 0.05, 0.22))
    chest = 0.5 * (hip + neck) + 0.12 * (neck - hip)
    seed = room & (np.abs(lat) < max(0.35 * trunk, 1.1 * s)) & (np.abs(up - chest) < max(0.10 * (neck - hip), 1.1 * s))
    if not seed.any(): return {}
    if stubby:                                              # and the tail of a toy is longer than its arms
        core = room & (np.abs(lat) < 0.6 * trunk) & (np.abs(up - chest) < 0.08)
        k = np.flatnonzero(core.any((0, 2)))
        if len(k): room = room & (body.dep > float(body.dep.ravel()[k[0]]) - 0.5 * s)
    D = through_body(room, seed)
    reach = np.where(np.isfinite(D), D, -1.0)
    # a tail also lies far from the chest: an arm does not start behind the back
    core = room & (np.abs(lat) < 0.6 * trunk) & (np.abs(up - chest) < 0.08)
    k = np.flatnonzero(core.any((0, 2)))
    back = float(body.dep.ravel()[k[0]]) - 0.06 if len(k) else -0.3
    out = {}
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        zone = (reach > 0) & (lat * sgn > trunk) & (body.dep > back)
        if zone.sum() < 10: continue
        arm = _trace(body, D, np.where(zone, reach, -1.0), sgn, trunk, hip, neck, 0.07 if stubby else 0.11)
        if arm: out[side] = arm
    return out


def sure_arms(body, found, ways, hip, neck, posed=False, stubby=False, back=None):
    """Picks the best arm for each side. A shoulder lies just below the neck, an arm is about a third to a
    half of the body long, runs inside of it and is a tube, not a sheet of cloth. Compared are: the arm that
    find_arms() has found, the middle lines of everything else that sticks out (tip first, in model space;
    see aa_body), a way laid from where the shoulder should be to the end of such a line, and the
    mirror image of the other arm. ways: [(places, by how much this end sticks out)]; back: the
    middle line of the trunk -> {"L": ..., "R": ...}"""
    H = body.H; w = slab_profile(body.q, np.linspace(hip + 0.02, neck - 0.03, 15), gap=2)[:, 1]
    trunk = 0.5 * float(np.nanquantile(w, 0.12)) if not np.isnan(w).all() else 0.1
    half = float(np.clip(1.15 * trunk, 0.075, 0.20)); zs = neck - (0.05 if not stubby else 0.04); norm = 0.42 if not stubby else 0.16; mid = float(middle_at(body, neck)[0])
    def own(p): d = np.asarray(p, float) - np.array([*body.ctr, body.z0]); return np.stack([d[..., :2] @ body.L[:2], d[..., :2] @ body.F[:2], d[..., 2]], -1) / H
    def angle(sh, el): return float(np.degrees(np.arccos(np.clip(-(el - sh)[2] / max(np.linalg.norm(el - sh), 1e-9), -1, 1))))
    def make(sh, el, hand, **kw):
        L = float(np.linalg.norm(el - sh) + np.linalg.norm(hand - el)); return dict(shoulder=body.world(sh), elbow=body.world(el), tip=body.world(hand), angle=angle(sh, el), length=L, thick=0.09, **kw)
    def line_of(sh, el, hand): return np.concatenate([sh + (el - sh) * np.linspace(0.25, 1, 6)[:, None], el + (hand - el) * np.linspace(0.15, 0.95, 6)[:, None]])
    def score(a, sgn):
        sh, el, hand = own(a["shoulder"]), own(a["elbow"]), own(a["tip"]); up, fo = np.linalg.norm(el - sh), np.linalg.norm(hand - el); L = up + fo
        if L < 0.45 * norm or (el[0] - mid) * sgn < 0.4 * half or not 0.35 < up / max(fo, 1e-6) < 3.0: return -9.0
        deep = body.deep(line_of(sh, el, hand)); out = float((deep == 0).mean()) * (0.25 if "followed" in a else 1.0)      # a thin arm that bends in a curve leaves the straight bones
        if out > 0.25: return -9.0
        v = 0.6 * min(float(np.quantile(deep, 0.65)) * body.s / 0.022, 1.0) - 2.0 * out - 3.5 * max(abs(L - norm) - 0.08, 0.0) / (norm / 0.42)
        v -= (1.5 if posed else 5.0) * max(abs(sh[2] - zs) - (0.10 if posed else 0.04), 0.0) + 1.5 * max(abs((sh[0] - mid) * sgn - 0.9 * half) - 0.03, 0.0)
        if hand[2] > sh[2] + 0.04 and L < 0.8 * norm: v -= 0.4                                 # a plate, a horn or a rock on the shoulder
        return v + (0.0 if a.get("laid") else 0.05 if a.get("mirrored") else 0.38 * a["followed"] if "followed" in a else 0.30)
    b = own(np.asarray(back)) if back is not None else None; deep0 = float(np.interp(zs, b[:, 2], b[:, 1])) if b is not None and (np.diff(b[:, 2]) > 0).all() else None
    def follow(q, sgn, edge, sticks):
        """an arm along the middle line of something that sticks out; its shoulder is where that line leaves the trunk"""
        out = np.flatnonzero((q[:, 0] - mid) * sgn >= edge)
        if len(out) < 4 or out[-1] < 5: return None
        near = np.hypot((q[:, 0] - mid) * sgn - 0.95 * half, q[:, 2] - zs) if deep0 is None else np.sqrt(((q[:, 0] - mid) * sgn - 0.95 * half) ** 2 + (q[:, 2] - zs) ** 2 + 0.5 * (q[:, 1] - deep0) ** 2); near[:max(out[-1] - 8, 3)] = 9.0; k = int(near.argmin())      # the place on the line nearest to where the shoulder should be
        P = q[k::-1]; t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; L = float(t[-1]); L = L if L < 0.52 else 0.46      # longer: something held in the hand
        def at(u): return np.array([np.interp(u, t, P[:, i]) for i in range(3)])
        sh, hand = at(0.0), at(0.98 * L); chord = hand - sh; u = np.linspace(0.38, 0.62, 13)
        off = [np.linalg.norm(np.cross(at(v * L) - sh, chord)) / max(np.linalg.norm(chord), 1e-9) for v in u]
        return make(sh, at(float(u[int(np.argmax(off))]) * L) if max(off) > 0.02 else at(0.5 * L), hand, followed=float(np.clip((sticks - 0.08) / 0.15, 0, 1)))
    def lay(hand, sgn, dep):
        """from the shoulder to the end of something, the elbow where the flesh is thickest near the middle"""
        sh = np.array([mid + sgn * half, dep, zs]); d = hand - sh; L = float(np.linalg.norm(d))
        if not 0.24 < L < 0.60: return None
        h = sh + d * (1 - 0.02 / L); best = None
        for t in (0.42, 0.47, 0.52):
            for o in np.linspace(-0.09, 0.09, 7):
                for q in np.linspace(-0.09, 0.09, 7):
                    e = sh + (h - sh) * t + np.array([o, q, 0.0]); deep = body.deep(line_of(sh, e, h)); v = float(np.minimum(deep, 5).mean()) - 25.0 * (o * o + q * q) - 6.0 * float((deep == 0).mean())
                    if best is None or v > best[0]: best = (v, e)
        return make(sh, best[1], h, laid=True)
    q = [(own(w), k) for w, k in ways]; out = {}; pts = {}
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        cand = [found[side]] if side in found else []
        if not stubby: cand += [follow(p, sgn, k * half, far) for p, far in q for k in (0.5, 0.7, 0.92)]
        if not posed and not stubby:
            dep = float(body.mid_depth(mid + half * sgn, zs)); cand += [lay(p[0], sgn, dep) for p, _ in q if (p[0][0] - mid) * sgn > 0.8 * half and 0.12 < p[0][2] < 1.02 and p[0][1] > -0.16]
        cand = [(score(a, sgn), i, a) for i, a in enumerate(cand) if a is not None]
        if cand and max(cand)[0] > -0.35: v, _, out[side] = max(cand); pts[side] = v
    for side, o, sgn in (("L", "R", 1.0), ("R", "L", -1.0)):
        if posed or o not in out or out[o].get("mirrored"): continue
        a = out[o]; m = own(np.array([a["shoulder"], a["elbow"], a["tip"]])) * np.array([-1.0, 1.0, 1.0]); a = dict(make(*m, mirrored=True), thick=a["thick"]); v = score(a, sgn)
        short = side in out and out[side]["length"] < 0.8 * a["length"]                       # a plate on the shoulder, not an arm
        if v > pts.get(side, -0.35) + (0.0 if side not in out else -0.35 if short else 0.12): out[side] = a; pts[side] = v
    return out


def hanging_angle(body, arm, sgn):
    """How far from the vertical an arm that is held out must stay when it is let down, so
    that it does not sink into the trunk, the armour or the skirt below it (degrees)."""
    sh = (np.asarray(arm["shoulder"], float) - np.array([*body.ctr, body.z0])) / body.H
    x0 = float(sh[:2] @ body.L[:2]) * sgn; z0 = float(sh[2])
    t = np.linspace(0.35, 1.0, 8) * arm["length"]
    zs = np.linspace(max(z0 - arm["length"] - 0.02, 0.05), z0, 22)
    w = slab_profile(body.q, zs)[:, 1] * 0.5
    good = ~np.isnan(w)
    if good.sum() < 3: return 14.0
    half = min(0.5 * arm["thick"], 0.07)
    for a in range(10, 48, 3):
        x = x0 + t * np.sin(np.radians(a)); z = z0 - t * np.cos(np.radians(a))
        if (x >= np.interp(z, zs[good], w[good]) + 0.75 * half).all(): return float(a)
    return 47.0


def _trace(body, D, far, sgn, trunk, hip, neck, shortest=0.11):
    s = body.s
    tip = np.unravel_index(int(np.argmax(far)), far.shape)
    dims = np.array(D.shape)
    # walk back towards the chest, always to the neighbour that lies nearest to it
    path = [np.array(tip)]
    while D[tuple(path[-1])] > 0 and len(path) < 900:
        c = path[-1]; best = None
        for o in _STEPS:
            n = c + o
            if (n < 0).any() or (n >= dims).any(): continue
            d = D[tuple(n)]
            if best is None or d < best[0]: best = (d, n)
        if best is None or best[0] >= D[tuple(c)]: break
        path.append(best[1])
    if len(path) * s < shortest: return None
    # the arm's cross-section at every step: the cells at the same distance that hang together
    pts, size, wide = [], [], []
    fin = np.isfinite(D)
    for c in path[::2]:
        d = D[tuple(c)]
        r = max(4, int(0.16 / s))
        lo = np.maximum(c - r, 0); hi = np.minimum(c + r + 1, dims)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        band = fin[box] & (np.abs(np.where(fin[box], D[box], 1e9) - d) < 1.0)
        lab = components(band); k = lab[tuple(c - lo)]
        cells = np.argwhere(lab == k) + lo if k else c[None]
        q = body.cell_pos(cells)
        pts.append(q.mean(0)); size.append(len(cells)); wide.append(float(np.ptp(q, 0).max()))
    pts = np.array(pts); size = np.array(size, float); wide = np.array(wide)
    # shoulder: the first place, coming from the hand, that lies in the trunk or suddenly gets much wider
    inside = pts[:, 0] * sgn < 1.02 * trunk
    end = int(np.argmax(inside)) if inside.any() else len(pts) - 1
    step = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for i in range(3, end):
        if step[i] < 0.9 * shortest: continue
        med = float(np.median(size[max(0, i - 8):i]))
        if size[i] > 3.2 * max(med, 6.0) and pts[i, 0] * sgn < trunk + 0.09: end = i; break
    # from the chest the way first climbs to the shoulder and then goes down a hanging arm: the
    # joint is at the top of that climb
    if end >= 6:
        k = end - int(np.argmax(pts[end // 2:end + 1, 2][::-1]))
        if pts[k, 2] > pts[end, 2] + 0.035: end = k
    if end < 3: return None
    length = float(step[end])
    # longer than any arm: the rest is something held in the hand
    first = 0
    if length > 0.52: first = int(np.searchsorted(step, length - 0.46)); length = float(step[end] - step[first])
    if length < shortest: return None
    seg = slice(first, end + 1)
    P, st = pts[seg][::-1], step[seg]
    st = (st[-1] - st)[::-1]                                  # 0 at the shoulder, grows towards the hand
    thick = float(np.median(wide[seg]))
    # cloth and wings are sheets, an arm is a tube
    if thick > max(0.70 * length, 0.17) or thick > 0.32: return None
    def at(t): return np.array([np.interp(t, st, P[:, k]) for k in range(3)])
    sh, el, hand = at(0.02 * length), at(0.5 * length), at(0.97 * length)
    # an arm springs from the upper half of the trunk
    if sh[2] < hip + 0.30 * (neck - hip): return None       # sure_arms() looks closer
    # the elbow is where the arm bends most, if it bends
    chord = hand - sh
    best = max(np.linspace(0.36, 0.62, 9), key=lambda t: np.linalg.norm(np.cross(at(t * length) - sh, chord)))
    if np.linalg.norm(np.cross(at(best * length) - sh, chord)) / max(np.linalg.norm(chord), 1e-9) > 0.02: el = at(best * length)
    up_dir = el - sh
    angle = float(np.degrees(np.arccos(np.clip(-up_dir[2] / max(np.linalg.norm(up_dir), 1e-9), -1, 1))))
    sh = sh.copy()
    # cloth that hangs from the arm hides where it meets the trunk: go on along the arm up to there
    gap = sh[0] * sgn - trunk
    if gap > 0.05:
        d = at(0.4 * length) - hand; d /= max(np.linalg.norm(d), 1e-9)
        if d[0] * sgn < -0.3: sh = sh + d * min(gap / (-d[0] * sgn), 0.5 - 0.5 * length if length < 1 else 0.0); el = 0.5 * (sh + hand)
    # the joint sits a little inside the trunk
    sh[0] -= sgn * min(0.25 * trunk, 0.03)
    return dict(shoulder=body.world(sh), elbow=body.world(el), tip=body.world(hand), angle=angle, length=length, thick=thick)
