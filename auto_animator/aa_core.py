"""Auto Animator core: shape analysis + skeleton fitting (pure numpy, no bpy).

Coordinates: Z up (Blender). A model is described by a point sample P (n x 3).
analyze() returns a rig description:
  {"cls": str, "F": [x,y,z], "L": [...], "U": [...],
   "bones": [[name, head, tail, parent, group], ...],
   "anims": [...], "notes": [...]}
"""
import math
import numpy as np

try: from . import aa_names, aa_limbs, aa_body, aa_legs, aa_kind
except ImportError: import aa_names, aa_limbs, aa_body, aa_legs, aa_kind

classify_name = aa_names.classify_name

# ----------------------------------------------------------------------------- classes
CLASSES = ["humanoid", "quadruped", "bird", "winged", "flyer", "serpent", "fish",
           "multileg", "blob", "prop"]

ANIMS = {
    "humanoid":  ["Idle", "Walk", "Wave"],
    "quadruped": ["Idle", "Walk"],
    "bird":      ["Idle", "Walk"],
    "winged":    ["Idle", "WingFlap", "Walk"],
    "flyer":     ["Hover"],
    "serpent":   ["Idle", "Slither"],
    "fish":      ["Idle", "Swim"],
    "multileg":  ["Idle", "Walk"],
    "blob":      ["Idle", "Bounce"],
    "prop":      ["Idle"],
}

# ----------------------------------------------------------------------------- helpers
def _unit(v):
    v = np.asarray(v, float); n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


try:
    from scipy import ndimage as _ndi
except Exception:
    _ndi = None


def _label(occ):
    """8-connected component labelling of a small 2D bool grid."""
    if _ndi is not None:
        lab, n = _ndi.label(occ, structure=np.ones((3, 3), int))
        return lab.astype(np.int32), int(n)
    lab = np.zeros(occ.shape, np.int32); cur = 0
    Hh, Ww = occ.shape
    for i, j in np.argwhere(occ):
        if lab[i, j]: continue
        cur += 1; lab[i, j] = cur; st = [(i, j)]
        while st:
            a, b = st.pop()
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < Hh and 0 <= y < Ww and occ[x, y] and not lab[x, y]:
                        lab[x, y] = cur; st.append((x, y))
    return lab, cur


def _dilate(m, r=1):
    out = m.copy()
    for _ in range(r):
        o = out.copy()
        o[1:, :] |= out[:-1, :]; o[:-1, :] |= out[1:, :]
        o[:, 1:] |= out[:, :-1]; o[:, :-1] |= out[:, 1:]
        out = o
    return out


class Grid2D:
    """Fixed raster over the horizontal plane so slabs can be compared."""
    def __init__(self, XY, cell):
        self.o = XY.min(0) - 2 * cell; self.c = cell
        self.shape = tuple((np.ceil((XY.max(0) - self.o) / cell).astype(int) + 3).tolist())

    def comps(self, XY, min_pts=8, dil=1):
        if len(XY) == 0: return []
        ij = np.floor((XY - self.o) / self.c).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, self.shape[0] - 1); ij[:, 1] = np.clip(ij[:, 1], 0, self.shape[1] - 1)
        occ = np.zeros(self.shape, bool); occ[ij[:, 0], ij[:, 1]] = True
        occ = _dilate(occ, dil)
        lab, n = _label(occ)
        pl = lab[ij[:, 0], ij[:, 1]]
        out = []
        for k in range(1, n + 1):
            sel = pl == k
            if sel.sum() < min_pts: continue
            mask = lab == k
            out.append(dict(mask=mask, n=int(sel.sum()), idx=np.nonzero(sel)[0],
                            c=XY[sel].mean(0), area=int(mask.sum())))
        return out


def _closest_on_segments(P, segs):
    """distance from each point to each segment; segs: (B,2,3) -> (n,B)."""
    A = segs[:, 0][None]; Bv = (segs[:, 1] - segs[:, 0])[None]
    L2 = np.maximum((Bv ** 2).sum(-1), 1e-12)
    t = np.clip(((P[:, None] - A) * Bv).sum(-1) / L2, 0, 1)
    Q = A + t[..., None] * Bv
    return np.sqrt(((P[:, None] - Q) ** 2).sum(-1))


# ----------------------------------------------------------------------------- legs
def find_legs(P, z0, H, grid, n_slabs=70, ground=0.035, area_stop=True, track_dil=1):
    """Track ground-contact components upward until they merge into the body.
    Returns list of legs: dict(path=[(z, xy), ...], top=z, foot=comp)."""
    XY = P[:, :2]; Z = P[:, 2]
    g = Z < z0 + ground * H
    feet = grid.comps(XY[g], min_pts=10)
    if not feet: return []
    dz = H / n_slabs
    legs = []
    for f in feet:
        pts = XY[g][f["idx"]]
        legs.append(dict(mask=f["mask"], area0=max(f["area"], 1), area=max(f["area"], 1), path=[(z0, f["c"])],
                         top=None, alive=True, foot=f, foot_pts=pts, ext=np.ptp(pts, 0), part_of=None,
                         zmin=float(Z[g][f["idx"]].min())))
    z = z0 + ground * H
    while z < z0 + 0.8 * H and any(l["alive"] for l in legs):
        s = (Z >= z) & (Z < z + dz * 1.5)
        cs = grid.comps(XY[s], min_pts=4)
        live = [l for l in legs if l["alive"]]
        hits = {id(l): [c for c in cs if (c["mask"] & _dilate(l["mask"], track_dil)).any()] for l in live}
        pick = {id(l): (max(hits[id(l)], key=lambda c: c["n"]) if hits[id(l)] else None) for l in live}
        # a small contact that runs into a bigger one while that one is still just a foot
        # (a claw tip into its paw, a toe into its foot) is a part of it, not a leg of its own
        for l in live:
            c = pick[id(l)]
            if c is None: continue
            others = [o for o in live if o is not l and any(cc is c for cc in hits[id(o)])]
            if not others: continue
            big = max(others, key=lambda o: o["area"])
            med = max(float(np.median(([big["area0"]] + big.get("areas", []))[-6:])), 4)
            still_a_foot = c["area"] <= (3.0 if area_stop else 12.0) * med      # the big one goes on as a leg
            if l["area"] < 0.45 * big["area"] and l["area0"] < 0.45 * big["area0"] and still_a_foot:
                l["part_of"] = big
        for l in live:
            if l["part_of"] is not None:
                l["alive"] = False; l["top"] = z; continue
            c = pick[id(l)]
            if c is None:
                l["alive"] = False; l["top"] = z; continue
            shared = [o for o in live if o is not l and o["part_of"] is None and any(cc is c for cc in hits[id(o)])]
            recent = ([l["area0"]] + l.get("areas", []))[-6:]
            med = float(np.median(recent))
            if shared or (area_stop and c["area"] > 3.0 * max(med, 4)) or c["area"] > 12 * max(med, 4):
                l["alive"] = False; l["top"] = z; continue
            l["mask"] = c["mask"]; l["area"] = c["area"]; l.setdefault("areas", []).append(c["area"])
            l["path"].append((z + dz * 0.75, c["c"]))
        z += dz
    for l in legs:
        if l["top"] is None: l["top"] = z
    # the foot print of a paw includes its claws
    for l in legs:
        b = l["part_of"]
        while b is not None and b["part_of"] is not None: b = b["part_of"]
        if b is not None: b["foot_pts"] = np.concatenate([b["foot_pts"], l["foot_pts"]])
    # drop things that are not legs (very short, or long flat ground contacts like tails/robes)
    out = []
    for l in legs:
        if l["part_of"] is not None: continue
        h = l["top"] - z0
        flat = max(l["ext"]) > 0.35 * H and h < 0.12 * H
        if h >= 0.05 * H and not flat:
            out.append(l)
    return out


def _elong(pts):
    """how stretched a foot print is (1 = round)"""
    q = pts - pts.mean(0)
    w = np.linalg.eigvalsh(q.T @ q / max(len(q), 1))
    return float(np.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12)))


def pick_legs(legs, want, H, extra=None):
    """More ground contacts than the animal has legs (a tail tip or a wing tip also rests
    on the ground): keep the `want` that look like a set of feet - compact prints of
    similar size that reach the body at a similar height. `extra(legs)` may add to the
    cost of a set."""
    if len(legs) <= want: return legs, []
    from itertools import combinations
    el = [max(0.0, _elong(l["foot_pts"]) - 1.6) for l in legs]
    la = [math.log(max(l["area0"], 1)) for l in legs]
    tp = [l["top"] / H for l in legs]
    best = None
    for sub in combinations(range(len(legs)), want):
        a = np.array([la[i] for i in sub]); t = np.array([tp[i] for i in sub])
        cost = float(a.std() + 4.0 * t.std() + sum(el[i] for i in sub) - 0.15 * a.mean())
        if extra is not None: cost += float(extra([legs[i] for i in sub]))
        if best is None or cost < best[0]: best = (cost, sub)
    keep = [legs[i] for i in best[1]]
    return keep, [l for l in legs if not any(l is k for k in keep)]


NEED_LEGS = {"quadruped": 4, "multileg": 4, "bird": 2, "winged": 2}      # legs needed to walk


def _feet_check(P, legs, z0):
    """-> (how far the middle of the feet lies from the middle of the body, as a share of
    the body's length; shortest leg / longest leg; how far apart the feet are along the
    body, as a share of its length)"""
    XY = P[:, :2]; com = XY.mean(0); c = XY - com
    w, v = np.linalg.eigh(c.T @ c); ax = v[:, -1]
    length = max(np.ptp(np.quantile(c @ ax, [0.02, 0.98])), 1e-9)
    feet = np.array([l["path"][0][1] for l in legs])
    off = abs(float((feet.mean(0) - com) @ ax)) / length
    tops = np.array([l["top"] - z0 for l in legs])
    return off, float(tops.min() / max(tops.max(), 1e-9)), float(np.ptp(feet @ ax)) / length


def choose_legs(P, z0, H, grid, cls, legs, notes, want_n=None):
    """The legs of a walking animal, from the ground contacts `legs` of the first look
    (what touches the ground at the very bottom of the model). That look fails when the
    lowest point is not a foot (the tip of a long tail hangs lower than the feet), when
    the feet end at different heights, or when a thin leg is lost on the way up. Then
    thicker slices of the bottom are tried, the thinnest that works first.
    -> (legs, contacts left out)"""
    need = min(NEED_LEGS.get(cls, 2), want_n) if want_n else NEED_LEGS.get(cls, 2)

    def prepare(legs, again=False):
        legs = [l for l in legs if l["top"] - z0 < 0.75 * H]
        if again:
            # not legs: toes and feather tips (too short), a tail lying along the ground (runs
            # further sideways than it rises)
            legs = [l for l in legs if l["top"] - l["zmin"] >= 0.06 * H
                    and np.linalg.norm(l["path"][-1][1] - l["path"][0][1]) <= 1.5 * (l["top"] - l["zmin"])]
        # want_n: the number of legs was given by hand (a dragon that stands on two legs and rests its tail on the ground)
        want = want_n or {"quadruped": 4, "bird": 2}.get(cls) or (4 if cls == "winged" and len(legs) > 4 else None)
        dropped = []
        if want and len(legs) > want:
            def extra(sub):
                # feet belong under the middle of the body, at one level; a pair stands side by side
                off, _, apart = _feet_check(P, sub, z0)
                level = float(np.std([l["zmin"] for l in sub])) / H
                return 3.0 * off + 15.0 * level + (4.0 * apart if want == 2 else 0.0)
            legs, dropped = pick_legs(legs, want, H, extra if (again or want_n) else None)
        return legs, dropped

    def good(legs):
        if len(legs) < need: return False
        off, ratio, _ = _feet_check(P, legs, z0)
        return off < 0.35 and ratio >= 0.2

    if cls == "multileg":                 # thin slanted legs drift sideways as they rise
        more = find_legs(P, z0, H, grid, track_dil=3)
        if len(more) > len(legs): legs = more
    first, dropped = prepare(legs)
    if good(first): return first, dropped
    best = None
    for ground in (0.06, 0.09, 0.12, 0.16):
        cand, drop = prepare(find_legs(P, z0, H, grid, ground=ground, track_dil=3 if cls == "multileg" else 1), again=True)
        if not good(cand): continue
        if best is None or (cls == "multileg" and len(cand) > len(best[0])): best = (cand, drop, ground)
        if cls != "multileg": break
    if best is None:
        if len(first) >= need and _feet_check(P, first, z0)[0] >= 0.35:
            notes.append("what touches the ground lies at one end of the body (a tail?): not taken as legs")
            return [], dropped + first
        return first, dropped
    legs, dropped, ground = best
    for l in legs: l["floor"] = l["zmin"]
    notes.append(f"legs found in the lowest {ground:.0%} of the height (the very bottom was not the feet)")
    return legs, dropped


def _path_at(path, zq):
    zs = np.array([p[0] for p in path]); xy = np.array([p[1] for p in path])
    if zq <= zs[0]: return xy[0]
    if zq >= zs[-1]: return xy[-1]
    return np.array([np.interp(zq, zs, xy[:, 0]), np.interp(zq, zs, xy[:, 1])])


# ----------------------------------------------------------------------------- facing
# Models made from a picture keep the picture's point of view: its camera looks at the
# model from +X, so a character that looks out of its picture faces +X, one drawn in
# profile faces -Y (picture left) or +Y. Nobody is drawn from behind.
CAMERA = np.array([1.0, 0.0, 0.0])


def toward_camera(F):
    """of F and -F the one that does not look away from the picture's camera"""
    F = _unit([F[0], F[1], 0])
    c = float(F @ CAMERA)
    if c < -0.35: return -F
    if abs(c) <= 0.35 and F[1] > 0: return -F          # in profile: more often drawn facing picture left
    return F


def habit(F):
    """what a front would be by habit: models made from a picture look along +X, those of the glTF standard along -Y"""
    return 0.8 * float(np.clip(F[0] - F[1], -1, 1))


def mirror_axis(P, n=3000, cell_frac=0.03, seed=4):
    """Horizontal direction of the plane that mirrors the body onto itself (left = right),
    or None for a body with no clear mirror plane (a ball, a pot seen from above)."""
    XY = P[:, :2]; c = (XY.min(0) + XY.max(0)) / 2
    size = max(float(np.ptp(XY, 0).max()), float(np.ptp(P[:, 2])), 1e-6)
    cell = cell_frac * size
    lo = np.array([XY[:, 0].min(), XY[:, 1].min(), P[:, 2].min()]) - 2 * cell
    shape = np.ceil((np.array([XY[:, 0].max(), XY[:, 1].max(), P[:, 2].max()]) - lo) / cell).astype(int) + 3
    occ = np.zeros(shape, bool)
    ijk = np.floor((P - lo) / cell).astype(int); occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    for ax in range(3):                                   # one cell of slack
        o = occ.copy(); a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(1, None); b[ax] = slice(None, -1); a, b = tuple(a), tuple(b)
        o[a] |= occ[b]; o[b] |= occ[a]; occ = o
    Q = P[np.random.default_rng(seed).choice(len(P), min(n, len(P)), replace=False)]
    best = []
    for deg in range(0, 180, 5):
        d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        nrm = np.array([-d[1], d[0]])
        R = Q.copy(); R[:, :2] = Q[:, :2] - 2 * ((Q[:, :2] - c) @ nrm)[:, None] * nrm[None]
        ijk = np.floor((R - lo) / cell).astype(int)
        ok = ((ijk >= 0) & (ijk < shape)).all(1)
        hit = np.zeros(len(R), bool); hit[ok] = occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        best.append((float(hit.mean()), deg))
    sc = np.array([b[0] for b in best])
    k = int(sc.argmax())
    if sc[k] < 0.80 or sc[k] - np.median(sc) < 0.06: return None
    deg = best[k][1]
    return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])


def mirror_turn(P, F, span=60, step=2, n=6000, cell_frac=0.02, seed=4):
    """A facing found from feet, from the body's long axis or from the picture's camera can
    be off by a good part of a quarter turn (a hen drawn three-quarter, a beetle on a
    slant). The body itself says where straight ahead is: its left half mirrors its right.
    -> degrees to turn F (anticlockwise seen from above) onto the mirror plane, or None
    when the body has no clear mirror plane near F or F is already within 15 degrees."""
    XY = P[:, :2]
    size = max(float(np.ptp(XY, 0).max()), float(np.ptp(P[:, 2])), 1e-6); cell = cell_frac * size
    lo = np.array([XY[:, 0].min(), XY[:, 1].min(), P[:, 2].min()]) - 3 * cell
    shape = np.ceil((np.array([XY[:, 0].max(), XY[:, 1].max(), P[:, 2].max()]) - lo) / cell).astype(int) + 6
    occ = np.zeros(shape, bool)
    ijk = np.floor((P - lo) / cell).astype(int); occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    for ax in range(3):                                   # one cell of slack
        o = occ.copy(); a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(1, None); b[ax] = slice(None, -1); a, b = tuple(a), tuple(b)
        o[a] |= occ[b]; o[b] |= occ[a]; occ = o
    Q = P[np.random.default_rng(seed).choice(len(P), min(n, len(P)), replace=False)]
    c = XY.mean(0); a0 = math.atan2(F[1], F[0]); degs = list(range(-span, span + 1, step)); sc = []
    for deg in degs:
        a = a0 + math.radians(deg); nrm = np.array([-math.sin(a), math.cos(a)])
        best = 0.0
        for off in np.linspace(-0.06, 0.06, 7) * size:   # the plane need not pass through the middle
            R = Q.copy(); R[:, :2] = Q[:, :2] - 2 * ((Q[:, :2] - c) @ nrm - off)[:, None] * nrm[None]
            q = np.floor((R - lo) / cell).astype(int)
            ok = ((q >= 0) & (q < shape)).all(1)
            hit = np.zeros(len(R), bool); hit[ok] = occ[q[ok, 0], q[ok, 1], q[ok, 2]]
            best = max(best, float(hit.mean()))
        sc.append(best)
    sc = np.array(sc); k = int(sc.argmax()); turn = degs[k]
    side = [sc[i] for i in range(len(degs)) if abs(abs(degs[i] - turn) - 20) < 1]
    sharp = float(sc[k] - np.mean(side)) if side else 0.0
    if abs(turn) < 15 or sc[k] < 0.80 or sc[k] - sc[degs.index(0)] < 0.10 or sharp < 0.15: return None
    return turn


# ----------------------------------------------------------------------------- two legs
def _wide_as_a_person(P, legs, z0, H):
    """A body on two feet: a person is widest across the feet (shoulders and arms), a bird
    is longest from the beak to the tail."""
    a, b = (l["path"][0][1] for l in legs[:2])
    lat = _unit([*(a - b), 0])[:2]; fwd = np.array([-lat[1], lat[0]])
    q = P[(P[:, 2] > z0 + 0.35 * H) & (P[:, 2] < z0 + 0.72 * H), :2]
    if len(q) < 50: return False
    ext = [np.ptp(np.quantile(q @ d, [0.02, 0.98])) for d in (lat, fwd)]
    return bool(ext[0] >= 0.95 * ext[1])


def _stands_up(P, legs, z0, H):
    """an upright body whose two feet stand side by side under it"""
    ext = np.ptp(np.quantile(P[:, :2], [0.01, 0.99], axis=0), 0)
    feet = np.array([l["path"][0][1] for l in legs[:2]])
    off = np.linalg.norm(feet.mean(0) - P[:, :2].mean(0))
    return bool(H > 1.05 * ext.max() and off < 0.15 * H and _wide_as_a_person(P, legs, z0, H))


# ----------------------------------------------------------------------------- main
def find_kind(P, N, name, folder):
    """What a model is: its name says it, or its shape where the name says nothing. A name that means a thing is
    not believed when the shape is clearly that of a person (a boy in a file called "field"). -> (class, note)"""
    hint = classify_name(name, folder)
    if hint is not None and (hint not in ("prop", "blob") or aa_names.figure(name)): return hint, f"name-class={hint}"
    try: kind, sure, seen = aa_kind.look(P, N)
    except Exception as e: return hint or "prop", f"name-class={hint}, shape not read ({e})"
    if hint is None: return kind, f"name-class=None: by its shape a {kind} ({sure:.0%} sure)"
    if kind == "humanoid" and sure > 0.99: return kind, f"name-class={hint}, but it has the shape of a person"
    return hint, f"name-class={hint}"


def _apart(a, b):
    """how far two readings of one body differ: the joint that has moved most, as a share of its height"""
    x, y = ({bone[0]: np.asarray(bone[1], float) for bone in r["bones"]} for r in (a, b))
    return max(float(np.linalg.norm(x[n] - y[n])) for n in x) / a["H"] if set(x) == set(y) and a["cls"] == b["cls"] else 1.0


def analyze(P, name="", cls=None, flip=False, heading=None, folder="", neck=None, legs=None, normals=None):
    """Read the body from points P that cover its surface (normals: their directions). It is read twice, from
    different points; where the two readings disagree a third one decides."""
    P = np.asarray(P, float); given = bool(cls); note = ""
    if not given: cls, note = find_kind(P, normals, name, folder)
    def read(seed):
        n = min(120000, len(P) if seed == 1 else int(0.9 * len(P))); Q = P[np.random.default_rng(seed).choice(len(P), n, replace=False)] if n < len(P) else P
        r = _read(Q, name, cls, flip, heading, folder, neck, legs, given); r["notes"].insert(0, note or f"kind given: {cls}"); return r
    a = read(1)
    if a["cls"] not in ("humanoid", "quadruped", "bird", "winged", "multileg"): return a
    b = read(2); d = _apart(a, b)
    if d < 0.06: return a
    c = read(3); r = [a, b, c]; far = [sum(min(_apart(x, y), 0.3) for y in r if y is not x) for x in r]; best = r[int(np.argmin(far))]
    best["notes"].append(f"read three times: the first two differed by {d:.0%} of the height"); return best


def _read(P, name, cls, flip, heading, folder, neck, want_legs, given_cls):
    """one reading of the body; cls: its kind, or None"""
    notes = []
    z0, z1 = P[:, 2].min(), P[:, 2].max(); H = z1 - z0
    XY = P[:, :2]; span = np.ptp(XY, 0).max()
    grid = Grid2D(XY, cell=max(span, H) * 0.012)
    hint = classify_name(name, folder)
    legs = find_legs(P, z0, H, grid)
    nl = len(legs)
    notes.append(f"legs={nl}")
    if cls == "quadruped" and hint == "quadruped" and not given_cls and nl <= 2:
        two = legs if nl == 2 else find_legs(P, z0, H, Grid2D(XY, cell=H * 0.006), area_stop=False)      # finer: short legs close together
        if len(two) == 2 and _stands_up(P, two, z0, H): cls = "humanoid"
    if cls == "humanoid" and hint == "quadruped" and not given_cls:
        notes.append("an animal by its name, but it stands on two legs: treated as a person")
    if cls is None:
        ext = np.ptp(P, 0)
        if nl == 2 and (ext[2] > 1.3 * max(ext[0], ext[1]) or _wide_as_a_person(P, legs, z0, H)): cls = "humanoid"
        elif nl >= 6: cls = "multileg"
        elif nl >= 3: cls = "quadruped"
        elif nl == 2: cls = "bird"
        elif max(ext[0], ext[1]) > 2.2 * ext[2]: cls = "serpent"
        else: cls = "blob"
    U = np.array([0, 0, 1.0])
    rig = dict(cls=cls, bones=[], notes=notes, H=float(H), z0=float(z0))
    if cls == "humanoid":
        _humanoid(P, legs, z0, H, grid, rig, heading, neck)
    elif cls in ("quadruped", "bird", "winged", "multileg"):
        _legged(P, legs, z0, H, grid, rig, flip, heading, want_n=want_legs)
    elif cls in ("serpent", "fish"):
        _long_body(P, z0, H, rig, flip, heading)
    else:  # flyer, blob, prop
        _upright_chain(P, z0, H, grid, rig, heading)
    if heading is None:                       # a facing set by hand is left alone
        turn = mirror_turn(P, np.asarray(rig["F"], float))
        if turn is not None:
            a = math.atan2(rig["F"][1], rig["F"][0]) + math.radians(turn)
            r2 = _read(P, name, cls, False, [math.cos(a), math.sin(a), 0.0], folder, neck, want_legs, given_cls)
            r2["notes"].append(f"facing lined up with the body's mirror plane (turned {turn:+d} degrees)")
            return r2
    if cls in ("winged", "flyer"):
        _wings(P, rig)
    if cls == "winged" and not any(b[4] == "wing" for b in rig["bones"]):
        notes.append("no wings found")
    if aa_names.hops(name): rig["hops"] = True
    rig["anims"] = [a for a in ANIMS[rig["cls"]]
                    if not (a == "Wave" and not rig.get("can_wave", True))
                    and not (a in ("WingFlap", "Hover") and not any(b[4] == "wing" for b in rig["bones"]) and rig["cls"] == "winged")]
    for k in ("F", "L", "U"):
        rig[k] = np.asarray(rig.get(k, [0, 0, 0]), float).tolist()
    for k in ("can_walk", "can_wave"):
        if k in rig: rig[k] = bool(rig[k])
    rig["bones"] = [[b[0], np.asarray(b[1], float).tolist(), np.asarray(b[2], float).tolist(), b[3], b[4]]
                    for b in rig["bones"]]
    return rig


def _frame(F):
    U = np.array([0, 0, 1.0]); F = _unit([F[0], F[1], 0]); L = np.cross(U, F)
    return F, L, U


def _add(rig, name, h, t, parent, group):
    h = np.asarray(h, float); t = np.asarray(t, float)
    if np.linalg.norm(t - h) < 1e-4: t = h + np.array([0, 0, 1e-3])
    rig["bones"].append([name, h, t, parent, group])


def _chain(rig, prefix, pts, parent, group):
    prev = parent
    for i in range(len(pts) - 1):
        nm = f"{prefix}{i+1}"
        _add(rig, nm, pts[i], pts[i + 1], prev, group); prev = nm
    return prev


def _curve(P, origin, axis, t0, t1, n, zmin=None, sel=None):
    """centroid curve of slabs perpendicular to axis between t0..t1."""
    t = (P - origin) @ axis
    out = []
    for k in range(n + 1):
        tk = t0 + (t1 - t0) * k / n
        w = abs(t1 - t0) / n * 0.75
        m = np.abs(t - tk) < w
        if sel is not None: m &= sel
        if zmin is not None: m &= P[:, 2] > zmin
        if m.sum() < 5:
            out.append(None); continue
        c = P[m].mean(0); c = c + (tk - (c - origin) @ axis) * axis
        out.append(c)
    # fill gaps by interpolation
    idx = [i for i, c in enumerate(out) if c is not None]
    if not idx: return None
    for i in range(len(out)):
        if out[i] is None:
            j = min(idx, key=lambda j: abs(j - i)); out[i] = out[j] + (i - j) * (t1 - t0) / n * axis
    return np.array(out)


def _solid_depth(P, budget=110000):
    """solid voxel model of the body and, for every solid cell, how deep inside it lies"""
    try: from . import aa_skin
    except ImportError: import aa_skin
    g = aa_skin.voxelize(np.asarray(P, np.float32), budget)
    cur = g["solid"].copy(); depth = np.zeros(cur.shape, np.int16); k = 0
    while cur.any() and k < 80:
        k += 1; depth[cur] = k
        nxt = cur.copy()
        nxt[1:] &= cur[:-1]; nxt[:-1] &= cur[1:]
        nxt[:, 1:] &= cur[:, :-1]; nxt[:, :-1] &= cur[:, 1:]
        nxt[:, :, 1:] &= cur[:, :, :-1]; nxt[:, :, :-1] &= cur[:, :, 1:]
        cur = nxt
    idx = np.argwhere(depth > 0)
    return g["origin"] + (idx + 0.5) * g["s"], depth[depth > 0]


def _core_curve(cells, depth, origin, axis, t0, t1, n, zlow):
    """Line through the deepest part of the trunk, slab by slab. Thin things that stand
    on the body or hang over it (spikes, lanterns, wings, a raised tail) are shallow and
    do not pull it, unlike the plain mean of the surface points."""
    t = (cells - origin) @ axis
    out = []
    for k in range(n + 1):
        tk = t0 + (t1 - t0) * k / n
        m = (np.abs(t - tk) < abs(t1 - t0) / n * 0.75) & (cells[:, 2] > zlow)
        if m.sum() < 8:
            out.append(None); continue
        dm = depth[m]
        c = cells[m][dm >= max(2, 0.7 * dm.max())]
        if len(c) < 3:
            out.append(None); continue
        c = c.mean(0)
        out.append(c + (tk - (c - origin) @ axis) * axis)
    return out


# ----------------------------------------------------------------------------- humanoid
def _humanoid(P, legs, z0, H, grid, rig, heading, neck=None):
    notes = rig["notes"]
    fine = Grid2D(P[:, :2], cell=H * 0.006)                # finer raster so close boots stay apart
    legs2 = find_legs(P, z0, H, fine, area_stop=False)     # people: legs end where they meet
    if len(legs2) >= 2: legs = legs2
    if len(legs) > 2:
        # pick the two contacts that look like a matching pair of feet (not a staff or cane)
        best = None
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                a, b = legs[i], legs[j]
                cost = abs(a["area0"] - b["area0"]) / max(a["area0"], b["area0"]) + abs(a["top"] - b["top"]) / H
                if best is None or cost < best[0]: best = (cost, [a, b])
        legs = best[1]
        notes.append("picked the matching pair of feet")
    legs = sorted(legs, key=lambda l: -len(l["path"]))[:2]
    inside = reach = two = first = None                     # the legs once more, seen from the inside: in any pose, up to the hip joints
    try:
        inside = aa_body.Inside(P, z0, H); reach = aa_body.Reach(inside); two = aa_legs.pair(reach)
        if two is not None: first = aa_legs.fit(reach, two)
    except Exception as e: notes.append(f"legs from the inside not tried ({e})"); two = None
    posed = bool(two is not None and two["posed"])
    if heading is not None:
        F = _unit(heading)
    elif posed and first["F"] is not None and first["sure"] > 0.4:
        F = first["F"]; notes.append("caught in the middle of a movement: front from the bend of the knees and the toes")
    elif len(legs) == 2 or two is not None:
        d = legs[0]["path"][0][1] - legs[1]["path"][0][1] if len(legs) == 2 else np.subtract(*(reach.ends[i]["at"][:2] for i in two["ends"]))
        lat = _unit([d[0], d[1], 0]); F = np.cross([0, 0, 1.0], lat); votes = habit(F); clip = lambda x, most: float(np.clip(x, -most, most))      # across the feet; which way is ahead?
        if two is not None:                     # the feet reach out in front of the legs, knees bend and toes point forwards
            for i, w in zip(two["ends"], two["ways"]):
                v = aa_legs.print_ahead(P, inside, reach.ends[i]["at"], w, 0.0)
                if v is not None: votes += clip(float(v @ F[:2]) / 0.03, 1.2)
            if first["F"] is not None: votes += clip(0.8 * first["sure"], 1.5) * float(F @ first["F"])
        elif len(legs) == 2: votes += clip(sum(((l["foot_pts"] - _path_at(l["path"], z0 + 0.07 * H)) @ F[:2]).mean() for l in legs) / (0.02 * H), 2.0)
        if inside is not None:                  # a snout or a chin sticks out in front, a tail behind
            c = first["pelvis"] if two is not None else np.array([*P[:, :2].mean(0), z0]); q = (P[P[:, 2] > z0 + 0.66 * H] - c) @ F; votes += clip((np.quantile(q, 0.995) + np.quantile(q, 0.005)) / (0.15 * H), 0.3)
            tail = aa_legs.tail_of(reach, two["ends"] if two is not None else (), c, F, H)
            if tail is not None: votes -= clip(tail / 0.10, 1.0)
        if votes < 0: F = -F
        notes.append(f"front from feet, knees and head ({abs(votes):.1f})")
    else:
        m = mirror_axis(P)
        F = toward_camera(m) if m is not None else CAMERA.copy()
        notes.append("facing from the body's mirror plane" if m is not None else "facing the picture's camera")
    F, L, U = _frame(F)
    rig.update(F=F, L=L, U=U)
    ctr = P[:, :2].mean(0)
    # hip height: the joints of the legs from the inside, or where the legs merge (clamped to human-ish proportions)
    tops = [l["top"] for l in legs]; crotch = 0.0
    if two is not None:
        hip_z = float(first["pelvis"][2]); can_walk = True; crotch = float(inside.height(first["crotch"]))
    else:
        hip_z = float(np.clip(min(tops) if len(legs) == 2 else z0 + 0.45 * H, z0 + 0.32 * H, z0 + 0.56 * H))
        can_walk = len(legs) == 2 and min(tops) - z0 > 0.18 * H
        if len(legs) == 2: crotch = (min(tops) - z0) / H
    rig["can_walk"] = can_walk
    if posed: rig["posed"] = True
    if not can_walk: notes.append("legs hidden (robe/dress): no walk")
    # torso centre line from the central component of horizontal slabs
    def slab_center(z, w=0.02, near=None):
        m = np.abs(P[:, 2] - z) < w * H
        if m.sum() < 5: return np.array([ctr[0], ctr[1], z])
        cs = grid.comps(P[m, :2], min_pts=5)
        if not cs: return np.array([ctr[0], ctr[1], z])
        if near is not None:                    # shoulder plates and raised hands may hold more points than the neck
            big = max(c["n"] for c in cs)
            c = min([c for c in cs if c["n"] >= 0.06 * big], key=lambda c: np.linalg.norm(c["c"] - near))
            return np.array([c["c"][0], c["c"][1], z])
        c = min(cs, key=lambda c: np.linalg.norm(c["c"] - ctr) - 0.002 * c["n"])
        return np.array([c["c"][0], c["c"][1], z])
    shoulder_z = z0 + 0.74 * H
    neck_z = z0 + 0.78 * H
    # neck = narrowest central slab width in 0.60..0.92 H. A neck carries a head: somewhere
    # above it the body is clearly bigger again. The crown of a tall hat has nothing bigger
    # above it, so it is not taken for the neck.
    widths = []; above = []
    for frac in list(np.linspace(0.60, 0.92, 33)) + list(np.linspace(0.93, 0.98, 6)):
        z = z0 + frac * H
        m = np.abs(P[:, 2] - z) < 0.008 * H
        if m.sum() < 5: continue
        c = slab_center(z)
        q = P[m]; q = q[np.linalg.norm(q[:, :2] - c[:2], axis=1) < 0.25 * H]
        if len(q) < 5: continue
        size = np.ptp(q @ L) * np.ptp(q @ F)
        above.append((z, size))
        if frac <= 0.9201: widths.append((np.ptp(q @ L), z, size))
    if neck:                                # set by hand: a share of the height
        neck_z = z0 + float(neck) * H; shoulder_z = neck_z - 0.05 * H
    elif widths:
        wz = sorted(widths)[0]
        carries = [w for w in widths if max([a[1] for a in above if a[0] > w[1]], default=0) >= 1.2 * w[2]]
        if carries and not any(w is wz for w in carries):
            wz = sorted(carries)[0]
            notes.append("the narrowest part was a hat: neck placed under the head")
        neck_z = wz[1]; shoulder_z = neck_z - 0.05 * H
    # the neck and the arms once more, from the inside of the body
    drop = {}; head_mid = None; body = None
    try:
        body = aa_limbs.Body(P, F, L, ctr, z0, H)
        given = neck
        nk, big_head = (float(neck), False) if given else aa_limbs.neck_height(body, (neck_z - z0) / H, crotch)
        if nk is None: nk = 0.84; notes.append("no neck to be seen: put at the usual height")
        elif abs(nk * H + z0 - neck_z) > 0.02 * H: notes.append(f"neck moved from {(neck_z - z0) / H:.2f} to {nk:.2f} of the height")
        at = aa_legs.neck_on(first["above"]) if two is not None and not given and not big_head else None      # the same, on the middle line of the body
        if at is not None:
            z = float(inside.height(at[0]))
            if (at[1] and abs(z - nk) > 0.02) or z < nk - 0.025: notes.append(f"neck on the middle line of the body: {z:.2f} instead of {nk:.2f} of the height"); nk = z
            else: at = None
        neck_z = z0 + nk * H; shoulder_z = neck_z - (0.05 if not big_head else 0.04) * H
        if big_head: rig["big_head"] = True
        if big_head and two is None and len(legs) == 2:
            # a toy with a big head: hips and legs in proportion to what is below the head
            notes.append("big head: legs and hips in proportion to the body below it")
            hip_z = float(np.clip(min(tops), z0 + 0.36 * nk * H, z0 + 0.62 * nk * H))
            can_walk = min(tops) - z0 > 0.05 * H
            rig["can_walk"] = can_walk
        if two is not None:                     # now that the neck is known: the pelvis once more, in proportion to the trunk
            first = aa_legs.fit(reach, two, neck=at[0] if at is not None else body.world(aa_limbs.middle_at(body, nk))); hip_z = float(first["pelvis"][2])
        # the hands may hang lower than the hips: only what lies below the place where the legs meet is surely a leg
        low = min((hip_z - z0) / H, max(crotch - 0.04, 0.6 * (hip_z - z0) / H) if two is not None and not big_head else 1.0)
        found = aa_limbs.find_arms(body, low, nk, stubby=big_head, legs=[(g["line"], first["r"]) for g in first["legs"]] if posed else ())
        # everything that sticks out and is not a leg, seen from the middle of the body and from between the legs
        ways = [(aa_body.smooth(r.way(e["tip"], 0.0)["P"], 4), (e["far"] - e["join"]) * r.k) for r, feet in ((reach, two["ends"] if two else ()), (first["above"] if two else None, ())) if r is not None
                for i, e in enumerate(r.ends) if i not in feet and (r is reach or inside.height(e["at"]) > 0.3)]
        found = aa_limbs.sure_arms(body, found, ways, (hip_z - z0) / H, nk, posed, stubby=big_head, back=first["line"] if two is not None else None)
        head_mid = aa_limbs.head_centre(body, nk)
    except Exception as e:
        notes.append(f"arms from the inside not tried ({e})"); found = {}
    arms = {}
    if len(found) < 2:
        arms = _arms_silhouette(P, slab_center(hip_z)[:2], F, L, z0, H, hip_z, shoulder_z, notes)
    for side, a in found.items():
        arms[side] = (a["shoulder"], a["elbow"], a["tip"], 1.0)
        rest = aa_limbs.hanging_angle(body, a, 1.0 if side == "L" else -1.0); rig.setdefault("arm_hang", {})[side] = float(rest)
        if a["angle"] > rest + 12: drop[side] = float(min(a["angle"], 150.0) - rest)     # held out: let down in the animations
    if len(arms) == 1:
        side = next(iter(arms)); other = "R" if side == "L" else "L"
        def flip(p): q = np.array(p, float); q[:2] -= 2 * float((q[:2] - ctr) @ L[:2]) * L[:2]; return q
        m = [flip(p) for p in arms[side][:3]]
        line = np.array([m[0] + (m[1] - m[0]) * t for t in np.linspace(0.3, 1, 5)] + [m[1] + (m[2] - m[1]) * t for t in np.linspace(0.2, 0.9, 5)])
        if body is not None and np.mean([i or np.sqrt(((P[::6] - q) ** 2).sum(1)).min() < 0.05 * H for i, q in zip(body.inside(line), line)]) >= 0.8:
            arms[other] = (m[0], m[1], m[2], _arm_gap(P, m, ctr, H)); notes.append(f"arm {other}: like the other one, mirrored")
            if side in drop: drop[other] = drop[side]
            if side in rig.get("arm_hang", {}): rig["arm_hang"][other] = rig["arm_hang"][side]
    if drop:
        rig["arm_drop"] = drop
        notes.append("arms held out: " + ", ".join(f"{k} let down by {v:.0f} degrees" for k, v in sorted(drop.items())))
    free = {s: arms[s][3] for s in arms}
    rig["arm_free"] = {s: round(float(v), 2) for s, v in free.items()}
    # forearm clearly joined to the body -> no wave; otherwise the wave is built and
    # then judged on the mesh itself (it is weakened or removed if the skin would stretch)
    can_wave = free.get("R", 0) >= 0.5
    rig["arm_swing"] = bool(free and min(free.values()) >= 0.6)
    if "R" in arms and not can_wave: notes.append(f"right arm welded to body ({free['R']:.2f}): no wave")
    if not can_wave: notes.append("arms not separated: no wave")
    rig["can_wave"] = can_wave
    joints = aa_legs.place(first, inside, F) if two is not None else None
    if joints is not None:                      # the trunk as one even curve from the pelvis up to the neck
        n0 = first["line"][-1]; up = aa_body.along(first["line"], np.linspace(0, 1, 60) * aa_legs._length(first["line"])); hips = first["pelvis"].copy()
        up = up[int(np.argmin(np.linalg.norm(up - hips, axis=1))):]; reach_ = aa_legs._length(up); d = float(np.clip(1.0 - 0.07 * H / max(reach_, 1e-9), 0.6, 0.95))
        spine, chest = aa_body.along(up, 0.45 * d * reach_), aa_body.along(up, d * reach_)
    else:
        hips = slab_center(hip_z)
        if len(legs) == 2:                      # between the legs, not in one of them
            mid = np.mean([_path_at(l["path"], hip_z - 0.02 * H) for l in legs], 0)
            if np.linalg.norm(mid - hips[:2]) > 0.04 * H: hips[:2] = mid
        axis = hips[:2] if np.linalg.norm(hips[:2] - ctr) < 0.12 * H else ctr
        spine = slab_center(hip_z + 0.45 * (shoulder_z - hip_z), near=axis)
        chest = slab_center(shoulder_z - 0.02 * H, near=spine[:2])
    neck = slab_center(neck_z, near=chest[:2]) if joints is None else n0.copy()
    head_top = np.array([neck[0], neck[1], P[:, 2].max()])
    if head_mid is not None:                    # a head carried forward: the bone runs through the middle of it
        d = head_mid - neck; lean = math.degrees(math.atan2(np.linalg.norm(d[:2]), max(d[2], 1e-6)))
        if lean > 18: head_top = neck + d * 2.0; notes.append(f"head carried {lean:.0f} degrees forward")
    _add(rig, "hips", hips - U * 0.02 * H, hips, None, "spine")
    _add(rig, "spine", hips, spine, "hips", "spine")
    _add(rig, "chest", spine, chest, "spine", "spine")
    _add(rig, "neck", chest, neck, "chest", "neck")
    _add(rig, "head", neck, neck + (head_top - neck) * 0.75, "neck", "head")
    rig["head_plane"] = [neck.tolist(), _unit(head_top - neck).tolist()]
    if joints is not None:
        rig["soles"] = {}
        for side, j in joints.items():
            stands = float(inside.height(j["ankle"])) < 0.16 and float(P[np.linalg.norm(P[:, :2] - j["ankle"][:2], axis=1) < 0.12 * H, 2].min()) < z0 + 0.03 * H
            ground, wide = aa_legs.sole(P, j, F, H, z0)
            rig["soles"][side] = dict(at=[p.tolist() for p in ground], wide=wide, stands=bool(stands), foot=bool(j["foot"]))
            if j["hip"][2] - z0 < 0.215 * H and not posed:      # the legs of a toy: each steps as one piece
                x, y = 0.5 * (j["ankle"][:2] + j["knee"][:2]) if not j["foot"] else j["ankle"][:2]; high = float(j["hip"][2]) - z0; rig.setdefault("pegs", {})[side] = [float(x), float(y), z0 + 0.8 * high]
                _add(rig, f"foot.{side}", [x, y, z0 + 0.5 * high], [x, y, z0], "hips", "foot"); continue
            if posed:                           # the skin of the foot, to find out how it stands flat
                a_, t_ = j["ankle"], j["toe"]; ax = t_ - a_; u_ = np.clip(((P - a_) @ ax) / max(float(ax @ ax), 1e-9), 0, 1); shin = aa_legs._unit(j["knee"] - a_)
                near = P[(np.linalg.norm(P - a_ - u_[:, None] * ax, axis=1) < 0.075 * H) & ((P - a_) @ shin < 0.015 * H)]; near = near[:: max(1, len(near) // 300)]
                rig.setdefault("foot_points", {})[f"foot.{side}"] = near.tolist()
            _add(rig, f"thigh.{side}", j["hip"], j["knee"], "hips", "leg")
            _add(rig, f"shin.{side}", j["knee"], j["ankle"], f"thigh.{side}", "leg")
            foot = j["toe"] - j["ankle"]; m = float(np.linalg.norm(foot)); long = float(np.linalg.norm(ground[2] - ground[0])) if not posed else 1.25 * m
            if j["foot"] and long > 0.085 * H and m > 0.05 * H and first["r"] < 0.105 * H:      # a foot that bends at its toes
                ball = j["ankle"] + foot * 0.62 if posed else np.array([*(ground[1] + (ground[2] - ground[1]) * 0.05)[:2], z0 + 0.35 * (j["ankle"][2] - z0)])
                _add(rig, f"foot.{side}", j["ankle"], ball, f"shin.{side}", "foot"); _add(rig, f"toes.{side}", ball, j["toe"], f"foot.{side}", "foot")
            else: _add(rig, f"foot.{side}", j["ankle"], j["toe"] if m > 0.02 * H else j["ankle"] - U * 0.03 * H, f"shin.{side}", "foot")
    else:
        for side, l in zip(("L", "R"), _sort_lr(legs, L, ctr)):
            if l is None: continue
            sgn = 1 if side == "L" else -1
            hp = np.array([*_path_at(l["path"], hip_z - 0.04 * H), hip_z - 0.03 * H])
            hp[:2] = hips[:2] + (hp[:2] - hips[:2]) * 1.0
            kz = z0 + 0.5 * (hip_z - z0)
            kn = np.array([*_path_at(l["path"], kz), kz]) + F * 0.01 * H
            az = z0 + 0.06 * H
            an = np.array([*_path_at(l["path"], az), az])
            # under a robe or a skirt the trace of a leg wanders to the middle: hip and knee stay on their own side
            side_an = float((an[:2] - hips[:2]) @ L[:2])
            def keep_side(q, share):
                off = float((q[:2] - hips[:2]) @ L[:2])
                if off * np.sign(side_an) < share * abs(side_an): q[:2] += (share * side_an - off) * L[:2]
                return q
            hp = keep_side(hp, 0.45); kn = keep_side(kn, 0.65)
            fp = l["foot_pts"]; pr = fp @ F[:2]
            toe2 = fp[(pr > np.quantile(pr, 0.80)) & (pr < np.quantile(pr, 0.95))].mean(0)
            toe = np.array([toe2[0], toe2[1], z0 + 0.02 * H])
            if not can_walk: continue
            _add(rig, f"thigh.{side}", hp, kn, "hips", "leg")
            _add(rig, f"shin.{side}", kn, an, f"thigh.{side}", "leg")
            _add(rig, f"foot.{side}", an, toe, f"shin.{side}", "foot")
    for side in ("L", "R"):
        if side not in arms: continue
        sh, el, ha, _ = arms[side]
        _add(rig, f"upperarm.{side}", sh, el, "chest", "arm")
        _add(rig, f"forearm.{side}", el, ha, f"upperarm.{side}", "arm")


def _arms_silhouette(P, ctr, F, L, z0, H, hip_z, shoulder_z, notes):
    """Arms = outer silhouette from the shoulder down to where it steps inward (below the hand)."""
    P0 = P
    depth = (P[:, :2] - ctr) @ F[:2]
    P = P[depth > -0.045 * H]                 # ignore backpacks / capes hanging behind
    lat = (P[:, :2] - ctr) @ L[:2]
    depth = (P[:, :2] - ctr) @ F[:2]
    dz = H / 90
    zs = np.arange(hip_z - 0.24 * H, shoulder_z - 0.02 * H, dz)
    arms = {}
    for side, sgn in (("L", 1), ("R", -1)):
        s = lat * sgn
        w = np.array([np.quantile(s[np.abs(P[:, 2] - z) < dz], 0.995) if (np.abs(P[:, 2] - z) < dz).sum() > 8 else np.nan
                      for z in zs])
        if np.isnan(w).mean() > 0.3: continue
        w = np.where(np.isnan(w), np.nanmin(w), w)
        drop = w[2:] - w[:-2]                       # positive where silhouette widens going up
        lo_ok = (zs[1:-1] < hip_z + 0.16 * H)
        if not lo_ok.any(): continue
        k = int(np.argmax(np.where(lo_ok, drop, -1)))
        if drop[k] < 0.03 * H:
            notes.append(f"arm {side}: no hand step"); continue
        z_hand = zs[k + 1]
        r = 0.028 * H
        def centre(z):
            m = (np.abs(P[:, 2] - z) < 1.5 * dz)
            wz = np.quantile(s[m], 0.995) if m.sum() > 8 else np.nan
            q = P[m & (s > wz - 2 * r)]
            return q.mean(0) if len(q) > 5 else None
        hand = centre(z_hand + 0.03 * H)
        upper = centre(shoulder_z - 0.07 * H)
        if hand is None or upper is None:
            notes.append(f"arm {side}: centre failed"); continue
        elbow = centre((upper[2] + hand[2]) / 2)
        if elbow is None: elbow = (upper + hand) / 2
        # an arm is a compact tube: reject capes / wide sleeves / cloaks
        zc = (upper[2] + hand[2]) / 2
        m = (np.abs(P[:, 2] - zc) < 1.5 * dz)
        wz = np.quantile(s[m], 0.995)
        q = m & (s > wz - 2 * r)
        thick = np.ptp(depth[q]) if q.sum() > 5 else 1.0
        if thick > 0.11 * H:
            notes.append(f"arm {side}: not a compact arm (cape/sleeve)"); continue
        sh = upper.copy(); sh[2] = shoulder_z
        sh = sh - L * sgn * 0.5 * r
        tip = hand + (hand - elbow) * 0.35
        # is the arm a free limb (gap to the torso) or welded to the body?
        fine = Grid2D(P0[:, :2], cell=H * 0.006)
        free = 0; tests = 0
        for z in np.linspace(hand[2] + 0.01 * H, elbow[2] + 0.02 * H, 8):   # forearm + hand
            m = np.abs(P0[:, 2] - z) < 0.006 * H
            cs = fine.comps(P0[m, :2], min_pts=4)
            ac = centre(z)
            if ac is None or len(cs) < 2: tests += 1; continue
            arm_c = min(cs, key=lambda c: np.linalg.norm(c["c"] - ac[:2]))
            tor_c = min(cs, key=lambda c: np.linalg.norm(c["c"] - ctr))
            tests += 1; free += arm_c is not tor_c
        arms[side] = (sh, elbow, tip, free / max(tests, 1))
    return arms


def _arm_gap(P, arm, ctr, H):
    """share of the forearm that has air between itself and the trunk"""
    fine = Grid2D(P[:, :2], cell=H * 0.006); free = tests = 0
    for t in np.linspace(0.1, 0.9, 8):
        c = arm[1] + (arm[2] - arm[1]) * t
        m = np.abs(P[:, 2] - c[2]) < 0.006 * H
        cs = fine.comps(P[m, :2], min_pts=4); tests += 1
        if len(cs) < 2: continue
        free += min(cs, key=lambda k: np.linalg.norm(k["c"] - c[:2])) is not min(cs, key=lambda k: np.linalg.norm(k["c"] - ctr))
    return free / tests


def _sort_lr(legs, L, ctr):
    if len(legs) < 2: return [legs[0] if legs else None, None]
    a, b = legs[0], legs[1]
    if (a["path"][0][1] - ctr) @ L[:2] < (b["path"][0][1] - ctr) @ L[:2]: a, b = b, a
    return [a, b]


# ----------------------------------------------------------------------------- legged animals
def _as_leg(g, z0):
    """a leg seen from the inside (aa_legs.ground_legs) in the form that find_legs() gives"""
    P = g["way"]["P"]; path = [(z0, g["at"][:2])] + [(float(p[2]), p[:2]) for p in P if p[2] > z0]; path.sort(key=lambda q: q[0])
    return dict(path=path, top=float(g["top"][2]), zmin=float(P[:, 2].min()), foot_pts=P[:3, :2], area0=1)


def _legged(P, legs, z0, H, grid, rig, flip, heading, want_n=None):
    notes = rig["notes"]; cls = rig["cls"]
    legs, dropped = choose_legs(P, z0, H, grid, cls, legs, notes, want_n=want_n)
    # the same legs from the inside: their middle lines, and those that the slices have missed
    seen = []; need = min(NEED_LEGS.get(cls, 2), want_n) if want_n else NEED_LEGS.get(cls, 2)
    try:
        inside = aa_body.Inside(P, z0, H); reach = aa_body.Reach(inside); low = (min([l["floor"] for l in legs if "floor" in l], default=z0) - z0) / H
        seen = aa_legs.ground_legs(reach, low)
        if len(legs) >= need:
            near = [min(seen, key=lambda g: np.linalg.norm(g["at"][:2] - l["path"][0][1]), default=None) for l in legs]
            ok = all(g is not None and np.linalg.norm(g["at"][:2] - l["path"][0][1]) < 0.13 * H for g, l in zip(near, legs)) and len({id(g) for g in near}) == len(legs)
            seen = near if ok else []
        else:
            want = want_n or {"quadruped": 4, "bird": 2, "winged": 4 if len(seen) >= 4 else 2}.get(cls, len(seen)); seen = aa_legs.match(seen, H, want)
            if len(seen) >= max(len(legs), 3 if cls == "quadruped" else 2):
                if len(seen) > len(legs): notes.append(f"{len(seen)} legs found from the inside of the body")
                legs = [_as_leg(g, z0) for g in seen]
            else: seen = []
    except Exception as e: notes.append(f"legs from the inside not tried ({e})"); seen = []
    if dropped: notes.append(f"{len(dropped)} ground contact(s) that are not legs (tail tip ...) left out")
    if len(legs) < 2: legs = []          # a single ground contact is a sitting body, not a leg
    floors = [l["floor"] for l in legs if "floor" in l]
    if floors and min(floors) - z0 > 0.02 * H:
        rig["stand_z"] = float(min(floors))       # it stands on its feet; something else hangs lower
    feet =np.array([l["path"][0][1] for l in legs]) if legs else np.zeros((0, 2))
    # body axis
    top_leg = max([l["top"] for l in legs], default=z0 + 0.3 * H)
    body = P[P[:, 2] > top_leg - 0.02 * H]
    if len(body) < 50: body = P
    if heading is not None:
        A = _unit([heading[0], heading[1], 0])
    else:
        src = feet if len(feet) >= 4 else body[:, :2]
        cxy = src - src.mean(0)
        w, v = np.linalg.eigh(cxy.T @ cxy)
        A = _unit([v[0, -1], v[1, -1], 0])
        if len(feet) < 4:
            cb = body[:, :2] - body[:, :2].mean(0); w2, v2 = np.linalg.eigh(cb.T @ cb)
            A = _unit([v2[0, -1], v2[1, -1], 0])
        elif len(feet) == 4 and w[-1] < 2.2 * max(w[-2], 1e-12):
            # Feet in a near square (short, wide animals): pair them up. The line from the
            # middle of one pair to the middle of the other is the body axis; of the two
            # ways to pair, the body itself is longer along the right one.
            cands = []
            for i, j, k, m in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
                d = (feet[i] + feet[j]) / 2 - (feet[k] + feet[m]) / 2
                cands.append((float(np.linalg.norm(d)), d))
            cands.sort(key=lambda c: -c[0])
            cands = [_unit([c[1][0], c[1][1], 0]) for c in cands[:2]]
            cb = body[:, :2] - body[:, :2].mean(0)
            ext = [np.ptp(np.quantile(cb @ c[:2], [0.02, 0.98])) for c in cands]
            pickc = 1 if (cls != "winged" and ext[1] > 1.1 * ext[0]) else 0
            A = cands[pickc]; notes.append("body axis from pairs of feet")
    o = np.array([*P[:, :2].mean(0), z0])
    t = (P - o) @ A
    tmin, tmax = t.min(), t.max()
    ft = (np.c_[feet, np.zeros(len(feet))] - o) @ A if len(feet) else np.array([tmin * 0.4, tmax * 0.4])
    lo, hi = ft.min(), ft.max()
    if hi - lo < 0.15 * (tmax - tmin):          # legs bunched (biped): use body extent
        lo, hi = lo - 0.1 * (tmax - tmin), hi + 0.1 * (tmax - tmin)
    if heading is None:
        def score(m):
            q = P[m]
            if len(q) < 10: return 0
            return np.quantile(q[:, 2], 0.95) + 0.15 * H * min(len(q) / max((~m).sum(), 1), 1)
        s_hi = score(t > hi); s_lo = score(t < lo); clip = lambda x, most: float(np.clip(x, -most, most))
        if cls == "multileg": s_hi, s_lo = -s_hi, -s_lo   # bugs: the big raised end is the abdomen
        votes = habit(A) + clip((s_hi - s_lo) / (0.17 * H), 1.2)
        if seen and cls != "multileg":            # feet reach out forwards, a hock or a heel lies behind the leg
            v = [aa_legs.print_ahead(P, inside, g["at"], g["way"], low, g["rise"]) for g in seen]; v = [float(x @ A[:2]) for x in v if x is not None]; votes += clip(np.mean(v) / 0.04, 1.2) if v else 0.0
            votes -= clip(np.mean([aa_legs.bulge(g["way"]["P"], A) for g in seen]) / (0.03 * H), 1.0)
        notes.append(f"front from head, feet and legs ({abs(votes):.1f})")
        if votes < 0: A = -A; t = -t; tmin, tmax = -tmax, -tmin; lo, hi = -hi, -lo
        if flip: A = -A; t = -t; tmin, tmax = -tmax, -tmin; lo, hi = -hi, -lo
    F, L, U = _frame(A)
    rig.update(F=F, L=L, U=U)
    zb = top_leg - 0.02 * H
    sel = P[:, 2] > zb
    # spine from hind to front leg region
    n = 6
    curve = _curve(P, o, F, lo, hi, n, sel=sel)
    if curve is None:
        curve = np.array([o + F * (lo + (hi - lo) * k / n) + U * (zb + 0.15 * H - z0) for k in range(n + 1)])
    try:
        cells, depth = _solid_depth(P)
        for k, c in enumerate(_core_curve(cells, depth, o, F, lo, hi, n, zb - 0.06 * H)):
            if c is not None: curve[k] = c
    except Exception as e:
        notes.append(f"trunk core not found ({e})")
    sp = [curve[0], curve[n // 2], curve[n]]
    _add(rig, "hips", sp[0] - F * 0.02 * H, sp[0], None, "spine")
    _add(rig, "spine", sp[0], sp[1], "hips", "spine")
    _add(rig, "chest", sp[1], sp[2], "spine", "spine")
    # a paw held up in front is no head, and what looks like the end of the body behind may be a tail
    held, tails = [], None
    if seen:
        try:
            held, tails = aa_legs.stick_out(reach, F, [g["at"] for g in seen], o, lo, hi); sides = [np.sign((g["at"] - o) @ L) for g in seen if (g["at"] - o) @ F > 0.5 * (lo + hi)]
            held = [w for _, w in sorted(held, key=lambda x: -x[0]) if cls == "quadruped" and len(sides) == 1 and np.sign((w["P"][: len(w["P"]) // 2].mean(0) - o) @ L) != sides[0]][:1]
        except Exception as e: notes.append(f"tail from the inside not tried ({e})"); held, tails = [], None
    # neck + head toward the front extreme
    front = P[t > hi]
    for w in held:
        line = aa_body.smooth(w["P"], 3); front = front[np.sqrt(((front[:, None] - line[None, ::3]) ** 2).sum(-1)).min(1) > 1.9 * float(np.median(w["r"])) + 0.02 * H]; notes.append("a paw is held up in front")
        side = "L" if (line[: len(line) // 2].mean(0) - o) @ L > 0 else "R"; n = aa_legs._length(line); pts = aa_body.along(line[::-1], [0.0, 0.5 * n, n]); _add(rig, f"paw.{side}_1", pts[0], pts[1], "chest", "paw"); _add(rig, f"paw.{side}_2", pts[1], pts[2], f"paw.{side}_1", "paw")
    if len(front) > 30:
        tip = front[np.argsort((front - o) @ F)[-max(5, len(front) // 40):]].mean(0)
        top = front[front[:, 2] > np.quantile(front[:, 2], 0.7)].mean(0)
        hc = (tip * 0.5 + top * 0.5)
        nb = sp[2]
        # A long neck (horse, heron) bends half way up. A head that sits right on the
        # shoulders (bear, lion with a mane, crocodile) turns as one piece from its base:
        # otherwise the snout would move without the rest of the face.
        fb = front[front[:, 2] > zb]
        frac = 0.5
        if len(fb) > 20:
            wl = np.ptp(np.quantile((fb - o) @ L, [0.05, 0.95])); wz = np.ptp(np.quantile(fb[:, 2], [0.05, 0.95]))
            ratio = np.linalg.norm(tip - nb) / max(math.sqrt(max(wl * wz, 1e-12)), 1e-6)
            frac = float(np.clip(0.12 + (ratio - 1.2) * 0.38 / 1.4, 0.12, 0.5))
            notes.append(f"neck length/thickness {ratio:.2f}: head starts at {frac:.2f}")
        mid = nb + (hc - nb) * frac; mid[2] = max(mid[2], nb[2] + (hc[2] - nb[2]) * frac)
        _add(rig, "neck", nb, mid, "chest", "neck")
        _add(rig, "head", mid, tip, "neck", "head")
        k = (frac - 0.12) / 0.38                       # 0: head on the shoulders, 1: long neck
        rig["neck_long"] = round(float(k), 2)
        rig["head_plane"] = [mid.tolist(), _unit((1 - k) * F + k * _unit(tip - mid)).tolist()]
    # tail toward the back extreme
    back = (t < lo - 0.08 * (tmax - tmin))
    if tails is not None and len(tails) == 1 and abs(float((tails[0][1]["P"][0] - o) @ L)) < 0.10 * H + 0.2 * abs(float((tails[0][1]["P"][0] - tails[0][1]["P"][-1]) @ F)):
        line = aa_body.smooth(tails[0][1]["P"], 3)[::-1]; n = aa_legs._length(line); _chain(rig, "tail", list(aa_body.along(line, np.linspace(0, n, 5))), "hips", "tail")
    elif back.sum() > 40 and (lo - tmin) > 0.12 * (tmax - tmin) and (tails is None or len(tails)):
        tc = _curve(P, o, -F, -lo, -tmin, 4, sel=back)
        if tc is not None:
            _chain(rig, "tail", [sp[0]] + list(tc[1:]), "hips", "tail")
    # legs
    feet_apart = min([float(np.linalg.norm(a["path"][0][1] - b["path"][0][1])) for i, a in enumerate(legs) for b in legs[:i]], default=H)
    for i, l in enumerate(legs):
        zf = l.get("floor", z0)                    # where this foot ends
        foot = np.array([*l["path"][0][1], zf]); tf = (foot - o) @ F
        side = "L" if (foot - o) @ L > 0 else "R"
        front_half = tf > (lo + hi) / 2 or len(legs) == 2; parent = "chest" if tf > (lo + hi) / 2 else "hips"
        nm = f"leg{i+1}.{side}"
        if seen:
            at = sp[2] if tf > (lo + hi) / 2 else sp[0]
            j = aa_legs.animal_leg(seen[i], F, H, zf, float(at[2]), hind=cls in ("bird", "winged") and len(legs) == 2 or not front_half, aside=cls == "multileg")
            hp, kn, an, toe = j["hip"], j["knee"], j["ankle"], j["toe"]; rig.setdefault("knees", {})[nm] = _unit(j["front"]).tolist()
            ground, wide = aa_legs.sole(P, dict(ankle=an, toe=toe, foot=False), F, H, zf, reach=0.48 * feet_apart)
            rig.setdefault("soles", {})[nm] = dict(at=[p.tolist() for p in ground], wide=wide, stands=True, foot=False); toe = ground[2] if cls != "multileg" else toe
        else:
            hz = l["top"]; hp = np.array([*_path_at(l["path"], hz - 0.02 * H), hz]); kz = zf + 0.5 * (hz - zf); kn = np.array([*_path_at(l["path"], kz), kz])
            an = np.array([*_path_at(l["path"], zf + 0.05 * H), zf + 0.05 * H]); toe = foot + F * 0.01 * H
        if seen and cls != "multileg" and hp[2] - zf < 0.215 * H:        # no more than a stub: it steps as one piece
            top = np.array([an[0], an[1], zf + 0.62 * (hp[2] - zf)]); rig.setdefault("pegs", {})[nm] = [float(an[0]), float(an[1]), float(hp[2])]
            _add(rig, nm + "_c", top, foot, parent, "foot"); continue
        _add(rig, nm + "_a", hp, kn, parent, "leg")
        _add(rig, nm + "_b", kn, an, nm + "_a", "leg")
        _add(rig, nm + "_c", an, toe, nm + "_b", "foot")
    rig["can_walk"] = len(legs) >= (4 if cls == "multileg" else 3 if cls == "quadruped" else 2)
    if not legs: notes.append("no legs found")
    elif not rig["can_walk"]: notes.append(f"only {len(legs)} legs found: no walk")


# ----------------------------------------------------------------------------- wings
def _wings(P, rig):
    F, L, U = np.array(rig["F"]), np.array(rig["L"]), np.array(rig["U"])
    sp = [b for b in rig["bones"] if b[4] == "spine"]
    if not sp: return
    c = np.mean([b[2] for b in sp], 0)
    lat = (P - c) @ L
    z0, H = rig["z0"], rig["H"]
    up = P[:, 2] > z0 + 0.25 * H
    body_w = np.quantile(np.abs(lat[up]), 0.12)
    for side, sgn in (("L", 1), ("R", -1)):
        w = up & (lat * sgn > max(body_w * 2.5, 0.14 * H))
        if w.sum() < 60: continue
        q = P[w]; d = (q - c) @ L * sgn
        root = q[d < np.quantile(d, 0.08)].mean(0)
        tip = q[d > np.quantile(d, 0.97)].mean(0)
        mid = q[np.abs(d - (d.min() + d.max()) / 2) < 0.06 * (d.max() - d.min())]
        mid = mid.mean(0) if len(mid) > 5 else (root + tip) / 2
        root = c + (root - c) * 0.5
        parent = "chest" if any(b[0] == "chest" for b in rig["bones"]) else sp[-1][0]
        _add(rig, f"wing1.{side}", root, mid, parent, "wing")
        _add(rig, f"wing2.{side}", mid, tip, f"wing1.{side}", "wing")
    # Wings beat about the long axis of the body: forward axis for a creature that
    # stands on legs, the body's own direction for an insect/bat drawn upright.
    ax = F
    if rig["cls"] != "winged":
        ax = U
        core = P[np.abs(lat) < max(body_w * 1.5, 0.06 * H)]
        if len(core) > 50:
            cc = core - core.mean(0)
            q2 = np.c_[cc @ F, cc @ U]
            ew, ev = np.linalg.eigh(q2.T @ q2)
            if ew[1] > 1.5 * ew[0]:
                ax = _unit(ev[0, 1] * F + ev[1, 1] * U)
                if ax @ (U + F) < 0: ax = -ax
    rig["flap_axis"] = np.asarray(ax, float).tolist()


# ----------------------------------------------------------------------------- long bodies
def _tail_end(P, o, A, z0, H):
    """> 0: the head of a fish or a snake is at the front end of the axis A, < 0: its tail. The head end holds more
    body (a tail fin is tall, but thin), and the thickest place of a fish lies nearer to its head."""
    try:
        B = aa_body.Inside(P, z0, H, budget=120000); cells = B.place(np.argwhere(B.solid)); t = (cells - o) @ A; lo, hi = np.quantile(t, [0.001, 0.999]); thick = np.histogram(t, 24, (lo, hi))[0].astype(float)
        ends = float(thick[-5:].sum()), float(thick[:5].sum()); c = float((np.arange(24) + 0.5) @ thick ** 2 / max((thick ** 2).sum(), 1e-9)) / 24 - 0.5; return math.log(max(ends[0], 1) / max(ends[1], 1)) + 6.0 * c
    except Exception:
        t = (P - o) @ A; hi = P[t > np.quantile(t, 0.85)]; lo = P[t < np.quantile(t, 0.15)]; return math.log(max(float(np.ptp(hi[:, 1:], 0).sum()), 1e-9) / max(float(np.ptp(lo[:, 1:], 0).sum()), 1e-9))


def _long_body(P, z0, H, rig, flip, heading):
    xy = P[:, :2] - P[:, :2].mean(0)
    w, v = np.linalg.eigh(xy.T @ xy)
    A = _unit([v[0, -1], v[1, -1], 0]) if heading is None else _unit([heading[0], heading[1], 0])
    o = np.array([*P[:, :2].mean(0), z0])
    t = (P - o) @ A
    ext = np.ptp(P, 0)
    coiled = np.ptp(t) < 1.6 * max(H, 1e-6)
    if coiled:            # coiled snake / worm standing up: rising chain from the coil
        rig["notes"].append("coiled: vertical chain")
        return _upright_chain(P, z0, H, None, rig, heading, n=5)
    if heading is None:
        s = 4.0 * _tail_end(P, o, A, z0, H) + habit(A); rig["notes"].append(f"front from the thickest part ({abs(s):.1f})")
        if s < 0: A = -A; t = -t
        if flip: A = -A; t = -t
    F, L, U = _frame(A)
    rig.update(F=F, L=L, U=U)
    curve = _curve(P, o, F, t.min() + 0.01, t.max() - 0.01, 6)
    pts = list(curve)                       # tail (back, -F) -> head (front, +F)
    _add(rig, "root", pts[0] - F * 0.01 * H, pts[0], None, "spine")
    _chain(rig, "body", pts, "root", "spine")


# ----------------------------------------------------------------------------- upright chain (blob / prop / flyer)
def _upright_chain(P, z0, H, grid, rig, heading, n=4):
    F = _unit(heading) if heading is not None else CAMERA.copy()
    if heading is None:
        done = False
        if rig["cls"] == "flyer":
            # wings span the widest horizontal direction of the upper body -> that is the side axis
            up = P[P[:, 2] > z0 + 0.3 * H, :2]
            c = up - up.mean(0); w, v = np.linalg.eigh(c.T @ c)
            if w[-1] > 1.6 * w[0]:
                lat = np.array([v[0, -1], v[1, -1], 0.0])
                F = toward_camera(np.cross(lat, [0, 0, 1.0])); done = True
        if not done:
            m = mirror_axis(P)
            if m is not None: F = toward_camera(m)
            rig["notes"].append("facing from the body's mirror plane" if m is not None else "facing the picture's camera")
    F, L, U = _frame(F)
    rig.update(F=F, L=L, U=U)
    pts = []
    c0 = P[:, :2].mean(0)
    for k in range(n + 1):
        z = z0 + H * (0.02 + 0.93 * k / n)
        m = np.abs(P[:, 2] - z) < H / (2 * n)
        c = P[m, :2].mean(0) if m.sum() > 5 else c0
        c = c0 + (c - c0) * 0.6
        pts.append(np.array([c[0], c[1], z]))
    _add(rig, "root", pts[0] - U * 0.01 * H, pts[0], None, "spine")
    _chain(rig, "body", pts, "root", "spine")
    rig["chain"] = "vertical"
    if rig["cls"] in ("blob", "prop", "flyer", "serpent", "fish"):
        rig["can_walk"] = False
