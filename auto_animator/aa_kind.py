"""Auto Animator - what a model is, judged by its shape alone (pure numpy, no bpy).

Used when neither the name of the file nor its folder says it. The body is looked at from the
inside (aa_body): which limbs reach the floor and where they stand, whether a trunk rises from
two of them with a head on top and arms at its sides, whether a body lies over its feet and
reaches out beyond them. Furniture, houses and tools have limbs too, but their feet stand at the
very edge and most of their surface looks along three axes at right angles.
"""
import math

import numpy as np

try: from . import aa_body, aa_legs
except ImportError: import aa_body, aa_legs


def boxy(N, near=9.0):
    """share of a surface that looks along three axes at right angles. N: its directions"""
    if N is None or not len(N): return 0.0
    N = np.asarray(N, float); s, c = math.sin(math.radians(near)), math.cos(math.radians(near)); z = np.abs(N[:, 2]); flat = z < s
    a = np.degrees(np.arctan2(N[flat, 1], N[flat, 0])) % 90; h = np.bincount((a / 3).astype(int) % 30, minlength=30); w = int(round(near / 3))
    side = max((sum(h[(t + d) % 30] for d in range(-w, w)) for t in range(30)), default=0); return float((z > c).mean() + side / len(N))


class Twin:
    """How well a body is mirrored onto itself by an upright plane: left like right"""

    def __init__(self, P, frac=0.03, n=5000):
        self.cell = frac * float(np.ptp(P, 0).max()); self.lo = P.min(0) - 3 * self.cell; self.dims = np.ceil((P.max(0) - self.lo) / self.cell).astype(int) + 4; k = np.floor((P - self.lo) / self.cell).astype(int); o = np.zeros(self.dims, bool); o[tuple(k.T)] = True
        for ax in range(3):                                    # one cell of slack
            a = [slice(None)] * 3; b = [slice(None)] * 3; a[ax] = slice(1, None); b[ax] = slice(None, -1); a, b = tuple(a), tuple(b); w = o.copy(); w[a] |= o[b]; w[b] |= o[a]; o = w
        self.o = o; self.Q = P[np.random.default_rng(4).choice(len(P), min(n, len(P)), replace=False)]

    def score(self, ax, c, shift=0.05):
        """ax: a direction in the plane, c: a place near it; shift: how far aside (of the size of the body) the plane may lie"""
        n = np.array([-ax[1], ax[0]]); best = 0.0; size = self.cell / 0.03
        for off in np.linspace(-shift, shift, 7) * size:
            R = self.Q.copy(); R[:, :2] -= 2 * ((R[:, :2] - np.asarray(c)[:2]) @ n - off)[:, None] * n; k = np.floor((R - self.lo) / self.cell).astype(int); ok = ((k >= 0) & (k < self.dims)).all(1); best = max(best, float(self.o[tuple(k[ok].T)].sum()) / len(R))
        return best


def _span(x): return float(np.ptp(np.quantile(x, [0.01, 0.99]))) if len(x) else 0.0


def _limbs(R, skip):
    """what sticks out besides some ends of the body -> [(tip, root, free length, radius)], lengths in heights of the body"""
    out = []
    for i, e in enumerate(R.ends):
        if i in skip or (e["far"] - e["join"]) * R.k < 0.09: continue
        w = R.way(e["tip"], e["join"]); out.append((e["at"], w["P"][-1], (e["far"] - e["join"]) * R.k, float(np.median(w["r"])) / R.body.H))
    return out


def person(B, R, legs, q, box):
    """how much a body looks like somebody on two legs -> (score, what was seen)"""
    two = aa_legs.pair(R)
    if two is None or len(legs) > 3: return 0.0, "no pair of legs"
    f = aa_legs.fit(R, two); H = B.H; r = f["r"] / H; crotch = float(B.height(f["crotch"])); top = f["line"][-1]; up = top - f["pelvis"]
    lean = math.degrees(math.atan2(float(np.linalg.norm(up[:2])), max(float(up[2]), 1e-9))); feet = [R.ends[i]["at"] for i in two["ends"]]
    lat = aa_legs._unit((feet[0] - feet[1]) * [1, 1, 0]) if not two["posed"] or f["F"] is None else np.cross(aa_legs.UP, f["F"]); mid = f["pelvis"]
    arms = [l for l in _limbs(R, two["ends"]) if B.height(l[1]) > crotch + 0.12 and B.height(l[1]) < 0.93 and B.height(l[0]) < 0.97]
    sides = {np.sign(float((l[0] - mid) @ lat)) for l in arms if abs(float((l[0] - mid) @ lat)) > 0.10 * H}
    pts = B.place(np.argwhere(B.solid)); wide = _span((pts - mid) @ lat) / H; deep = _span((pts - mid) @ np.cross(aa_legs.UP, lat)) / H
    head = B.height(pts[:, :3]) > 0.9; crown = max(_span(pts[head] @ lat), _span(pts[head] @ np.cross(aa_legs.UP, lat))) / H if head.any() else 1.0
    says = dict(crotch=round(crotch, 2), r=round(r, 3), lean=round(lean), arms=len(arms), sides=len(sides), wide=round(wide, 2), deep=round(deep, 2), crown=round(crown, 2), free=round(two["free"], 2), posed=two["posed"], sure=round(f["sure"], 2))
    if not (0.02 < r < 0.155 and 0.10 < crotch < 0.64 and lean < (50 if crotch > 0.3 else 38) and max(wide, deep) < 1.25) or (two["posed"] and len(arms) < 2): return 0.0, says
    s = 0.0
    s += 0.35 * len(sides) + (0.25 if crotch > 0.25 else 0.0) + 0.5 * min(max(1.15 - max(wide, deep), 0.0), 0.5) / 0.5
    s += 0.35 if wide > 0.9 * deep or two["posed"] else -0.9
    s += 0.35 if crown < 0.42 else -0.5
    s -= 1.2 * max(box - 0.30, 0.0) + (0.35 if len(legs) == 3 else 0.0) + (0.3 if not arms and crotch < 0.25 else 0.0); return s, says


def animal(B, R, legs, P, box, twin):
    """a body that lies over three or more feet and reaches out beyond them -> (score, what was seen)"""
    if len(legs) < 3: return 0.0, "fewer than three legs"
    H = B.H; at = np.array([l["at"][:2] for l in legs]); XY = P[:, :2]
    c = at.mean(0); w, v = np.linalg.eigh((XY - XY.mean(0)).T @ (XY - XY.mean(0))); ax = v[:, -1]; t = (XY - c) @ ax; f = (at - c) @ ax; lo, hi = np.quantile(t, [0.005, 0.995])
    over = max(hi - f.max(), f.min() - lo) / max(hi - lo, 1e-9); both = (np.ptp(f)) / max(hi - lo, 1e-9); free = float(np.median([l["free"] for l in legs])); r = float(np.median([l["r"] for l in legs]))
    y = np.array([-ax[1], ax[0]]); s_ = (at - c) @ y; wide = float(np.ptp(s_)) / max(_span((XY - c) @ y), 1e-9); alike = float(np.std([l["rise"] for l in legs]) / max(np.mean([l["rise"] for l in legs]), 1e-9))
    twins = max(twin.score(d, c) for d in (ax, y))
    says = dict(twins=round(twins, 2), n=len(legs), over=round(over, 2), both=round(both, 2), wide=round(wide, 2), free=round(free, 2), r=round(r, 3), alike=round(alike, 2), box=round(box, 2), long=round((hi - lo) / H, 2))
    if wide < 0.35: return 0.0, says                           # all in one line: a fence
    s = 1.0 + 3.0 * min(over - 0.14, 0.2) - 2.0 * max(both - 0.72, 0.0) - 4.0 * max(box - 0.26, 0.0) - 0.8 * max(alike - 0.35, 0.0) - (0.9 if free < 0.08 else 0.0) - (0.5 if len(legs) == 5 else 0.0) - 2.0 * max(0.72 - twins, 0.0); return s, says


def bird(B, R, legs, P, box, twin):
    """a body on two legs that is longer than wide -> (score, what was seen)"""
    two = aa_legs.pair(R)
    if two is None or two["posed"] or len(legs) > 3: return 0.0, "no pair of legs"
    H = B.H; a, b = (R.ends[i]["at"] for i in two["ends"]); lat = aa_legs._unit((a - b) * [1, 1, 0]); fwd = np.cross(aa_legs.UP, lat); mid = 0.5 * (a + b); C = 0.5 * (two["ways"][0]["P"][-1] + two["ways"][1]["P"][-1]); crotch = float(B.height(C))
    pts = B.place(np.argwhere(B.solid)); x, y = (pts - mid) @ fwd, (pts - mid) @ lat; wide, deep = _span(y) / H, _span(x) / H; off = abs(float(x.mean())) / max(deep * H, 1e-9); top = pts[B.height(pts) > 0.9]; crown = _span(top @ lat) / H; twins = twin.score(fwd, mid)
    says = dict(crotch=round(crotch, 2), wide=round(wide, 2), deep=round(deep, 2), off=round(off, 2), crown=round(crown, 2), twins=round(twins, 2), free=round(two["free"], 2))
    if crotch < 0.07 or box > 0.35: return 0.0, says
    return 1.0 + 1.5 * min(deep / max(wide, 1e-9) - 1.0, 0.4) - 1.5 * max((1.0 - crotch) / max(deep, 1e-9) - 1.3, 0.0) - 3.0 * max(off - 0.2, 0.0) - 2.0 * max(crown - 0.5, 0.0) - 8.0 * max(0.85 - twins, 0.0), says


def fishy(P, H, box, twin, ends):
    """a long smooth body, higher than wide, that narrows before its tail -> (score, what was seen)"""
    XY = P[:, :2]; c = XY.mean(0); w, v = np.linalg.eigh((XY - c).T @ (XY - c)); ax = v[:, -1]; t = (XY - c) @ ax; lo, hi = np.quantile(t, [0.002, 0.998]); y = (XY - c) @ np.array([-ax[1], ax[0]]); L = hi - lo
    if L < 1.35 * H: return 0.0, "not long"
    side = twin.score(ax, c); front = twin.score(np.array([-ax[1], ax[0]]), c + ax * 0.5 * (lo + hi))
    if side < 0.88 or ends > 14: return 0.0, dict(side=round(side, 2), ends=ends)
    n = 20; k = np.clip(((t - lo) / L * n).astype(int), 0, n - 1); high = np.array([_span(P[k == i, 2]) for i in range(n)]) / L; wide = np.array([_span(y[k == i]) for i in range(n)]) / L; best = (0.0, None)
    for g, o in ((high, wide), (wide, high)):                  # a fin that stands up (fish), or lies flat (dolphin)
        for h, u in ((g, o), (g[::-1], o[::-1])):
            i = 1 + int(h[1:8].argmin()); fin = float(h[: i].max()); neck = float(h[i]); trunk = float(h[i:].max()); at = i + int(h[i:].argmax())
            s = min(fin / max(neck, 1e-6) - 1, 1.0) + min(trunk / max(neck, 1e-6) - 1.5, 1.0) - 2.0 * max(float(u[:i].min()) / max(fin, 1e-6) - 0.25, 0) + (0.3 if 0.35 < at / n < 0.95 else -0.3) - 2.0 * max(box - 0.3, 0) - 3.0 * max(front - 0.85, 0) - 2.0 * max(float(h[-1]) / max(trunk, 1e-6) - 0.6, 0) - 1.5 * max(float(max(u)) / max(trunk, 1e-6) - 1.0, 0)
            if s > best[0]: best = (s, dict(side=round(side, 2), front=round(front, 2), fin=round(fin, 2), neck=round(neck, 2), trunk=round(trunk, 2), at=at, thin=round(float(u[:i].min()), 3)))
    return best


def look(P, N=None):
    """-> (class, how sure 0..1, what was seen)"""
    P = np.asarray(P, float); lo, hi = np.quantile(P, [0.0005, 0.9995], axis=0); size = hi - lo; H = float(size[2]); big = float(size.max())
    if H < 0.03 * big: return "prop", 0.9, "flat"
    q = [_span(P[:, k]) / H for k in range(3)]; box = boxy(N); B = aa_body.Inside(P, lo[2], H, budget=110000); R = aa_body.Reach(B); whole = float(np.isfinite(R.D[B.solid]).mean()); says = dict(box=round(box, 2), whole=round(whole, 2), ends=len(R.ends))
    if whole < 0.9: return "prop", 0.8, says                   # several things
    legs = aa_legs.ground_legs(R); twin = Twin(P); says["legs"] = len(legs)
    for kind, (s, w) in (("humanoid", person(B, R, legs, q, box)), ("quadruped", animal(B, R, legs, P, box, twin)), ("bird", bird(B, R, legs, P, box, twin)), ("fish", fishy(P, H, box, twin, len(R.ends)))): says[kind] = (round(s, 2), w)
    a, b, c, d = (says[k][0] for k in ("humanoid", "quadruped", "bird", "fish"))
    if a > 0.65 and a >= b: return "humanoid", min(a, 1.0), says
    if b > 0.70: return "multileg" if len(legs) >= 6 else "quadruped", min(b, 1.0), says
    if c > 0.70: return "bird", min(c, 1.0), says
    if d > 1.0 and len(legs) < 3: return "fish", min(0.5 * d, 1.0), says
    return "prop", 0.5, says
