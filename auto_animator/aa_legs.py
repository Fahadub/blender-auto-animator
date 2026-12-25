"""Auto Animator - the legs of a body that stands, runs or kicks (pure numpy, no bpy).

Works on the inside model of aa_body. The ends of the body that belong to the two legs are
picked, the middle line of each is followed up to the place where they meet, and ankle,
knee and hip are put on it. Cloth hides the upper part of many legs: then the hip is put
where it lies in a body of these proportions.
"""
import math

import numpy as np

try: from . import aa_body
except ImportError: import aa_body

UP = np.array([0.0, 0.0, 1.0])
HIP = 0.58          # hip joint: share of the way from the ankle to the neck, for a grown-up figure


def _unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v)); return v / n if n > 1e-9 else v


def pair(reach, low=0.06):
    """The two ends of the body that are its feet -> dict(ends=(i, j), meet, free, ways, posed) or None.
    posed: at least one foot is off the ground (a runner, a kick)"""
    body, E, k = reach.body, reach.ends, reach.k; best = None
    h = [float(body.height(e["at"])) for e in E]; ground = [i for i in range(len(E)) if h[i] < low]
    ways = {}
    def thick(i, stop):
        w = reach.way(E[i]["tip"], stop); ways[i, stop] = w; r = w["r"]; return float(np.median(r[len(r) // 5:])) if len(r) > 4 else float(np.median(r))
    def long(i, stop, top):                                    # from the tip up to the height where the legs meet
        w = ways[i, stop]; return float(w["d"][min(int(np.searchsorted(np.maximum.accumulate(w["P"][:, 2]), top)), len(w["d"]) - 1)]) / body.H
    def look(ids, posed):
        nonlocal best
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]; J = reach.meet(i, j); free = (min(E[i]["far"], E[j]["far"]) - J) * k
                if free < (0.25 if posed else 0.06): continue
                apart = np.linalg.norm(E[i]["at"] - E[j]["at"]) / body.H
                if apart < 0.05: continue
                if posed and (max(h[i], h[j]) < low or apart > 0.6 and max(h[i], h[j]) < 0.12): continue      # both stand; the hands of a bust that hang down to its edge
                odd = 0.30 * abs(math.log(thick(i, J) / thick(j, J)))
                if posed: odd += 1.6 * abs(E[i]["far"] - E[j]["far"]) * k + 0.5 * sum(g not in (i, j) and (E[g]["far"] - E[g]["join"]) * k > 0.08 for g in ground)      # other feet are on the floor: this is a tail or a hand
                else: top = min(ways[i, J]["P"][-1][2], ways[j, J]["P"][-1][2]); odd += 1.6 * abs(long(i, J, top) - long(j, J, top))
                # legs hang on the same trunk: seen from the middle of the body they part late
                score = min(free, 0.45) - odd + (1.5 * J * k + 0.5 * min(E[i]["far"], E[j]["far"]) * k if posed else 0.0)
                if best is None or score > best[0]: best = (score, i, j, J, free, posed)
    if len(ground) >= 2: look(ground, False)
    stands = best
    if best is None or best[0] < 0:
        best = None; tops = [i for i in range(len(E)) if h[i] < 0.62 and E[i]["far"] * k > 0.45]
        if len(tops) >= 2: look(tops, True)
        if best is None or best[0] < 0.1: best = stands if stands is not None and stands[0] > -0.3 else None      # not alike, but it stands on them
    if best is None: return None
    _, i, j, J, free, posed = best
    return dict(ends=(i, j), meet=J, free=free, ways=[ways[i, J], ways[j, J]], posed=posed)


def corner(w, H, free):
    """The ankle on the middle line of a leg: where the foot turns into the shin.
    -> (index on the line, does a foot stick out?)"""
    P, d = aa_body.smooth(w["P"], 3), w["d"]; hi = min(0.24 * H, 0.5 * free * H); a, b = 0.045 * H, 0.07 * H; best = (0.0, None)
    for n in np.flatnonzero((d > 0.025 * H) & (d < hi)):
        p0 = aa_body.along(P, max(d[n] - a, 0.0)); p1 = P[n]; p2 = aa_body.along(P, d[n] + b); u, v = _unit(p1 - p0), _unit(p2 - p1)
        if not (np.linalg.norm(p1 - p0) > 0.3 * a and np.linalg.norm(p2 - p1) > 0.3 * b): continue
        bend = math.degrees(math.acos(float(np.clip(u @ v, -1, 1))))
        if bend > best[0]: best = (bend, int(n))
    if best[1] is not None and best[0] > 38: return best[1], True
    return int(np.searchsorted(d, min(0.05 * H, 0.22 * free * H))), False


def _bend(h, k, a):
    """(angle of a joint in degrees, the axis it bends about: the left side of the body when it is a knee)"""
    u, v = _unit(np.subtract(k, h)), _unit(np.subtract(a, k)); n = np.cross(u, v)
    return math.degrees(math.atan2(float(np.linalg.norm(n)), float(u @ v))), _unit(n)


def middle_joint(line, h, a, lo=0.42, hi=0.58, straight=0.025):
    """The knee on the middle line of a leg (places from the ankle up to the hip): where it lies
    farthest from the straight way between hip and ankle, or half way when the leg is straight.
    straight: the least distance that counts as a bend, as a share of the leg's length"""
    L = float(np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1))); t = np.linspace(lo, hi, 17) * L; Q = aa_body.along(line, t)
    ax = _unit(np.subtract(h, a)); off = np.linalg.norm((Q - a) - ((Q - a) @ ax)[:, None] * ax, axis=1); k = int(off.argmax())
    return Q[k] if off[k] > straight * L else aa_body.along(line, 0.5 * L)


def trunk_line(body, C, neck=None, n=25):
    """The middle line of the trunk from the place where the legs meet (C) up to the neck, as one even
    curve: a straight back stays straight, a bent one keeps its bend. -> (places, distances from C)"""
    R = aa_body.Reach(body, body.cell(C))
    if neck is None:
        high = [e for e in R.ends if body.height(e["at"]) > 0.6] or R.ends; tip = max(high, key=lambda e: body.height(e["at"]))["tip"]
    else: tip = body.cell(neck)
    P = R.way(tip, 0.0)["P"][::-1]; a, b = np.asarray(C, float), P[-1] if neck is None else np.asarray(neck, float)
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t /= max(t[-1], 1e-9); w = 2 * t * (1 - t)
    mid = (w[:, None] * (P - ((1 - t) ** 2)[:, None] * a - (t ** 2)[:, None] * b)).sum(0) / max(float((w ** 2).sum()), 1e-9)
    u = np.linspace(0, 1, n)[:, None]; return (1 - u) ** 2 * a + 2 * u * (1 - u) * mid + u ** 2 * b, R


def neck_on(above):
    """The base of the head, on the middle line that runs from between the legs up through the head: the
    narrowest place under the head, or, when a collar or a hood hides it, where the body gets wider than the
    head again. above: distances from between the legs. -> (place, is it a clear neck?) or None"""
    B = above.body; H = B.H; high = [e for e in above.ends if B.height(e["at"]) > 0.7]
    if not high: return None
    w = above.way(max(high, key=lambda e: B.height(e["at"]))["tip"], 0.0); d = w["d"] / H; r = np.convolve(np.pad(w["r"], 2, "edge"), np.ones(5) / 5, "valid") / H; P = aa_body.smooth(w["P"], 4)
    head = r[(d > 0.06) & (d < 0.13)]; zone = np.flatnonzero((d > 0.09) & (d < 0.32))
    if len(head) < 2 or len(zone) < 3: return None
    head = float(np.median(head)); m = int(zone[r[zone].argmin()]); chest = float(r[(d > d[m]) & (d < d[m] + 0.16)].max(initial=0.0))
    if r[m] < 0.82 * head and chest > 1.25 * r[m]: return P[m], True
    wide = zone[r[zone] > 1.15 * head]; return (P[max(int(wide[0]) - 1, 0)], False) if len(wide) else None


def _length(P): return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def fit(reach, two, neck=None):
    """Where the pelvis and both legs lie. two: from pair(); neck: place of the neck, if it is known.
    -> dict(legs, pelvis, line of the trunk, F: the direction that knees and toes point to (or None),
    sure: how clearly they show it, posed), to be finished by place() once the front is settled"""
    body = reach.body; H = body.H; W = two["ways"]; P = [aa_body.smooth(w["P"], 3) for w in W]
    C = 0.5 * (P[0][-1] + P[1][-1]); line, above = trunk_line(body, C, neck); trunk = _length(line)
    ank = [corner(w, H, two["free"]) for w in W]
    r = float(np.median(np.concatenate([w["r"][len(w["r"]) // 2:max(int(0.9 * len(w["r"])), len(w["r"]) // 2 + 1)] for w in W])))
    seen = float(np.mean([w["d"][-1] - w["d"][a] for w, (a, _) in zip(W, ank)]))        # from the ankle to where the legs meet
    whole = reach.way(reach.ends[two["ends"][0]]["tip"], 0.0); at = int(np.searchsorted(-whole["D"], -(two["meet"] - 4)))
    jump = float(np.median(whole["r"][at:at + 4]) ** 2 / max(2 * r ** 2, 1e-12)) if at < len(whole["r"]) - 1 else 1.0
    # The hip joint lies a little above the place where the legs meet. Under a skirt or behind a cape that
    # place is too low (the body gets much wider there at once, or the legs come out too short): then the
    # proportions of a body decide. Thick legs may well be short ones.
    stout = float(np.clip((r / H - 0.06) / 0.05, 0, 1)); e0 = float(np.clip(0.9 * r, 0.03 * H, 0.10 * H))
    upper = trunk - max(0.0, float(body.height(line[-1])) - 0.86) * H; share = (seen + e0) / max(seen + upper, 1e-9)
    trust = (1.0 - float(np.clip((jump - 1.5) / 0.8, 0, 1))) if share >= 0.46 else stout
    e = trust * e0 + (1 - trust) * max((HIP - 0.07 * stout) * (seen + upper) - seen, 0.3 * e0)
    G = aa_body.along(line, float(np.clip(e, 0.02 * H, 0.75 * trunk)))
    legs = []
    for w, p, (a, foot) in zip(W, P, ank):
        q = p[a:]; d = w["d"][a:] - w["d"][a]; n = max(int(np.searchsorted(d, 0.8 * d[-1])), min(2, len(q) - 1))      # near its end the line bends over to the other leg
        th = aa_body.along(q, [0.5 * d[-1], 0.8 * d[-1]]); side = 0.5 * (th[0] + th[1]) - G; legs.append(dict(ankle=q[0], toe=p[0], foot=foot, line=q[:n + 1], th=th, side=side))
    # front: a knee bends about the body's left side, the toes point ahead, and the feet stand side by side
    votes = []; long = float(np.clip((seen / H - 0.12) / 0.12, 0, 1)); feet = 0
    for g in legs:
        far = g["line"][-1]; mid = G + 0.5 * (far - G); k = middle_joint(np.concatenate([g["line"], [mid]]), G, g["ankle"]); ang, ax = _bend(mid, k, g["ankle"])
        w = long * float(np.clip((ang - 14) / 30, 0, 1))
        if w > 0: votes.append((1.2 * w, np.cross(ax, UP)))
        t = g["toe"] - g["ankle"]; m = float(np.linalg.norm(t[:2])) / H
        if m > 0.04 and abs(t[2]) < 1.2 * m * H and body.height(g["ankle"]) < (0.16 if two["posed"] else 0.12): votes.append((float(np.clip((m - 0.07) / 0.04, 0, 1)), _unit(t * [1, 1, 0]))); feet += 1
    F = None; sure = 0.0
    if votes:
        s = sum(w * _unit(v * [1, 1, 0]) for w, v in votes); sure = float(np.linalg.norm(s)); F = _unit(s)
    return dict(legs=legs, pelvis=G, crotch=C, line=line, F=F, sure=sure, r=r, posed=two["posed"], seen=seen, above=above)


def place(f, body, F):
    """Hips and knees once the front F is known -> {"L": dict(hip, knee, ankle, toe, foot), "R": ...}"""
    L = np.cross(UP, F); G = f["pelvis"]; a, b = f["legs"]
    if a["side"] @ L < b["side"] @ L: a, b = b, a
    wide = 0.5 * abs(float((a["side"] - b["side"]) @ L)); out = {}
    for side, sgn, g in (("L", 1.0, a), ("R", -1.0, b)):
        lat = [float((q - G) @ L) * sgn for q in g["th"]]; up = 0.35 * _length(g["line"]); step = max(float(np.linalg.norm(g["th"][1] - g["th"][0])), 1e-9)
        x = float(np.clip(lat[1] + min(lat[1] - lat[0], 0.0) * min(up / step, 1.5), max(0.6 * wide, 0.7 * f["r"]), max(wide, 0.7 * f["r"])))
        hip = G + sgn * x * L; line = np.concatenate([g["line"], [hip]]); knee = middle_joint(line, hip, g["ankle"])
        # a knee bends forwards: what looks like a bend to the back or to the side is a fold of cloth or a plate of armour
        ax = _unit(hip - g["ankle"]); half = _length(line); off = (knee - g["ankle"]) - ((knee - g["ankle"]) @ ax) * ax; f_ = _unit(F - (F @ ax) * ax); s_ = np.cross(ax, f_)
        ahead = max(float(off @ f_), 0.0); aside = float(np.clip(off @ s_, -0.12 * half, 0.12 * half)) if ahead > 0.02 * half else 0.0
        if ahead <= 0.02 * half: knee = 0.5 * (hip + g["ankle"]) + 0.012 * half * f_
        else: knee = g["ankle"] + ((knee - g["ankle"]) @ ax) * ax + ahead * f_ + aside * s_
        out[side] = dict(hip=hip, knee=knee, ankle=g["ankle"], toe=g["toe"], foot=g["foot"])
    return out


def sole(P, j, F, H, floor, reach=None):
    """The sole of a foot that stands on the floor -> (heel, ball, toe tip) as places on the floor, seen from
    the ankle along the direction the foot points to, and half its width. A leg without a visible foot
    stands on its own end. reach: how far to the side its own points lie at most"""
    t = (np.asarray(j["toe"]) - j["ankle"]) * [1, 1, 0]; m = float(np.linalg.norm(t)); f = _unit(t) if j["foot"] and m > 0.04 * H else np.asarray(F, float)
    q = P[(P[:, 2] < floor + 0.035 * H)]; d = q[:, :2] - np.asarray(j["ankle"])[:2]; x = d @ f[:2]; y = d @ np.array([-f[1], f[0]])
    near = (np.abs(y) < min(0.085 * H, reach or 1e9)) & (x > -0.14 * H) & (x < max(m, 0.04 * H) + 0.05 * H); x, y = x[near], y[near]
    if len(x) < 12: lo, hi, wide = -0.03 * H, max(0.6 * m, 0.03 * H), 0.03 * H
    else: lo, hi = np.quantile(x, 0.03), np.quantile(x, 0.97); wide = 0.5 * float(np.ptp(np.quantile(y, [0.04, 0.96])))
    base = np.array([j["ankle"][0], j["ankle"][1], floor]); return [base + f * v for v in (lo, lo + 0.70 * (hi - lo), hi)], wide


def print_ahead(P, body, tip, way, floor, rise=1.0):
    """A foot reaches out in front of the leg it carries, on a person as on a fox: from the middle line of the leg
    a little above the floor to the middle of its print. floor, rise: heights as shares of the body's height
    -> (way in x and y, as a share of the height) or None"""
    H = body.H; low = P[(P[:, 2] < body.z0 + (floor + 0.03) * H) & (np.linalg.norm(P[:, :2] - np.asarray(tip)[:2], axis=1) < 0.13 * H)]; z = body.height(way["P"]) - floor; m = (z > min(0.09, 0.35 * rise)) & (z < min(0.16, 0.70 * rise))
    return (low[:, :2].mean(0) - way["P"][m][:, :2].mean(0)) / H if len(low) > 9 and m.any() else None


def bulge(line, F):
    """how far the middle line of a leg bows out along F from the straight way between its ends (the hock of a dog: backwards)"""
    Q = aa_body.smooth(line, 3); ax = _unit(Q[0] - Q[-1]); off = ((Q - Q[-1]) - ((Q - Q[-1]) @ ax)[:, None] * ax) @ np.asarray(F, float); return float(off[np.abs(off).argmax()])


def tail_of(reach, skip, c, F, H):
    """a thin tail that hangs or curls at one end of an upright body: the place of its middle against c along F, or None"""
    out = None; L = np.cross(UP, F)
    for i, e in enumerate(reach.ends):
        if i in skip: continue
        w = reach.way(e["tip"], e["join"]); thin = w["r"] < 0.05 * H; m = len(thin) if thin.all() else int(np.argmin(thin)); Q = w["P"][:m]
        if m > 3 and _length(Q) > 0.16 * H and 0.08 < reach.body.height(Q[-1]) < 0.6 and abs(float((Q[-1] - c) @ L)) < 0.1 * H: out = float((Q.mean(0) - c) @ F) / H
    return out


# ----------------------------------------------------------------------------- animals
def ground_legs(reach, floor=0.0, low=0.07, least=0.05):
    """The limbs of an animal that end on the floor, toes of one foot taken together. floor: height of the
    floor as a share of the body's height -> [dict(tip, at, way, free, top, rise)], tail and hem left out"""
    B, E, k = reach.body, reach.ends, reach.k; ids = [i for i, e in enumerate(E) if B.height(e["at"]) - floor < low]; feet = []
    for i in ids:
        mates = [f for f in feet if np.linalg.norm((E[f[0]]["at"] - E[i]["at"])[:2]) < 0.16 * B.H and (min(E[f[0]]["far"], E[i]["far"]) - reach.meet(f[0], i)) * k < 0.45 * (E[i]["far"] * k) and _joined_low(reach, f[0], i, floor)]
        if mates: mates[0].append(i)
        else: feet.append([i])
    out = []
    for f in feet:
        i = f[0]; others = [g[0] for g in feet if g is not f] + [j for j in range(len(E)) if j not in sum(feet, [])]
        stop = max([reach.meet(i, j) for j in others], default=0.0); free = (E[i]["far"] - stop) * k
        if free < least: continue
        w = reach.way(E[i]["tip"], stop); n = len(w["r"]); usual = float(np.median(w["r"][max(1, n // 6):max(3, int(0.6 * n))]))
        wide = np.flatnonzero((np.arange(n) > 0.3 * n) & (w["r"] > 1.5 * usual))      # here the leg has come into the body
        if len(wide) and wide[0] > 4: w = {k_: v[:wide[0]] for k_, v in w.items()}; free = float(w["d"][-1]) / B.H
        rise = float(B.height(w["P"][-1])) - floor
        if rise < 0.45 * free or rise < 0.04: continue                  # it lies on the floor: a tail, the hem of a coat
        at = np.mean([E[j]["at"] for j in f], 0); out.append(dict(tip=E[i]["tip"], at=at, way=w, free=free, top=w["P"][-1], rise=rise, r=float(np.median(w["r"][len(w["r"]) // 3:])) / B.H))
    return out


def _joined_low(reach, i, j, floor):
    """do two ends on the floor belong to one foot? their ways meet just above the floor"""
    J = reach.meet(i, j); w = reach.way(reach.ends[i]["tip"], J); return float(reach.body.height(w["P"][-1])) - floor < 0.09


def match(found, H, want):
    """the set of `want` legs that look most alike: same length, thickness and height, side by side"""
    from itertools import combinations
    if len(found) <= want: return found
    def odd(c):
        v = np.array([[f["free"], f["rise"], 0.5 * math.log(f["r"])] for f in c]); xy = np.array([f["at"][:2] for f in c]) / H
        return float(v[:, :2].std(0).sum() * 4 + v[:, 2].std()) - 0.6 * float(np.mean([f["free"] for f in c])) + (0.0 if want != 2 else 1.5 * max(float(np.linalg.norm(xy[0] - xy[1])) - 0.5, 0))
    return list(min(combinations(found, want), key=odd))


def animal_leg(g, F, H, floor, spine, hind, aside=False):
    """Joints of one leg of an animal, from the middle line of its visible part. spine: height of the back's
    middle line; hind: does it carry the rear? aside: a bug, whose legs stand out to the sides.
    -> dict(hip, knee, ankle, toe, front: where the middle joint points to)"""
    P = aa_body.smooth(g["way"]["P"], 3)[::-1]; top, tip = P[0], P[-1]; L = _length(P); foot = np.array([tip[0], tip[1], floor])
    if aside:                                                  # body - knee, the highest place - foot
        knee = middle_joint(P[::-1], top, tip, 0.30, 0.72, 0.02); up = knee - 0.5 * (top + tip); front = _unit(up if np.linalg.norm(up) > 0.03 * L else UP + 0.5 * _unit((tip - top) * [1, 1, 0]))
        return dict(hip=top, knee=knee, ankle=aa_body.along(P, 0.90 * L), toe=foot, front=front)
    high = float(top[2]) - floor; back = float(spine) - floor
    inside = float(np.clip((high / max(back, 1e-9) - 0.36) / 0.14, 0, 1))       # a real leg goes on inside the body, a stub under a ball does not
    hip = top + UP * (0.92 * inside * (back - high)) + F * (0.01 * H * inside)
    ax = _unit(tip - top); off = ((P - top) - ((P - top) @ ax)[:, None] * ax) @ F; z = (P[:, 2] - floor) / max(high, 1e-9); mid = (z > 0.25) & (z < 0.85)
    if hind and inside > 0.3 and mid.any() and off[mid].min() < -0.030 * H:      # a hock: the heel of an animal that walks on its toes
        i = int(np.flatnonzero(mid)[off[mid].argmin()]); hock = P[i]; knee = top + F * 0.045 * H + UP * (0.18 * (hip[2] - top[2]))
        return dict(hip=hip, knee=knee, ankle=hock, toe=foot, front=F)
    low = aa_body.along(P, max(L - max(0.05 * H, 0.22 * L), 0.5 * L))
    if inside > 0.3: return dict(hip=hip, knee=top - F * (0.02 if not hind else -0.02) * H, ankle=low, toe=foot, front=-F if not hind else F)
    w = g["way"]; c, toes = corner(w, H, g["free"])                    # a stub: straight up from its middle; long toes end where the leg begins
    q = w["P"][c:] if toes and len(w["P"]) - c > 3 else P[::-1][len(P) // 4:]; axis = np.median(q[: max(3, int(0.7 * len(q)))], 0)
    hip = np.array([axis[0], axis[1], hip[2]]); low = np.array([axis[0], axis[1], floor + (min(1.15 * (w["P"][c][2] - floor) + 0.012 * H, 0.55 * (hip[2] - floor)) if toes else low[2] - floor)])
    return dict(hip=hip, knee=0.5 * (hip + low) + F * 0.012 * L, ankle=low, toe=foot, front=F)


def stick_out(reach, F, feet, o, lo, hi):
    """What else sticks out of an animal: (raised front limbs [way], tails [way]). feet: the places of its feet;
    o, lo, hi: a place on the body's axis, and where along it the hind and the front feet stand"""
    B, k, H = reach.body, reach.k, reach.body.H; L = np.cross(UP, F); up, tails = [], []; mid = 0.5 * (lo + hi)
    for i, e in enumerate(reach.ends):
        if min([np.linalg.norm(e["at"][:2] - f[:2]) for f in feet], default=9e9) < 0.12 * H and B.height(e["at"]) < 0.1: continue
        stop = max([reach.meet(i, j) for j in range(len(reach.ends)) if j != i], default=0.0); out = (e["far"] - stop) * k; w = reach.way(e["tip"], stop); r = float(np.median(w["r"])) / H; t = float((e["at"] - o) @ F); root = float((w["P"][-1] - o) @ F)
        if t < lo and root < mid and out > max(0.10, 2.2 * r) and r < 0.12: tails.append((out, w))
        elif root > mid and out > 0.16 and 0.12 < B.height(e["at"]) < 0.75 and r < 0.09 and abs(float((w["P"][: len(w["P"]) // 2].mean(0) - o) @ L)) > 0.04 * H and B.height(w["P"][-1]) < 0.75: up.append((out, w))
    return up, tails
