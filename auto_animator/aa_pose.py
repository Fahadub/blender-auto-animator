"""Auto Animator - from what a clip asks for to where every bone is (pure numpy, no bpy).

A clip turns joints in the directions of the body (forward, left, up). On top of that
 - feet are put to places: the knee and the hip follow from where the foot has to be, so a
   foot that stands on the floor stays there and does not slide;
 - a model that was caught in the middle of a movement (a runner, arms stretched out) is
   first brought into a natural stance, and the clips are played from there.
Directions: turning about L (left) by a positive angle nods forward.
"""
import math

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, float); n = float(np.linalg.norm(v)); return v / n if n > 1e-9 else v


def turn(axis, deg):
    """rotation matrix about an axis"""
    a = unit(axis); r = math.radians(deg); c, s = math.cos(r), math.sin(r); x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def between(a, b):
    """the shortest rotation that turns the direction a onto b"""
    a, b = unit(a), unit(b); n = np.cross(a, b); s = float(np.linalg.norm(n)); c = float(a @ b)
    if s < 1e-9:
        if c > 0: return np.eye(3)
        n = np.cross(a, [1.0, 0, 0]); n = n if np.linalg.norm(n) > 0.1 else np.cross(a, [0, 1.0, 0]); return turn(n, 180.0)
    return turn(n, math.degrees(math.atan2(s, c)))


def part(R, share):
    """a share of a rotation"""
    ang = math.degrees(math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    if ang < 1e-4: return np.eye(3)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-6: ax = np.linalg.eigh((R + np.eye(3)) / 2)[1][:, -1]
    return turn(ax, ang * share)


def across(v, u):
    """the part of v at right angles to the direction u, as a direction"""
    return unit(np.asarray(v, float) - float(np.dot(v, u)) * np.asarray(u, float))


def two_bones(h, a, l1, l2, front, most=0.9995):
    """The middle joint of a leg from its hip h to the ankle a; the joint points to `front`.
    An ankle farther away than the leg is long is pulled in. -> (knee, ankle)"""
    d = np.subtract(a, h); D = float(np.linalg.norm(d)); u = d / max(D, 1e-9)
    D = min(max(D, abs(l1 - l2) * 1.01 + 1e-6), (l1 + l2) * most); c = float(np.clip((l1 * l1 + D * D - l2 * l2) / (2 * l1 * D), -1, 1))
    return h + u * (l1 * c) + across(front, u) * (l1 * math.sqrt(max(1 - c * c, 0.0))), h + u * D


def _frame(u, n):
    u = unit(u); n = across(n, u); return np.stack([u, n, np.cross(u, n)], 1)


class Leg:
    """one leg: its three bones, how long they are, which way its middle joint points, its sole"""

    def __init__(self, bones, F, L, sole=None, front=None):
        (self.a, h, k), (self.b, _, a), (self.c, _, toe) = [(b[0], np.asarray(b[1], float), np.asarray(b[2], float)) for b in bones]
        self.hip, self.knee, self.ankle = h, k, a; self.l1, self.l2 = float(np.linalg.norm(k - h)), float(np.linalg.norm(a - k)); self.length = self.l1 + self.l2
        d = unit(a - h); off = (k - h) - float((k - h) @ d) * d; want = across(F if front is None else front, d)
        # the bend that the model shows, as long as it goes the right way
        self.front = unit(off) if np.linalg.norm(off) > 0.02 * self.length and unit(off) @ want > 0.35 else want
        self.side = np.cross(self.front, d)                    # the axis it bends about
        self.toes = None                                       # the bone of the toes, if the foot has one
        self.sole = sole or dict(heel=-0.03 * self.length, ball=0.03 * self.length, toe=0.05 * self.length, deep=0.05 * self.length)
        self.foot_turn = np.eye(3); self.home = a.copy(); self.ahead = unit(F); self.wide = 0.0

    def target(self, F, L, fwd=0.0, side=0.0, up=0.0, pitch=0.0, yaw=0.0):
        """Where the ankle is and how foot and toes are turned when the sole touches a place `fwd`, `side`, `up`
        away from its usual one. pitch > 0: toes up, standing on the heel; < 0: heel up, on the ball (a
        foot without toes of its own: on its tip)."""
        lat = np.cross(UP, self.ahead); S = self.sole; tip = S["ball"] if self.toes else S["ball"] + 0.75 * (S["toe"] - S["ball"])
        e = self.ahead * (S["heel"] if pitch > 0 else tip) - UP * S["deep"]; Y = turn(UP, yaw)
        R = Y @ turn(lat, -pitch); at = self.home + e + F * fwd + L * side + UP * up; bent = pitch
        if pitch < 0:                                          # the toes stay flat on the floor and hang only as far as there is room below them
            free = math.degrees(math.asin(min(max(up, 0.0) / max(S["toe"] - S["ball"], 1e-6), 1.0))); bent = max(pitch, -0.8 * free)
        return at - R @ e, R @ self.foot_turn, Y @ turn(lat, -bent) @ self.foot_turn

    def solve(self, h, a, R, spin):
        """bones for a hip at h, an ankle wanted at a and a foot turned by R -> (turns of the three bones, ankle)"""
        front = spin @ self.front; k, a = two_bones(h, a, self.l1, self.l2, front)
        d0, d1 = unit(self.ankle - self.hip), unit(a - h); n0 = np.cross(self.front, d0); n1 = np.cross(across(front, d1), d1)
        return _frame(k - h, n1) @ _frame(self.knee - self.hip, n0).T, _frame(a - k, n1) @ _frame(self.ankle - self.knee, n0).T, R, a

    def room(self, h, a, share):
        """how far the hip at h may still rise (negative: must come down) for the leg to reach a"""
        d = np.subtract(a, h); m = (share * self.length) ** 2 - d[0] ** 2 - d[1] ** 2
        return float(a[2] + math.sqrt(m) - h[2]) if m > 0 else -0.5 * self.length


def foot_bone(leg):
    """name of the foot of a leg: L, R for a person, leg1.L ... for an animal"""
    return f"foot.{leg}" if leg in ("L", "R") else leg + "_c"


def follow(rig, before):
    """Bones of a rig were moved by hand: what was measured around them goes along, and what was found out while
    the clips were made is forgotten. before: {bone: its head before}"""
    now = {b[0]: b[1] for b in rig["bones"]}
    def way(n, flat=False): d = [a - b for a, b in zip(now[n], before[n])] if n in now and n in before else [0.0] * 3; return [d[0], d[1], 0.0] if flat else d
    def shift(p, d): return [float(a + b) for a, b in zip(p, d)]
    for leg, s in (rig.get("soles") or {}).items(): s["at"] = [shift(p, way(foot_bone(leg), flat=True)) for p in s["at"]]      # the sole stays on the floor
    for leg, hip in (rig.get("pegs") or {}).items(): rig["pegs"][leg] = shift(hip, way(foot_bone(leg)))
    for bone, cloud in (rig.get("foot_points") or {}).items(): rig["foot_points"][bone] = [shift(p, way(bone)) for p in cloud]
    if rig.get("head_plane"): rig["head_plane"][0] = shift(rig["head_plane"][0], way("head"))
    for k in ("strength", "speeds", "arm_drop_share", "rest_strain", "floor_lift", "qa", "notes"): rig.pop(k, None)
    return rig


class Peg(Leg):
    """A leg so short that it has no joints to speak of (a hen, a toy sheep): one stiff piece below the body
    that steps as a whole and leans the way it swings."""

    def __init__(self, bone, hip, F, L, sole):
        n, h = bone[0], np.asarray(bone[1], float); self.a = self.b = self.c = n; self.toes = None
        self.hip = np.asarray(hip, float); self.knee = self.ankle = h; self.length = max(float(self.hip[2] - h[2]) + float(sole["deep"]), 1e-6); self.l1 = self.l2 = 0.5 * self.length
        self.front = unit(F); self.side = unit(L); self.sole = sole; self.foot_turn = np.eye(3); self.home = h.copy(); self.ahead = unit(F); self.wide = 0.0
        self.lean = 0.0 if sole["toe"] - sole["heel"] > 0.9 * self.length else 0.8      # long toes stay flat, a hoof leans

    def solve(self, h, a, R, spin):
        d = np.subtract(a, h) - (self.ankle - self.hip); ang = math.degrees(math.atan2(float(d @ self.ahead), self.length)); W = turn(np.cross(UP, self.ahead), -self.lean * max(-22.0, min(22.0, ang))) @ R
        foot = -UP * self.sole["deep"]; return W, W, W, np.asarray(a, float) + R @ foot - W @ foot      # the sole keeps its place

    def room(self, h, a, share): return 0.0


class Body:
    """The skeleton of a rig with its natural stance. Poses are given in the directions of the body."""

    def __init__(self, rig):
        self.F, self.L = unit(rig["F"]), unit(rig["L"]); self.H = float(rig["H"]); self.floor = float(rig.get("stand_z", rig.get("z0", 0.0)))
        self.names = [b[0] for b in rig["bones"]]; self.parent = {b[0]: b[3] for b in rig["bones"]}
        self.head = {b[0]: np.asarray(b[1], float) for b in rig["bones"]}; self.tail = {b[0]: np.asarray(b[2], float) for b in rig["bones"]}
        self.group = {}
        for b in rig["bones"]: self.group.setdefault(b[4], []).append(b[0])
        self.root = next((n for n in self.names if self.parent[n] is None), None)
        self.stance = {n: np.eye(3) for n in self.names}; self.shift = np.zeros(3); self.easy = {}; self.legs = {}
        by = {b[0]: b for b in rig["bones"]}; soles = rig.get("soles") or {}
        for side in ("L", "R"):
            if all(f"{p}.{side}" in by for p in ("thigh", "shin", "foot")):
                self.legs[side] = self._leg([by[f"{p}.{side}"] for p in ("thigh", "shin", "foot")], soles.get(side))
                if f"toes.{side}" in by: self.legs[side].toes = f"toes.{side}"
        for n in self.names:
            if n.endswith("_a") and n[:-2] + "_b" in by and n[:-2] + "_c" in by:
                x = (rig.get("knees") or {}).get(n[:-2]); self.legs[n[:-2]] = self._leg([by[n[:-2] + s] for s in ("_a", "_b", "_c")], soles.get(n[:-2]), x)
        for n, hip in (rig.get("pegs") or {}).items():
            b = by.get(foot_bone(n))
            if b is not None: g = self._leg([(n, hip, b[1]), (n, b[1], b[1]), b], soles.get(n)); self.legs[n] = Peg(b, hip, self.F, self.L, g.sole); self.legs[n].wide = g.wide
        if rig.get("posed") and "L" in self.legs and "R" in self.legs: self._stand_up(rig)
        self._arms(rig)

    def _leg(self, bones, sole, front=None):
        leg = Leg(bones, self.F, self.L, front=front)
        if sole:
            heel, ball, toe = (np.asarray(p, float) for p in sole["at"]); d = (toe - heel) * [1, 1, 0]
            leg.ahead = unit(d) if np.linalg.norm(d) > 0.01 * self.H else self.F
            x = [float((p - leg.ankle) @ leg.ahead) for p in (heel, ball, toe)]; leg.sole = dict(heel=x[0], ball=x[1], toe=x[2], deep=float(leg.ankle[2] - heel[2])); leg.wide = float(sole.get("wide", 0.0))
        else: leg.sole["deep"] = float(leg.ankle[2] - self.floor)
        return leg

    # ---------------------------------------------------------------- the natural stance
    def _stand_up(self, rig):
        """A figure caught in the middle of a movement: the trunk upright, the shoulders over the hips, both
        feet flat on the floor below it."""
        F, L, H = self.F, self.L, self.H; spine = [n for n in self.group.get("spine", []) if n != self.root]
        top = self.tail[spine[-1]] if spine else self.tail[self.root]; lean = top - self.head[self.root]
        ahead, aside = math.degrees(math.atan2(lean @ F, lean[2])), math.degrees(math.atan2(lean @ L, lean[2])); hips = turn(F, aside) @ turn(L, -(ahead - 4.0)) if abs(ahead) > 4 or abs(aside) > 2 else np.eye(3)
        self.stance[self.root] = hips
        if "upperarm.L" in self.head and "upperarm.R" in self.head and spine:      # shoulders turned against the hips
            s = hips @ (self.head["upperarm.L"] - self.head["upperarm.R"]); yaw = float(np.clip(math.degrees(math.atan2(-(s @ F), s @ L)), -50, 50))
            for i, n in enumerate(spine): self.stance[n] = turn(UP, -yaw * (i + 1) / len(spine)) @ hips
        else:
            for n in spine: self.stance[n] = hips
        for n in self.group.get("neck", []): self.stance[n] = part(self.stance[self.parent[n]], 0.5)
        # both feet: turned to the front, as flat as a foot on the floor
        down = math.radians(15.0); deep = []
        for leg in self.legs.values():
            foot = self.tail[leg.toes or leg.c] - self.head[leg.c]; m = float(np.linalg.norm(foot)); lat = np.cross(leg.front, unit(leg.ankle - leg.knee))
            leg.foot_turn = _frame(F * math.cos(down) - UP * math.sin(down), L) @ _frame(foot, lat).T; leg.ahead = F.copy()
            cloud = rig.get("foot_points", {}).get(leg.c)
            if cloud is not None and len(cloud) > 20:
                q = (np.asarray(cloud, float) - leg.ankle) @ leg.foot_turn.T; x = q @ F; z = float(np.quantile(q[:, 2], 0.03))
                leg.sole = dict(heel=float(np.quantile(x, 0.03)), ball=float(np.quantile(x, 0.03) + 0.7 * np.ptp(np.quantile(x, [0.03, 0.97]))), toe=float(np.quantile(x, 0.97)), deep=-z)
            else: leg.sole = dict(heel=-0.3 * m, ball=0.6 * m, toe=m, deep=0.35 * m)
            deep.append(leg.sole["deep"])
        root = self.head[self.root]; at = {k: root + hips @ (leg.hip - root) for k, leg in self.legs.items()}; high = min(self.floor + leg.sole["deep"] + 0.985 * leg.length for leg in self.legs.values())
        self.shift = UP * (high - float(np.mean([p[2] for p in at.values()])))
        for k, leg in self.legs.items():
            p = at[k] + self.shift; sgn = 1.0 if k == "L" else -1.0; y = float((p - self.head[self.root] - self.shift) @ L) * sgn       # a hand's breadth between the feet
            leg.home = np.array([p[0], p[1], self.floor + leg.sole["deep"]]) + L * sgn * (max(y + 0.012 * H, 1.25 * leg.wide + 0.012 * H, 0.055 * H) - y)
            for n, R in zip((leg.a, leg.b, leg.c), leg.solve(p, leg.home, leg.foot_turn, np.eye(3))[:3]): self.stance[n] = R
            if leg.toes: self.stance[leg.toes] = leg.foot_turn

    def _arms(self, rig):
        """Arms that the model holds out for the sake of modelling (T-pose) or of its pose are let down.
        stance: arms that must come down for every clip; easy: arms that are fine as they are, but hang
        freely when the figure walks or uses its hands."""
        hang = rig.get("arm_hang") or {}; free = rig.get("arm_free") or {}
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            u, f = "upperarm." + side, "forearm." + side
            if u not in self.head or f not in self.head or free.get(side, 0) < 0.5: continue
            base = self.stance[self.parent[u]]; du, df = unit(base @ (self.tail[u] - self.head[u])), unit(base @ (self.tail[f] - self.head[f]))
            out = math.degrees(math.acos(float(np.clip(-du[2], -1, 1)))); bend = math.degrees(math.acos(float(np.clip(du @ df, -1, 1)))); low = float(hang.get(side, 14.0))
            t = math.radians(low); want = unit(-UP * math.cos(t) + self.L * sgn * math.sin(t) + self.F * 0.05); Nu = between(du, want)
            fore = unit(want * math.cos(math.radians(14.0)) + self.F * math.sin(math.radians(14.0))); Nf = between(Nu @ df, fore) @ Nu if bend > 24 or (Nu @ df) @ self.F < -0.05 else Nu
            down = {u: Nu @ base, f: Nf @ base}
            if out > low + 12 and (rig.get("posed") or out > 52 or (bend < 26 and out > low + 18)): self.stance.update(down)
            else:
                self.stance.update({u: base, f: base})
                if out > low + 12 or bend > 45: self.easy.update(down)
        self._full = (dict(self.stance), dict(self.easy)); self._bases = {a + s: self.parent["upperarm" + s] for s in (".L", ".R") for a in ("upperarm", "forearm") if a + s in self.head}

    def let_down(self, share):
        """how much of the way down the held-out arms go (settled on the mesh, see aa_blender)"""
        for n, p in self._bases.items():
            base = self._full[0][p]; self.stance[n] = part(self._full[0][n] @ base.T, share) @ base
            if n in self._full[1]: self.easy[n] = part(self._full[1][n] @ base.T, share) @ base

    # ---------------------------------------------------------------- poses
    def trunk(self, turns, move, easy=0.0):
        """turns and places of all bones but for the feet that are put to places
        turns: {bone: rotation in the directions of the body}, move: of the root; easy: 0..1, how far arms hang freely"""
        W, X = {}, {}; I = np.eye(3)
        def rest(n): return part(self.easy[n] @ self.stance[n].T, easy) @ self.stance[n] if easy > 0 and n in self.easy else self.stance[n]
        for n in self.names:
            p = self.parent[n]; C = turns.get(n, I)
            if p is None: W[n] = C @ rest(n); X[n] = self.head[n] + self.shift + move
            else: W[n] = W[p] @ rest(p).T @ C @ rest(n); X[n] = X[p] + W[p] @ (self.head[n] - self.head[p])
        return W, X

    def spin(self, W, leg):
        """how far the body that carries a leg is turned about the vertical: knees point with it"""
        p = self.parent[leg.a]; f = W[p] @ self.stance[p].T @ self.F; a = math.degrees(math.atan2(np.cross(self.F, f)[2], self.F @ f)); return turn(UP, 0.6 * a)

    def pose(self, turns, move=(0.0, 0.0, 0.0), feet=None, easy=0.0):
        """-> (turns of all bones against their rest, places of their heads). feet: {leg: dict(at: ankle, turn, toes: turn of the toes, share)};
        share < 1 mixes the placed foot with the one that only hangs on its hip"""
        W, X = self.trunk(turns, np.asarray(move, float), easy)
        for k, t in (feet or {}).items():
            leg = self.legs[k]; s = t.get("share", 1.0)
            if isinstance(leg, Peg):
                p = self.parent[leg.c]; R, _, _, a = leg.solve(X[p] + W[p] @ (leg.hip - self.head[p]), t["at"], t["turn"], None); W[leg.c] = R if s >= 1 else part(R @ W[leg.c].T, s) @ W[leg.c]; X[leg.c] = X[leg.c] + s * (a - X[leg.c]); continue
            Wa, Wb, Wc, a = leg.solve(X[leg.a], t["at"], t["turn"], self.spin(W, leg))
            for n, R in ((leg.a, Wa), (leg.b, Wb), (leg.c, Wc)) + (((leg.toes, t["toes"]),) if leg.toes else ()): W[n] = R if s >= 1 else part(R @ W[n].T, s) @ W[n]
            X[leg.b] = X[leg.a] + W[leg.a] @ (leg.knee - leg.hip); X[leg.c] = X[leg.b] + W[leg.b] @ (leg.ankle - leg.knee)
            if leg.toes: X[leg.toes] = X[leg.c] + W[leg.c] @ (self.head[leg.toes] - self.head[leg.c])
        return W, X

    def room(self, turns, move, feet, share=0.985):
        """how far the hips may still rise before a foot is pulled off its place (negative: how far they must come down)"""
        W, X = self.trunk(turns, np.asarray(move, float)); r = [self.legs[k].room(X[self.legs[k].a], t["at"], share) for k, t in feet.items() if t.get("hold", True) and not isinstance(self.legs[k], Peg)]
        return min(r) if r else 0.0
