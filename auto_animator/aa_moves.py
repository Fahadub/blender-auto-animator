"""Auto Animator - the livelier part of the animation library.

Every function takes an Anim (see aa_blender) and bakes one clip into it. A pose is
written as {bone: [(axis, degrees), ...]} in the directions of the body: turning about L
(left) by a positive angle nods forward, about U (up) turns to the left, about F (front)
raises the left side. "_loc" moves a bone, "_scale" stretches it, "_air" lifts the whole
body off the floor after its feet have been set on it.

All angles are those of a relaxed, clearly visible movement; Anim multiplies them by the
strength that is being tried (see animate() in aa_blender). "_feet" puts feet to places: a leg
that a clip does not mention keeps its foot where it stands, whatever the body does above it.
"""
import math

from mathutils import Quaternion, Vector

from . import aa_gait

FPS = 30

# clips that end somewhere else than they began, or that are one single action: a game
# plays them once instead of looping them
ONCE = {"Jump", "Hit", "Die", "Attack", "Cast"}


def _s(x): return math.sin(x)
def _c(x): return math.cos(x)
def _pos(x): return x if x > 0 else 0.0


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def window(t, a, b, c, d):
    """0 before a, rises to 1 at b, stays until c, back to 0 at d"""
    return ease((t - a) / max(b - a, 1e-6)) * (1.0 - ease((t - c) / max(d - c, 1e-6)))


def legs_of(a):
    """names of the legs of an animal, without the joint letter: leg1.L ..."""
    return sorted(a.body.legs) if a.body.legs else sorted({b.rsplit("_", 1)[0] for b in a.groups.get("leg", []) if "_" in b})


def where(a, bone, axis):
    """place of the head of a bone along one of the body's directions"""
    b = next(x for x in a.rig["bones"] if x[0] == bone)
    return Vector(b[1]).dot(axis)


def front_and_hind(a):
    legs = legs_of(a)
    if not legs: return [], []
    x = {n: float(a.body.legs[n].hip @ a.body.F) if n in a.body.legs else where(a, n + "_a", a.F) for n in legs}
    mid = 0.5 * (min(x.values()) + max(x.values()))
    return [n for n in legs if x[n] > mid], [n for n in legs if x[n] <= mid]


def _tail(a, d, ph, amp=4.0, lift=0.0, speed=1):
    """the tail swings behind the body; lift > 0 raises it"""
    for i, b in enumerate(a.groups.get("tail", [])):
        d[b] = [(a.U, (amp + 0.7 * amp * i) * _s(speed * ph - 0.6 * i))] + ([(a.L, lift * (1.0 + 0.3 * i))] if lift else [])


def _wings(a, d, amount):
    for b in a.groups.get("wing", []):
        ax, sgn = a.hinge(b); d[b] = [(ax, sgn * amount * (1.0 if b.startswith("wing1") else 0.55))]


# ----------------------------------------------------------------------------- people
def person_leg(a, d, side, thigh, knee, foot=0.0, roll=0.0):
    """One leg: the thigh (forward is positive), the bend of the knee, and how far the toes
    point down in the end. The ankle makes up for the other two, so that a foot on the
    floor lies flat."""
    if not a.has("thigh." + side): return
    d["thigh." + side] = [(a.L, -thigh)] + ([(a.F, roll)] if roll else [])
    d["shin." + side] = [(a.L, knee)]
    d["foot." + side] = [(a.L, max(-38.0, min(38.0, foot + thigh - knee)))]


def person_arm(a, d, side, swing=0.0, out=0.0, elbow=0.0, twist=0.0):
    """One arm: the upper arm (forward is positive), away from the body, and the bend of the elbow"""
    if not a.has("upperarm." + side): return
    sgn = 1.0 if side == "L" else -1.0
    d["upperarm." + side] = [(a.F, sgn * out), (a.L, -swing)] + ([(a.U, sgn * twist)] if twist else [])
    d["forearm." + side] = [(a.L, -elbow)]


def loose(a, side):
    """does this arm hang free of the body?"""
    return a.rig.get("arm_free", {}).get(side, 0) >= 0.5 and a.has("forearm." + side)


def foot(d, leg, **where):
    """puts the foot of a leg to a place, counted from where it stands: fwd, side, up, pitch, yaw, hold, share"""
    d.setdefault("_feet", {})[leg] = where


def leg_length(a): return min(l.length for l in a.body.legs.values())


def on_the_way(a, gait, make, least=0.45, dip=0.055):
    """The longest stride of a gait that these legs can do without the hips sinking by more than `dip`
    of their length. make(stride) -> the clip. Plays it, and notes how fast the floor runs."""
    a.even = True; full = gait.reach * leg_length(a); k = 1.0
    while k > least and a.lowest(make(full * k)) < -dip: k -= 0.06
    a.bake(make(full * k)); a.speed = full * k * a.gain * FPS / a.n


def give(a):
    """How much the trunk of an animal may move over its feet: 1 on long legs, little on stubs, which cannot
    make up for it"""
    return min(1.0, leg_length(a) / (0.42 * a.H)) ** 1.5 if a.body.legs else 1.0


def rolls(a):
    """how much of a step is done by the turn of the foot: hooves and stubs hardly roll"""
    l = leg_length(a); return min(1.0, max(0.25, (l / a.H - 0.10) / 0.25))


def person_idle(a):
    """standing at ease: the weight goes from one foot to the other, the chest breathes"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    spine = g.get("spine", [])[1:]
    def fn(ph, f):
        d = {}; w = _s(ph); breath = _s(2 * ph)
        for side, sg in (("L", 1.0), ("R", -1.0)):
            if a.has("upperarm." + side): person_arm(a, d, side, swing=2.0 * _s(ph + 0.6 * sg), out=2.0 + 1.6 * breath, elbow=3 + 3 * breath)
        d["hips"] = [(F, 1.5 * w), (U, 1.2 * _s(ph - 0.4))]
        for b in spine: d[b] = [(F, -2.0 * w / len(spine)), (L, 1.9 * breath / len(spine))]
        for b in g.get("neck", []): d[b] = [(U, 3.0 * _s(ph - 1.0)), (L, -0.8 * breath)]
        for b in g.get("head", []): d[b] = [(U, 4.0 * _s(ph - 1.3)), (L, 1.5 * _s(2 * ph - 0.5))]
        d["_loc"] = {"hips": L * (0.013 * H * w) - U * (0.003 * H * (1 - breath))}
        return d
    a.bake(fn)


def person_strike(a):
    """A blow from above: the right arm is swung back over the head while the body turns away,
    then comes down in front with the whole trunk behind it and a step forward."""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", [])[1:]; a.easy = 0.6
    lead = "R" if loose(a, "R") else "L"; other = "L" if lead == "R" else "R"
    sg = 1.0 if lead == "R" else -1.0; l = leg_length(a) if a.body.legs else 0.4 * H
    def fn(ph, f):
        t = f / n; d = {}
        wind = window(t, 0.0, 0.32, 0.36, 0.47)
        hit = window(t, 0.38, 0.49, 0.58, 1.0); step = window(t, 0.30, 0.46, 0.62, 0.92)
        person_arm(a, d, lead, swing=128 * wind + 34 * hit, out=10 * wind, elbow=74 * wind + 14 * hit)
        if loose(a, other): person_arm(a, d, other, swing=-12 * wind - 26 * hit, out=10, elbow=26 + 20 * hit)
        if other in a.body.legs:                                         # a step into the blow, the heel behind comes up
            foot(d, other, fwd=0.34 * l * step, up=0.30 * l * step * (1 - step), pitch=26 * step * (1 - step) * (1 if t < 0.5 else -1))
            foot(d, lead, pitch=-22 * hit)
        d["hips"] = [(U, sg * (-9 * wind + 12 * hit))]
        for b in spine: d[b] = [(U, sg * (-20 * wind + 24 * hit) / len(spine)), (L, (-10 * wind + 20 * hit) / len(spine))]
        for b in g.get("head", []): d[b] = [(U, sg * (17 * wind - 20 * hit)), (L, 4 * wind - 9 * hit)]
        d["_loc"] = {"hips": F * (l * (-0.07 * wind + 0.21 * hit)) - U * (l * (0.02 * wind + 0.07 * hit))}
        return d
    a.bake(fn)
    a.rig["attack_marks"] = dict(frames=n, windup_end=round(0.36 * n), impact=round(0.49 * n), paw=None)


def person_walk(a, run=False):
    """One foot after the other. The feet travel with the floor and carry the body over them; the hips
    lean over the foot that stands, the shoulders turn against the hips, the arms go with the other leg."""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    spine = g.get("spine", [])[1:]; legs = a.body.legs; a.easy = 1.0
    swing = min(a.rig.get("arm_free", {}).values(), default=0) >= 0.5
    def upper(d, p, k):                                                  # p: phase of the left foot, 0: it comes down
        c = _c(2 * math.pi * p); lean = _c(2 * math.pi * (p - 0.16)) * (0.6 if run else 1.0)
        if swing:
            for side, q in (("L", p), ("R", p + 0.5)):
                ahead = -_c(2 * math.pi * (q - 0.03))                    # 1: the arm is in front, the leg of its side behind
                if run: person_arm(a, d, side, swing=-6 + 36 * ahead, out=5, elbow=76 + 14 * _pos(ahead))
                else: person_arm(a, d, side, swing=1 + 21 * ahead, out=2.5, elbow=4 + 17 * _pos(ahead))
        d["hips"] = [(U, -5.0 * k * c), (F, 3.0 * lean)]
        for b in spine:
            w = 1.0 / len(spine); d[b] = [(U, 10.5 * k * w * c), (F, -3.4 * w * lean), (L, (11.0 if run else 2.5) * w)]
        for b in g.get("neck", []): d[b] = [(U, -2.7 * k * c), (L, -4.5 if run else -0.8)]
        for b in g.get("head", []): d[b] = [(U, -2.7 * k * c), (L, (-4.5 if run else -1.2) + 1.0 * _c(4 * math.pi * p))]
    k = 1.5 if run else 1.0
    if not legs:                                                         # nothing to be seen of the legs: it sways along
        def fn(ph, f):
            d = {}; p = f / a.n; upper(d, p, k); d["hips"] = [(U, -5.0 * k * _c(ph)), (F, 3.6 * k * _s(ph)), (L, 3.0 if run else 0.0)]
            d["_loc"] = {"hips": L * (0.012 * H * _s(ph)) + U * (0.012 * k * H * abs(_s(ph)))}
            if run: d["_air"] = 0.045 * H * _pos(-_c(2 * ph))
            return d
        return a.bake(fn)
    G = aa_gait.PERSON["Run" if run else "Walk"]; l = leg_length(a); B = a.body; mid = B.head["hips"] + B.shift; Fn, Ln = B.F, B.L
    home = {n: float((x.home - mid) @ Fn) for n, x in legs.items()}; centre = min(max(sum(home.values()) / len(home), -0.10 * l), 0.16 * l); across_ = {}
    for n, x in legs.items():                                            # the feet come under the hips, however wide the model stands
        sg = 1.0 if n == "L" else -1.0; y = float((x.home - mid) @ Ln) * sg; hip = float((x.hip - B.head["hips"]) @ Ln) * sg
        across_[n] = sg * (max(0.25 * y + 0.75 * 0.80 * hip if y > hip else y, min(1.12 * x.wide + 0.004 * H, y), 0.03 * H) - y)
    roll = 1.0 if all(x.sole["toe"] - x.sole["heel"] > 0.24 * l for x in legs.values()) and l > 0.25 * H else 0.45       # hooves and stubs hardly roll
    def make(S):
        def fn(ph, f):
            d = {}; p = f / a.n; upper(d, p, k)
            for n, q in (("L", p), ("R", p + 0.5)):
                x, up, pitch, down = G.foot(q); foot(d, n, fwd=a.full(centre - home[n]) + x * S, side=a.full(across_[n]), up=up * l, pitch=roll * pitch, hold=down or not run)
            bob = 0.055 * l * -_c(4 * math.pi * (p - 0.5 * G.duty)) if run else 0.022 * l * _c(4 * math.pi * (p - 0.31))
            d["_loc"] = {"hips": L * (0.030 * l * (0.5 if run else 1.0) * _c(2 * math.pi * (p - 0.31))) + U * bob + F * (0.03 * l if run else 0.0)}
            return d
        return fn
    on_the_way(a, G, make, dip=0.10 if run else 0.055)


def person_jump(a):
    """gathers in the knees, pushes off from the toes, draws up the legs and lands softly"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", [])[1:]; legs = a.body.legs; l = leg_length(a) if legs else 0.4 * H; a.easy = 1.0
    def fn(ph, f):
        t = f / n; d = {}
        down = window(t, 0.0, 0.17, 0.19, 0.285) + 0.8 * window(t, 0.70, 0.79, 0.81, 1.0)
        r = (t - 0.285) / 0.445; fly = 0 < r < 1; air = 4 * r * (1 - r) if fly else 0.0
        push = window(t, 0.20, 0.285, 0.30, 0.42); tuck = window(t, 0.32, 0.47, 0.55, 0.71); up = window(t, 0.20, 0.36, 0.52, 0.80)
        for side in legs:
            e = 1.0 if side == "L" else 0.6                              # not both knees alike: less like a toy
            foot(d, side, fwd=l * (0.10 * tuck * e - 0.03 * push), up=l * 0.30 * tuck * e, pitch=-38 * push - 14 * tuck - 10 * window(t, 0.62, 0.70, 0.72, 0.77), hold=not fly)
        for side in ("L", "R"):
            if loose(a, side): person_arm(a, d, side, swing=-36 * down + 118 * up, out=8 + 16 * up, elbow=22 * down + 18 * up)
        for b in spine: d[b] = [(L, (22 * down - 7 * up) / len(spine))]
        for b in g.get("head", []): d[b] = [(L, -9 * down - 5 * up)]
        d["hips"] = [(L, 12 * down)]
        d["_loc"] = {"hips": U * (l * (-0.30 * down + 0.05 * push)) - F * (0.07 * l * down)}
        d["_air"] = a.full(0.30 * H * air)                               # as high as ever, however gentle the limbs
        return d
    a.bake(fn)


def person_dance(a):
    """hips from side to side, the free heel comes up, arms that answer: two bars of eight"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    spine = g.get("spine", [])[1:]; legs = a.body.legs; l = leg_length(a) if legs else 0.4 * H; a.easy = 1.0
    def fn(ph, f):
        d = {}; b2 = 2 * ph
        s = _s(b2); hit = abs(_c(b2))                                    # s: hips to the left (+) or right
        for side, sg in (("L", 1.0), ("R", -1.0)):
            idle = _pos(-sg * s)                                         # this leg carries no weight
            if side in legs: foot(d, side, pitch=-30 * idle ** 1.3, side=-sg * 0.05 * l * idle, yaw=-sg * 9 * idle)
            if loose(a, side):
                w = _s(b2 + (0 if side == "L" else math.pi) + 0.5)
                person_arm(a, d, side, swing=26 + 22 * w, out=26 + 14 * _s(ph) * sg, elbow=84 + 26 * w)
        d["hips"] = [(F, 5.5 * s), (U, 6.0 * _s(ph))]
        for b in spine: d[b] = [(F, -10.0 * s / len(spine)), (U, -12.0 * _s(ph) / len(spine)), (L, 3.0 * hit / len(spine))]
        for b in g.get("head", []): d[b] = [(F, 6.0 * _s(b2 - 0.5)), (L, 5.0 * hit)]
        d["_loc"] = {"hips": L * (0.085 * l * s) - U * (l * (0.035 + 0.045 * hit))}
        return d
    a.bake(fn)


def person_cheer(a):
    """both arms fly up and pump, the heels leave the ground"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    spine = g.get("spine", [])[1:]; legs = a.body.legs; l = leg_length(a) if legs else 0.4 * H; a.easy = 1.0
    def fn(ph, f):
        d = {}; pump = 0.5 + 0.5 * _s(2 * ph)
        for side in ("L", "R"):
            if loose(a, side): person_arm(a, d, side, swing=128 + 22 * pump, out=16, elbow=52 - 34 * pump)
            if side in legs: foot(d, side, pitch=-24 * pump ** 1.5)
        for b in spine: d[b] = [(L, -5.0 * pump / len(spine)), (U, 5.0 * _s(ph) / len(spine))]
        for b in g.get("head", []): d[b] = [(L, -9.0 * pump)]
        d["_loc"] = {"hips": U * (l * (-0.10 * (1 - pump) + 0.035 * pump))}
        d["_air"] = 0.045 * H * _pos(_s(2 * ph)) ** 3
        return d
    a.bake(fn)


def person_talk(a):
    """chatting: one hand and then the other underlines what is said, the head nods and turns, the weight
    rests on one leg and then on the other"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    spine = g.get("spine", [])[1:]; a.easy = 0.8
    def fn(ph, f):
        d = {}; w = _s(ph)
        for side, q in (("R", 0.0), ("L", 2.6)):
            if not loose(a, side): continue
            say = 0.5 + 0.5 * _s(ph + q); beat = 0.5 + 0.5 * _s(3 * ph + q)
            person_arm(a, d, side, swing=4 + 20 * say, out=4 + 4 * beat * say, elbow=16 + 50 * say + 12 * beat * say, twist=-14 * say)
        d["hips"] = [(F, 1.8 * w), (U, 2.0 * _s(ph - 0.5))]
        for b in spine: d[b] = [(F, -2.4 * w / len(spine)), (U, 3.0 * _s(ph) / len(spine)), (L, 1.2 * _s(2 * ph) / len(spine))]
        for b in g.get("neck", []): d[b] = [(L, 1.5 * _s(2 * ph - 0.5))]
        for b in g.get("head", []): d[b] = [(U, 6.0 * _s(ph - 0.6)), (L, 3.5 * _s(3 * ph)), (F, 2.0 * _s(ph))]
        d["_loc"] = {"hips": L * (0.013 * H * w)}
        return d
    a.bake(fn)


def person_work(a):
    """hammering: the arm goes up beside the head and comes down in front, trunk and knees go along; the
    other hand holds the piece"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    spine = g.get("spine", [])[1:]; l = leg_length(a) if a.body.legs else 0.4 * H; k = 0.4 + 0.6 * give(a); a.easy = 1.0
    lead, other, sg = ("R", "L", 1.0) if loose(a, "R") else ("L", "R", -1.0); up = aa_gait.curve([(0.0, 1.0), (0.22, 0.0), (0.34, 0.04), (0.50, 0.12), (0.86, 1.0)])      # slowly up, quickly down
    def fn(ph, f):
        x = up(f / a.n); d = {}
        person_arm(a, d, lead, swing=36 + 66 * x, out=6 * x, elbow=22 + 80 * x)
        if loose(a, other): person_arm(a, d, other, swing=28, out=2, elbow=54, twist=-16)
        d["hips"] = [(L, 5.0 * k * (1 - x))]
        for b in spine: d[b] = [(L, k * (6 + 14 * (1 - x)) / len(spine)), (U, sg * (5 - 11 * x) / len(spine))]
        for b in g.get("head", []): d[b] = [(L, 5.0)]
        d["_loc"] = {"hips": U * (-l * (0.03 + 0.05 * (1 - x))) - F * (0.05 * l * (1 - x))}
        return d
    a.bake(fn)


def person_gather(a):
    """down on bent knees, both hands pick something off the ground, and up again"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", [])[1:]; legs = a.body.legs; l = leg_length(a) if legs else 0.4 * H; k = 0.4 + 0.6 * give(a); a.easy = 1.0
    def fn(ph, f):
        t = f / n; d = {}; dn = window(t, 0.02, 0.32, 0.70, 0.98); pick = window(t, 0.26, 0.36, 0.64, 0.74)
        for side, q in (("L", 0.0), ("R", math.pi)):
            if loose(a, side): person_arm(a, d, side, swing=62 * k * dn + 9 * pick * _s(5 * ph + q), out=3 * dn, elbow=14 * dn + 13 * pick * (1 + _s(5 * ph + q)), twist=-8 * dn)
        if "R" in legs: foot(d, "R", pitch=-15 * dn)                     # a heel comes off the ground
        d["hips"] = [(L, 20.0 * k * dn)]
        for b in spine: d[b] = [(L, 38.0 * k * dn / len(spine))]
        for b in g.get("neck", []) + g.get("head", []): d[b] = [(L, -9.0 * k * dn)]
        d["_loc"] = {"hips": U * (-0.33 * l * dn) - F * (0.15 * l * dn)}
        return d
    a.bake(fn)


def rod(a, d, pull=0.0, share=1.0):
    """both hands hold a rod in front of the belly"""
    if loose(a, "R"): person_arm(a, d, "R", swing=share * (18 + 6 * pull), out=2 * share, elbow=share * (62 + 22 * pull), twist=-12 * share)
    if loose(a, "L"): person_arm(a, d, "L", swing=share * (28 + 4 * pull), out=0.0, elbow=share * (56 + 16 * pull), twist=-24 * share)


def person_fish(a):
    """a rod held over the water: a light sway, and once a short pull"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", [])[1:]; l = leg_length(a) if a.body.legs else 0.4 * H; a.easy = 1.0
    def fn(ph, f):
        d = {}; w = _s(ph); pull = window(f / n, 0.55, 0.62, 0.66, 0.82); rod(a, d, pull)
        d["hips"] = [(F, 1.2 * w)]
        for b in spine: d[b] = [(L, (4.0 - 9.0 * pull) / len(spine)), (U, 2.0 * w / len(spine)), (F, -1.6 * w / len(spine))]
        for b in g.get("head", []): d[b] = [(L, 6.0), (U, 5.0 * w)]
        d["_loc"] = {"hips": L * (0.010 * H * w) - U * (0.02 * l) - F * (0.04 * l * pull)}
        return d
    a.bake(fn)


def person_cast(a):
    """one throw with a rod: back over the shoulder, a quick swing forward, and then it is held as in Fish"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", [])[1:]; legs = a.body.legs; l = leg_length(a) if legs else 0.4 * H; a.easy = 1.0
    lead, other, sg = ("R", "L", 1.0) if loose(a, "R") else ("L", "R", -1.0)
    def fn(ph, f):
        t = f / n; d = {}; back = window(t, 0.0, 0.32, 0.36, 0.48); fwd = window(t, 0.37, 0.48, 0.54, 0.82); hold = ease((t - 0.54) / 0.36); rod(a, d, 0.0, hold)
        for side, x in ((lead, (100 * back + 58 * fwd, 12 * back, 100 * back + 12 * fwd)), (other, (24 * back + 14 * fwd, 4 * back, 34 * back + 22 * fwd))):
            if loose(a, side): d["upperarm." + side] = d["upperarm." + side] + [(L, -x[0]), (F, (1.0 if side == "L" else -1.0) * x[1])]; d["forearm." + side] = d["forearm." + side] + [(L, -x[2])]
        if lead in legs: foot(d, lead, pitch=-20 * fwd)
        d["hips"] = [(U, sg * (-6 * back + 7 * fwd))]
        for b in spine: d[b] = [(U, sg * (-15 * back + 14 * fwd) / len(spine)), (L, (-8 * back + 13 * fwd + 4 * hold) / len(spine))]
        for b in g.get("head", []): d[b] = [(U, sg * (13 * back - 12 * fwd)), (L, 6 * hold)]
        d["_loc"] = {"hips": F * (l * (-0.06 * back + 0.13 * fwd)) - U * (l * (0.02 * hold + 0.04 * fwd))}
        return d
    a.bake(fn)


def person_die(a):
    """struck, the knees give way, the body falls on its back and stays there"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", [])[1:]; legs = a.body.legs; l = leg_length(a) if legs else 0.4 * H
    def fn(ph, f):
        t = f / n; d = {}
        hit = window(t, 0.0, 0.09, 0.14, 0.34)
        fall = ease((t - 0.16) / 0.40) ** 1.6
        bounce = window(t, 0.56, 0.62, 0.63, 0.72)
        buckle = window(t, 0.10, 0.30, 0.36, 0.62); held = 1.0 - ease((t - 0.20) / 0.18)
        for side in ("L", "R"):
            e = 1.0 if side == "L" else 0.6
            person_leg(a, d, side, 30 * buckle * e + 9 * fall * e, 62 * buckle * e + 20 * fall * e, foot=14 * fall)
            if held > 0 and side in legs: foot(d, side, share=held, pitch=18 * fall)       # the feet hold as long as they can
            if a.has("upperarm." + side): person_arm(a, d, side, swing=26 * hit + 18 * buckle - 6 * fall, out=20 * hit + 46 * fall, elbow=26 * hit + 14 * fall)
        d["hips"] = [(L, a.full(-86.0 * fall + 4.0 * bounce)), (U, a.full(7.0 * fall))]
        for b in spine: d[b] = [(L, (-15.0 * hit + 14.0 * buckle * (1 - fall)) / len(spine)), (U, 9.0 * hit / len(spine))]
        for b in g.get("head", []): d[b] = [(L, -16.0 * hit + 9.0 * bounce), (U, 24.0 * fall)]
        d["_loc"] = {"hips": F * a.full(-0.34 * H * fall) - U * a.full(0.30 * l * buckle * held)}
        d["_air"] = 0.012 * H * bounce
        return d
    a.bake(fn)


# ----------------------------------------------------------------------------- four legs, birds, bugs
def beast_leg(a, d, n, swing, knee=0.0, foot=0.0):
    """One leg of an animal: the whole leg forward (positive), the bend in the middle, the toes"""
    if not a.has(n + "_a"): d[n + "_c"] = [(a.L, max(-30.0, min(30.0, -swing)))]; return
    d[n + "_a"] = [(a.L, -swing)]
    if a.has(n + "_b"): d[n + "_b"] = [(a.L, knee)]
    if a.has(n + "_c"): d[n + "_c"] = [(a.L, max(-30.0, min(30.0, foot + 0.6 * (swing - knee))))]


def shortness(a):
    """0: long legs that carry the walk, 1: stubs, the body has to rock along"""
    if not a.body.legs: return 1.0
    return min(max((0.34 - sum(x.length for x in a.body.legs.values()) / len(a.body.legs) / a.H) / 0.26, 0.0), 1.0)


def carry(a): return [n for n in legs_of(a) if n in a.body.legs]


def beast_walk(a, gait="Walk"):
    """Walk: one foot after the other. Trot: crosswise pairs. Run: a gallop, the hind legs
    push off together and the front legs reach out, the back works along."""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    fore, hind = front_and_hind(a); spine = g.get("spine", []); root = spine[0]; legs = a.body.legs
    def offset(n):                                                       # when this foot comes down, as a share of the cycle
        left = n.endswith(".L"); front = n in fore
        if gait == "Walk": return (0.0 if left else 0.5) + (0.25 if front else 0.0)
        if gait == "Trot": return 0.0 if front == left else 0.5
        return (0.0 if left else 0.09) + (0.45 if front else 0.0)
    G = aa_gait.BEAST[gait]; l = leg_length(a); short = 0.35 * shortness(a); easy = give(a); roll = rolls(a); wide = {n: float((legs[n].home - a.body.head[root]) @ a.body.L) for n in fore + hind}
    k = {"Walk": 1.0, "Trot": 1.3, "Run": 2.4}[gait]
    def make(S):
        def fn(ph, f):
            d = {}; p = f / a.n
            for n in fore + hind:
                x, up, pitch, down = G.foot(p - offset(n)); foot(d, n, fwd=x * S, side=-0.12 * easy * wide[n], up=up * l, pitch=roll * pitch, hold=down)
            if gait == "Run":                                            # gathered when the front feet leave, stretched when the hind feet have pushed
                q = 2 * math.pi * (p - 0.20)
                d[root] = [(L, 7.0 * easy * _s(q))]
                for b in spine[1:]: d[b] = [(L, -8.0 * easy * _s(q - 0.5) / max(len(spine) - 1, 1))]
                nod = 6.0 * _s(q - 0.7); d["_loc"] = {root: U * (l * 0.13 * _c(q - 2.6))}
            else:
                d[root] = [(U, 1.8 * k * _s(ph)), (F, (1.4 + 4.0 * short) * _c(ph))]
                for b in spine[1:]: d[b] = [(U, -2.2 * k * _s(ph) / max(len(spine) - 1, 1))]
                nod = (2.6 + 1.6 * short) * k * _s(2 * ph); d["_loc"] = {root: U * (l * (0.05 if gait == "Trot" else 0.018) * _c(2 * ph + 0.6)) + L * (0.03 * l * _s(ph))}
            for b in g.get("neck", []): d[b] = [(L, nod)]
            for b in g.get("head", []): d[b] = [(L, -0.7 * nod), (U, 1.5 * _s(ph))]
            _tail(a, d, ph, amp=3.0 * k, lift={"Walk": 0.0, "Trot": 2.0, "Run": 5.0}[gait])
            _wings(a, d, 2.0 * _s(2 * ph))
            return d
        return fn
    on_the_way(a, G, make, dip={"Walk": 0.06, "Trot": 0.09, "Run": 0.14}[gait])


def bird_walk(a, run=False):
    """short quick steps; the head goes back and forth so that it stands still in the air for a moment"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    legs = carry(a); spine = g.get("spine", []); root = spine[0]; short = 0.5 * shortness(a); G = aa_gait.BIRD["Run" if run else "Walk"]; l = leg_length(a); k = 1.4 if run else 1.0; roll = rolls(a)
    def make(S):
        def fn(ph, f):
            d = {}; p = f / a.n
            for n in legs:
                x, up, pitch, down = G.foot(p + (0.0 if n.endswith(".L") else 0.5)); foot(d, n, fwd=x * S, up=up * l, pitch=roll * pitch, hold=down)
            d[root] = [(F, (4.0 + 3.0 * short) * k * _c(ph - 1.0)), (U, -3.0 * k * _c(ph)), (L, 5.0 if run else 0.0)]
            bob = _s(2 * ph)
            for b in g.get("neck", []): d[b] = [(L, 9.0 * bob - (4.0 if run else 0.0)), (F, -2.5 * _c(ph - 1.0))]
            for b in g.get("head", []): d[b] = [(L, -10.0 * bob)]
            _tail(a, d, ph, amp=5.0 * k)
            _wings(a, d, (9.0 if run else 2.5) * (0.5 + 0.5 * _s(2 * ph)))
            d["_loc"] = {root: L * (0.10 * l * _c(ph - 1.9)) + U * (l * 0.05 * k * _c(2 * ph - 3.6))}
            return d
        return fn
    on_the_way(a, G, make, dip=0.10)


def bug_walk(a, run=False):
    """crawling: neighbouring legs work against each other, three (or more) always carry the body"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    legs = carry(a); k = 1.3 if run else 1.0; G = aa_gait.BUG["Run" if run else "Walk"]; l = leg_length(a)
    order = {sd: sorted([n for n in legs if n.endswith(sd)], key=lambda n: float(a.body.legs[n].hip @ a.body.F)) for sd in (".L", ".R")}
    root = g.get("spine", ["hips"])[0]
    def make(S):
        def fn(ph, f):
            d = {}; p = f / a.n
            for sd in (".L", ".R"):
                for i, n in enumerate(order[sd]):
                    x, up, pitch, down = G.foot(p + 0.5 * (i % 2) + (0.0 if sd == ".L" else 0.5)); foot(d, n, fwd=x * S, up=up * l, hold=down)
            d[root] = [(U, 2.2 * k * _s(ph)), (F, 1.6 * _c(ph))]
            _tail(a, d, ph, amp=3.0 * k)
            for b in g.get("neck", []) + g.get("head", []): d[b] = [(L, 2.5 * _s(2 * ph)), (U, 2.0 * _s(ph))]
            return d
        return fn
    on_the_way(a, G, make, dip=0.12)


def beast_jump(a):
    """an animal gathers itself, leaps with stretched legs and lands on its front feet"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    fore, hind = front_and_hind(a); spine = g.get("spine", []); root = spine[0]; n = a.n; l = leg_length(a)
    if len(fore) + len(hind) <= 2: fore, hind = [], fore + hind
    def fn(ph, f):
        t = f / n; d = {}
        down = window(t, 0.0, 0.17, 0.20, 0.30) + 0.7 * window(t, 0.72, 0.80, 0.82, 1.0)
        r = (t - 0.28) / 0.46; fly = 0 < r < 1; air = 4 * r * (1 - r) if fly else 0.0
        rise = window(t, 0.20, 0.32, 0.36, 0.52); dive = window(t, 0.48, 0.62, 0.70, 0.84); reach = window(t, 0.28, 0.42, 0.60, 0.76)
        for x in hind: foot(d, x, fwd=-0.55 * l * window(t, 0.25, 0.38, 0.48, 0.70), up=l * (0.10 * window(t, 0.27, 0.38, 0.48, 0.70) + 0.28 * window(t, 0.46, 0.58, 0.64, 0.76)), pitch=-30 * window(t, 0.22, 0.32, 0.5, 0.72), hold=not fly)
        for x in fore: foot(d, x, fwd=0.42 * l * reach, up=l * (0.34 * rise + 0.10 * reach), pitch=-24 * rise, hold=not fly and rise < 0.05)
        d[root] = [(L, -15 * rise + 11 * dive)]
        for b in spine[1:]: d[b] = [(L, 6 * down - 4 * air)]
        for b in g.get("neck", []): d[b] = [(L, 7 * down - 6 * rise)]
        for b in g.get("head", []): d[b] = [(L, 6 * down - 5 * rise + 5 * dive)]
        _tail(a, d, ph, amp=3.0, lift=7 * air)
        _wings(a, d, 34 * window(t, 0.22, 0.38, 0.55, 0.80))
        d["_loc"] = {root: U * (-0.26 * l * down)}
        d["_air"] = a.full((0.42 * H if len(hind) + len(fore) > 2 else 0.34 * H) * air)
        return d
    a.bake(fn)


def waddle(a, run=False):
    """for a body whose legs are too short or too well hidden to move: it rocks from side to
    side and hops along, like a penguin or a toy"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    root = g.get("spine", ["root"])[0]; k = 1.35 if run else 1.0
    def fn(ph, f):
        d = {root: [(F, 7.0 * k * _s(ph)), (U, 5.0 * k * _c(ph)), (L, 4.0 * (k - 0.6) * abs(_s(ph)))]}
        for b in g.get("neck", []): d[b] = [(F, -3.5 * k * _s(ph))]
        for b in g.get("head", []): d[b] = [(F, -3.5 * k * _s(ph)), (L, 3.5 * _s(2 * ph))]
        for side in ("L", "R"):
            if loose(a, side): person_arm(a, d, side, swing=16 * k * _s(ph + (0 if side == "R" else math.pi)), out=10 * k)
        _tail(a, d, ph, amp=5.0 * k)
        _wings(a, d, 6.0 * k * abs(_s(ph)))
        d["_air"] = 0.030 * k * H * abs(_c(ph))
        return d
    a.bake(fn)


# ----------------------------------------------------------------------------- everybody
def look_about(a):
    """a stop to look around: far to one side, far to the other"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    n = a.n; spine = g.get("spine", [])
    def fn(ph, f):
        t = f / n; d = {}
        turn = window(t, 0.06, 0.18, 0.36, 0.50) - window(t, 0.50, 0.64, 0.82, 0.96)
        breath = _s(2 * ph)
        k = 0.6 if g.get("neck") else 1.0
        for b in g.get("neck", []): d[b] = [(U, 13 * turn), (L, 1.0 * breath)]
        for b in g.get("head", []): d[b] = [(U, 26 * k * turn + 9 * turn), (L, -4 * abs(turn) + 1.2 * breath)]
        for i, b in enumerate(spine[1:]): d[b] = [(U, 5 * turn), (L, 0.8 * breath)]
        if not g.get("head"):                                            # no head of its own: the body turns
            for i, b in enumerate(spine[1:]): d[b] = [(U, 13 * turn), (F, 2 * breath)]
        _tail(a, d, ph, amp=5.0, speed=2)
        return d
    a.bake(fn)


def struck(a):
    """a blow lands: a jerk backwards that runs through the whole body, then back to rest"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; cls = a.rig["cls"]; spine = g.get("spine", []); root = spine[0]
    person = cls == "humanoid"
    def fn(ph, f):
        t = f / n; d = {}
        h = window(t, 0.0, 0.16, 0.22, 1.0)
        late = window(t, 0.06, 0.26, 0.30, 1.0)
        if person:
            step = window(t, 0.10, 0.34, 0.50, 0.96)                     # a short step back to catch the body
            if "R" in a.body.legs: foot(d, "R", fwd=-0.20 * leg_length(a) * step, up=0.22 * leg_length(a) * step * (1 - step))
            for side in ("L", "R"):
                if a.has("upperarm." + side): person_arm(a, d, side, swing=20 * h, out=20 * h, elbow=34 * late)
            for b in spine[1:]: d[b] = [(L, -13 * h), (U, 8 * h)]
        else:
            d[root] = [(L, -7 * h), (F, 5 * h)]
            for b in spine[1:]: d[b] = [(L, -4 * h), (U, 4 * late)]
        for b in g.get("neck", []): d[b] = [(L, -9 * h)]
        for b in g.get("head", []): d[b] = [(L, -15 * h), (U, 11 * late)]
        for i, b in enumerate(g.get("tail", [])): d[b] = [(L, -7 * late)]
        _wings(a, d, 20 * h)
        back = {"serpent": 0.10, "fish": 0.08}.get(cls, 0.055)
        d["_loc"] = {root: F * (-back * H * h) - U * ((0.05 * leg_length(a) * late) if a.body.legs else 0.0)}
        if cls in ("blob", "prop") or a.rig.get("chain") == "vertical":
            sq = 1 - 0.14 * h + 0.07 * window(t, 0.30, 0.50, 0.55, 0.9); r = 1 / math.sqrt(sq); d["_scale"] = {root: (r, sq, r)}
        return d
    a.bake(fn)


def beast_die(a):
    """an animal topples over on its side, a bug on its back, a fish turns its belly up, a
    slime melts away; the last pose stays"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; cls = a.rig["cls"]; spine = g.get("spine", []); root = spine[0]
    soft = cls == "blob" or a.rig.get("chain") == "vertical"
    over = {"multileg": 172.0, "fish": 168.0, "serpent": 150.0, "flyer": 160.0}.get(cls, 84.0)
    def fn(ph, f):
        t = f / n; d = {}
        hit = window(t, 0.0, 0.09, 0.14, 0.36)
        fall = ease((t - 0.18) / 0.42) ** 1.5; bounce = window(t, 0.60, 0.66, 0.67, 0.76)
        limp = ease((t - 0.45) / 0.45)
        if soft:                                                         # melts: broad and flat
            sq = max(0.22, 1 - 0.10 * hit - 0.74 * ease((t - 0.12) / 0.62)); r = min(1.75, 1 / math.sqrt(sq))
            d["_scale"] = {root: (r, sq, r)}
            for i, b in enumerate(spine[1:]): d[b] = [(L, 6 * hit), (F, 5 * _s(3 * ph) * (1 - limp))]
            return d
        d[root] = [(L, -7 * hit), (F, a.full(-over * fall + 5 * bounce))]
        for i, b in enumerate(spine[1:]): d[b] = [(U, 6 * hit - 4 * limp)]
        for x in legs_of(a):
            if cls == "multileg":
                sgn = 1.0 if x.endswith(".L") else -1.0
                d[x + "_a"] = [(F, sgn * (16 * _s(5 * ph) * (1 - limp) * fall + 34 * limp))]
            else: beast_leg(a, d, x, 12 * _s(4 * ph) * fall * (1 - limp) - 8 * limp, 26 * hit + 14 * limp)
        for b in g.get("neck", []): d[b] = [(L, -8 * hit + 7 * limp)]
        for b in g.get("head", []): d[b] = [(L, -9 * hit + 9 * limp)]
        for i, b in enumerate(g.get("tail", [])): d[b] = [(L, 6 * limp), (U, 5 * _s(3 * ph) * (1 - limp))]
        _wings(a, d, 26 * hit + 18 * limp)
        d["_air"] = 0.014 * H * bounce
        return d
    a.bake(fn)


# ----------------------------------------------------------------------------- fish and snakes
def body_wave(a, side=12.0, waves=0.9, steady=0.62, tail=1.0, head=0.25, nod=0.0, only_front=False):
    """A wave that runs through a long body from the head to the tail. One place of the body
    (steady: share of its length from the tail) keeps its spot and its direction, as the
    chest of a fish does: the tail beats and the rest answers.
    tail, head: how much of the bend each end gets; only_front: the rear lies still"""
    U, L = a.U, a.L
    names = a.groups.get("spine", []); root, chain = names[0], names[1:]
    bones = {b[0]: b for b in a.rig["bones"]}
    if not chain: chain = [root]
    at = [Vector(bones[b][1]) for b in chain]; vec = [Vector(bones[b][2]) - Vector(bones[b][1]) for b in chain]
    n = len(chain); m = min(max(int(round(steady * n)), 0), n - 1)
    pivot = Vector(bones[root][1])
    def fn(ph, f):
        d = {}; turns = []
        for i, b in enumerate(chain):
            k = (i + 0.5) / n                                            # 0: tail end, 1: head end
            w = tail + (head - tail) * k
            if only_front: w = _pos((k - 0.45) / 0.55)
            p = ph - waves * 2 * math.pi * (1 - k)
            d[b] = [(U, side * w * _s(p))] + ([(L, nod * w * _s(p + 1.2))] if nod else [])
            q = Quaternion()
            for axis, deg in d[b]: q = Quaternion(axis, math.radians(deg * a.gain)) @ q
            turns.append(q)
        if only_front or root == chain[0]: return d
        # undo at the root what adds up on the way to the steady place, and put that place back
        total = Quaternion()
        for q in turns[:m + 1]: total = total @ q
        back = total.inverted(); axis, ang = back.to_axis_angle()
        d[root] = [(axis, a.full(math.degrees(ang)))]
        R = back; p = pivot + R @ (at[0] - pivot)
        for i in range(m + 1):
            R = R @ turns[i]
            if i == m: p = p + R @ (vec[i] * 0.5)
            else: p = p + R @ vec[i]
        d["_loc"] = {root: (at[m] + vec[m] * 0.5 - p) * (1.0 / max(a.gain, 1e-3))}
        return d
    a.bake(fn)


# ----------------------------------------------------------------------------- soft bodies and things
def soft_hop(a, walk=False):
    """Squash, stretch, fly, squash: how a slime gets about. walk: small hops one after the other"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    n = a.n; spine = g.get("spine", []); root = spine[0]
    high = 0.14 if walk else 0.55
    def fn(ph, f):
        t = f / n; d = {}
        press = window(t, 0.0, 0.20, 0.23, 0.33); land = window(t, 0.71, 0.79, 0.81, 0.97)
        r = (t - 0.28) / 0.46; air = 4 * r * (1 - r) if 0 < r < 1 else 0.0
        launch = window(t, 0.24, 0.34, 0.38, 0.56)
        w = 0.6 if walk else 1.0
        sq = 1 - w * (0.27 * press + 0.24 * land) + w * 0.24 * launch
        d["_scale"] = {root: (1 / math.sqrt(sq), sq, 1 / math.sqrt(sq))}
        for i, b in enumerate(spine[1:]): d[b] = [(L, w * ((9 if walk else 3) * launch - 5 * land) / max(len(spine) - 1, 1) * 2)]
        _wings(a, d, 14 * launch - 8 * land)
        d["_air"] = high * H * air
        return d
    a.bake(fn)


def thing_spin(a):
    """once round, floating a little: a coin, a prize, something to be picked up"""
    U, H, g = a.U, a.H, a.groups
    root = g.get("spine", ["root"])[0]
    a.gain = 1.0                                                         # a full turn is a full turn at any strength
    def fn(ph, f):
        return {root: [(U, 360.0 * f / a.n)], "_air": 0.05 * H * (1 + _s(2 * ph))}
    a.bake(fn)


def thing_float(a):
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    root = g.get("spine", ["root"])[0]
    def fn(ph, f):
        return {root: [(F, 3.0 * _s(ph + 0.8)), (L, 2.0 * _s(ph)), (U, 7.0 * _s(ph))], "_air": 0.06 * H * (1 + _s(ph))}
    a.bake(fn)


def thing_shake(a):
    """rattles twice and stops: something wants to get out"""
    F, L, U, H, g = a.F, a.L, a.U, a.H, a.groups
    root = g.get("spine", ["root"])[0]
    def fn(ph, f):
        t = f / a.n
        e = window(t, 0.02, 0.10, 0.22, 0.34) + window(t, 0.46, 0.54, 0.68, 0.84)
        return {root: [(F, 5.5 * e * _s(16 * ph)), (U, 3.5 * e * _s(13 * ph))], "_air": 0.02 * H * e * abs(_s(8 * ph))}
    a.bake(fn)


def thing_pop(a):
    """squeezed, springs up and settles: a button pressed, a box just opened"""
    H, g = a.H, a.groups
    root = g.get("spine", ["root"])[0]
    def fn(ph, f):
        t = f / a.n
        x = 0.0 if t <= 0 else math.exp(-5.0 * t) * _s(4 * ph)
        sq = 1 - 0.30 * x; r = 1 / math.sqrt(max(sq, 0.4))
        return {"_scale": {root: (r, sq, r)}, "_air": 0.10 * H * _pos(-x)}
    a.bake(fn)
