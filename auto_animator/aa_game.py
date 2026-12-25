"""Auto Animator - make a model ready for a game engine (pure numpy, no bpy).

A game wants every model the same way round: standing on the ground at the origin,
looking along one fixed direction, at its real size. Here: Blender front (-Y, which
becomes +Z in a glTF file / three.js), feet at z = 0, optional height in metres.
"""
import math
import numpy as np

# clips a game usually asks for, by kind of model (see _build() in aa_blender)
GAME_CLIPS = {
    "humanoid":  ["Idle", "Walk", "Run", "Jump", "Talk", "Wave", "Look", "Dance", "Cheer", "Work", "Gather",
                  "Fish", "Cast", "Hit", "Die"],
    "quadruped": ["Idle", "Walk", "Trot", "Run", "Jump", "Eat", "Look", "Hit", "Die"],
    "bird":      ["Idle", "Walk", "Run", "Jump", "Peck", "Look", "Hit", "Die"],
    "winged":    ["Idle", "WingFlap", "Fly", "Walk", "Run", "Look", "Hit", "Die"],
    "flyer":     ["Hover", "Hit", "Die"],
    "serpent":   ["Idle", "Slither", "Hit", "Die"],
    "fish":      ["Idle", "Swim", "Hit", "Die"],
    "multileg":  ["Idle", "Walk", "Run", "Jump", "Hit", "Die"],
    "blob":      ["Idle", "Walk", "Jump", "Bounce", "Hit", "Die"],
    "prop":      ["Idle", "Float", "Spin", "Shake", "Pop"],
}
# clips that need an arm that hangs free of the body
HANDS = ("Wave", "Work", "Gather", "Cheer", "Fish", "Cast")


def every_clip(cls):
    """all the clips that a model of this kind can have"""
    return GAME_CLIPS[cls] + ([] if cls == "prop" else ["Attack"]) + (["Hop"] if cls in ("quadruped", "bird") else [])


def clip_list(rig, extra=()):
    """the rig's own animations plus the game clips its body can do"""
    have = list(rig.get("anims", []))
    if rig.get("anims_fixed"):                    # the owner's list for this model is final
        return have + [a for a in extra if a not in have]
    cls = rig["cls"]
    group = {b[4] for b in rig["bones"]}
    free = max(rig.get("arm_free", {}).values(), default=0) >= 0.5 and "arm" in group
    out = []
    for name in GAME_CLIPS.get(cls, have):
        if name in ("Eat", "Peck", "Look") and "head" not in group: continue
        if name in HANDS and not (free or "Wave" in have): continue
        if name in ("WingFlap", "Fly") and "wing" not in group: continue
        if name in ("Trot", "Jump") and cls != "blob" and cls != "humanoid" and not rig.get("can_walk", True): continue
        out.append(name)
    out += [a for a in have if a not in out]
    if rig.get("hops") and cls in ("quadruped", "bird") and "leg" in group: out.append("Hop")
    out += [a for a in extra if a not in out]
    return out


def game_frame(rig, z_low, z_high, height=None):
    """The move that turns a model so that it faces -Y, stands on z = 0 over the origin and is
    `height` tall if given -> dict(R turn (3,3), o its new origin, k scale, deg, H height afterwards)"""
    F = np.asarray(rig["F"], float)
    ang = -math.pi / 2 - math.atan2(F[1], F[0])           # turn F onto -Y
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    H = float(z_high) - float(z_low)
    sp = [b for b in rig["bones"] if b[4] == "spine"]
    pts = np.array([p for b in sp for p in (b[1], b[2])], float) if sp else np.zeros((1, 3))
    # the floor is under the feet: a tail tip that hangs lower than the feet goes below it
    o = np.array([pts[:, 0].mean(), pts[:, 1].mean(), float(rig.get("stand_z", z_low))])
    k = float(height) / H if height else 1.0
    return dict(R=R, o=o, k=k, deg=math.degrees(ang), H=H * k, below=float(o[2] - z_low) * k)


def move_rig(rig, fr):
    """apply a game_frame() to the description of a skeleton (in place)"""
    R, o, k = fr["R"], fr["o"], fr["k"]
    def tp(p): return ((np.asarray(p, float) - o) @ R.T * k)
    def tv(v): return (np.asarray(v, float) @ R.T)
    rig["bones"] = [[b[0], tp(b[1]).tolist(), tp(b[2]).tolist(), b[3], b[4]] for b in rig["bones"]]
    for key in ("F", "L", "U", "flap_axis"):
        if rig.get(key) is not None: rig[key] = tv(rig[key]).tolist()
    for v in (rig.get("soles") or {}).values(): v["at"] = [tp(p).tolist() for p in v["at"]]
    for n, v in (rig.get("foot_points") or {}).items(): rig["foot_points"][n] = tp(v).tolist()
    for n, v in (rig.get("knees") or {}).items(): rig["knees"][n] = tv(v).tolist()
    for n, v in (rig.get("pegs") or {}).items(): rig["pegs"][n] = tp(v).tolist()
    if rig.get("head_plane") is not None:
        rig["head_plane"] = [tp(rig["head_plane"][0]).tolist(), tv(rig["head_plane"][1]).tolist()]
    rig["H"] = fr["H"]; rig["z0"] = 0.0
    rig["game_frame"] = dict(scale=k, turned=fr["deg"], height=fr["H"], below=fr["below"])
    rig.pop("stand_z", None)                              # now z = 0


def to_game_frame(g, rig, height=None):
    """Turn the model (g from aa_glb.read_glb, changed in place) and its rig so that it
    faces -Y, stands on z = 0 over the origin, and is `height` tall if given.
    -> (scale, angle in degrees)"""
    V = g["V"]
    fr = game_frame(rig, V[:, 2].min(), V[:, 2].max(), height)
    Rf = fr["R"].astype(np.float32)
    g["V"] = ((V - fr["o"].astype(np.float32)) @ Rf.T * np.float32(fr["k"])).astype(np.float32)
    g["N"] = (g["N"] @ Rf.T).astype(np.float32)
    move_rig(rig, fr)
    return fr["k"], fr["deg"]


def socket_points(rig, top_z):
    """where to hang things on the model: {socket name: (position, bone)}"""
    bones = {b[0]: b for b in rig["bones"]}
    F = np.asarray(rig["F"], float); H = rig["H"]
    out = {}
    head = next((b for b in rig["bones"] if b[4] == "head"), None)
    spine = [b for b in rig["bones"] if b[4] == "spine"]
    top_bone = head or (spine[-1] if spine else rig["bones"][0])
    t = np.asarray(top_bone[2], float)
    out["socket_head_top"] = ([t[0], t[1], float(top_z)], top_bone[0])
    if rig["cls"] == "humanoid":
        for side in ("R", "L"):
            fa = bones.get("forearm." + side)
            if fa is not None:
                h, tl = np.asarray(fa[1], float), np.asarray(fa[2], float)
                out["socket_hand." + side] = ((h + (tl - h) * 0.8).tolist(), fa[0])     # the tail lies a little past the hand
        ch = bones.get("chest")
        if ch is not None:
            p = np.asarray(ch[2], float) - F * 0.09 * H - np.array([0, 0, 0.03 * H])
            out["socket_back"] = (p.tolist(), "chest")
    else:
        # where a breath / a shot leaves the creature: the front tip of its head
        p = np.asarray(top_bone[2], float) + (F * 0.02 * H if head is not None else np.zeros(3))
        out["socket_launch"] = (p.tolist(), top_bone[0])
    return out
