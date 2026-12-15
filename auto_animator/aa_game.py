"""Auto Animator - make a model ready for a game engine (pure numpy, no bpy).

A game wants every model the same way round: standing on the ground at the origin,
looking along one fixed direction, at its real size. Here: Blender front (-Y, which
becomes +Z in a glTF file / three.js), feet at z = 0, optional height in metres.
"""
import math
import numpy as np

# clips a game usually asks for, by kind of model (see animate() in aa_blender)
GAME_CLIPS = {
    "humanoid":  ["Idle", "Walk", "Run", "Talk", "Wave", "Work", "Gather", "Cheer", "Fish", "Cast"],
    "quadruped": ["Idle", "Walk", "Run", "Eat"],
    "bird":      ["Idle", "Walk", "Run", "Peck"],
}


def clip_list(rig, extra=()):
    """the rig's own animations plus the game clips its body can do"""
    have = list(rig.get("anims", []))
    if rig.get("anims_fixed"):                    # the owner's list for this model is final
        return have + [a for a in extra if a not in have]
    out = []
    for name in GAME_CLIPS.get(rig["cls"], have):
        if name in have:
            out.append(name)
        elif name in ("Walk", "Run") and rig["cls"] == "humanoid":
            out.append(name)                      # legs hidden under a robe: the figure glides, body and arms move
        elif name == "Run" and "Walk" in have:
            out.append(name)
        elif name == "Talk" and rig["cls"] == "humanoid":
            out.append(name)
        elif name in ("Work", "Gather", "Cheer", "Fish", "Cast") and "Wave" in have:
            out.append(name)                      # needs a free right arm, like the wave
        elif name in ("Eat", "Peck") and len(have) > 1 and any(b[4] == "head" for b in rig["bones"]):
            out.append(name)
    out += [a for a in have if a not in out]
    out += [a for a in extra if a not in out]
    return out


def to_game_frame(g, rig, height=None):
    """Turn the model (g from aa_glb.read_glb, changed in place) and its rig so that it
    faces -Y, stands on z = 0 over the origin, and is `height` tall if given.
    -> (scale, angle in degrees)"""
    F = np.asarray(rig["F"], float)
    ang = -math.pi / 2 - math.atan2(F[1], F[0])           # turn F onto -Y
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    V = g["V"]
    z0 = float(V[:, 2].min()); H = float(V[:, 2].max()) - z0
    sp = [b for b in rig["bones"] if b[4] == "spine"]
    pts = np.array([p for b in sp for p in (b[1], b[2])], float) if sp else np.asarray(V, float)
    # the floor is under the feet: a tail tip that hangs lower than the feet goes below it
    o = np.array([pts[:, 0].mean(), pts[:, 1].mean(), float(rig.get("stand_z", z0))])
    k = float(height) / H if height else 1.0
    Rf = R.astype(np.float32)

    def tp(p): return ((np.asarray(p, float) - o) @ R.T * k)
    def tv(v): return (np.asarray(v, float) @ R.T)

    g["V"] = ((V - o.astype(np.float32)) @ Rf.T * np.float32(k)).astype(np.float32)
    g["N"] = (g["N"] @ Rf.T).astype(np.float32)
    rig["bones"] = [[b[0], tp(b[1]).tolist(), tp(b[2]).tolist(), b[3], b[4]] for b in rig["bones"]]
    for key in ("F", "L", "U", "flap_axis"):
        if rig.get(key) is not None: rig[key] = tv(rig[key]).tolist()
    if rig.get("head_plane") is not None:
        rig["head_plane"] = [tp(rig["head_plane"][0]).tolist(), tv(rig["head_plane"][1]).tolist()]
    rig["H"] = H * k; rig["z0"] = 0.0
    rig["game_frame"] = dict(scale=k, turned=math.degrees(ang), height=H * k, below=float(o[2] - z0) * k)
    rig.pop("stand_z", None)                              # now z = 0
    return k, math.degrees(ang)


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
