"""Auto Animator - Blender side: armature, skin weights, procedural animations, export.

The model's faces are never deleted or cut. Skin weights come from a voxel model of
the body (aa_skin). Every animation is then played on a sample of the mesh: if skin
would stretch into webs, or parts would push into each other, the animation is made
gentler, and only removed when even a gentle version does not look right."""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix, Quaternion

from . import aa_core, aa_gait, aa_moves, aa_pose, aa_skin

GAINS = (1.0, 0.6, 0.35)     # animation strength tried in this order
ENERGY = 1.0                 # default liveliness: 0.5 calm ... 1 lively ... 1.6 very lively
WEB_MAX = 0.03               # skin that a pose may draw out by more than a fingertip (share of the surface): the
                             # cloth under a raised arm, a cape behind a step. Threads from one part to another
                             # do not come up any more since arms are kept apart from what they only touch
HIT_MAX = 0.0025             # surface samples allowed to run into another part
# A clip that is quick or strong may do more: thighs brush past each other in a run, an arm touches
# the hip, a jacket is drawn up by raised arms, and nobody minds. (stretch, contact) for these clips:
LOOSER = {"Walk": (0.06, 0.030), "Trot": (0.06, 0.030), "Run": (0.15, 0.042), "Jump": (0.17, 0.030), "Hop": (0.06, 0.020),
          "Fly": (0.05, 0.010), "Dance": (0.09, 0.020), "Cheer": (0.13, 0.022), "Attack": (0.11, 0.022), "Hit": (0.07, 0.020),
          "Die": (0.09, 0.028), "Wave": (0.06, 0.014), "Talk": (0.05, 0.020), "Work": (0.08, 0.028), "Gather": (0.15, 0.036),
          "Fish": (0.05, 0.030), "Cast": (0.08, 0.030), "Eat": (0.05, 0.016), "Peck": (0.05, 0.016)}


# ----------------------------------------------------------------------------- mesh data
def world_verts(ob):
    me = ob.data; n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world, np.float32)
    return co @ M[:3, :3].T + M[:3, 3]


def world_normals(ob):
    me = ob.data; n = len(me.vertices)
    no = np.empty(n * 3, np.float32); me.vertices.foreach_get("normal", no); no = no.reshape(-1, 3)
    M = np.array(ob.matrix_world, np.float64)[:3, :3]
    no = (no @ np.linalg.inv(M)).astype(np.float32)
    return no / np.maximum(np.linalg.norm(no, axis=1), 1e-9)[:, None]


def triangles(ob):
    me = ob.data
    nl = len(me.loops); npoly = len(me.polygons)
    if npoly and nl == 3 * npoly:
        lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
        return lv.reshape(-1, 3)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(-1, 3)


def mesh_points(objs, n=150000, seed=0):
    """an even sample of the surface of some meshes, whether they have millions of vertices or a hundred
    -> (places, directions of the surface)"""
    from . import aa_glb
    V, F, off = [], [], 0
    for ob in objs:
        v = world_verts(ob); V.append(v); F.append(triangles(ob).astype(np.int64) + off); off += len(v)
    V, F = np.concatenate(V), np.concatenate(F); return aa_glb.surface_sample(V, F, n, seed), aa_glb.directions(V, F)


def _extra_surface(V, F, s, rng, cap=3000000):
    """points on big triangles, so that low-poly meshes still give a closed voxel shell -> (places, directions)"""
    if len(F) == 0: return None
    def longest(f):
        a, b, c = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
        return np.maximum(np.maximum(np.linalg.norm(a - b, axis=1), np.linalg.norm(b - c, axis=1)),
                          np.linalg.norm(c - a, axis=1))
    sel = rng.choice(len(F), 200000, replace=False) if len(F) > 200000 else np.arange(len(F))
    if np.quantile(longest(F[sel]), 0.98) <= 0.6 * s: return None
    e = longest(F); big = np.nonzero(e > 0.6 * s)[0]
    n = np.minimum(np.ceil((e[big] / (0.5 * s)) ** 2).astype(np.int64), 2000)
    if n.sum() > cap: n = np.maximum((n * (cap / n.sum())).astype(np.int64), 1)
    idx = np.repeat(big, n)
    r1 = np.sqrt(rng.random(len(idx))).astype(np.float32); r2 = rng.random(len(idx)).astype(np.float32)
    a, b, c = V[F[idx, 0]], V[F[idx, 1]], V[F[idx, 2]]
    n = np.cross(b - a, c - a); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    return (1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b + (r1 * r2)[:, None] * c, n


# ----------------------------------------------------------------------------- armature
def build_armature(rig, name="AutoRig"):
    arm = bpy.data.armatures.new(name)
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects: o.select_set(False)
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    U = Vector(rig["U"])
    for bn, h, t, parent, group in rig["bones"]:
        eb = arm.edit_bones.new(bn); eb.head = h; eb.tail = t
        eb.align_roll(U if abs((Vector(t) - Vector(h)).normalized().dot(U)) < 0.95 else Vector(rig["F"]))
    for bn, h, t, parent, group in rig["bones"]:
        if parent and parent in arm.edit_bones:
            eb = arm.edit_bones[bn]; eb.parent = arm.edit_bones[parent]
            if (eb.head - eb.parent.tail).length < 1e-5: eb.use_connect = True
    bpy.ops.object.mode_set(mode='OBJECT')
    ob["aa_rig"] = repr(rig.get("cls"))
    return ob


# ----------------------------------------------------------------------------- skin weights
def set_vertex_groups(ob, names, Wu8):
    """store weights (n,B uint8) as vertex groups; no geometry is touched"""
    me = ob.data
    ob.vertex_groups.clear()
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    fast = True
    for b, name in enumerate(names):
        col = Wu8[:, b]
        if not col.any():
            ob.vertex_groups.new(name=name); continue
        if fast:
            try:
                attr = me.attributes.new(name=name, type='FLOAT', domain='POINT')
                attr.data.foreach_set("value", col.astype(np.float32) / 255.0)
                try: me.attributes.active = attr
                except Exception: me.attributes.active_index = me.attributes.find(attr.name)
                res = bpy.ops.geometry.attribute_convert(mode='VERTEX_GROUP')
                if 'FINISHED' not in res or name not in ob.vertex_groups: raise RuntimeError("convert failed")
                continue
            except Exception:
                fast = False
                a = me.attributes.get(name)
                if a is not None and name not in ob.vertex_groups: me.attributes.remove(a)
        vg = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
        q = col >> 2
        for level in np.unique(q):
            if level: vg.add(np.nonzero(q == level)[0].tolist(), float(level) * 4.0 / 255.0, 'REPLACE')
    return fast


def skin(objs, arm_ob, rig, surface_pts=None, surface_dirs=None, model=None):
    """weights for every mesh from one voxel model of the whole body.
    surface_pts, surface_dirs: points of the original full-detail surface and where they look, when objs are
    light copies; model: the voxel model, if it was made already"""
    rng = np.random.default_rng(11)
    verts = [world_verts(ob) for ob in objs]
    if model is not None: pass
    elif surface_pts is not None:
        pts, dirs = np.asarray(surface_pts, np.float32), surface_dirs
    else:
        allv = verts[0] if len(verts) == 1 else np.concatenate(verts); dirs = np.concatenate([world_normals(ob) for ob in objs])
        lo, hi = allv.min(0), allv.max(0); ext = np.maximum(hi - lo, 1e-6)
        s = max(float((ext.prod() / 450000) ** (1 / 3)), float(ext.max()) / 240)
        extra = [e for e in (_extra_surface(v, triangles(ob), s, rng) for ob, v in zip(objs, verts)) if e is not None]
        if extra: allv = np.concatenate([allv] + [e[0] for e in extra]); dirs = np.concatenate([dirs] + [e[1] for e in extra])
        pts = allv
    if model is None: model = aa_skin.build(pts, rig, normals=dirs)
    dense = []; loose = 0
    for ob, v in zip(objs, verts):
        w = aa_skin.arms_apart(v, aa_skin.sample_weights(v, model), model); loose += aa_skin.steady_parts(v, triangles(ob).astype(np.int64), w, rig["H"])
        fast = set_vertex_groups(ob, model["names"], w)
        mod = ob.modifiers.new("AutoRig", 'ARMATURE'); mod.object = arm_ob
        mw = ob.matrix_world.copy(); ob.parent = arm_ob; ob.matrix_world = mw
        dense.append(w)
    st = model["stats"]
    rig.setdefault("notes", []).append(
        f"skin: voxel {st['voxel'] * 100:.2f}%H, {st['solid']} solid cells, {st['gaps']} between parts that touch, {loose} loose pieces" +
        (f", bones outside body: {model['missing']}" if model["missing"] else "") + ("" if fast else ", slow path"))
    return model, verts, dense


def make_checker(objs, verts, dense, rig):
    Fs, Ns, off = [], [], 0
    for ob, v in zip(objs, verts):
        Fs.append(triangles(ob) + off); Ns.append(world_normals(ob)); off += len(v)
    one = len(objs) == 1
    return aa_skin.Checker(verts[0] if one else np.concatenate(verts), Fs[0] if one else np.concatenate(Fs),
                           dense[0] if one else np.concatenate(dense), Ns[0] if one else np.concatenate(Ns), rig["H"])


class FloorProbe:
    """Tells, for a pose, how far the body is below the floor it stands on. The points are those of the
    checker; what already hangs below the floor at rest (a tail tip) may stay where it is, no lower.
    A body on four or more legs is watched as a front half and a back half, so that it can be tipped
    back onto its feet instead of being lifted as a whole."""
    max_pitch = math.radians(8.0)

    def __init__(self, checker, rig):
        U = np.asarray(rig["U"], np.float32); F = np.asarray(rig["F"], np.float32)
        P, W = checker.PV, checker.PW
        if len(P) > 9000:                                     # everything near the floor, and a sample of the rest
            z = P @ U
            keep = np.union1d(np.argsort(z)[:4000], np.random.default_rng(3).choice(len(P), 5000, replace=False))
            P, W = P[keep], W[keep]
        self.P, self.U, self.F = P, U, F
        k = min(4, W.shape[1])                                # the four strongest bones of every point, as in a game file
        self.idx = np.argpartition(-W, k - 1, axis=1)[:, :k]
        w = np.take_along_axis(W, self.idx, 1)
        self.w = (w / np.maximum(w.sum(1, keepdims=True), 1e-9)).astype(np.float32)
        self.Ph = np.concatenate([self.P, np.ones((len(self.P), 1), np.float32)], 1)
        z = self.P @ U
        floor = float(rig.get("stand_z", rig.get("z0", float(z.min())))); self.level = floor
        heads = [i for i, b in enumerate(rig["bones"]) if b[4] == "head"]; on = np.flatnonzero(W[:, heads].sum(1) > 0.6) if heads else []
        self.head = on if len(on) > 20 else None              # the points of the head
        self.thr = np.minimum(z, floor).astype(np.float32)
        self.groups = [np.arange(len(z))]
        hips = [b for b in rig["bones"] if b[4] == "leg" and b[0].endswith("_a")]
        if rig["cls"] in ("quadruped", "winged", "multileg") and rig.get("chain") != "vertical":
            x = self.P @ F
            if len(hips) >= 4:
                hx = np.array([float(np.dot(np.asarray(h[1], np.float32), F)) for h in hips])
                mid = 0.5 * (hx.min() + hx.max())
            else:                                     # legs not found: the middle of the body
                mid = 0.5 * (float(x.min()) + float(x.max()))
            front = x >= mid
            if front.any() and (~front).any(): self.groups = [np.flatnonzero(front), np.flatnonzero(~front)]

    def above(self, mats):
        """how far the lowest place of the head is above the floor"""
        Q = np.einsum("mk,mkij->mij", self.w[self.head], mats[:, :3, :][self.idx[self.head]]); return float((np.einsum("mij,mj->mi", Q, self.Ph[self.head]) @ self.U).min()) - self.level

    def need(self, mats, pivot):
        """-> [(how far its lowest point is below the floor: > 0 below, < 0 that far above it;
        where that point is along the body, from the pivot)] for each half"""
        Q = np.einsum("mk,mkij->mij", self.w, mats[:, :3, :][self.idx])
        Pp = np.einsum("mij,mj->mi", Q, self.Ph)
        d = self.thr - Pp @ self.U
        out = []
        for idx in self.groups:
            i = idx[int(np.argmax(d[idx]))]
            out.append((float(d[i]), float((Pp[i] - pivot) @ self.F)))
        return out


# ----------------------------------------------------------------------------- animation helpers
class Anim:
    def __init__(self, arm_ob, rig, name, frames, gain=1.0, floor=None, level=0, body=None, arms=1.0):
        """level: how many livelier versions of this clip have been turned down before; body: the skeleton with
        its natural stance (aa_pose.Body); arms: share of the strength that the arms get"""
        self.ob, self.rig, self.name, self.n, self.gain, self.level = arm_ob, rig, name, frames, gain, level
        self.floor = floor; self.lifted = 0.0; self.moved = 0.0
        self.grounded = False                    # True: every pose is set down on the floor (the clips of aa_moves)
        self.body = body or aa_pose.Body(rig); self.arms = arms
        self.plant = True                        # legs that a clip does not move keep their feet where they are
        self.easy = 0.0                          # 1: arms that are bent or held away by the model hang freely
        self.even = False                        # True: the hips come down by the same amount in the whole clip (a walk)
        self.speed = 0.0                         # how fast the floor runs under the feet, in lengths of the model per second
        self.F, self.L, self.U = Vector(rig["F"]), Vector(rig["L"]), Vector(rig["U"])
        self.H = rig["H"]
        self.act = bpy.data.actions.new(name)
        arm_ob.animation_data_create(); arm_ob.animation_data.action = self.act
        for pb in arm_ob.pose.bones: pb.rotation_mode = 'QUATERNION'
        self.groups = {}
        for b in rig["bones"]: self.groups.setdefault(b[4], []).append(b[0])
        bones = arm_ob.data.bones
        self.rest = {b.name: b.matrix_local.copy() for b in bones}
        self.rest_inv = {n: m.inverted() for n, m in self.rest.items()}
        self.axes = {n: np.array(m.to_3x3()) for n, m in self.rest.items()}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in bones}
        self.order = []
        def walk(b):
            self.order.append(b.name)
            for c in b.children: walk(c)
        for b in bones:
            if b.parent is None: walk(b)
        self.skin_order = [b[0] for b in rig["bones"]]
        self.poses = []; self.track = None

    def has(self, n): return n in self.ob.pose.bones

    def hinge(self, bone):
        """(axis, sign) a wing bone flaps about: the long axis of the body, mirrored left/right"""
        ax = self.rig.get("flap_axis")
        return (Vector(ax) if ax is not None else self.F), (1.0 if bone.endswith(".L") else -1.0)

    def full(self, deg):
        """an angle that stays what it is at every strength (a fall ends on the ground)"""
        return deg / max(self.gain, 1e-3)

    def q(self, bone, axis, deg):
        R = Matrix.Rotation(math.radians(deg), 3, axis)
        Bm = self.rest[bone].to_3x3()
        return (Bm.inverted() @ R @ Bm).to_quaternion()

    def _fk(self, rot, loc, scl):
        """skin matrices (B,4,4) of a pose, computed here so the heavy mesh is never re-evaluated"""
        pose = {}
        for n in self.order:
            chan = Matrix.LocRotScale(loc.get(n, Vector((0, 0, 0))), rot.get(n, Quaternion()), scl.get(n, Vector((1, 1, 1))))
            p = self.parent[n]
            pose[n] = (pose[p] @ self.rest_inv[p] @ self.rest[n] @ chan) if p else (self.rest[n] @ chan)
        mw = self.ob.matrix_world; mwi = mw.inverted()
        out = np.empty((len(self.skin_order), 4, 4), np.float32)
        for i, n in enumerate(self.skin_order):
            out[i] = np.array(mw @ pose[n] @ self.rest_inv[n] @ mwi) if n in pose else np.eye(4)
        return out

    def ask(self, spec):
        """what a clip asks for in one frame, in numbers -> (turns, way of the root, feet, height in the air)"""
        g = self.gain; turns = {}; B = self.body; F, L = B.F, B.L
        for bone, rots in spec.items():
            if bone.startswith("_") or bone not in B.head: continue
            k = g * (self.arms if bone.startswith(("upperarm", "forearm")) else 1.0); R = np.eye(3)
            for axis, deg in rots: R = aa_pose.turn(axis, deg * k) @ R
            turns[bone] = R
        move = np.zeros(3)
        for bone, v in spec.get("_loc", {}).items():
            if bone == B.root: move += np.array(v, float) * g
        air = float(spec.get("_air") or 0.0) * g; asked = spec.get("_feet", {}); feet = {}
        for k, leg in B.legs.items():
            t = asked.get(k)
            if t is None:
                if not self.plant or any(n in turns for n in (leg.a, leg.b)): continue
                t = {}
            v = {n: t.get(n, 0.0) * g for n in ("fwd", "side", "up", "pitch", "yaw")}
            at, R, toes = leg.target(F, L, **v); feet[k] = dict(at=at, turn=R, toes=toes, hold=t.get("hold", True), share=t.get("share", 1.0))
        return turns, move, feet, air

    def heights(self, asked, loop=True):
        """how far the hips come down in every frame so that each leg reaches the place of its foot"""
        r = np.array([min(self.body.room(t, m, f), 0.0) if f and min(x["share"] for x in f.values()) > 0.5 else 0.0 for t, m, f, _ in asked])
        if self.even or not len(r) or r.min() > -1e-6: return np.full(len(r), float(r.min()) if len(r) else 0.0)
        k = 4; pad = (lambda x: np.concatenate([x[-1 - 2 * k:-1], x, x[1:2 * k + 1]])) if loop and len(r) > 4 * k else (lambda x: np.pad(x, 2 * k, "edge"))
        q = pad(r); low = np.array([q[max(i - k, 0):i + k + 1].min() for i in range(len(q))]); w = np.hanning(2 * k + 3)[1:-1]; return np.convolve(low, w / w.sum(), "same")[2 * k:-2 * k]

    def matrices(self, spec):
        """the skin matrices of a pose at full strength, without making a clip of it"""
        g, self.gain = self.gain, 1.0; asked = self.ask(spec); self.gain = g; turns, move, feet, _ = asked; dz = min(self.body.room(turns, move, feet), 0.0) if feet else 0.0
        W, X = self.body.pose(turns, move + aa_pose.UP * dz, feet, easy=self.easy); out = np.zeros((len(self.skin_order), 4, 4), np.float32); out[:, 3, 3] = 1
        for i, n in enumerate(self.skin_order): out[i, :3, :3] = W[n]; out[i, :3, 3] = X[n] - W[n] @ self.body.head[n]
        return out

    def lowest(self, fn):
        """the most that the hips have to come down in a clip, as a share of the length of the legs"""
        asked = [self.ask(fn(2 * math.pi * f / self.n, f)) for f in range(self.n)]
        return min(self.body.room(t, m, f) for t, m, f, _ in asked) / min(l.length for l in self.body.legs.values())

    def bake(self, fn):
        """fn(phase 0..2pi, frame) -> {bone: [(axis, deg), ...]}, and if wanted
        '_loc'    way of the root, '_scale' stretch of a bone, '_air' how far the whole body is off the floor
        '_feet'   {leg: dict(fwd, side, up, pitch, yaw: away from its usual place; hold: does it carry weight; share)}
        Legs that are not mentioned keep their feet where they stand."""
        zero = Vector((0, 0, 0)); one = Vector((1, 1, 1)); B = self.body; loop = self.name not in aa_moves.ONCE
        frames = list(range(0, self.n + 1)); specs = [fn(2 * math.pi * f / self.n, f) for f in frames]; asked = [self.ask(s) for s in specs]
        down = self.heights(asked, loop); keys = []; free = []
        for spec, (turns, move, feet, air), dz in zip(specs, asked, down):
            lift = aa_pose.UP * air
            for t in feet.values(): t["at"] = t["at"] + lift
            W, X = B.pose(turns, move + aa_pose.UP * dz + (lift if feet else 0.0), feet, easy=self.easy); rot, loc, scl = {}, {}, {}
            for n in self.order:
                p = self.parent[n]; A = self.axes[n]; R = A.T @ ((W[p].T @ W[n]) if p else W[n]) @ A; rot[n] = Matrix(R.tolist()).to_quaternion()
            loc[B.root] = Vector((self.axes[B.root].T @ (X[B.root] - B.head[B.root])).tolist())
            for leg in B.legs.values():                        # legs without joints move as a whole
                if isinstance(leg, aa_pose.Peg): n = leg.c; p = self.parent[n]; loc[n] = Vector((self.axes[n].T @ (W[p].T @ (X[n] - X[p]) - (B.head[n] - B.head[p]))).tolist())
            for bone, sc in spec.get("_scale", {}).items():
                if self.has(bone): scl[bone] = Vector([1 + (c - 1) * self.gain for c in sc])
            keys.append((rot, loc, scl, air if not feet else 0.0)); free.append(1.0 - (min(t["share"] for t in feet.values()) if len(feet) else 0.0))
        if self.floor is not None and max(free) > 1e-3: self._stand(keys, free)
        elif self.floor is None:
            for rot, loc, scl, air in keys:
                if air: loc[B.root] = loc[B.root] + self.rest[B.root].to_3x3().inverted() @ (self.U * air)
        last = {}
        for f, (rot, loc, scl, _) in zip(frames, keys):
            for pb in self.ob.pose.bones:
                q = rot.get(pb.name, Quaternion())
                if pb.name in last and last[pb.name].dot(q) < 0: q = -q
                last[pb.name] = q; pb.rotation_quaternion = q
                pb.location = loc.get(pb.name, zero); pb.scale = scl.get(pb.name, one)
                pb.keyframe_insert("rotation_quaternion", frame=f + 1)
                pb.keyframe_insert("location", frame=f + 1)
                pb.keyframe_insert("scale", frame=f + 1)
            self.poses.append(self._fk(rot, loc, scl))
        ad = self.ob.animation_data
        slot = ad.action_slot if hasattr(ad, "action_slot") else None
        self.track = ad.nla_tracks.new(); self.track.name = self.name
        st = self.track.strips.new(self.name, 1, self.act); st.action_frame_end = self.n + 1
        if slot is not None and hasattr(st, "action_slot"):
            try: st.action_slot = slot
            except Exception: pass
        ad.action = None
        for pb in self.ob.pose.bones:
            pb.rotation_quaternion = Quaternion(); pb.location = zero; pb.scale = one

    def _stand(self, keys, free=None):
        """Nothing goes below the floor (free: for every key, how much of the body no foot holds, 0..1). A skeleton that only turns its joints pushes a foot through the
        floor whenever a slanted leg passes under the body, and a head that comes down to bite does the
        same. In every key the root is raised by what is missing; a body on four or more legs is first
        tipped, so that its other end stays on the floor. Only the root moves: the shape is untouched."""
        fp = self.floor
        root = next((n for n in self.order if self.parent[n] is None), None)
        if root is None or root not in self.skin_order: return None
        ri = self.skin_order.index(root)
        h0 = np.array(self.ob.matrix_world @ self.rest[root].to_translation(), np.float32)
        Binv = self.rest[root].to_3x3().inverted()
        tol = 1e-5 * self.H
        slack = 0.003 * self.H                                # a body this little above the floor is left alone
        cls = self.rig["cls"]; two = len(fp.groups) == 2
        # Clips in which the feet stay on the floor: a body that the pose has taken off the floor (legs spread
        # in a walk, a back that arches in the idle) is set down again; standing in place, both its ends are.
        still = self.name in ("Idle", "Eat", "Peck") and cls not in ("fish", "flyer")
        down = still or (self.name == "Walk" and (two or cls == "bird"))
        set_down = down or self.grounded                       # first onto the floor, then "_air" lifts it off
        two = two and self.name not in ("Run", "Jump", "Hit", "Die", "Fly")      # these pitch the body on purpose
        cap = fp.max_pitch * (1.0 if self.name in ("Attack", "Eat", "Peck") else 0.6)
        def soft(v): return v if v > 0 else min(0.0, v + slack)
        for k, (rot, loc, scl, air) in enumerate(keys):
            much = 1.0 if free is None else free[k]
            if much < 1e-3: continue
            for it in range(3):
                mats = self._fk(rot, loc, scl)
                need = fp.need(mats, mats[ri][:3, :3] @ h0 + mats[ri][:3, 3])
                deep = max(n[0] for n in need)
                if it == 0 and deep > tol: self.lifted = max(self.lifted, deep)
                tipped = False; lift = 0.0
                if it == 0 and two and abs(need[0][1] - need[1][1]) > 0.25 * self.H:
                    (lf, xf), (lh, xh) = need
                    vf, vh = (soft(lf), soft(lh)) if still else (max(lf, 0.0), max(lh, 0.0))
                    if abs(vf - vh) > tol:
                        phi = max(-cap, min(cap, -(vf - vh) / (xf - xh))) * much
                        rot[root] = self.q(root, self.L, math.degrees(phi)) @ rot.get(root, Quaternion())
                        lift = max(vf + xf * phi, vh + xh * phi)      # below zero when the tip alone raised both ends
                        tipped = True
                if not tipped:
                    lift = deep if deep > tol else (soft(deep) if set_down else 0.0)
                lift *= much
                if abs(lift) > tol:
                    loc[root] = loc.get(root, Vector((0, 0, 0))) + Binv @ (self.U * lift)
                    self.moved = max(self.moved, abs(lift))
                if not tipped: break                          # a plain move is exact: nothing left to look at
            if air: loc[root] = loc.get(root, Vector((0, 0, 0))) + Binv @ (self.U * air)
        return root

    def remove(self):
        if self.track is not None: self.ob.animation_data.nla_tracks.remove(self.track)
        bpy.data.actions.remove(self.act)


def _s(ph, k=0.0): return math.sin(ph - k)
def _c(ph, k=0.0): return math.cos(ph - k)


# ----------------------------------------------------------------------------- animation library
def anim_idle(a):
    """an animal at rest: it breathes, looks about a little, the tail swings; the feet stay where they are"""
    F, L, U, g = a.F, a.L, a.U, a.groups; k = aa_moves.give(a)
    def fn(ph, f):
        d = {}
        for i, b in enumerate(g.get("spine", [])):
            d[b] = [(L, 1.0 * k * _s(ph, 0.4 * i))]
        for b in g.get("neck", []): d[b] = [(U, 3.0 * _s(ph, 1.0)), (L, 1.0 * _s(2 * ph))]
        for b in g.get("head", []): d[b] = [(U, 4.0 * _s(ph, 1.3)), (L, 1.5 * _s(2 * ph, 0.5))]
        for i, b in enumerate(g.get("tail", [])): d[b] = [(U, (3 + 2.5 * i) * _s(ph, 0.6 * i))]
        for b in g.get("arm", []):
            if b.startswith("upperarm"):
                sgn = 1 if b.endswith(".L") else -1
                d[b] = [(F, sgn * (1.5 + 1.5 * _s(ph)))]        # only ever away from the body
        for b in g.get("wing", []):
            ax, sgn = a.hinge(b)
            if b.startswith("wing1"): d[b] = [(ax, sgn * (2 + 2 * _s(ph)))]
        return d
    a.bake(fn)


def anim_wave(a):
    F, L, U = a.F, a.L, a.U
    n = a.n
    def ease(x): return 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0), 1))
    # three versions, from a full wave to one where the upper arm stays by the body
    # (for sleeves that are joined to the torso): the forearm does the waving
    if a.gain > 0.9: out, fwd, bend = -32, -18, -105
    elif a.gain > 0.5: out, fwd, bend = -7, -10, -112
    else: out, fwd, bend = -3, -6, -88
    a.gain = 1.0
    def fn(ph, f):
        up = ease(f / (n * 0.22)) * (1 - ease((f - n * 0.78) / (n * 0.22)))
        wave = math.sin(2 * math.pi * 3 * (f - n * 0.22) / (n * 0.56)) if n * 0.22 < f < n * 0.78 else 0
        # upper arm lifts out and a little forward, forearm bends up in front: a friendly "hi"
        d = {"upperarm.R": [(F, out * up), (L, fwd * up)],
             "forearm.R": [(L, bend * up), (F, 16 * wave * up)],
             "head": [(U, -6 * up)]}
        for i, b in enumerate(a.groups.get("spine", [])[1:]): d[b] = [(F, 1.5 * up)]
        return d
    a.bake(fn)


def _arm_free(a, side):
    return a.rig.get("arm_free", {}).get(side, 0) >= 0.5 and a.has("forearm." + side)


def anim_cheer(a):
    """hurray: the free forearms go up and pump"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    def fn(ph, f):
        pump = 0.5 + 0.5 * _s(2 * ph)
        d = {}
        for side, sgn in (("L", 1), ("R", -1)):
            if _arm_free(a, side):
                d["forearm." + side] = [(L, -96 - 12 * pump)]
                d["upperarm." + side] = [(F, sgn * 6.0), (L, -8 - 4 * pump)]
        for b in g.get("spine", [])[1:]: d[b] = [(L, -1.5 * pump)]
        d["head"] = [(L, -4.0 * pump)]
        d["_loc"] = {"hips": U * (0.008 * a.H * pump)}
        return d
    a.bake(fn)


def anim_eat(a, peck=False):
    """the head goes down until the mouth touches the ground, and nibbles (a bird: quick pecks)"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    n = a.n; sp = g.get("spine", []); easy = aa_moves.give(a); l = aa_moves.leg_length(a) if a.body.legs else 0.0
    fore = [k for k, x in a.body.legs.items() if k in aa_moves.front_and_hind(a)[0]] if l and len(a.body.legs) > 2 else []
    def ease(x): return 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))
    long = float(a.rig.get("neck_long", 0.5)); share = 0.30 + 0.70 * long      # without a neck the whole body bows
    def bend(d, k):                                            # k: 1 is a deep bow
        for b in g.get("neck", []): d[b] = [(L, (34 if peck else 40) * share * k)]
        for b in g.get("head", []): d[b] = [(L, (24 if peck else 16) * share * k)]
        if len(sp) > 1: d[sp[-1]] = [(L, 6.0 * share * k)]
        if sp: d[sp[0]] = [(L, (5.0 * easy + 9.0 * easy * (1 - long) if fore else 8.0 + 26.0 * (1 - long)) * k)]
        return d
    deep = 1.0
    if a.floor is not None and a.floor.head is not None:       # as far as it takes for this neck and these legs
        lo, hi = 0.0, 1.7
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            if a.floor.above(a.matrices(bend({}, mid))) > 0.012 * a.H: lo = mid
            else: hi = mid
        deep = lo
    def fn(ph, f):
        t = f / n
        if peck: dn = max(0.0, _s(2 * ph)) ** 2
        else: dn = ease(t / 0.2) * (1 - ease((t - 0.8) / 0.2)) * (1 - 0.07 + 0.07 * _s(8 * ph))
        d = bend({}, deep * dn)
        for i, b in enumerate(g.get("tail", [])): d[b] = [(U, (2 + 2 * i) * _s(ph, 0.6 * i))]
        return d
    a.bake(fn)


def anim_attack(a):
    """One strike: the body draws back, then snaps forward. What leads the blow depends on
    the body: a front paw and the head (four legs), the beak (birds), a raised arm or the
    whole trunk (upright monsters), the front legs (bugs), the head end of a snake or a
    fish, the whole of a round or a flying body. Frame marks are kept in the rig
    ("attack_marks") so that a game can time its hit effect."""
    F, L, U, g = a.F, a.L, a.U, a.groups
    n = a.n; cls = a.rig["cls"]; H = a.H
    style = a.rig.get("attack_style")            # "sting": the tail strikes; "lean" / "butt" / "ram": no arm / no paw / no head move
    bones = {b[0]: b for b in a.rig["bones"]}
    sp = g.get("spine", []); root = sp[0] if sp else None
    legs = sorted({b.rsplit("_", 1)[0] for b in g.get("leg", []) if "_" in b})
    mid = np.mean([Vector(bones[x + "_a"][1]).dot(F) for x in legs]) if legs else 0.0
    front = [x for x in legs if Vector(bones[x + "_a"][1]).dot(F) > mid]
    upright = a.rig.get("chain") == "vertical"
    wings = g.get("wing", [])
    paw = None
    def ease(x): return 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))
    def beat(f):
        t = f / n
        wind = ease(t / 0.38) * (1 - ease((t - 0.38) / 0.10))      # rear back
        hit = ease((t - 0.38) / 0.10) * (1 - ease((t - 0.56) / 0.44))   # strike, then come back
        return wind, hit
    def tail_wag(d, ph):
        for i, b in enumerate(g.get("tail", [])): d[b] = [(U, (4 + 3 * i) * _s(2 * ph, 0.5 * i))]
    def tail_sting(d, wind, hit):                # a raised tail whips over the back
        for i, b in enumerate(g.get("tail", [])): d[b] = [(L, -(2 + i) * wind + (7 + 2 * i) * hit)]
    def flare(d, wind, hit, up=16.0, down=6.0):  # wings open on the way back, fold on the blow
        for b in wings:
            ax, sgn = a.hinge(b); k = 1.0 if b.startswith("wing1") else 0.5
            d[b] = [(ax, sgn * k * (up * wind - down * hit))]

    if cls == "humanoid":
        sides = [] if style == "lean" else [s for s in ("R", "L") if _arm_free(a, s)]
        def fn(ph, f):
            wind, hit = beat(f); d = {}
            for s in sides:                      # a raised arm comes down
                d["upperarm." + s] = [(L, -30 * wind - 14 * hit)]
                d["forearm." + s] = [(L, -92 * wind - 18 * hit)]
            back, fwd = (3.0, 6.0) if sides else (5.0, 9.0)       # no free arm: the whole trunk is thrown forward
            for b in sp[1:]: d[b] = [(L, -back * wind + fwd * hit)]
            for b in g.get("neck", []): d[b] = [(L, -2 * wind + 3 * hit)]
            for b in g.get("head", []): d[b] = [(L, -4 * wind + 6 * hit)]
            if root: d["_loc"] = {root: F * (H * (-0.03 * wind + 0.09 * hit)) + U * (H * (0.008 * wind - 0.012 * hit))}
            return d
    elif upright or cls in ("blob", "prop", "flyer"):
        chain = sp[1:]
        def fn(ph, f):
            wind, hit = beat(f); d = {}
            k = max(len(chain), 1)
            for i, b in enumerate(chain): d[b] = [(L, (-6 * wind + 11 * hit) * (0.5 + 0.5 * (i + 1) / k))]
            flare(d, wind, hit, up=22.0, down=16.0)
            if root and cls == "flyer":          # up and back, then a dive
                d["_loc"] = {root: F * (H * (-0.05 * wind + 0.14 * hit)) + U * (H * (0.05 * wind - 0.04 * hit))}
            elif root:                           # squash, then stretch into the blow
                sq = 1 - 0.09 * wind + 0.06 * hit; r = 1 / math.sqrt(sq)
                d["_scale"] = {root: (r, sq, r)}
                d["_loc"] = {root: F * (H * (-0.04 * wind + 0.12 * hit)) + U * (H * 0.03 * hit)}
            return d
    elif cls in ("serpent", "fish"):
        chain = sp[1:]                           # tail end -> head end
        span = (Vector(bones[chain[-1]][2]) - Vector(bones[root][1])).length if chain and root else H
        reach = max(H, 0.5 * span)
        def fn(ph, f):
            wind, hit = beat(f); d = {}
            k = max(len(chain) - 1, 1)
            for i, b in enumerate(chain):
                w = max(0.0, (i / k - 0.3) / 0.7)                 # the head end does the striking
                if w > 0: d[b] = [(L, w * (-8 * wind + 6 * hit)), (U, w * 4 * _s(2 * ph))]
            if root: d["_loc"] = {root: F * (reach * (-0.05 * wind + 0.15 * hit))}
            return d
    elif cls == "bird":
        def fn(ph, f):
            wind, hit = beat(f); d = {}
            for b in g.get("neck", []): d[b] = [(L, -8 * wind + 15 * hit)]
            for b in g.get("head", []): d[b] = [(L, -9 * wind + 18 * hit)]
            for b in sp[1:]: d[b] = [(L, -2.5 * wind + 4.0 * hit)]
            tail_wag(d, ph); flare(d, wind, hit)
            if root: d["_loc"] = {root: F * (H * (-0.03 * wind + 0.09 * hit)) + U * (H * 0.015 * wind)}
            return d
    elif cls == "multileg":
        byf = sorted(legs, key=lambda x: -Vector(bones[x + "_a"][1]).dot(F))
        pair = [next((x for x in byf if x.endswith(sd)), None) for sd in (".L", ".R")]      # the front leg of each side
        def fn(ph, f):
            wind, hit = beat(f); d = {}
            if root: d[root] = [(L, -6 * wind + 3 * hit)]         # the front of the body lifts, then drops on the prey
            for x in pair:
                if x is None: continue
                sgn = 1 if x.endswith(".L") else -1
                d[x + "_a"] = [(F, sgn * 14 * wind), (U, -sgn * (-6 * wind + 20 * hit))]
            for b in g.get("neck", []) + g.get("head", []): d[b] = [(L, -4 * wind + 7 * hit)]
            if style == "sting": tail_sting(d, wind, hit)
            else: tail_wag(d, ph)
            if root: d["_loc"] = {root: F * (H * (-0.04 * wind + 0.12 * hit))}
            return d
    else:                                        # four legs (with or without wings)
        paw = None if style in ("butt", "ram") else next((x for x in front if x.endswith(".R")), front[0] if front else None)
        stiff = style == "ram"                   # antlers or a mane too close to the back: the head keeps still, the body charges
        def fn(ph, f):
            wind, hit = beat(f)
            d = {}
            if not stiff:
                for b in g.get("neck", []): d[b] = [(L, -7 * wind + 6 * hit)]
                for b in g.get("head", []): d[b] = [(L, -9 * wind + 11 * hit)]
            for b in sp[1:]: d[b] = [(L, -3.0 * wind + 3.5 * hit)]
            if paw:
                d[paw + "_a"] = [(L, -38 * wind + 20 * hit)]
                d[paw + "_b"] = [(L, 26 * wind)]
            if style == "sting": tail_sting(d, wind, hit)
            else: tail_wag(d, ph)
            flare(d, wind, hit)
            if root: d["_loc"] = {root: F * (a.H * (-0.035 * wind + (0.14 if stiff else 0.10) * hit)) + U * (a.H * 0.02 * wind)}
            return d
    a.bake(fn)
    a.rig["attack_marks"] = dict(frames=n, windup_end=round(0.38 * n), impact=round(0.48 * n), paw=(paw + "_c") if paw else None)


def anim_wings(a, name_speed=1, amp=26, bob=0.0):
    F, L, U, g = a.F, a.L, a.U, a.groups
    def fn(ph, f):
        p = ph * name_speed
        d = {}
        for b in g.get("wing", []):
            ax, sgn = a.hinge(b)
            if b.startswith("wing1"): d[b] = [(ax, sgn * (8 + amp * _s(p)))]
            else: d[b] = [(ax, sgn * (4 + amp * 0.45 * _s(p, 0.7)))]
        for i, b in enumerate(g.get("spine", [])): d[b] = [(L, 1.5 * _s(p, math.pi))]
        for b in g.get("head", []) + g.get("neck", []): d[b] = [(L, 1.5 * _s(p, math.pi))]
        for i, b in enumerate(g.get("tail", [])): d[b] = [(L, (2 + i) * _s(p, 0.6 * i))]
        root = (g.get("spine") or [None])[0]
        if bob and root: d["_loc"] = {root: U * (bob * a.H * _s(p, 1.2))}
        return d
    a.bake(fn)


def anim_hop(a):
    """A frog's hop, one per loop: it crouches, leaps up in an arc with its hind legs stretched back, reaches
    forward with its front legs, lands and settles. The game moves it forward; the clip only lifts it."""
    F, L, U, g = a.F, a.L, a.U, a.groups
    bones = {b[0]: b for b in a.rig["bones"]}
    legs = sorted({b.rsplit("_", 1)[0] for b in g.get("leg", []) if "_" in b})
    mid = float(np.mean([Vector(b[1]).dot(F) for b in a.rig["bones"] if b[4] == "leg"])) if legs else 0.0
    hind = [n for n in legs if n + "_a" in bones and Vector(bones[n + "_a"][1]).dot(F) <= mid]
    fore = [n for n in legs if n not in hind]
    root = (g.get("spine") or [None])[0]
    def ease(x): x = min(max(x, 0.0), 1.0); return 0.5 - 0.5 * math.cos(math.pi * x)
    def fn(ph, f):
        t = f / a.n
        crouch = ease(t / 0.2) * (1 - ease((t - 0.2) / 0.1)) + ease((t - 0.78) / 0.1) * (1 - ease((t - 0.9) / 0.1))
        r = (t - 0.28) / 0.5                                   # 0..1 while in the air
        air = math.sin(math.pi * min(max(r, 0.0), 1.0))
        pitch = 12 * math.sin(math.pi * min(max(2 * r, 0.0), 1.0)) if 0 < r < 0.5 else (-8 * math.sin(math.pi * min(max(2 * r - 1, 0.0), 1.0)) if 0.5 <= r < 1 else 0.0)
        reach = ease((r - 0.4) / 0.4) * (1 - ease((r - 0.95) / 0.1)) if r > 0 else 0.0
        d = {}
        for n in hind:
            d[n + "_a"] = [(L, 30 * air - 8 * crouch)]
            if n + "_b" in bones: d[n + "_b"] = [(L, 12 * crouch - 14 * air)]
        for n in fore:
            d[n + "_a"] = [(L, -18 * reach + 6 * crouch)]
        if root:
            d[root] = [(L, -pitch)]
            d["_loc"] = {root: U * (a.H * (0.45 * air - 0.05 * crouch))}
        for b in g.get("head", []): d[b] = [(L, 0.4 * pitch)]
        return d
    a.bake(fn)


def anim_float(a):
    """A bird afloat on water: it rocks gently, paddles under the surface, wags its tail and looks about."""
    F, L, U, g = a.F, a.L, a.U, a.groups
    legs = sorted({b.rsplit("_", 1)[0] for b in g.get("leg", []) if "_" in b})
    def fn(ph, f):
        d = {}
        sp = g.get("spine", [])
        if sp: d[sp[0]] = [(L, 1.6 * _s(ph)), (F, 1.2 * _s(ph, 1.0))]
        for b in g.get("neck", []): d[b] = [(U, 5.0 * _s(ph, 0.8)), (L, -1.5 * _s(2 * ph))]
        for b in g.get("head", []): d[b] = [(U, 4.0 * _s(ph, 1.2))]
        for i, b in enumerate(g.get("tail", [])): d[b] = [(U, (5 + 3 * i) * _s(2 * ph, 0.5 * i))]
        for n in legs:
            d[n + "_a"] = [(L, 12 * _s(2 * ph + (0 if n.endswith(".L") else math.pi)))]
        return d
    a.bake(fn)


def anim_glide(a):
    """A bird whose wings are folded on the model, on the wing: the body tips towards level, the legs tuck back,
    the head looks ahead and the whole bird rocks and rises a little as it glides."""
    F, L, U, g = a.F, a.L, a.U, a.groups
    legs = sorted({b.rsplit("_", 1)[0] for b in g.get("leg", []) if "_" in b})
    sp = [b for b in a.rig["bones"] if b[4] == "spine"]
    root = (g.get("spine") or [None])[0]
    pitch = 0.0
    if sp:
        v = Vector(sp[-1][2]) - Vector(sp[0][1])
        pitch = max(0.0, min(60.0, math.degrees(math.atan2(v.dot(U), max(1e-6, v.dot(F)))) - 5.0))
    def fn(ph, f):
        d = {}
        if root: d[root] = [(L, pitch + 2.0 * _s(ph)), (F, 4.0 * _s(ph, 0.6))]
        for n in legs:
            d[n + "_a"] = [(L, 40.0)]
            d[n + "_b"] = [(L, 30.0)]
        for b in g.get("neck", []): d[b] = [(L, -0.5 * pitch)]
        for b in g.get("head", []): d[b] = [(L, -0.4 * pitch + 2.0 * _s(ph, 1.0))]
        for i, b in enumerate(g.get("tail", [])): d[b] = [(L, -4.0 - 2.0 * i + 2.0 * _s(ph, 0.5 * i))]
        if root: d["_loc"] = {root: U * (0.02 * a.H * _s(ph))}
        return d
    a.bake(fn)


def anim_sway(a, amp=3.0, squash=0.0):
    F, L, U, g = a.F, a.L, a.U, a.groups
    chain = g.get("spine", [])[1:]
    def fn(ph, f):
        d = {}
        for i, b in enumerate(chain):
            d[b] = [(F, amp * _s(ph, 0.5 * i)), (L, amp * 0.6 * _s(ph, 0.5 * i + 1.2))]
        if squash and g.get("spine"):
            s = 1 + squash * _s(2 * ph); r = 1 / math.sqrt(s)
            d["_scale"] = {g["spine"][0]: (r, s, r)}
        for b in g.get("wing", []):
            ax, sgn = a.hinge(b)
            d[b] = [(ax, sgn * (2 + 3 * _s(ph)))]
        return d
    a.bake(fn)


def anim_rock(a, amp=1.0):
    """a rigid object (cart...) just rocks a little as one piece"""
    F, L, g = a.F, a.L, a.groups
    root = (g.get("spine") or [None])[0]
    def fn(ph, f):
        return {root: [(F, amp * _s(ph)), (L, 0.6 * amp * _s(ph, 1.2))]} if root else {}
    a.bake(fn)


def _build(arm_ob, rig, name, gain, floor=None, level=0, body=None, arms=1.0):
    """Bake one clip at one strength. level counts the livelier versions already turned down: some
    clips have a second, more modest way of doing the same thing; arms: share of the strength the arms get.
    -> Anim, or None: no such clip"""
    M = aa_moves
    cls = rig["cls"]; vertical = rig.get("chain") == "vertical"
    if name in rig.get("floor_keep", ()): floor = None          # a clip kept exactly as it was (approved by its owner)
    if cls in ("fish", "flyer"): floor = None                   # in the water, in the air: no floor to stand on
    def A(frames, grounded=False):
        a = Anim(arm_ob, rig, name, frames, gain, floor, level, body, arms); a.grounded = grounded
        a.plant = name not in ("Fly", "Swim", "Hover", "Hop", "Die", "Float") and cls not in ("fish", "flyer", "serpent")
        return a
    person = cls == "humanoid"; animal = cls in ("quadruped", "bird", "winged", "multileg")
    legs = [b for b in rig["bones"] if b[4] in ("leg", "foot")]; n_legs = len({b[0].rsplit("_", 1)[0] for b in legs})
    walks = bool(legs) and rig.get("can_walk", True)
    soft = cls == "blob" or (vertical and cls != "prop"); long = [l.length for l in body.legs.values()] if body else []
    def cycle(base): return aa_gait.frames(base, min(long), rig["H"]) if long else base      # short legs step faster
    if name in ("Slither", "Swim") and vertical: a = A(48); anim_sway(a, amp=5.0)
    elif name == "Slither": a = A(48); M.body_wave(a, side=17, waves=1.15, steady=0.5, tail=1.0, head=0.7, nod=1.5, only_front=level > 1)
    elif name == "Idle":
        if cls == "prop": a = A(96); anim_rock(a)
        elif cls == "fish" and not vertical: a = A(96); M.body_wave(a, side=6, waves=0.7, tail=1.0, head=0.2, nod=0.8)
        elif cls == "serpent" and not vertical: a = A(96); M.body_wave(a, side=5, only_front=True, nod=2.5)
        elif cls in ("blob", "flyer"): a = A(96); anim_sway(a, amp=2.5)
        elif person: a = A(96, True); M.person_idle(a)
        else: a = A(96); anim_idle(a)
    elif name in ("Walk", "Run", "Trot"):
        run = name == "Run"
        if person: a = A(cycle(20 if run else 30), True); M.person_walk(a, run)
        elif cls == "multileg" and walks: a = A(cycle(16 if run else 24), True); M.bug_walk(a, run)
        elif animal and walks and n_legs >= 3:
            a = A(cycle({"Walk": 34, "Trot": 22, "Run": 16}[name]), True); M.beast_walk(a, name)
        elif animal and walks: a = A(cycle(18 if run else 28), True); M.bird_walk(a, run)
        elif animal: a = A(16 if run else 26, True); M.waddle(a, run)
        elif soft: a = A(18 if run else 26, True); M.soft_hop(a, walk=True)
        else: return None
    elif name == "Jump":
        if person: a = A(38, True); M.person_jump(a)
        elif animal and walks: a = A(34, True); M.beast_jump(a)
        else: a = A(38, True); M.soft_hop(a)
    elif name == "Dance":
        if not person: return None
        a = A(64, True); M.person_dance(a)
    elif name == "Look": a = A(110, person or animal); M.look_about(a)
    elif name == "Hit": a = A(18, cls != "prop"); M.struck(a)
    elif name == "Die": a = A(48, True); (M.person_die if person else M.beast_die)(a)
    elif name == "Spin": a = A(60, True); M.thing_spin(a)
    elif name == "Float": a = A(72, True); M.thing_float(a)
    elif name == "Shake": a = A(60, True); M.thing_shake(a)
    elif name == "Pop": a = A(24, True); M.thing_pop(a)
    elif name == "Wave": a = A(64); anim_wave(a)
    elif name in ("Talk", "Work", "Gather", "Fish", "Cast"):
        if not person: return None
        a = A({"Talk": 84, "Work": 36, "Gather": 66, "Fish": 90, "Cast": 40}[name], True); getattr(M, "person_" + name.lower())(a)
    elif name == "Cheer":
        a = A(36, level < 3)
        if level < 3: M.person_cheer(a)
        else: a.gain = 0.9; anim_cheer(a)                        # with the forearms only: never tears a sleeve
    elif name == "Eat": a = A(72); anim_eat(a)
    elif name == "Peck": a = A(40); anim_eat(a, peck=True)
    elif name == "Attack":
        chop = person and level < 3 and not rig.get("attack_style") and any(_free(rig, s) for s in "RL")
        a = A(36, chop)
        if chop: M.person_strike(a)
        else:
            if person and level >= 3: a.gain = 0.9
            anim_attack(a)
    elif name == "WingFlap": a = A(40); anim_wings(a)
    elif name == "Hover": a = A(24); anim_wings(a, amp=22, bob=0.012)
    elif name == "Swim" and cls == "bird": a = A(60); anim_float(a)
    elif name == "Swim": a = A(36); M.body_wave(a, side=15, waves=0.85, tail=1.0, head=0.2, nod=1.0)
    elif name == "Fly" and cls == "bird": a = A(48); anim_glide(a)
    elif name == "Fly": a = A(20); anim_wings(a, amp=34, bob=0.02)
    elif name == "Hop": a = A(36); anim_hop(a)
    elif name == "Bounce": a = A(40); anim_sway(a, amp=1.5, squash=0.05)
    else: return None
    return a


def _free(rig, side):
    return rig.get("arm_free", {}).get(side, 0) >= 0.5 and any(b[0] == "forearm." + side for b in rig["bones"])


def strengths(energy):
    """the strengths a clip is tried at, the liveliest first"""
    out = [energy]
    for g in (0.75 * energy,) + GAINS:
        if g < 0.9 * out[-1]: out.append(g)
    return tuple(out)


def settle_arms(arm_ob, rig, checker, body):
    """Arms that are held out are let down as far as the skin of the shoulder allows."""
    down = [n for n in body._bases if np.abs(body.stance[n] - body.stance[body._bases[n]]).max() > 1e-3]
    if not down and not rig.get("posed"): return
    def strain(share):
        body.let_down(share); a = Anim(arm_ob, rig, "_rest", 2, body=body); a.bake(lambda ph, f: {})
        r = checker.measure(a.poses[0]) if checker is not None else (0.0, 0.0); a.remove(); return r
    web0, hit0 = strain(0.0) if down and rig.get("posed") else (0.0, 0.0)          # what the legs of a runner cost, not the arms
    for share in (1.0, 0.85, 0.7, 0.55, 0.4) if down else (1.0,):
        web, hit = strain(share)
        if web <= web0 + 2 * WEB_MAX and hit <= hit0 + 5 * HIT_MAX: break
    rig["arm_drop_share"] = share
    rig.setdefault("notes", []).append((f"arms let down by {share:.0%}" if down else "brought into a natural stance") + f" (stretch {web * 100:.2f}%, contact {hit * 100:.2f}%)")
    rig["rest_strain"] = (web, hit)


def animate(arm_ob, rig, checker=None, only=None, energy=None, progress=None):
    """Build the animations of this rig. With a checker, each one is tested on the mesh: too much
    stretching or parts running into each other -> first the arms, if it is them, then the whole
    clip is made gentler.
    energy: how lively the clips are (1: as designed); progress(done, all, name): called for every clip"""
    made, report = [], {}
    energy = float(energy or rig.get("energy") or ENERGY)
    floor = FloorProbe(checker, rig) if checker is not None and rig.get("floor_fix", True) else None
    lifted = {}; why = {}; body = aa_pose.Body(rig); speeds = {}
    if "arm_drop_share" in rig: body.let_down(rig["arm_drop_share"])
    settle_arms(arm_ob, rig, checker, body)
    web0, hit0 = rig.get("rest_strain", (0.0, 0.0)); names = [x[0] for x in rig["bones"]]
    arm_bones = {i for i, x in enumerate(rig["bones"]) if x[4] == "arm"}
    def limits(name):                            # what the let-down arms already cost is not held against a clip
        w, h = LOOSER.get(name, (WEB_MAX, HIT_MAX))
        if rig.get("posed"): w, h = 1.5 * w, 1.5 * h      # legs caught in a stride have to be bent back a long way
        return w + web0, h + hit0
    def attempt(name):
        web_max, hit_max = limits(name)
        gains = strengths(energy) + ((0.2,) if name == "Idle" else ()); easier = 1.0
        for gi, g in enumerate(gains):
            last = None
            for arms in (easier, 0.6 * easier, 0.3 * easier, 0.0):
                a = _build(arm_ob, rig, name, g, floor, gi, body, arms)
                if a is None: return False
                poses = a.poses[::max(1, len(a.poses) // 9)]; web = hit = 0.0; m = []
                if checker is not None:
                    m = [checker.measure(p) for p in poses]
                    web = max(x[0] for x in m); hit = max(x[1] for x in m)
                ok = web <= web_max and hit <= hit_max
                report.setdefault(name, []).append((g, arms, round(web, 4), round(hit, 4)))
                if ok or (name == "Idle" and gi == len(gains) - 1):
                    lifted[name] = a.lifted; made.append(name)
                    if a.speed: speeds[name] = a.speed
                    rig.setdefault("strength", {})[name] = [g, arms]; return True
                # is it the arms? then only they become calmer
                worst = poses[int(np.argmax([x[0] / web_max + x[1] / hit_max for x in m]))]; pair = checker.measure(worst, detail=True)[2]
                blame = checker.blame(worst, arm_bones) if arm_bones else 0.0
                if gi == len(gains) - 1 and pair is not None and hit > hit_max:      # say which parts run into each other
                    import collections
                    cnt = collections.Counter(tuple(sorted((names[x], names[y]))) for x, y in zip(*pair)); why[name] = ", ".join(f"{k[0]} + {k[1]}" for k, v in cnt.most_common(3))
                a.remove(); over = web / web_max + hit / hit_max; stuck = last is not None and over > 0.9 * last; last = over
                if blame < 0.5 or stuck: break             # it is not the arms, or calmer arms do not help
            easier = min(easier, max(arms, 0.3)) if arms < 1.0 else easier
        return False
    todo = [n for n in rig["anims"] if not only or n in only]
    for i, name in enumerate(todo):
        if progress: progress(i, len(todo), name)
        if attempt(name): continue
        plain = {"humanoid": ["lean"], "quadruped": ["butt", "ram"], "winged": ["butt", "ram"]}.get(rig["cls"], [])
        if name == "Attack" and not rig.get("attack_style"):
            # what leads the blow cannot move cleanly (an "arm" that is a spear, a leaf or a sleeve grown into the
            # body; a front leg that runs into the chest; antlers that lie on the back): strike without it, with
            # the whole trunk, then with the head alone, then as a charge of the whole body
            for st in plain:
                rig["attack_style"] = st
                if attempt(name):
                    rig.setdefault("notes", []).append(f"strike: a simpler blow ({st}), the usual one cannot move cleanly here"); break
                rig.pop("attack_style", None)
    bpy.context.scene.frame_start = 1; rig["speeds"] = {k: round(v, 4) for k, v in speeds.items()}
    for k, v in why.items():
        if k not in made and v: rig.setdefault("notes", []).append(f"{k} left out, these parts run into each other: {v}")
    up = {k: round(v / rig["H"], 4) for k, v in lifted.items() if k in made and v > 0.002 * rig["H"]}
    if up:
        rig["floor_lift"] = up
        rig.setdefault("notes", []).append("floor: kept above the ground in " + ", ".join(f"{k} ({v * 100:.1f}% of the height)" for k, v in up.items()))
    return made, report


def solo_track(arm_ob, name):
    """Make only the named NLA track play (name=None: all tracks back on)."""
    n = 0
    for t in arm_ob.animation_data.nla_tracks:
        on = (name is None or t.name == name)
        t.mute = not on
        t.is_solo = (name is not None and t.name == name)
        if t.name == name: n = int(t.strips[0].action_frame_end)
    bpy.context.view_layer.update()
    return n


# ----------------------------------------------------------------------------- light copies
def _to_linear(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def _to_srgb(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def surface_colours(g, UV, M, tint=None, tmpdir=None):
    """colour (n,3 float 0..1) of points of a model read with aa_glb.read_glb: UV their spot in
    the picture, M their material. Every material brings its own picture and its own tint."""
    import os, tempfile
    from . import aa_bake
    C = np.full((len(UV), 3), 0.8, np.float32)
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="aa_tex_")
    pics = g.setdefault("_pics", {})
    for i, m in (g.get("materials") or {}).items():
        sel = np.flatnonzero(M == i)
        if len(sel) == 0: continue
        f = np.asarray(m["factor"][:3], np.float32)
        if m["base"]:
            if i not in pics:
                mime, raw = m["base"]
                ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime, ".png")
                p = os.path.join(tmpdir, f"base_{os.getpid()}_{i}{ext}")
                with open(p, "wb") as fh: fh.write(raw)
                img = bpy.data.images.load(p); w, h = img.size
                pix = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(pix)
                pics[i] = pix.reshape(h, w, 4)[..., :3].copy()
                bpy.data.images.remove(img)
                try: os.remove(p)
                except OSError: pass
            c = aa_bake.sample_image(pics[i], UV[sel]).astype(np.float32)
            if np.abs(f - 1).max() > 0.004: c = _to_srgb(_to_linear(c) * f)
        else: c = np.broadcast_to(_to_srgb(f), (len(sel), 3))
        if tint is not None: c = _to_srgb(_to_linear(c) * tint[sel])
        C[sel] = c
    return np.clip(C, 0, 1).astype(np.float32)


def vertex_colours(g, tmpdir=None):
    """colour of every vertex of a model read with aa_glb.read_glb; kept in g["C"]"""
    if g.get("C") is None: g["C"] = surface_colours(g, g["UV"], g["M"], g.get("tint"), tmpdir)
    return g["C"]


def add_glass(name, verts, faces, arm_ob, bone, tint=(0.72, 0.88, 1.0), alpha=0.3):
    """a clear pane (new geometry, see aa_repair) that moves with one bone of the rig"""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], np.asarray(faces).tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("M_Glass"); mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
    bsdf.inputs["Alpha"].default_value = alpha
    bsdf.inputs["Roughness"].default_value = 0.06; bsdf.inputs["Metallic"].default_value = 0.0
    mat.use_backface_culling = False
    for attr, val in (("surface_render_method", 'BLENDED'), ("blend_method", 'BLEND')):
        try: setattr(mat, attr, val)
        except Exception: pass
    me.materials.append(mat)
    vg = ob.vertex_groups.new(name=bone)
    vg.add(list(range(len(me.vertices))), 1.0, 'REPLACE')
    mod = ob.modifiers.new("AutoRig", 'ARMATURE'); mod.object = arm_ob
    mw = ob.matrix_world.copy(); ob.parent = arm_ob; ob.matrix_world = mw
    return ob


def add_sockets(arm_ob, rig, top_z):
    """named points a game hangs things on (a tool in the hand, a label over the head):
    empties tied to bones, not turned at rest"""
    from . import aa_game
    out = []
    for name, (pos, bone) in aa_game.socket_points(rig, top_z).items():
        if bone not in arm_ob.data.bones: continue
        e = bpy.data.objects.new(name, None)
        e.empty_display_size = 0.02 * rig["H"]
        bpy.context.scene.collection.objects.link(e)
        e.parent = arm_ob; e.parent_type = 'BONE'; e.parent_bone = bone
        bpy.context.view_layer.update()
        e.matrix_world = Matrix.Translation(Vector(pos))
        out.append(e)
    return out


def part_arms(ob, model):
    """A generated figure is one closed skin: a hand that lies on a pocket has grown together with it, and so has
    a sleeve with the jacket beside it. In the light copy (never in the original) such a place is opened and
    both sides are closed again, each for itself. New faces are marked in the attribute "aa_new". -> faces opened"""
    import bmesh
    V, F = world_verts(ob), triangles(ob).astype(np.int64); cut, arm = aa_skin.grown_together(V, F, aa_skin.arms_apart(V, aa_skin.sample_weights(V, model), model), model); n = int(cut.sum())
    if not n or n > 0.08 * len(F): return 0
    bm = bmesh.new(); bm.from_mesh(ob.data); new = bm.faces.layers.int.new("aa_new"); key = {tuple(sorted(v.index for v in f.verts)): f for f in bm.faces}
    dead = [key[k] for k in (tuple(sorted(map(int, t))) for t in F[cut]) if k in key]; rim = {e for f in dead for e in f.edges}
    bmesh.ops.delete(bm, geom=dead, context="FACES_ONLY"); open_ = {e for e in rim if e.is_valid and len(e.link_faces) == 1}
    def face(*p):
        if len(set(p)) == 3 and bm.faces.get(p) is None: bm.faces.new(p)[new] = 1
    def close(p):                                              # across from side to side, from the armpit down
        i, j = 0, len(p) - 1
        while j - i > 1:
            if (p[i + 1].co - p[j].co).length <= (p[i].co - p[j - 1].co).length: face(p[i], p[i + 1], p[j]); i += 1
            else: face(p[i], p[j - 1], p[j]); j -= 1
    while open_:
        e = open_.pop(); ring = [e.verts[0], e.verts[1]]
        while ring[-1] is not ring[0]:
            e = next((x for x in ring[-1].link_edges if x in open_), None)
            if e is None: break
            open_.discard(e); ring.append(e.other_vert(ring[-1]))
        if ring[-1] is not ring[0]: continue                   # not a closed rim
        ring.pop(); side = [int(arm[v.index]) for v in ring]; turns = [i for i in range(len(ring)) if side[i] != side[i - 1]]
        if not turns:                                          # a rim on one side only: a lid
            if len(ring) == len(set(ring)) > 2 and bm.faces.get(ring) is None:
                for f in bmesh.ops.triangulate(bm, faces=[bm.faces.new(ring)])["faces"]: f[new] = 1
            continue
        ends = []                                              # an arm and what it touched: each side gets a skin of its own
        for a, b in zip(turns, turns[1:] + [turns[0] + len(ring)]): p = [ring[i % len(ring)] for i in range(a, b)]; close(p); ends += [p[0]] + ([p[-1]] if len(p) > 1 else [])
        close(ends)                                            # and the armpit between them is closed
    bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free(); ob.data.update(); return n


def light_object(g, target_tris, name="Model", tex_px=2048, nrm_px=1024, tmpdir=None, voxel=0.003, adaptivity=0.0, area_max=1.15, rig=None):
    """Light copy of a heavy model read with aa_glb.read_glb: a clean new skin is drawn
    around the original and reduced with Blender's shape-preserving Decimate; colours and
    fine surface detail are then painted onto it from the original. The original file is
    not touched. rig: its skeleton, to free arms that have grown together with the body; the voxel model that
    this takes is kept in g["_skin"]."""
    import os, tempfile, time
    from . import aa_glb, aa_bake, aa_atlas
    laps = g.setdefault("_laps", []); t_ = [time.time()]
    def lap(label):
        laps.append(f"{label} {time.time() - t_[0]:.1f}s"); t_[0] = time.time()
    V, F, UV, Nh = g["V"], g["F"], g["UV"], g["N"]
    # a quick coarse copy, used only to find fast which part of the light mesh every
    # original point is near (see "anchor" below) and as a fallback shape
    pos, Fi, cell, inv = aa_glb.thin(V, F, max(target_tris * 6, 120000))
    lap("thin")
    def new_object(verts, faces):
        me = bpy.data.meshes.new(name)
        verts = np.ascontiguousarray(verts, np.float32); faces = np.ascontiguousarray(faces, np.int32)
        me.vertices.add(len(verts)); me.vertices.foreach_set("co", verts.ravel())
        me.loops.add(len(faces) * 3); me.loops.foreach_set("vertex_index", faces.ravel())
        me.polygons.add(len(faces)); me.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 3, 3, dtype=np.int32))
        try: me.polygons.foreach_set("loop_total", np.full(len(faces), 3, np.int32))
        except Exception: pass
        me.update(calc_edges=True)
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        for o in bpy.context.selected_objects: o.select_set(False)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True)
        return ob
    def tri_count(ob): return len(ob.data.polygons)
    # The light shape: first a clean new skin is drawn closely around the original
    # (one closed surface, nothing welded wrongly, nothing inside), then that skin is
    # reduced with Blender's shape-preserving Decimate.
    ob = None
    size = float((V.max(0) - V.min(0)).max())
    area0 = aa_glb.surface_area(V, F)
    if voxel:
        try:
            Vw, Fw, _ = aa_glb.weld(V, F)
            ob = new_object(Vw, Fw)
            del Vw, Fw
            lap("mesh")
            ob.data.remesh_voxel_size = voxel * size; ob.data.remesh_voxel_adaptivity = adaptivity
            bpy.ops.object.voxel_remesh()
            bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.mesh.quads_convert_to_tris(); bpy.ops.object.mode_set(mode='OBJECT')
            me = ob.data
            co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
            area1 = aa_glb.surface_area(co.reshape(-1, 3), triangles(ob).astype(np.int64))
            g["_remesh"] = dict(tris=tri_count(ob), area_kept=round(area1 / max(area0, 1e-12), 3))
            lap("remesh")
            if tri_count(ob) < 2000 or not (0.80 * area0 < area1 < area_max * area0):   # thin parts lost, or a shell inside a shell: do not use it
                bpy.data.objects.remove(ob); ob = None
                g["_remesh"]["used"] = False
        except Exception as e:
            g["_remesh"] = dict(error=str(e)); ob = None
    if ob is None:
        ob = new_object(pos, Fi)
        lap("mesh")
    me = ob.data
    if len(me.polygons) > target_tris * 1.1:
        mod = ob.modifiers.new("dec", 'DECIMATE'); mod.ratio = target_tris / len(me.polygons)
        bpy.ops.object.modifier_apply(modifier="dec")
    me = ob.data
    me.validate()          # a thin part squeezed flat leaves two faces on the same three points: keep one
    if rig is not None:
        g["_skin"] = aa_skin.build(np.asarray(V, np.float32), rig, normals=Nh)
        if any(b[4] == "arm" for b in rig["bones"]): g["_freed"] = part_arms(ob, g["_skin"]); me = ob.data
        lap("skin")
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    lap("decimate")
    # A fresh, tidy texture layout for the light mesh (see aa_atlas): a few large pieces,
    # like photographs of the model from six sides. Which side a triangle belongs to is
    # judged on a smoothed copy of the shape, so that small bumps do not scatter pieces.
    nv = len(me.vertices)
    real = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", real)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.mesh.vertices_smooth(factor=0.5, repeat=10)
    bpy.ops.object.mode_set(mode='OBJECT')
    me = ob.data
    tris = triangles(ob)
    Ps = world_verts(ob)
    Nf = np.cross(Ps[tris[:, 1]] - Ps[tris[:, 0]], Ps[tris[:, 2]] - Ps[tris[:, 0]]).astype(np.float64)
    Nf /= np.maximum(np.linalg.norm(Nf, axis=1), 1e-12)[:, None]
    if len(me.vertices) == nv: me.vertices.foreach_set("co", real); me.update()
    P = world_verts(ob); Nv = world_normals(ob)
    uvs, ainfo = aa_atlas.layout(P, tris, Nf, size_px=tex_px)
    g["_atlas"] = ainfo
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", uvs.reshape(-1))
    lap("unwrap")
    # colour of every point of the original surface
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="aa_tex_")
    C = vertex_colours(g, tmpdir)
    # The pictures of the original are finer than its vertices: more points are laid on the
    # surface, so that the light copy keeps the detail of the picture and not only that of the mesh.
    more = None
    if "M" in g and any(m["base"] for m in (g.get("materials") or {}).values()):
        want = int(min(max(0.75 * tex_px ** 2, 600000), 3200000)) - len(V)
        if want > 0.15 * len(V):
            Vd, Nd, UVd, Md, first = aa_glb.densify(V, F, Nh, UV, g["M"], want)
            tint = g["tint"][first] if g.get("tint") is not None else None
            more = (Vd, Nd, surface_colours(g, UVd, Md, tint, tmpdir), first)
    g.pop("_pics", None)
    lap("colours")
    # every point of the original surface drops onto the nearest spot of the light mesh
    # and paints its colour (and its surface direction, for the normal map) there
    # first guess for every original point: the light triangle nearest to the thinned
    # vertex it was merged into (found once for those few vertices)
    anchor = aa_bake.TriGrid(P, tris).nearest(np.asarray(pos, np.float32))[inv]
    lap("anchor")
    if more is not None:
        Vd, Nd, Cd, first = more
        color, normal, Nv2 = aa_bake.transfer(np.concatenate([V, Vd]), np.concatenate([Nh, Nd]), np.concatenate([C, Cd]), P, Nv, tris, uvs,
                                              tex_px, nrm_px or None, anchor=np.concatenate([anchor, anchor[first]]))
    else: color, normal, Nv2 = aa_bake.transfer(V, Nh, C, P, Nv, tris, uvs, tex_px, nrm_px or None, anchor=anchor)
    # shading directions of the light mesh taken from the original surface (smooth and true)
    fresh = me.attributes.get("aa_new"); new = np.zeros(len(tris), np.int32)
    if fresh is not None: fresh.data.foreach_get("value", new); me.attributes.remove(fresh)
    new = new > 0
    try:
        if new.any():                                          # the faces that closed an armpit have a direction of their own
            aa_bake.paint_lids(color, normal, tris, uvs, new, len(P)); Nl = Nv2[tris]; fn = np.cross(P[tris[new, 1]] - P[tris[new, 0]], P[tris[new, 2]] - P[tris[new, 0]]); own = np.zeros_like(P)
            for k in range(3): np.add.at(own, tris[new, k], fn)
            Nl[new] = own[tris[new]] / np.maximum(np.linalg.norm(own[tris[new]], axis=2, keepdims=True), 1e-12); me.normals_split_custom_set(Nl.reshape(-1, 3).astype(float).tolist())
        else: me.normals_split_custom_set_from_vertices(Nv2.astype(float).tolist())
        me.update()
    except Exception as e:
        g.setdefault("_notes", []).append(f"custom normals not set: {e}")
    lap("paint")
    def to_image(nm, arr, colorspace, quality):
        # written to a real JPEG file and loaded back, so the exporter stores it as it is
        hh, ww = arr.shape[:2]
        tmp = bpy.data.images.new(nm + "_tmp", ww, hh, alpha=False)
        rgba = np.ones((hh, ww, 4), np.float32); rgba[..., :3] = arr
        tmp.pixels.foreach_set(rgba.ravel())
        pth = os.path.join(tmpdir, f"{nm}_{os.getpid()}.jpg")
        tmp.filepath_raw = pth; tmp.file_format = 'JPEG'
        try: tmp.save(quality=quality)
        except TypeError: tmp.save()
        bpy.data.images.remove(tmp)
        img = bpy.data.images.load(pth); img.name = nm
        img.colorspace_settings.name = colorspace
        img.pack()
        return img
    mat = bpy.data.materials.new("M_" + name[:40]); mat.use_nodes = True
    nt = mat.node_tree; bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.85; bsdf.inputs["Metallic"].default_value = 0.0
    tb = nt.nodes.new("ShaderNodeTexImage"); tb.image = to_image(name[:30] + "_base", color, "sRGB", 84)
    nt.links.new(tb.outputs["Color"], bsdf.inputs["Base Color"])
    if nrm_px:
        tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = to_image(name[:30] + "_normal", normal, "Non-Color", 86)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    me.materials.append(mat)
    return ob


# ----------------------------------------------------------------------------- pipeline
def auto_rig_objects(objs, name="", folder="", cls=None, flip=False, heading=None, rig=None, qa=True, surface_pts=None, surface_dirs=None, model=None,
                     game_clips=False, extra=None, energy=None, progress=None):
    if rig is None:
        P, N = mesh_points(objs); rig = aa_core.analyze(P, name, cls=cls, flip=flip, heading=heading, folder=folder, normals=N)
    if extra: rig["extra_anims"] = list(extra)            # e.g. ["Attack"] for a monster
    if game_clips:
        from . import aa_game
        rig["anims"] = aa_game.clip_list(rig, extra=rig.get("extra_anims", ()))
    arm = build_armature(rig)
    model, verts, dense = skin(objs, arm, rig, surface_pts=surface_pts, surface_dirs=surface_dirs, model=model)
    checker = make_checker(objs, verts, dense, rig) if qa else None
    made, report = animate(arm, rig, checker, energy=energy, progress=progress)
    rig["qa"] = report
    rig.setdefault("notes", []).append("check (strength, stretch, contact): " + "; ".join(
        f"{k} " + " > ".join(f"{g:g}{'' if arms == 1.0 else f' arms {arms:.1g}'}:{w * 100:.2f}%/{h * 100:.2f}%" for g, arms, w, h in v) for k, v in report.items()))
    return arm, rig, made


# triangles of a light copy by kind of model (a game character made from a picture has about 24 000)
LIGHT_TRIS = {"humanoid": 24000, "quadruped": 18000, "bird": 14000, "winged": 24000, "flyer": 14000,
              "serpent": 16000, "fish": 14000, "multileg": 18000, "blob": 14000, "prop": 22000}


def light_from_file(src, out, height=None, tris=None, cls=None, flip=False, heading=None, rig=None, tex_px=2048, extra=None):
    """One heavy file -> a small animated GLB ready for a game: facing forward, feet on
    the ground at the origin, `height` metres tall if given, about 2 MB.
    -> (rig, animations made). The scene is emptied first."""
    from . import aa_files
    rig, res = aa_files.animate_file(src, out, mode="light", height=height, tris=tris, cls=cls, flip=flip, heading=heading,
                                     rig=rig, tex_px=tex_px, extra=extra or (), replace=True)
    return rig, [c["name"] for c in res["clips"]]


def export_glb(path, objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True,
                              export_animation_mode='NLA_TRACKS', export_skins=True,
                              export_def_bones=False, export_optimize_animation_size=True)
