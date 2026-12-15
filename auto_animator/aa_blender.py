"""Auto Animator - Blender side: armature, skin weights, procedural animations, export.

The model's faces are never deleted or cut. Skin weights come from a voxel model of
the body (aa_skin). Every animation is then played on a sample of the mesh: if skin
would stretch into webs, or parts would push into each other, the animation is made
gentler, and only removed when even a gentle version does not look right."""
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix, Quaternion

from . import aa_core, aa_skin

GAINS = (1.0, 0.6, 0.35)     # animation strength tried in this order
WEB_MAX = 0.008              # stretched skin tolerated in a pose (share of the surface):
                             # a bent elbow stays below it, a web between arm and body does not
HIT_MAX = 0.0025             # surface samples allowed to run into another part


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
    P = np.concatenate([world_verts(ob) for ob in objs])
    if len(P) > n: P = P[np.random.default_rng(seed).choice(len(P), n, replace=False)]
    return P


def _extra_surface(V, F, s, rng, cap=3000000):
    """points on big triangles, so that low-poly meshes still give a closed voxel shell"""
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
    return (1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b + (r1 * r2)[:, None] * c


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


def skin(objs, arm_ob, rig, surface_pts=None):
    """weights for every mesh from one voxel model of the whole body.
    surface_pts: points of the original full-detail surface, when objs are light copies"""
    rng = np.random.default_rng(11)
    verts = [world_verts(ob) for ob in objs]
    if surface_pts is not None:
        pts = np.asarray(surface_pts, np.float32)
    else:
        allv = verts[0] if len(verts) == 1 else np.concatenate(verts)
        lo, hi = allv.min(0), allv.max(0); ext = np.maximum(hi - lo, 1e-6)
        s = max(float((ext.prod() / 450000) ** (1 / 3)), float(ext.max()) / 240)
        extra = [e for e in (_extra_surface(v, triangles(ob), s, rng) for ob, v in zip(objs, verts)) if e is not None]
        pts = allv if not extra else np.concatenate([allv] + extra)
    model = aa_skin.build(pts, rig)
    dense = []
    for ob, v in zip(objs, verts):
        w = aa_skin.sample_weights(v, model)
        fast = set_vertex_groups(ob, model["names"], w)
        mod = ob.modifiers.new("AutoRig", 'ARMATURE'); mod.object = arm_ob
        mw = ob.matrix_world.copy(); ob.parent = arm_ob; ob.matrix_world = mw
        dense.append(w)
    st = model["stats"]
    rig.setdefault("notes", []).append(
        f"skin: voxel {st['voxel'] * 100:.2f}%H, {st['solid']} solid cells" +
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
        floor = float(rig.get("stand_z", rig.get("z0", float(z.min()))))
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
    def __init__(self, arm_ob, rig, name, frames, gain=1.0, floor=None):
        self.ob, self.rig, self.name, self.n, self.gain = arm_ob, rig, name, frames, gain
        self.floor = floor; self.lifted = 0.0; self.moved = 0.0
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

    def bake(self, fn, step=2):
        """fn(phase 0..2pi, frame) -> {bone: [(axis, deg), ...]}, optional '_loc' / '_scale'"""
        g = self.gain
        zero = Vector((0, 0, 0)); one = Vector((1, 1, 1))
        def make(frames):
            keys = []
            for f in frames:
                spec = fn(2 * math.pi * f / self.n, f)
                rot, loc, scl = {}, {}, {}
                for bone, rots in spec.items():
                    if bone.startswith("_") or not self.has(bone): continue
                    qq = Quaternion()
                    for axis, deg in rots: qq = self.q(bone, axis, deg * g) @ qq
                    rot[bone] = qq
                for bone, v in spec.get("_loc", {}).items():
                    if self.has(bone): loc[bone] = self.rest[bone].to_3x3().inverted() @ (Vector(v) * g)
                for bone, sc in spec.get("_scale", {}).items():
                    if self.has(bone): scl[bone] = Vector([1 + (c - 1) * g for c in sc])
                keys.append((rot, loc, scl))
            return keys
        frames = list(range(0, self.n, step)) + [self.n]; keys = make(frames)
        between = []
        if self.floor is not None:
            root = self._stand(keys)
            if root and step > 1 and max(self.lifted, self.moved) > 0.002 * self.H:
                # the floor step puts corners into the root's path: a key on every frame, or a foot dips
                # between two keys. Short, quick clips (walk, run) get it for every bone, long slow ones
                # for the root alone.
                more = [f for f in range(0, self.n + 1) if f not in set(frames)]
                k2 = make(more); self._stand(k2)
                if self.n <= 40:
                    both = sorted(zip(frames + more, keys + k2), key=lambda x: x[0])
                    frames = [x[0] for x in both]; keys = [x[1] for x in both]
                else:
                    between = [(f, root, k) for f, k in zip(more, k2)]
        for f, (rot, loc, scl) in zip(frames, keys):
            for pb in self.ob.pose.bones:
                pb.rotation_quaternion = rot.get(pb.name, Quaternion())
                pb.location = loc.get(pb.name, zero); pb.scale = scl.get(pb.name, one)
                pb.keyframe_insert("rotation_quaternion", frame=f + 1)
                pb.keyframe_insert("location", frame=f + 1)
                pb.keyframe_insert("scale", frame=f + 1)
            self.poses.append(self._fk(rot, loc, scl))
        for f, root, (rot, loc, scl) in between:
            pb = self.ob.pose.bones[root]
            pb.rotation_quaternion = rot.get(root, Quaternion())
            pb.location = loc.get(root, zero); pb.scale = scl.get(root, one)
            pb.keyframe_insert("rotation_quaternion", frame=f + 1)
            pb.keyframe_insert("location", frame=f + 1)
            pb.keyframe_insert("scale", frame=f + 1)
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

    def _stand(self, keys):
        """Nothing goes below the floor. A skeleton that only turns its joints pushes a foot through the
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
        cap = fp.max_pitch * (1.0 if self.name in ("Attack", "Eat", "Peck") else 0.6)
        def soft(v): return v if v > 0 else min(0.0, v + slack)
        for rot, loc, scl in keys:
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
                        phi = max(-cap, min(cap, -(vf - vh) / (xf - xh)))
                        rot[root] = self.q(root, self.L, math.degrees(phi)) @ rot.get(root, Quaternion())
                        lift = max(vf + xf * phi, vh + xh * phi)      # below zero when the tip alone raised both ends
                        tipped = True
                if not tipped:
                    lift = deep if deep > tol else (soft(deep) if down else 0.0)
                if abs(lift) > tol:
                    loc[root] = loc.get(root, Vector((0, 0, 0))) + Binv @ (self.U * lift)
                    self.moved = max(self.moved, abs(lift))
                if not tipped: break                          # a plain move is exact: nothing left to look at
        return root

    def remove(self):
        if self.track is not None: self.ob.animation_data.nla_tracks.remove(self.track)
        bpy.data.actions.remove(self.act)


def _s(ph, k=0.0): return math.sin(ph - k)
def _c(ph, k=0.0): return math.cos(ph - k)


# ----------------------------------------------------------------------------- animation library
def anim_idle(a):
    F, L, U, g = a.F, a.L, a.U, a.groups
    def fn(ph, f):
        d = {}
        for i, b in enumerate(g.get("spine", [])):
            d[b] = [(L, 1.0 * _s(ph, 0.4 * i))]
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


def anim_walk(a, amp=16.0, run=False):
    F, L, U, g = a.F, a.L, a.U, a.groups
    cls = a.rig["cls"]
    k = 1.55 if run else 1.0                    # a run is the same gait, wider and bouncier
    legs = sorted({b.rsplit("_", 1)[0] if "_" in b else b.split(".")[0] + "." + b.split(".")[-1]
                   for b in g.get("leg", [])})
    bones = {b[0]: b for b in a.rig["bones"]}
    def leg_phase(name):
        if cls == "humanoid" or cls == "bird" or cls == "winged" and len(legs) <= 2:
            return 0 if name.endswith(".L") else math.pi
        h = Vector(bones[name + "_a"][1]) if name + "_a" in bones else Vector((0, 0, 0))
        front = h.dot(F) > np.mean([Vector(b[1]).dot(F) for b in a.rig["bones"] if b[4] == "leg"])
        left = name.endswith(".L")
        if cls == "multileg":
            order = sorted([n for n in legs if n.endswith(name[-2:])], key=lambda n: Vector(bones[n + "_a"][1]).dot(F))
            return (order.index(name) % 2) * math.pi + (0 if left else math.pi)
        return 0 if (front == left) else math.pi
    def fn(ph, f):
        d = {}
        if cls == "humanoid":
            for side in ("L", "R"):
                p = ph + (0 if side == "L" else math.pi)
                d[f"thigh.{side}"] = [(L, -amp * k * _s(p))]
                d[f"shin.{side}"] = [(L, 22 * k * max(0.0, _c(p, -0.4)))]
                d[f"foot.{side}"] = [(L, -8 * max(0.0, _c(p, -0.4)))]
                sgn = 1 if side == "L" else -1
                if a.rig.get("arm_swing", False):
                    d[f"upperarm.{side}"] = [(F, sgn * 3.0), (L, 9 * k * _s(p))]
                    d[f"forearm.{side}"] = [(L, (-4 - 4 * max(0.0, _s(p))) * (2.2 if run else 1.0))]
            for b in g.get("spine", [])[1:]: d[b] = [(U, 2.5 * k * _s(ph))] + ([(L, 3.0)] if run else [])
            d["_loc"] = {"hips": U * (0.006 * k * a.H * abs(_c(ph)))}
        else:
            A = amp * (0.8 if cls == "multileg" else 1.0)
            for n in legs:
                p = ph + leg_phase(n)
                if cls == "multileg":
                    sgn = 1 if n.endswith(".L") else -1
                    d[n + "_a"] = [(U, 9 * _s(p)), (F, sgn * 6 * max(0.0, _c(p)))]
                else:
                    d[n + "_a"] = [(L, -A * k * _s(p))]
                    d[n + "_b"] = [(L, 18 * k * max(0.0, _c(p, -0.4)))]
            for i, b in enumerate(g.get("tail", [])): d[b] = [(U, (3 + 2 * i) * _s(ph, 0.5 * i))]
            # the head is carried steady: it goes with the body and does not nod on its own
            for b in g.get("wing", []):
                ax, sgn = a.hinge(b)
                if b.startswith("wing1"): d[b] = [(ax, sgn * 2 * _s(2 * ph))]
            root = g.get("spine", ["hips"])[0]
            d["_loc"] = {root: U * (0.004 * k * a.H * abs(_c(ph)))}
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
    a.bake(fn, step=1)


def _arm_free(a, side):
    return a.rig.get("arm_free", {}).get(side, 0) >= 0.5 and a.has("forearm." + side)


def anim_talk(a):
    """standing and chatting: small nods, a turn of the head, the right hand helps a little"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    hand = _arm_free(a, "R")
    def fn(ph, f):
        d = {}
        for b in g.get("head", []): d[b] = [(U, 5.0 * _s(ph, 0.6)), (L, 3.0 * _s(2 * ph))]
        for b in g.get("neck", []): d[b] = [(L, 1.5 * _s(2 * ph, 0.5))]
        for b in g.get("spine", [])[1:]: d[b] = [(U, 1.2 * _s(ph)), (L, 0.8 * _s(2 * ph, 1.0))]
        if hand:
            lift = 0.55 + 0.45 * _s(2 * ph, 0.8)
            d["forearm.R"] = [(L, -34 * lift), (F, 5 * _s(4 * ph) * lift)]
        return d
    a.bake(fn)


def anim_arm_job(a, kind):
    """the game's hand jobs, done with the right forearm so that a sleeve joined to the
    body is never torn: Work (chop / hammer), Fish (hold a rod), Cast (one throw)"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    n = a.n
    def ease(x): return 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))
    def fn(ph, f):
        t = f / n
        d = {}
        if kind == "Work":
            up = 0.5 + 0.5 * _c(ph)                               # 1 = raised, 0 = struck
            d["forearm.R"] = [(L, -28 - 62 * up)]
            d["upperarm.R"] = [(L, -9 * up)]
            for b in g.get("spine", [])[1:]: d[b] = [(L, 3.0 - 3.0 * up)]
            d["head"] = [(L, 3.0 - 2.0 * up)]
        elif kind == "Fish":
            d["forearm.R"] = [(L, -66 + 4 * _s(ph)), (F, 3 * _s(ph, 1.0))]
            d["upperarm.R"] = [(L, -6)]
            for b in g.get("spine", [])[1:]: d[b] = [(U, 1.0 * _s(ph))]
            d["head"] = [(L, 2.0), (U, 2.0 * _s(ph, 0.7))]
        else:                                                      # Cast: back, forward, hold
            back = ease(t / 0.35) * (1 - ease((t - 0.35) / 0.15))
            fwd = ease((t - 0.35) / 0.15)
            d["forearm.R"] = [(L, -40 * fwd - 108 * back)]
            d["upperarm.R"] = [(L, -10 * back - 14 * fwd)]
            for b in g.get("spine", [])[1:]: d[b] = [(L, -2.5 * back + 3.5 * fwd), (U, -3 * back + 3 * fwd)]
        return d
    a.bake(fn, step=1 if kind == "Cast" else 2)


def anim_gather(a):
    """lean down a little and pick with the hands"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    def fn(ph, f):
        dn = 0.5 - 0.5 * _c(ph)
        d = {}
        for b in g.get("spine", [])[1:]: d[b] = [(L, 9.0 * dn)]
        for b in g.get("neck", []): d[b] = [(L, 3.0 * dn)]
        for side in ("L", "R"):
            if _arm_free(a, side):
                d["forearm." + side] = [(L, (-30 - 10 * _s(3 * ph)) * dn)]
        return d
    a.bake(fn)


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
    """the head goes down to the ground and nibbles (a bird: quick pecks)"""
    F, L, U, g = a.F, a.L, a.U, a.groups
    n = a.n
    def ease(x): return 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))
    def fn(ph, f):
        t = f / n
        if peck: dn = max(0.0, _s(2 * ph)) ** 2
        else: dn = ease(t / 0.2) * (1 - ease((t - 0.8) / 0.2)) * (1 + 0.08 * _s(8 * ph))
        d = {}
        for b in g.get("neck", []): d[b] = [(L, (26 if peck else 22) * dn)]
        for b in g.get("head", []): d[b] = [(L, (16 if peck else 14) * dn)]
        sp = g.get("spine", [])
        if len(sp) > 1: d[sp[-1]] = [(L, 5.0 * dn)]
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
    a.bake(fn, step=1)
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
    a.bake(fn, step=1)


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
    a.bake(fn, step=1)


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


def anim_undulate(a, amp=10.0, waves=1.0, front_only=False):
    """Body wave along the chain. front_only: only the head end moves (safe for coiled
    snakes, whose coils would otherwise push into each other)."""
    U, L, g = a.U, a.L, a.groups
    chain = g.get("spine", [])[1:] or g.get("spine", [])
    def fn(ph, f):
        d = {}
        n = max(len(chain), 1)
        for i, b in enumerate(chain):
            k = i / n                                  # 0 = tail end, 1 = head end
            if a.rig["cls"] == "fish": w = 0.35 + 0.65 * (1 - k)
            elif front_only: w = max(0.0, (k - 0.55) / 0.45)
            else: w = 0.35 + 0.65 * k
            if w <= 0: continue
            d[b] = [(U, amp * w * _s(ph, waves * 2 * math.pi * k)), (L, 0.4 * amp * w * _s(ph, 1.3 + k))]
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


def _build(arm_ob, rig, name, gain, floor=None):
    cls = rig["cls"]; vertical = rig.get("chain") == "vertical"
    if name in rig.get("floor_keep", ()): floor = None          # a clip kept exactly as it was (approved by its owner)
    def A(frames): return Anim(arm_ob, rig, name, frames, gain, floor)
    if name in ("Slither", "Swim") and vertical: a = A(48); anim_sway(a, amp=5.0)
    elif name == "Slither": a = A(48); anim_undulate(a, amp=9, waves=0.8, front_only=True)
    elif name == "Idle":
        if cls == "prop": a = A(96); anim_rock(a)
        elif cls in ("serpent", "fish") and not vertical:
            a = A(96); anim_undulate(a, amp=5, front_only=(cls == "serpent"))
        elif cls in ("blob", "flyer"): a = A(96); anim_sway(a, amp=2.5)
        else: a = A(96); anim_idle(a)
    elif name == "Walk": a = A(30 if cls != "multileg" else 24); anim_walk(a)
    elif name == "Run": a = A(20 if cls != "multileg" else 16); anim_walk(a, run=True)
    elif name == "Wave": a = A(64); anim_wave(a)
    elif name == "Talk": a = A(60); anim_talk(a)
    elif name in ("Work", "Fish", "Cast"): a = A({"Work": 30, "Fish": 60, "Cast": 30}[name]); anim_arm_job(a, name)
    elif name == "Gather": a = A(42); anim_gather(a)
    elif name == "Cheer": a = A(36); anim_cheer(a)
    elif name == "Eat": a = A(72); anim_eat(a)
    elif name == "Peck": a = A(40); anim_eat(a, peck=True)
    elif name == "Attack": a = A(36); anim_attack(a)
    elif name == "WingFlap": a = A(40); anim_wings(a)
    elif name == "Hover": a = A(24); anim_wings(a, amp=22, bob=0.012)
    elif name == "Swim" and cls == "bird": a = A(60); anim_float(a)
    elif name == "Swim": a = A(36); anim_undulate(a, amp=14, waves=0.8)
    elif name == "Fly" and cls == "bird": a = A(48); anim_glide(a)
    elif name == "Fly": a = A(20); anim_wings(a, amp=34, bob=0.02)
    elif name == "Hop": a = A(36); anim_hop(a)
    elif name == "Bounce": a = A(40); anim_sway(a, amp=1.5, squash=0.035)
    else: return None
    return a


def animate(arm_ob, rig, checker=None, only=None):
    """Build the animations of this rig. With a checker, each one is tested on the mesh:
    too much stretching or parts running into each other -> a gentler version is tried."""
    made, report = [], {}
    floor = FloorProbe(checker, rig) if checker is not None and rig.get("floor_fix", True) else None
    lifted = {}; why = {}
    def attempt(name):
        gains = GAINS + ((0.2,) if name == "Idle" else ())
        for gi, g in enumerate(gains):
            a = _build(arm_ob, rig, name, g, floor)
            if a is None: return False
            lifted[name] = a.lifted
            web = hit = 0.0
            if checker is not None:
                m = [checker.measure(p) for p in a.poses[::max(1, len(a.poses) // 8)]]
                web = max(x[0] for x in m); hit = max(x[1] for x in m)
            ok = web <= WEB_MAX and hit <= HIT_MAX
            report.setdefault(name, []).append((g, round(web, 4), round(hit, 4)))
            if ok or (name == "Idle" and gi == len(gains) - 1):
                made.append(name); return True
            if gi == len(gains) - 1 and checker is not None and hit > HIT_MAX:      # say which parts run into each other
                import collections
                cnt = collections.Counter(); names = [x[0] for x in rig["bones"]]
                for p in a.poses[::max(1, len(a.poses) // 8)]:
                    pr = checker.measure(p, detail=True)[2]
                    if pr is not None:
                        for x, y in zip(*pr): cnt[tuple(sorted((names[x], names[y])))] += 1
                why[name] = ", ".join(f"{k[0]} + {k[1]}" for k, v in cnt.most_common(3))
            a.remove()
        return False
    for name in rig["anims"]:
        if only and name not in only: continue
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
    bpy.context.scene.frame_start = 1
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
def vertex_colours(g, tmpdir=None):
    """colour (n,3 float 0..1) of every vertex of a model read with aa_glb.read_glb, taken
    from its base colour picture; kept in g["C"]"""
    import os, tempfile
    from . import aa_bake
    if g.get("C") is not None: return g["C"]
    C = np.full((len(g["V"]), 3), 0.8, np.float32)
    if "base" in g["images"]:
        tmpdir = tmpdir or tempfile.mkdtemp(prefix="aa_tex_")
        mime, raw = g["images"]["base"]
        ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime, ".png")
        p = os.path.join(tmpdir, f"base_{os.getpid()}{ext}")
        with open(p, "wb") as f: f.write(raw)
        src_img = bpy.data.images.load(p)
        w, h = src_img.size
        pix = np.empty(w * h * 4, np.float32); src_img.pixels.foreach_get(pix)
        C = aa_bake.sample_image(pix.reshape(h, w, 4), g["UV"]).astype(np.float32)
        del pix; bpy.data.images.remove(src_img)
        try: os.remove(p)
        except OSError: pass
    g["C"] = C
    return C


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


def light_object(g, target_tris, name="Model", tex_px=2048, nrm_px=1024, tmpdir=None, voxel=0.003, adaptivity=0.0, area_max=1.15):
    """Light copy of a heavy model read with aa_glb.read_glb: a clean new skin is drawn
    around the original and reduced with Blender's shape-preserving Decimate; colours and
    fine surface detail are then painted onto it from the original. The original file is
    not touched."""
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
    lap("colours")
    # every point of the original surface drops onto the nearest spot of the light mesh
    # and paints its colour (and its surface direction, for the normal map) there
    # first guess for every original point: the light triangle nearest to the thinned
    # vertex it was merged into (found once for those few vertices)
    anchor = aa_bake.TriGrid(P, tris).nearest(np.asarray(pos, np.float32))[inv]
    lap("anchor")
    color, normal, Nv2 = aa_bake.transfer(V, Nh, C, P, Nv, tris, uvs, tex_px, nrm_px or None, anchor=anchor)
    # shading directions of the light mesh taken from the original surface (smooth and true)
    try:
        me.normals_split_custom_set_from_vertices(Nv2.astype(float).tolist())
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
def auto_rig_objects(objs, name="", folder="", cls=None, flip=False, heading=None, rig=None, qa=True, surface_pts=None,
                     game_clips=False, extra=None):
    if rig is None:
        rig = aa_core.analyze(mesh_points(objs), name, cls=cls, flip=flip, heading=heading, folder=folder)
    if extra: rig["extra_anims"] = list(extra)            # e.g. ["Attack"] for a monster
    if game_clips:
        from . import aa_game
        rig["anims"] = aa_game.clip_list(rig, extra=rig.get("extra_anims", ()))
    arm = build_armature(rig)
    model, verts, dense = skin(objs, arm, rig, surface_pts=surface_pts)
    checker = make_checker(objs, verts, dense, rig) if qa else None
    made, report = animate(arm, rig, checker)
    rig["qa"] = report
    rig.setdefault("notes", []).append("check (strength, stretch, contact): " + "; ".join(
        f"{k} " + " > ".join(f"{g:g}:{w * 100:.2f}%/{h * 100:.2f}%" for g, w, h in v) for k, v in report.items()))
    return arm, rig, made


# triangles of a light copy by kind of model (a game character made from a picture has about 24 000)
LIGHT_TRIS = {"humanoid": 24000, "quadruped": 18000, "bird": 14000, "winged": 24000, "flyer": 14000,
              "serpent": 16000, "fish": 14000, "multileg": 18000, "blob": 14000, "prop": 22000}


def light_from_file(src, out, height=None, tris=None, cls=None, flip=False, heading=None, rig=None, tex_px=2048, extra=None):
    """One heavy GLB file -> a small animated GLB ready for a game: facing forward, feet on
    the ground at the origin, `height` metres tall if given, about 2 MB.
    -> (rig, animations made). The scene is emptied first."""
    import os
    from . import aa_glb, aa_game
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    g = aa_glb.read_glb(src)
    name = os.path.splitext(os.path.basename(src))[0]
    if rig is None:
        V = g["V"]
        pts = V[np.random.default_rng(1).choice(len(V), min(len(V), 150000), replace=False)]
        rig = aa_core.analyze(pts, name, cls=cls, flip=flip, heading=heading, folder=os.path.basename(os.path.dirname(src)))
    aa_game.to_game_frame(g, rig, height=height)
    if extra: rig["extra_anims"] = list(extra)            # e.g. ["Attack"] for a monster
    rig["anims"] = aa_game.clip_list(rig, extra=rig.get("extra_anims", ()))
    ob = light_object(g, tris or LIGHT_TRIS.get(rig["cls"], 16000), name="model", tex_px=tex_px, adaptivity=0.25)
    arm, rig, made = auto_rig_objects([ob], rig=rig, surface_pts=g["V"])
    socks = add_sockets(arm, rig, float(g["V"][:, 2].max()))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in [ob, arm] + socks: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', use_selection=True, export_animation_mode='NLA_TRACKS',
                              export_skins=True, export_def_bones=False, export_optimize_animation_size=True,
                              export_image_format='AUTO')
    return rig, made


def export_glb(path, objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True,
                              export_animation_mode='NLA_TRACKS', export_skins=True,
                              export_def_bones=False, export_optimize_animation_size=True)
