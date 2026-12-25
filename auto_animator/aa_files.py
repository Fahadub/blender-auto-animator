"""Auto Animator - from file to file: a 3D model goes in, an animated GLB comes out.

Two ways of doing it:
  full   the model keeps its mesh, its materials and its pictures as they are; it only
         gets a skeleton, clips, the right way round and the right size
  light  a heavy model (hundreds of thousands of triangles) is drawn again with a small
         number of them, its look painted onto the new mesh; see aa_blender.light_object
"auto" picks light for heavy models and full for the others.
"""
import os, shutil, tempfile, time

import bpy
import numpy as np
from mathutils import Matrix

from . import aa_blender, aa_core, aa_game, aa_glb, aa_moves

FORMATS = (".glb", ".gltf", ".fbx", ".obj", ".ply", ".stl", ".blend")
FPS = 30
KEEP = 30000                 # up to this many triangles a model is light enough as it is
_PROXY = ("-col", "-convcol", "-colonly", "-convcolonly")       # collision shapes, by their usual names


class AlreadyAnimated(ValueError):
    """the model has clips of its own, and nobody said that they may be replaced"""


def _empty():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS


def _import(src):
    ext = os.path.splitext(src)[1].lower()
    if ext in (".glb", ".gltf"): bpy.ops.import_scene.gltf(filepath=src)
    elif ext == ".fbx": bpy.ops.import_scene.fbx(filepath=src)
    elif ext == ".obj": bpy.ops.wm.obj_import(filepath=src)
    elif ext == ".ply": bpy.ops.wm.ply_import(filepath=src)
    elif ext == ".stl": bpy.ops.wm.stl_import(filepath=src)
    elif ext == ".blend": bpy.ops.wm.open_mainfile(filepath=src)
    else: raise ValueError(f"unknown kind of file: {ext} (known: {', '.join(FORMATS)})")


def load_still(src):
    """Open any known file and leave nothing but its visible meshes, each as it looks right now:
    placed in the scene, without parents, modifiers or bones. -> (objects, joints, clip names)"""
    _empty(); _import(src)
    scene = bpy.context.scene; scene.render.fps = FPS
    joints = sum(len(o.data.bones) for o in scene.objects if o.type == "ARMATURE")
    clips = [a.name for a in bpy.data.actions]
    for o in scene.objects:                                # as modelled, not in the middle of a clip
        if o.animation_data: o.animation_data_clear()
        if o.type == "ARMATURE":
            for pb in o.pose.bones: pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); right = None
    if joints and src.lower().endswith(".glb"):
        arms = [o for o in scene.objects if o.type == "ARMATURE"]; heads = {b.name: tuple(o.matrix_world @ b.head_local) for o in arms for b in o.data.bones}
        try: right = aa_glb.upright(src, heads)
        except Exception: right = None                         # an unusual file: it stays as Blender shows it
    # Blender's importer adds a little ball that only draws the bones: it is no part of the model
    marks = {pb.custom_shape for o in scene.objects if o.type == "ARMATURE" for pb in o.pose.bones if pb.custom_shape}
    found = [o for o in scene.objects if o.type == "MESH" and o not in marks and not o.name.lower().endswith(_PROXY)
             and not o.hide_render and o.visible_get()]
    out = []
    for o in found:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        if len(me.polygons) == 0: continue
        M = o.matrix_world.copy(); me.transform(M)
        if right is not None and any(m.type == "ARMATURE" for m in o.modifiers): me.transform(Matrix(right.tolist()))
        if M.determinant() < 0: me.flip_normals()
        n = bpy.data.objects.new(o.name, me); out.append(n)
    for o in list(scene.objects): bpy.data.objects.remove(o)
    for a in list(bpy.data.actions): bpy.data.actions.remove(a)
    for n in out: scene.collection.objects.link(n)
    bpy.context.view_layer.update()
    if not out: raise ValueError("there is no mesh in this file")
    return out, joints, clips


def _save(path, objs, still=False, images="AUTO"):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    kw = dict(export_animations=False) if still else dict(export_animation_mode="NLA_TRACKS", export_skins=True,
                                                          export_def_bones=False, export_optimize_animation_size=True)
    if images == "JPEG": kw["export_image_quality"] = 88
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_image_format=images, **kw)


def _shrink_pictures(limit):
    """pictures larger than the limit are made smaller -> how many"""
    n = 0
    for im in bpy.data.images:
        w, h = im.size
        if max(w, h) > limit > 0:
            k = limit / max(w, h); im.scale(max(1, round(w * k)), max(1, round(h * k))); n += 1
    return n


def animate_file(src, out, mode="auto", height=None, tris=None, cls=None, flip=False, heading=None, rig=None, tex_px=2048,
                 extra=("Attack",), only=None, energy=None, replace=False, progress=None):
    """Animate one file. The scene of Blender is emptied first.

    mode: auto | full | light. height: metres, None keeps the size. cls: kind of model, None
    lets the add-on find out. only: names of the clips wanted, None for all that fit.
    energy: 0.5 calm ... 1 lively ... 1.6. replace: the model may lose clips it already has.
    progress(share 0..1, what, detail) is called along the way.
    -> (rig, result): result is a plain dict that says what was made"""
    t0 = time.time()
    say = progress or (lambda share, what, detail="": None)
    src, out = os.path.abspath(src), os.path.abspath(out)
    name = os.path.splitext(os.path.basename(src))[0]; folder = os.path.basename(os.path.dirname(src))
    if not os.path.isfile(src): raise FileNotFoundError(src)
    if os.path.normcase(src) == os.path.normcase(out): raise ValueError("the result needs a name of its own: the original is never overwritten")
    if mode not in ("auto", "full", "light"): raise ValueError("mode is auto, full or light")
    if cls is not None and cls not in aa_core.CLASSES: raise ValueError(f"unknown kind of model: {cls} (known: {', '.join(aa_core.CLASSES)})")
    say(0.02, "read")
    tmp = tempfile.mkdtemp(prefix="aa_")
    try:
        objs = None; g = None; joints, clips0 = 0, []
        if src.lower().endswith(".glb"):
            inf = aa_glb.info(src); joints, clips0 = inf["joints"], inf["clips"]
            if not joints and not clips0 and (mode == "light" or (mode == "auto" and inf["tris"] > 4 * KEEP)):
                _empty()
                try: g = aa_glb.read_glb(src)              # a heavy file is read much faster without Blender's importer
                except aa_glb.Packed: g = None
        if g is None: objs, joints, clips0 = load_still(src)
        if clips0 and not replace:
            raise AlreadyAnimated(f"this model already has clips ({', '.join(clips0[:8])}): allow them to be replaced, or use it as it is")
        if g is not None: pts, dirs = aa_glb.surface_sample(g["V"], g["F"], 150000), aa_glb.directions(g["V"], g["F"]); n_in = len(g["F"])
        else: pts, dirs = aa_blender.mesh_points(objs); n_in = sum(len(aa_blender.triangles(o)) for o in objs)
        say(0.12, "analyse")
        if rig is None: rig = aa_core.analyze(pts, name, cls=cls, flip=flip, heading=heading, folder=folder, normals=dirs)
        budget = int(tris or aa_blender.LIGHT_TRIS.get(rig["cls"], 16000))
        way = mode if mode != "auto" else ("light" if n_in > max(KEEP, 1.35 * budget) else "full")
        if joints: rig.setdefault("notes", []).append(f"the skeleton it came with ({joints} joints) was replaced")
        rig["extra_anims"] = [] if rig["cls"] == "prop" else [e for e in extra or ()]
        rig["anims"] = aa_game.clip_list(rig, extra=rig["extra_anims"])
        if only:
            can = set(rig["anims"]) | set(aa_game.every_clip(rig["cls"]))
            rig["anims"] = [n for n in dict.fromkeys(only) if n in can]
            lost = [n for n in dict.fromkeys(only) if n not in can]
            if lost: rig["notes"].append(f"not for a {rig['cls']}: {', '.join(lost)}")
            if not rig["anims"]: raise ValueError(f"none of the clips asked for fits a {rig['cls']}: it can have {', '.join(aa_game.every_clip(rig['cls']))}")
        say(0.18, "light copy" if way == "light" else "skeleton", rig["cls"])
        if way == "light":
            if g is None:                                  # opened by Blender: hand it over as a plain GLB
                p = os.path.join(tmp, "still.glb"); _save(p, objs, still=True); _empty(); g = aa_glb.read_glb(p)
            aa_game.to_game_frame(g, rig, height=height)
            ob = aa_blender.light_object(g, budget, name="model", tex_px=tex_px, tmpdir=tmp, adaptivity=0.25, rig=rig); model = g.pop("_skin", None)
            if g.get("_freed"): rig.setdefault("notes", []).append(f"arms that had grown together with the body were freed ({g['_freed']} faces of the light copy)")
            meshes, surface, dirs, top, images = [ob], g["V"], g["N"], float(g["V"][:, 2].max()), "AUTO"
        else:
            V = np.concatenate([aa_blender.world_verts(o) for o in objs])
            fr = aa_game.game_frame(rig, V[:, 2].min(), V[:, 2].max(), height)
            M = Matrix.Scale(fr["k"], 4) @ Matrix(fr["R"].tolist()).to_4x4() @ Matrix.Translation([-x for x in fr["o"]])
            for o in objs: o.data.transform(M)
            aa_game.move_rig(rig, fr)
            meshes, surface, dirs, model = objs, None, None, None
            top = float(max(aa_blender.world_verts(o)[:, 2].max() for o in objs))
            _shrink_pictures(tex_px); images = "JPEG" if os.path.getsize(src) > 3e6 else "AUTO"
        say(0.52, "skeleton", rig["cls"])
        arm, rig, made = aa_blender.auto_rig_objects(
            meshes, rig=rig, surface_pts=surface, surface_dirs=dirs, model=model, energy=energy,
            progress=lambda i, n, what: say(0.60 + 0.34 * i / max(n, 1), "clip", what))
        socks = aa_blender.add_sockets(arm, rig, top)
        say(0.95, "save")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        part = os.path.join(tmp, "out.glb"); _save(part, meshes + [arm] + socks, images=images)
        seconds = {t.name: (t.strips[0].action_frame_end - 1) / FPS for t in arm.animation_data.nla_tracks} if arm.animation_data else {}
        pace = rig.get("speeds") or {}                         # how fast the floor runs under the feet of a walk
        res = dict(cls=rig["cls"], mode=way, clips=[dict(name=n, seconds=round(seconds.get(n, 0), 3), loop=n not in aa_moves.ONCE, **({"speed": round(pace[n], 3)} if n in pace else {})) for n in made],
                   left_out=[n for n in rig["anims"] if n not in made], bones=len(rig["bones"]), bone_names=[b[0] for b in rig["bones"]],
                   triangles_before=int(n_in), triangles=int(sum(len(aa_blender.triangles(o)) for o in meshes)),
                   bytes_before=os.path.getsize(src), height=round(float(rig["H"]), 4), sockets=[s.name for s in socks],
                   attack_marks=rig.get("attack_marks"), notes=rig.get("notes", []))
        def note(js):
            by = {c["name"]: c for c in res["clips"]}
            for an in js.get("animations", []):
                if an.get("name") in by: an.setdefault("extras", {}).update({k: by[an["name"]][k] for k in ("loop", "speed") if k in by[an["name"]]})
            js.setdefault("asset", {}).setdefault("extras", {})["auto_animator"] = dict(
                kind=res["cls"], height=res["height"], clips=res["clips"], attack=res["attack_marks"])
        aa_glb.annotate(part, note)
        shutil.move(part, out)                             # the result appears only when it is complete
        res["bytes"] = os.path.getsize(out); res["out"] = out; res["took"] = round(time.time() - t0, 1)
        say(1.0, "done")
        return rig, res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
