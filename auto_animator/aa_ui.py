"""Auto Animator - Blender UI (sidebar panel + operators)."""
import os, json, glob, traceback
import bpy
from bpy.props import StringProperty, EnumProperty, BoolProperty, PointerProperty, FloatProperty
from . import aa_core, aa_blender

CLASS_ITEMS = [("AUTO", "Auto (تلقائي)", "Detect from the name and the shape")] + [
    (c.upper(), c.capitalize(), "") for c in aa_core.CLASSES]


class AA_Props(bpy.types.PropertyGroup):
    cls: EnumProperty(name="Type", items=CLASS_ITEMS, default="AUTO")
    flip: BoolProperty(name="Flip facing", description="Turn the detected front/back around", default=False)
    in_dir: StringProperty(name="Input folder", subtype='DIR_PATH')
    out_dir: StringProperty(name="Output folder", subtype='DIR_PATH')
    skip_done: BoolProperty(name="Skip finished files", default=True)
    light: BoolProperty(name="Light game copies (خفيفة للعبة)", default=True,
                        description="Make small files (about 2 MB) that face forward and stand on the ground, ready for a game. "
                                    "Off: keep every triangle of the original (very large files)")
    height: FloatProperty(name="Height in the game (m)", default=0.0, min=0.0, soft_max=5.0,
                          description="How tall the model should be in the game. 0 = keep its size")
    attack: BoolProperty(name="Strike clip for a monster (ضربة)", default=False,
                         description="Also make an Attack clip: the creature draws back and strikes, in the way its body allows")
    last: StringProperty(default="")


def _meshes(ctx):
    objs = [o for o in ctx.selected_objects if o.type == 'MESH']
    return objs or [o for o in ctx.scene.objects if o.type == 'MESH']


def _clear_rig(objs):
    for ob in objs:
        for m in [m for m in ob.modifiers if m.type == 'ARMATURE']: ob.modifiers.remove(m)
        if ob.parent and ob.parent.type == 'ARMATURE':
            mw = ob.matrix_world.copy(); arm = ob.parent; ob.parent = None; ob.matrix_world = mw
            if arm.name in bpy.data.objects: bpy.data.objects.remove(arm)


class AA_OT_analyze(bpy.types.Operator):
    bl_idname = "auto_animator.analyze"
    bl_label = "1) Detect + build skeleton"
    bl_description = "Detect the model type, place bones, compute skin weights and add the animations"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, ctx):
        p = ctx.scene.auto_animator
        objs = _meshes(ctx)
        if not objs:
            self.report({'ERROR'}, "Select the model (mesh) first"); return {'CANCELLED'}
        _clear_rig(objs)
        name = os.path.splitext(bpy.path.basename(bpy.data.filepath or objs[0].name))[0] + " " + objs[0].name
        cls = None if p.cls == "AUTO" else p.cls.lower()
        try:
            arm, rig, made = aa_blender.auto_rig_objects(objs, name=name, cls=cls, flip=p.flip, game_clips=True,
                                                         extra=["Attack"] if p.attack else None)
        except Exception as e:
            traceback.print_exc(); self.report({'ERROR'}, f"Failed: {e}"); return {'CANCELLED'}
        arm["aa_rig_json"] = json.dumps(rig)
        p.last = f"{rig['cls']}: {', '.join(made)}"
        self.report({'INFO'}, f"Type: {rig['cls']} | animations: {', '.join(made)} | {'; '.join(rig['notes'])}")
        return {'FINISHED'}


class AA_OT_rebuild(bpy.types.Operator):
    bl_idname = "auto_animator.rebuild"
    bl_label = "2) Re-apply after editing bones"
    bl_description = "After moving bones in Edit Mode: recompute weights and animations from the edited skeleton"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, ctx):
        objs = _meshes(ctx)
        arm = next((o.parent for o in objs if o.parent and o.parent.type == 'ARMATURE'), None)
        if not arm or "aa_rig_json" not in arm:
            self.report({'ERROR'}, "Run step 1 first"); return {'CANCELLED'}
        rig = json.loads(arm["aa_rig_json"])
        mw = arm.matrix_world
        for b in rig["bones"]:
            eb = arm.data.bones.get(b[0])
            if eb:
                b[1] = list(mw @ eb.head_local); b[2] = list(mw @ eb.tail_local)
        _clear_rig(objs)
        new, rig, made = aa_blender.auto_rig_objects(objs, rig=rig)
        new["aa_rig_json"] = json.dumps(rig)
        self.report({'INFO'}, f"Rebuilt: {', '.join(made)}")
        return {'FINISHED'}


class AA_OT_export(bpy.types.Operator):
    bl_idname = "auto_animator.export"
    bl_label = "3) Export GLB"
    filepath: StringProperty(subtype='FILE_PATH')

    def invoke(self, ctx, ev):
        self.filepath = os.path.splitext(bpy.data.filepath or "model")[0] + "_animated.glb"
        ctx.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}

    def execute(self, ctx):
        objs = _meshes(ctx)
        arm = next((o.parent for o in objs if o.parent and o.parent.type == 'ARMATURE'), None)
        aa_blender.export_glb(self.filepath, objs + ([arm] if arm else []))
        self.report({'INFO'}, f"Saved {self.filepath}")
        return {'FINISHED'}


class AA_OT_batch(bpy.types.Operator):
    bl_idname = "auto_animator.batch"
    bl_label = "Animate whole folder"
    bl_description = "Every .glb in the input folder (and sub-folders) is animated and saved to the output folder"

    def execute(self, ctx):
        p = ctx.scene.auto_animator
        src = bpy.path.abspath(p.in_dir); dst = bpy.path.abspath(p.out_dir)
        if not os.path.isdir(src) or not dst:
            self.report({'ERROR'}, "Choose input and output folders"); return {'CANCELLED'}
        files = sorted(glob.glob(os.path.join(src, "**", "*.glb"), recursive=True))
        ok = fail = 0
        wm = ctx.window_manager; wm.progress_begin(0, len(files))
        for i, f in enumerate(files):
            rel = os.path.relpath(f, src)
            out = os.path.join(dst, os.path.splitext(rel)[0] + ("" if p.light else "_animated") + ".glb")
            if p.skip_done and os.path.exists(out): continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            try:
                if p.light:
                    light, height, attack = p.light, p.height, p.attack
                    rig, made = aa_blender.light_from_file(f, out, height=height or None, extra=["Attack"] if attack else None)
                    p = bpy.context.scene.auto_animator; p.light = light; p.height = height; p.attack = attack   # the scene was emptied
                    p.in_dir, p.out_dir = src, dst
                    ok += 1; print("AutoAnimator OK", rel, rig["cls"], made)
                    wm = bpy.context.window_manager
                    continue
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.ops.import_scene.gltf(filepath=f)
                objs = [o for o in bpy.data.objects if o.type == 'MESH']
                name = os.path.splitext(os.path.basename(f))[0]
                arm, rig, made = aa_blender.auto_rig_objects(objs, name=name, folder=os.path.basename(os.path.dirname(f)), game_clips=True,
                                                             extra=["Attack"] if p.attack else None)
                aa_blender.export_glb(out, objs + [arm]); ok += 1
                print("AutoAnimator OK", rel, rig["cls"], made)
            except Exception as e:
                traceback.print_exc(); fail += 1; print("AutoAnimator FAIL", rel, e)
            wm.progress_update(i)
        wm.progress_end()
        self.report({'INFO'}, f"Done: {ok} animated, {fail} failed")
        return {'FINISHED'}


class AA_OT_light(bpy.types.Operator):
    bl_idname = "auto_animator.light_file"
    bl_label = "Light game copy of one GLB file"
    bl_description = ("Pick a heavy GLB file: a small animated copy (about 2 MB) is written next to it, "
                      "facing forward and standing on the ground. The original file is not changed")
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default="*.glb", options={'HIDDEN'})

    def invoke(self, ctx, ev):
        ctx.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}

    def execute(self, ctx):
        p = ctx.scene.auto_animator
        src = bpy.path.abspath(self.filepath)
        if not os.path.isfile(src):
            self.report({'ERROR'}, "Choose a .glb file"); return {'CANCELLED'}
        out = os.path.splitext(src)[0] + " - light.glb"
        cls = None if p.cls == "AUTO" else p.cls.lower()
        attack = p.attack
        try:
            rig, made = aa_blender.light_from_file(src, out, height=p.height or None, cls=cls, flip=p.flip, extra=["Attack"] if attack else None)
        except Exception as e:
            traceback.print_exc(); self.report({'ERROR'}, f"Failed: {e}"); return {'CANCELLED'}
        bpy.context.scene.auto_animator.last = f"{rig['cls']}: {', '.join(made)}"
        self.report({'INFO'}, f"Saved {out} | {rig['cls']} | {', '.join(made)}")
        return {'FINISHED'}


class AA_OT_play(bpy.types.Operator):
    bl_idname = "auto_animator.play"
    bl_label = "Play animation"
    track: StringProperty()

    def execute(self, ctx):
        objs = _meshes(ctx)
        arm = next((o.parent for o in objs if o.parent and o.parent.type == 'ARMATURE'), None)
        if not arm: return {'CANCELLED'}
        for t in arm.animation_data.nla_tracks:
            t.mute = t.name != self.track
            if t.name == self.track:
                ctx.scene.frame_start = 1; ctx.scene.frame_end = int(t.strips[0].action_frame_end)
        ctx.scene.frame_set(1)
        if not ctx.screen.is_animation_playing: bpy.ops.screen.animation_play()
        return {'FINISHED'}


class AA_PT_panel(bpy.types.Panel):
    bl_label = "Auto Animator"
    bl_space_type = 'VIEW_3D'; bl_region_type = 'UI'; bl_category = "Auto Animator"

    def draw(self, ctx):
        p = ctx.scene.auto_animator; l = self.layout
        b = l.box(); b.label(text="One model", icon='ARMATURE_DATA')
        b.prop(p, "cls"); b.prop(p, "flip"); b.prop(p, "attack")
        b.operator("auto_animator.analyze", icon='AUTO')
        b.operator("auto_animator.rebuild", icon='FILE_REFRESH')
        if p.last: b.label(text=p.last, icon='INFO')
        objs = _meshes(ctx)
        arm = next((o.parent for o in objs if o.parent and o.parent.type == 'ARMATURE'), None)
        if arm and arm.animation_data:
            col = b.column(align=True)
            for t in arm.animation_data.nla_tracks:
                col.operator("auto_animator.play", text=f"Play: {t.name}", icon='PLAY').track = t.name
        b.operator("auto_animator.export", icon='EXPORT')
        b3 = l.box(); b3.label(text="For a game (للعبة)", icon='MOD_DECIM')
        b3.prop(p, "height")
        b3.operator("auto_animator.light_file", icon='FILE_3D')
        b2 = l.box(); b2.label(text="Whole folder", icon='FILE_FOLDER')
        b2.prop(p, "in_dir"); b2.prop(p, "out_dir"); b2.prop(p, "skip_done"); b2.prop(p, "light")
        b2.operator("auto_animator.batch", icon='PLAY')


CLASSES_ = (AA_Props, AA_OT_analyze, AA_OT_rebuild, AA_OT_export, AA_OT_batch, AA_OT_light, AA_OT_play, AA_PT_panel)


def register():
    for c in CLASSES_: bpy.utils.register_class(c)
    bpy.types.Scene.auto_animator = PointerProperty(type=AA_Props)


def unregister():
    del bpy.types.Scene.auto_animator
    for c in reversed(CLASSES_): bpy.utils.unregister_class(c)
