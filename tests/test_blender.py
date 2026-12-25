"""Tests inside Blender, on shapes made on the spot (no model files needed):
  blender -b --factory-startup --python tests/test_blender.py
or, with the bpy module from PyPI:  python tests/test_blender.py"""
import os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
try:
    import bpy
    import numpy as np
    import shapes
    from auto_animator import aa_blender, aa_files, aa_game, aa_glb, aa_moves
except ImportError:
    bpy = None


def save(path, shape, colour=(0.8, 0.2, 0.1, 1), clip=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    V, F = shape; me = bpy.data.meshes.new("body"); me.from_pydata(V.tolist(), [], F.tolist()); me.update()
    m = bpy.data.materials.new("paint"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = colour
    me.materials.append(m); ob = bpy.data.objects.new("body", me); bpy.context.scene.collection.objects.link(ob)
    if clip: ob.keyframe_insert("location", frame=1); ob.location.x = 1; ob.keyframe_insert("location", frame=20)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_animations=clip)


@unittest.skipIf(bpy is None, "needs Blender")
class Animated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory(); cls.addClassCleanup(cls.dir.cleanup)

    def at(self, name): return os.path.join(self.dir.name, name)

    def run_on(self, name, shape, **kw):
        save(self.at(name + ".glb"), shape)
        return aa_files.animate_file(self.at(name + ".glb"), self.at(name + "-out.glb"), **kw)

    def test_a_person_in_t_pose(self):
        seen = []
        rig, r = self.run_on("person", shapes.person(), height=1.8, progress=lambda s, w, d="": seen.append((s, w, d)))
        names = [c["name"] for c in r["clips"]]
        self.assertEqual((r["cls"], r["mode"]), ("humanoid", "full")); self.assertAlmostEqual(r["height"], 1.8, 2)
        self.assertTrue({"Idle", "Walk", "Run", "Wave", "Die"} <= set(names), names)
        self.assertEqual({c["name"]: c["loop"] for c in r["clips"]}["Walk"], True)
        self.assertEqual({c["name"]: c["loop"] for c in r["clips"]}["Die"], False)
        i = aa_glb.info(r["out"]); self.assertEqual(sorted(i["clips"]), sorted(names)); self.assertEqual(i["joints"], r["bones"])
        self.assertEqual(seen[-1][:2], (1.0, "done")); self.assertEqual([s for s, *_ in seen], sorted(s for s, *_ in seen))

    def test_the_feet_never_sink_and_the_arms_come_down(self):
        rig, r = self.run_on("hero", shapes.person(), only=["Walk", "Run"], height=1.8)
        bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=r["out"])
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); body = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: len(o.data.vertices))
        for t in arm.animation_data.nla_tracks: t.is_solo = False; t.mute = t.name != "Walk"
        arm.animation_data.action = None
        last = next(int(t.strips[0].frame_end) for t in arm.animation_data.nla_tracks if t.name == "Walk")
        for f in range(1, last + 1, 4):
            bpy.context.scene.frame_set(f); ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3) @ np.array(ev.matrix_world)[:3, :3].T + np.array(ev.matrix_world)[:3, 3]
            self.assertGreater(co[:, 2].min(), -0.02, f"frame {f}"); self.assertLess(co[:, 2].min(), 0.03, f"frame {f}")
            self.assertLess(np.ptp(co[:, 0]), 1.25, "the arms are down, not held out"); ev.to_mesh_clear()

    def test_a_foot_on_the_floor_keeps_pace_with_it(self):
        rig, r = self.run_on("townsman", shapes.person(30), only=["Walk"], height=1.8); pace = r["clips"][0]["speed"]
        self.assertTrue(0.4 < pace < 2.5, pace); self.assertEqual(aa_glb.info(r["out"])["clips"], ["Walk"])
        bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=r["out"]); arm = next(o for o in bpy.data.objects if o.type == "ARMATURE"); at = []
        for t in arm.animation_data.nla_tracks: t.mute = False
        arm.animation_data.action = None; last = int(arm.animation_data.nla_tracks[0].strips[0].frame_end); fps = bpy.context.scene.render.fps
        for f in range(1, last + 1): bpy.context.scene.frame_set(f); at.append([np.array(arm.matrix_world @ arm.pose.bones[f"foot.{s}"].head) for s in "LR"])
        at = np.array(at); v = np.diff(at, axis=0) * fps; held = 0
        for k in (0, 1):
            low = at[:, k, 2] < at[:, k, 2].min() + 0.004; on = low[:-1] & low[1:]; held += on.sum(); np.testing.assert_allclose(v[on, k, 1], pace, atol=0.06 * pace); np.testing.assert_allclose(v[on, k, 0], 0, atol=0.03 * pace)
        self.assertGreater(held, 0.35 * last, "there is always a foot that carries the body")

    def test_a_sleeve_that_has_grown_into_the_body_is_freed(self):
        rig, r = self.run_on("jacket", shapes.person(4), mode="light", tris=6000, tex_px=256, only=["Cheer"], cls="humanoid")
        self.assertTrue(any("grown together" in n for n in r["notes"]), r["notes"]); self.assertEqual(rig["strength"]["Cheer"], [1.0, 1.0])

    def test_a_model_that_was_saved_in_a_fall_stands_again(self):
        rig, r = self.run_on("fallen", shapes.person(40), only=["Idle"], height=1.8)
        def tip(js):                                       # as in the middle of a clip: tipped forward, a knee up, an arm out
            for name, q in dict(hips=[0.5, 0, 0, 0.866], spine=[-0.26, 0, 0, 0.966], **{"thigh.L": [-0.42, 0, 0, 0.907], "upperarm.R": [0, 0, 0.5, 0.866]}).items(): next(n for n in js["nodes"] if n.get("name") == name)["rotation"] = q
            js.pop("animations", None)
        aa_glb.annotate(r["out"], tip); objs, joints, clips = aa_files.load_still(r["out"]); V = np.concatenate([aa_blender.world_verts(o) for o in objs])
        self.assertGreater(joints, 0); self.assertAlmostEqual(float(np.ptp(V[:, 2])), 1.8, 1)

    def test_a_beast_gallops(self):
        rig, r = self.run_on("horse", shapes.beast(), only=["Walk", "Trot", "Run", "Jump", "Dance"])
        self.assertEqual(r["cls"], "quadruped"); self.assertEqual([c["name"] for c in r["clips"]], ["Walk", "Trot", "Run", "Jump"])
        self.assertTrue(any("not for a quadruped: Dance" in n for n in r["notes"]))

    def test_a_fish_keeps_its_place(self):
        rig, r = self.run_on("shark", shapes.snake(1.2), only=["Swim"], cls="fish")
        self.assertEqual([c["name"] for c in r["clips"]], ["Swim"])

    def test_a_light_copy_keeps_the_colour(self):
        rig, r = self.run_on("statue", shapes.toy(), mode="light", tris=3000, tex_px=256, only=["Idle"], cls="humanoid")
        self.assertEqual(r["mode"], "light"); self.assertLessEqual(r["triangles"], 3400)
        g = aa_glb.read_glb(r["out"]); c = aa_blender.vertex_colours(g).mean(0)
        self.assertGreater(c[0], c[1] + 0.2, "red paint stays red")

    def test_clips_of_the_model_are_not_thrown_away(self):
        save(self.at("moving.glb"), shapes.toy(), clip=True)
        with self.assertRaises(aa_files.AlreadyAnimated): aa_files.animate_file(self.at("moving.glb"), self.at("x.glb"))
        self.assertFalse(os.path.exists(self.at("x.glb")))
        aa_files.animate_file(self.at("moving.glb"), self.at("x.glb"), replace=True, only=["Idle"])

    def test_the_original_is_never_overwritten(self):
        save(self.at("same.glb"), shapes.toy())
        with self.assertRaisesRegex(ValueError, "name of its own"): aa_files.animate_file(self.at("same.glb"), self.at("same.glb"))

    def test_nothing_fits(self):
        save(self.at("pot.glb"), shapes.ball([0, 0, 0.5], 0.5))
        with self.assertRaisesRegex(ValueError, "none of the clips"): aa_files.animate_file(self.at("pot.glb"), self.at("y.glb"), cls="prop", only=["Dance"])

    def test_bones_moved_by_hand_are_used(self):
        import auto_animator
        save(self.at("boy.glb"), shapes.person(30)); bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=self.at("boy.glb")); body = next(o for o in bpy.data.objects if o.type == "MESH")
        auto_animator.register()
        try:
            for o in bpy.data.objects: o.select_set(o is body)
            bpy.context.view_layer.objects.active = body; self.assertEqual(bpy.ops.auto_animator.analyze(), {"FINISHED"}); arm = body.parent; bpy.context.view_layer.objects.active = arm; clips = {t.name for t in arm.animation_data.nla_tracks}
            bpy.ops.object.mode_set(mode="EDIT"); b = arm.data.edit_bones["foot.L"]; b.head.x += 0.05; b.tail.x += 0.05; arm.data.edit_bones["shin.L"].tail.x += 0.05; bpy.ops.object.mode_set(mode="OBJECT")
            for o in bpy.data.objects: o.select_set(o is body)
            bpy.context.view_layer.objects.active = body; self.assertEqual(bpy.ops.auto_animator.rebuild(), {"FINISHED"}); new = body.parent
            self.assertEqual({t.name for t in new.animation_data.nla_tracks}, clips); self.assertTrue({"Walk", "Run"} <= clips)
        finally: auto_animator.unregister()

    def test_the_panel(self):
        import auto_animator
        auto_animator.register()
        try: self.assertEqual(bpy.context.scene.auto_animator.mode, "AUTO")
        finally: auto_animator.unregister()


if __name__ == "__main__":
    ok = unittest.main(argv=["test_blender"], exit=False, verbosity=1).result.wasSuccessful()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(0 if ok else 1)
