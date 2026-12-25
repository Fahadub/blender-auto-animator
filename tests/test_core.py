"""Tests that need only Python and numpy:  python -m unittest discover -s tests"""
import json, os, struct, sys, tempfile, unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "auto_animator")]
import aa_core, aa_gait, aa_game, aa_glb, aa_names, aa_pose, aa_skin, shapes      # noqa: E402


def fit(shape, name="", **kw):
    V, F = shape
    return aa_core.analyze(aa_glb.surface_sample(V, F, 60000), name, normals=aa_glb.directions(V, F), **kw)


def bone(rig, name):
    return next((b for b in rig["bones"] if b[0] == name), None)


class Names(unittest.TestCase):
    def test_kinds(self):
        for name, kind in {
            "cow": "quadruped", "chicken": "bird", "zombie-heavy": "humanoid", "Stone_Golem_02": "humanoid", "wooden_table_01": "prop",
            "adjustable_wrench": "prop", "fish_knife": "prop", "BarramundiFish": "fish", "FireDragon": "winged", "spider queen": "multileg",
            "البطل": "humanoid", "زومبي_نحيل": "humanoid", "عدو_حارس_البلور": "humanoid", "الدرع_اللولبي": "prop", "بقرة": "quadruped",
            "الخُروف": "quadruped", "دجاجة-2": "bird", "تنّين أحمر": "winged", "سمكة القرش": "fish", "عنكبوت": "multileg",
            "僵尸": "humanoid", "猫头鹰": "bird", "鳄鱼": "quadruped", "章鱼": "multileg", "鲨鱼": "fish",
            "XmpMetadataRoundedCube": None, "ليون": None,
        }.items():
            with self.subTest(name=name): self.assertEqual(aa_names.classify_name(name), kind)

    def test_the_folder_is_asked_when_the_name_says_nothing(self):
        self.assertEqual(aa_names.classify_name("model_07", "Horses"), "quadruped")

    def test_hoppers(self):
        self.assertTrue(aa_names.hops("tree_frog") and aa_names.hops("أرنب_بري"))
        self.assertFalse(aa_names.hops("horse"))


class Shapes(unittest.TestCase):
    def test_arms_are_found_in_every_pose(self):
        for deg in (90, 65, 45):
            with self.subTest(degrees=deg):
                r = fit(shapes.person(deg)); self.assertEqual(r["cls"], "humanoid"); self.assertTrue(r["can_walk"])
                for side, s in (("L", 1), ("R", -1)):
                    tip = np.array(bone(r, f"forearm.{side}")[2]); a = np.radians(deg)
                    want = np.array([0, s * (0.17 + 0.62 * np.sin(a)), 1.40 - 0.62 * np.cos(a)])
                    self.assertLess(np.linalg.norm(tip - want), 0.12); self.assertGreater(r["arm_drop"][side], deg - 48)

    def test_hanging_arms_stay_as_they_are(self):
        self.assertNotIn("arm_drop", fit(shapes.person(14)))

    def test_the_neck_is_under_the_head(self):
        r = fit(shapes.person()); z = bone(r, "neck")[2][2]
        self.assertTrue(1.42 < z < 1.60, z)

    def test_a_beast_has_four_legs_and_looks_ahead(self):
        r = fit(shapes.beast()); self.assertEqual(r["cls"], "quadruped"); self.assertTrue(r["can_walk"])
        self.assertEqual(sum(b[0].endswith("_a") for b in r["bones"]), 4); self.assertGreater(r["F"][0], 0.95)

    def test_a_cow_on_two_legs_is_treated_as_a_person(self):
        r = fit(shapes.toy(), "cow"); self.assertEqual(r["cls"], "humanoid"); self.assertTrue(r["can_walk"])
        self.assertLess(bone(r, "neck")[2][2], 0.55)
        self.assertEqual(fit(shapes.toy(), "cow", cls="quadruped")["cls"], "quadruped", "a kind chosen by hand is kept")

    def test_a_low_poly_body_is_judged_by_its_surface(self):
        V, F = shapes.person(); self.assertLess(len(V), 2000)
        self.assertEqual(len(aa_glb.surface_sample(V, F, 5000)), 5000)

    def test_a_snake_lies_along_its_length(self):
        r = fit(shapes.snake(), "snake"); self.assertEqual(r["cls"], "serpent"); self.assertGreater(abs(r["F"][0]), 0.98)


class Recognised(unittest.TestCase):
    """what a model is and where it looks, from its shape alone"""

    def test_the_kind_is_seen_without_a_name(self):
        for name, shape, kind in (("person", shapes.person(45), "humanoid"), ("toy", shapes.toy(), "humanoid"), ("beast", shapes.beast(), "quadruped"), ("fish", shapes.fish(), "fish"),
                                  ("table", shapes.table(), "prop"), ("chair", shapes.chair(), "prop"), ("ball", shapes.ball([0, 0, 0.5], 0.5), "prop")):
            with self.subTest(shape=name): self.assertEqual(fit(shape)["cls"], kind)

    def test_the_front_is_found_however_the_model_is_turned(self):
        for name, shape in (("person", shapes.person(45)), ("beast", shapes.beast()), ("fish", shapes.fish())):
            for deg in (100, 180):
                with self.subTest(shape=name, degrees=deg):
                    F = fit(shapes.turned(shape, deg))["F"]; self.assertGreater(F[0] * np.cos(np.radians(deg)) + F[1] * np.sin(np.radians(deg)), 0.9)

    def test_a_runner_is_put_on_both_feet(self):
        r = fit(shapes.runner()); self.assertEqual(r["cls"], "humanoid"); self.assertTrue(r["posed"]); self.assertGreater(r["F"][0], 0.9)
        b = aa_pose.Body(r); at = [leg.home for leg in b.legs.values()]
        self.assertLess(abs(at[0][0] - at[1][0]), 0.12, "side by side"); self.assertGreater(np.linalg.norm(at[0] - at[1]), 0.08)
        W, X = b.pose({}, feet={k: dict(at=g.home, turn=g.foot_turn, toes=g.foot_turn) for k, g in b.legs.items()})
        self.assertGreater(X["chest"][2] - X["hips"][2], 0.9 * np.linalg.norm(X["chest"] - X["hips"]), "the trunk is upright")

    def test_a_name_that_does_not_fit_is_not_believed(self):
        self.assertEqual(fit(shapes.person(45), "field")["cls"], "humanoid"); self.assertEqual(fit(shapes.person(45), "statue of a king")["cls"], "prop")


class Feet(unittest.TestCase):
    """feet travel with the floor and stay where they are put"""

    def test_a_foot_on_the_floor_never_slides(self):
        for table in (aa_gait.PERSON, aa_gait.BEAST, aa_gait.BIRD, aa_gait.BUG):
            for name, g in table.items():
                x = [g.foot(i / 400) for i in range(401)]; speed = [(b[0] - a[0]) * 400 for a, b in zip(x, x[1:]) if a[3] and b[3]]
                np.testing.assert_allclose(speed, -1.0, atol=1e-9, err_msg=name); self.assertTrue(all(p[1] >= -1e-9 for p in x)); self.assertTrue(all(abs(p[1]) < 1e-9 for p in x if p[3]))
                np.testing.assert_allclose(x[0][:3], x[-1][:3], atol=1e-9, err_msg="the loop closes")
                self.assertLess(max(abs(b[0] - a[0]) for a, b in zip(x, x[1:])), 0.03, "no jumps")

    def test_the_body_moves_over_its_feet(self):
        b = aa_pose.Body(fit(shapes.person(20), "person")); ask = {k: g.target(b.F, b.L) for k, g in b.legs.items()}; feet = {k: dict(at=a, turn=R, toes=t) for k, (a, R, t) in ask.items()}
        _, rest = b.pose({}, feet=feet); W, X = b.pose({"spine": aa_pose.turn(b.L, 25)}, move=-0.12 * aa_pose.UP + 0.04 * b.L, feet=feet)
        self.assertLess(X["hips"][2], rest["hips"][2] - 0.11)
        for k in "LR": np.testing.assert_allclose(X[f"foot.{k}"], feet[k]["at"], atol=1e-6); self.assertGreater((X[f"shin.{k}"] - rest[f"shin.{k}"]) @ b.F, 0.03, "the knees bend forwards")

    def test_a_leg_that_is_too_short_brings_the_hips_down(self):
        b = aa_pose.Body(fit(shapes.person(20), "person")); g = b.legs["L"]; far = g.home + 0.5 * b.F
        self.assertLess(b.room({}, np.zeros(3), {"L": dict(at=far)}), -0.05); self.assertGreaterEqual(b.room({}, np.zeros(3), {"L": dict(at=g.home + 0.05 * aa_pose.UP)}), 0.0)


class Skin(unittest.TestCase):
    def test_below_the_armpit_skin_belongs_to_the_arm_or_not(self):
        r = fit(shapes.person(6), "person"); V, F = shapes.person(6); m = aa_skin.build(aa_glb.surface_sample(V, F, 120000), r); W = aa_skin.arms_apart(V, aa_skin.sample_weights(V, m), m)
        n = [b[0] for b in r["bones"]]; arm = W[:, [n.index("upperarm.L"), n.index("forearm.L")]].astype(int).sum(1); low = (V[:, 2] < 1.15) & (V[:, 2] > 0.8) & (V[:, 1] > 0)
        self.assertGreater(low.sum(), 20); self.assertTrue(((arm[low] < 8) | (arm[low] > 247)).all())

    def test_a_loose_piece_moves_as_one(self):
        V, F = shapes.join(shapes.person(), shapes.ball([0.17, 0, 1.2], 0.02, 6)); W = np.zeros((len(V), 2), np.uint8); W[:, 0] = np.clip((V[:, 2] - 1.1) * 1250, 0, 255).astype(np.uint8); W[:, 1] = 255 - W[:, 0]
        self.assertEqual(aa_skin.steady_parts(V, F, W, 1.8), 1); n = len(shapes.ball([0, 0, 0], 1, 6)[0]); self.assertEqual(int(np.ptp(W[-n:], 0).max()), 0)


class Clips(unittest.TestCase):
    def test_every_kind_has_its_clips(self):
        for kind in aa_core.CLASSES: self.assertIn("Hover" if kind == "flyer" else "Idle", aa_game.every_clip(kind))

    def test_hands_only_with_a_free_arm(self):
        r = fit(shapes.person()); clips = aa_game.clip_list(r, ["Attack"])
        self.assertTrue({"Walk", "Run", "Jump", "Wave", "Dance", "Die", "Attack"} <= set(clips))
        self.assertFalse({"Work", "Cheer"} & set(aa_game.clip_list(dict(r, arm_free={}, anims=["Idle", "Walk"]))))

    def test_the_owners_list_is_final(self):
        self.assertEqual(aa_game.clip_list(dict(cls="quadruped", bones=[], anims=["Idle"], anims_fixed=True)), ["Idle"])

    def test_the_game_frame_puts_the_feet_on_the_ground_facing_minus_y(self):
        V, F = shapes.beast(); V = V + np.array([3, 2, 1], np.float32); r = fit((V, F))
        g = dict(V=V.copy(), N=np.zeros_like(V)); aa_game.to_game_frame(g, r, height=2.0)
        self.assertAlmostEqual(float(g["V"][:, 2].min()), 0, 3); self.assertAlmostEqual(float(np.ptp(g["V"][:, 2])), 2.0, 3)
        np.testing.assert_allclose(r["F"], [0, -1, 0], atol=0.02)


def write_glb(path, js, body=b""):
    j = json.dumps(js).encode(); j += b" " * (-len(j) % 4)
    chunks = struct.pack("<II", len(j), 0x4E4F534A) + j + (struct.pack("<II", len(body), 0x004E4942) + body if body else b"")
    with open(path, "wb") as f: f.write(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks)


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup); self.path = os.path.join(self.dir.name, "a.glb")

    def bytes(self):
        with open(self.path, "rb") as f: return f.read()

    def triangle(self, **more):
        pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
        js = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)], buffers=[dict(byteLength=len(pos))],
                  bufferViews=[dict(buffer=0, byteLength=len(pos))], accessors=[dict(bufferView=0, componentType=5126, count=3, type="VEC3")],
                  meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), material=0)])],
                  materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1, 0, 0, 1]))], **more)
        write_glb(self.path, js, pos)

    def test_info_and_notes(self):
        self.triangle(animations=[dict(name="Walk", channels=[], samplers=[])]); i = aa_glb.info(self.path)
        self.assertEqual((i["tris"], i["joints"], i["clips"]), (1, 0, ["Walk"]))
        before = self.bytes()[-36:]
        aa_glb.annotate(self.path, lambda js: js["animations"][0].update(extras=dict(loop=True, note="حركة")))
        data = self.bytes(); self.assertEqual(struct.unpack_from("<I", data, 8)[0], len(data)); self.assertEqual(data[-36:], before)
        self.assertEqual(aa_glb.info(self.path)["clips"], ["Walk"]); self.assertEqual(len(aa_glb.read_glb(self.path)["F"]), 1)

    def test_materials_are_read_one_by_one(self):
        self.triangle(); g = aa_glb.read_glb(self.path)
        self.assertEqual(g["M"].tolist(), [0, 0, 0]); self.assertEqual(g["materials"][0]["factor"], [1, 0, 0, 1])

    def test_a_compressed_mesh_is_refused_by_name(self):
        self.triangle(extensionsRequired=["KHR_draco_mesh_compression"])
        with self.assertRaisesRegex(aa_glb.Packed, "draco"): aa_glb.read_glb(self.path)

    def test_an_old_gltf_is_refused_with_a_reason(self):
        with open(self.path, "wb") as f: f.write(struct.pack("<4sII", b"glTF", 1, 20) + b"\0" * 8)
        with self.assertRaisesRegex(ValueError, "version 1"): aa_glb.info(self.path)


if __name__ == "__main__": unittest.main()
