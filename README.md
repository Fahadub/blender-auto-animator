# Auto Animator

**A Blender add-on that turns a static GLB into an animated model — automatically.**

Drop in a static glTF/GLB, and the add-on guesses what the model is, builds an armature, skins the mesh, generates a set of simple animations, checks them for stretching and self-contact, and exports a GLB. It runs locally and offline, inside Blender.

> This repository contains the add-on code only. No `.glb` models, textures, renders, or demo assets are included or required.

**Prefer a page to a Blender panel?** [DeepSeek Harness 3D & More](https://github.com/Fahadub/deepseek-harness-3DandMore) runs this add-on from the browser: choose a model, press one button and try the clips. The two-minute film on its front page shows the results.

## Features

- **Automatic recognition** — the name (English, Arabic and Chinese) is only a hint. When it says nothing, the kind is read from the shape alone:
  `humanoid`, `quadruped`, `bird`, `winged`, `flyer`, `serpent`, `fish`, `multileg`, `blob`, `prop`.
  The shape can overrule the name: a cartoon cow that stands on two legs, or a boy in a file called `field.glb`, is animated as a person.
  The front is found from the feet, the knees and the head, so the model may look in any direction. You can always set the type and the front by hand.
- **Armature + skinning** — places bones using the model's proportions (spine, limbs, head, tail, wings, …), computes skin weights and binds the original mesh to the skeleton.
- **Any pose** — arms and legs are found by walking through the solid body, so T-pose, A-pose, bent arms and a figure caught in the middle of a run all work. It is first brought into a natural stance: upright, both feet on the floor, arms down as far as armour and clothes allow.
- **Feet that stay where they stand** — in Walk, Trot and Run each foot travels back with the floor at one constant speed and the knees follow (inverse kinematics), so nothing slides. In all other clips the feet stay planted while the body moves above them. The speed of the floor is written into the file.
- **Arms that come free** — generated figures are often one closed skin in which a sleeve has grown into the jacket or a hand into a pocket. The light copy is opened there and both sides are closed again, so the arms can be raised. The original file is never touched.
- **Procedural animation set** per type:

  | Type | Clips |
  |---|---|
  | humanoid | Idle · Walk · Run · Jump · Talk · Wave · Look · Dance · Cheer · Work · Gather · Fish · Cast · Hit · Die |
  | quadruped | Idle · Walk (four-beat) · Trot · Run (gallop) · Jump · Eat · Look · Hit · Die — and Hop for frogs and rabbits |
  | bird | Idle · Walk · Run · Jump · Peck · Look · Hit · Die |
  | winged | Idle · WingFlap · Fly · Walk · Run · Look · Hit · Die |
  | flyer | Hover · Hit · Die |
  | serpent | Idle · Slither · Hit · Die |
  | fish | Idle · Swim · Hit · Die |
  | multileg | Idle · Walk · Run · Jump · Hit · Die |
  | blob | Idle · Walk · Jump · Bounce · Hit · Die |
  | prop | Idle · Float · Spin · Shake · Pop |

  Optional **Attack** clip for creatures. An animal whose legs are too short or hidden waddles instead of walking.
- **Liveliness** — one slider from calm to very lively. A clip that does not look clean at the chosen strength is made gentler by itself.
- **Built-in QA** — each clip is tested on the skinned mesh (stretch and body parts running into each other). The add-on tries gentler versions, drops a clip it cannot do cleanly, and writes the reason into the notes.
- **Floor handling** — the feet are set on the ground in every pose; only jumps, gallops and flights leave it.
- **Two kinds of result** (picked by itself, or by you):
  - *Full* — keeps the original mesh, materials and pictures; adds the armature and the clips.
  - *Light copy* — for heavy models: a few MB, reduced triangle budget, the colours of every material painted onto the new mesh.
  - Both face forward, stand on the ground (z = 0) and can be given a height in metres.
- **Any common format in** — GLB, glTF, FBX, OBJ, PLY, STL, BLEND. GLB out.
- **Whole-folder batch** — input folder → output folder (including sub-folders), skip already-finished files.
- **Command line** — the same work without a window (see below).
- **Rebuild** — tweak the bones in Edit Mode and re-apply weights + animations from the edited skeleton.
- **Options:** flip facing, pick the type manually, liveliness, game height, Attack clip.

## Requirements

- Blender **4.2 or newer** (tested on 4.5 LTS and 5.3).
- No extra Python packages beyond what ships with Blender (pure Python + `numpy`).
- No internet connection is used.

## Installation

1. Download [`auto_animator.zip`](https://github.com/Fahadub/blender-auto-animator/raw/main/auto_animator.zip) (or zip the `auto_animator/` folder yourself).
2. In Blender: **Edit → Preferences → Add-ons**, open the drop-down (top-right) → **Install from Disk…**
3. Pick `auto_animator.zip` and enable **Auto Animator**.
4. In the 3D viewport press **N** — a new **Auto Animator** tab appears in the sidebar.

## Quick start

1. **File → Import → glTF 2.0** and pick a static `.glb`.
2. Select the model.
3. In the **Auto Animator** sidebar tab leave **Type = Auto** and press **1) Detect + build skeleton**.
4. Press the **Play** buttons that appear to preview each clip.
5. Press **3) Export GLB** — or use **Game copy of one file** for a game-ready file next to the original.
6. For a whole library use **Whole folder**: pick Input folder / Output folder, leave *Size = Auto*, press **Animate whole folder**.

## Command line

```bash
blender -b --factory-startup --python auto_animator/aa_cli.py -- --in cow.glb --out cow-animated.glb --height 1.4
```

```bash
blender -b --factory-startup --python auto_animator/aa_cli.py -- --in models/ --out animated/ --mode light --energy 1.3
```

`--type`, `--clips Idle,Walk,Run`, `--mode auto|full|light`, `--energy`, `--tris`, `--texture`, `--flip`, `--no-attack` and `--replace` (allow clips the model already has to be replaced) are optional. `--job options.json` reads the same options from a file. Lines that start with `@@AA`, `@@AA_RESULT` and `@@AA_ERROR` carry JSON for programs that call it. The original file is never changed.

## Using the result in a game

Every clip in the GLB says whether it repeats: `extras.loop` is `true` for Idle, Walk, Run, … and `false` for Jump, Hit, Die, Attack and Cast (three.js shows it as `clip.userData.loop`). Walk, Trot and Run also carry `extras.speed`: move the model forward by that many metres per second (units of the file) and its feet do not slide. `asset.extras.auto_animator` lists the kind of model, its height, its clips and the moment an Attack lands. Empties named `socket_hand.R`, `socket_head_top`, `socket_back` and `socket_launch` mark where to hang a tool, a label or an effect.

## How it works

The add-on samples the surface of the mesh evenly and fills the body with small cells. Distances measured through these cells show what sticks out of the body (feet, hands, head, tail) and the middle line of every limb; from that it decides what the model is, where its front is and where the joints lie. The body is read twice from different samples, and a third time when the two readings disagree. Animations are procedural: a clip says where the feet go and how the joints turn, and the knees and hips follow. Before keeping a clip it measures the deformed mesh for extreme stretch and collisions; if needed first the arms, then the whole clip is made gentler. The light copy re-meshes the model, bakes a small texture and puts it in a game-friendly frame (forward, on the ground, optional height).

It is **not** a mocap system, not a retargeting tool, and there is no facial animation. It is meant for the "I have a static GLB and I want it to move" case.

## What changed since 1.4

Both versions were run on the same 27 models (people, monsters, animals, a fish; most of them made by 3D generators) and measured on the finished files:

| | 1.4 | 1.5 |
|---|---|---|
| Kind seen without a name (25 people and animals, each turned three ways) | 60 of 75 | 72 of 75 |
| Kind and front seen without a name | 38 of 75 | 68 of 75 |
| Clips made | 351 | 388 |
| Clips dropped because they looked wrong | 16 | 0 |
| Walks in which the feet hardly stepped | 12 of 26 | 3 of 26 (stubs of a hen, a sheep and a duck without legs) |
| Slip of a foot on the floor in Walk, against the pace (people) | about 125 % | about 9 % |
| Figure caught in the middle of a run | legs stay frozen in that pose | stands, walks, runs, jumps |
| Sleeve grown into the jacket | the arm hardly moves | the arm is freed and goes up |

Without their names, 272 of the 276 models of the harness library (furniture, houses, tools, plants, people, animals) are taken for what they are.

## Known limitations

- Shapes are simple, stylised procedural motions — not hand-keyed animation.
- If no arm can be told from the body (hidden under a wide robe), humanoid clips that need one (Wave, Work, Gather, Cheer, Fish, Cast) are skipped — the add-on says so in its notes. In *Full* mode the mesh is kept as it is, so arms that are part of the body's skin move less.
- Without a name, animals that sit or float (no legs to be seen) and creatures with wings are not told from objects: choose their type by hand or name the file.
- Heavy source meshes take time: a model with several million triangles can take minutes for the armature and clips, and more for the light copy.
- Unusual topologies or multi-mesh rigs may need the type set manually.
- Compressed meshes (Draco, meshopt) are opened through Blender's importer and need its codecs.

## Tests

```bash
python -m unittest discover -s tests
```

```bash
blender -b --factory-startup --python tests/test_blender.py
```

The first needs only Python and numpy, the second runs inside Blender. Both make their own test shapes; no model files are needed.

## License

MIT — see [LICENSE](LICENSE).

## Credits

Made by **Fahadub**. Built with Blender's Python API and `numpy`.
