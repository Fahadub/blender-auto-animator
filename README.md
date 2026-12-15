# Auto Animator

**A Blender add-on that turns a static GLB into an animated model — automatically.**

Drop in a static glTF/GLB, and the add-on guesses what the model is, builds an armature, skins the mesh, generates a set of simple animations, checks them for stretching and self-contact, and exports a GLB. It runs locally and offline, inside Blender.

> This repository contains the add-on code only. No `.glb` models, textures, renders, or demo assets are included or required.

## Features

- **Automatic type detection** from the file name and the shape of the mesh:
  `humanoid`, `quadruped`, `bird`, `winged`, `flyer`, `serpent`, `fish`, `multileg`, `blob`, `prop`.
  You can always override the detected type by hand.
- **Armature + skinning** — places bones using the model's proportions (spine, limbs, head, tail, wings, …), computes skin weights and binds the original mesh to the skeleton.
- **Procedural animation set** — simple, loopable clips per type:

  | Type | Clips |
  |---|---|
  | humanoid | Idle · Walk · Run · Talk · Wave · Work · Gather · Cheer · Fish · Cast |
  | quadruped | Idle · Walk · Run · Eat |
  | bird | Idle · Walk · Run · Peck |
  | winged | Idle · WingFlap · Walk |
  | flyer | Hover |
  | serpent | Idle · Slither |
  | fish | Idle · Swim |
  | multileg | Idle · Walk |
  | blob | Idle · Bounce |
  | prop | Idle |

  Optional **Attack** clip for monsters (enabled by a checkbox).
- **Built-in QA** — each clip is tested on the skinned mesh (stretch and body parts running into each other). The add-on tries gentler versions, drops a clip it cannot do cleanly, and writes the reason into the notes.
- **Floor handling** — the body is kept above the ground in every clip.
- **Two exports:**
  - *Full GLB* — keeps the original detail, with armature and all clips.
  - *Light game copy* — a few MB, reduced triangle budget, faces forward, stands on the ground (z = 0), optional height in metres, same clips.
- **Whole-folder batch** — input folder → output folder (including sub-folders), skip already-finished files, light copies or full files.
- **Rebuild** — tweak the bones in Edit Mode and re-apply weights + animations from the edited skeleton.
- **Options:** flip facing, pick the type manually, game height, Attack clip.

## Requirements

- Blender **4.2 or newer** (tested on 4.5 LTS and 5.2).
- No extra Python packages beyond what ships with Blender (pure Python + `numpy`).
- No internet connection is used.

## Installation

1. Download `auto_animator.zip` from the **Releases** page (or zip the `auto_animator/` folder yourself).
2. In Blender: **Edit → Preferences → Add-ons**, open the drop-down (top-right) → **Install from Disk…**
3. Pick `auto_animator.zip` and enable **Auto Animator**.
4. In the 3D viewport press **N** — a new **Auto Animator** tab appears in the sidebar.

## Quick start

1. **File → Import → glTF 2.0** and pick a static `.glb`.
2. Select the model.
3. In the **Auto Animator** sidebar tab leave **Type = Auto** and press **1) Detect + build skeleton**.
4. Press the **Play** buttons that appear to preview each clip.
5. Press **3) Export GLB** — or use **Light game copy of one GLB file** for a small game-ready file.
6. For a whole library use **Whole folder**: pick Input folder / Output folder, keep *Light game copies*, press **Animate whole folder**.

## How it works

The add-on samples the mesh into a point cloud, estimates the body frame (front, up, centre), finds legs / arms / wings / head with simple heuristics, derives a bone layout from those proportions, and skins the original mesh to that skeleton. Animations are procedural curves applied to the skeleton (walk/run cycles, breathing, head turns, arm gestures, tail/wing motion, …). Before keeping a clip it measures the deformed mesh for extreme stretch and collisions and falls back to a softer motion if needed. The light copy re-meshes the model, bakes a small texture and puts it in a game-friendly frame (forward, on the ground, optional height).

It is **not** a mocap system, not a retargeting tool, and there is no facial animation. It is meant for the "I have a static GLB and I want it to move" case.

## Known limitations

- Shapes are simple, stylised procedural motions — not hand-keyed animation.
- If a model's arms are welded to the body (or hidden in clothing), humanoid clips that need a free arm (Wave, Work, Gather, Cheer, Fish, Cast) are skipped — the add-on says so in its notes.
- Heavy source meshes take time: a model with several million triangles can take minutes for the armature and clips, and more for the light copy.
- Unusual topologies or multi-mesh rigs may need the type set manually.

## License

MIT — see [LICENSE](LICENSE).

## Credits

Made by **Fahadub**. Built with Blender's Python API and `numpy`.
