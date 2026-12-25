"""Auto Animator without a window: one file, or a whole folder, from the command line.

  blender -b --factory-startup --python auto_animator/aa_cli.py -- --in cow.glb --out cow-animated.glb
  blender -b --factory-startup --python auto_animator/aa_cli.py -- --in models/ --out animated/ --mode light

Every line that a program should read starts with a mark:
  @@AA {"share": 0.42, "what": "clip", "detail": "Walk"}     where the work is
  @@AA_RESULT {...}                                          what was made (see aa_files.animate_file)
  @@AA_ERROR {"error": "...", "kind": "AlreadyAnimated"}     why it could not be done

--job FILE reads the options from a JSON file instead ({"in": ..., "out": ..., "energy": 1.3}):
safe for paths in any language, whatever the command line does to them.
"""
import argparse, glob, json, os, sys, traceback

sys.dont_write_bytecode = True                             # leave no __pycache__ next to the add-on
if __package__ in (None, ""):                              # started by Blender as a plain script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "auto_animator"


def _say(mark, **data):
    print(mark + " " + json.dumps(data, ensure_ascii=True), flush=True)


def _arguments(argv):
    p = argparse.ArgumentParser(prog="auto_animator", description="Turns a still 3D model into an animated GLB")
    p.add_argument("--in", dest="src", required=True, help="a model (glb gltf fbx obj ply stl blend), or a folder of them")
    p.add_argument("--out", required=True, help="the animated .glb, or the folder for the results")
    p.add_argument("--mode", default="auto", choices=("auto", "full", "light"), help="full: mesh and materials stay; light: a small copy; auto: by size")
    p.add_argument("--type", default="auto", help="humanoid quadruped bird winged flyer serpent fish multileg blob prop, or auto")
    p.add_argument("--height", type=float, default=0.0, help="height in metres, 0 keeps the size")
    p.add_argument("--energy", type=float, default=1.0, help="how lively: 0.5 calm, 1 lively, 1.6 very lively")
    p.add_argument("--clips", default="", help="only these clips, separated by commas")
    p.add_argument("--tris", type=int, default=0, help="triangles of a light copy")
    p.add_argument("--texture", type=int, default=2048, help="largest side of the pictures in pixels")
    p.add_argument("--flip", action="store_true", help="the model was taken back to front")
    p.add_argument("--heading", default="", help="where it looks, as x,y in Blender's axes")
    p.add_argument("--no-attack", action="store_true", help="leave the strike out")
    p.add_argument("--replace", action="store_true", help="clips the model already has may be replaced")
    p.add_argument("--skip-done", action="store_true", help="folder: leave files alone that have a result already")
    return p.parse_args(argv)


def main(argv):
    from . import aa_files
    a = _arguments(argv)
    kw = dict(mode=a.mode, height=a.height or None, tris=a.tris or None, cls=None if a.type.lower() == "auto" else a.type.lower(),
              flip=a.flip, heading=[*map(float, a.heading.split(",")), 0.0][:3] if a.heading else None, tex_px=a.texture,
              extra=() if a.no_attack else ("Attack",), only=[c.strip() for c in a.clips.split(",") if c.strip()] or None,
              energy=min(max(a.energy, 0.2), 2.0), replace=a.replace)
    if not os.path.isdir(a.src):
        _, res = aa_files.animate_file(a.src, a.out, progress=lambda s, w, d="": _say("@@AA", share=round(s, 3), what=w, detail=d), **kw)
        _say("@@AA_RESULT", **res); return 0
    files = sorted(f for f in glob.glob(os.path.join(a.src, "**", "*"), recursive=True) if f.lower().endswith(aa_files.FORMATS))
    done = failed = 0
    for i, f in enumerate(files):
        out = os.path.join(a.out, os.path.splitext(os.path.relpath(f, a.src))[0] + ".glb")
        if a.skip_done and os.path.exists(out): continue
        _say("@@AA", share=round(i / len(files), 3), what="file", detail=os.path.relpath(f, a.src))
        try:
            _, res = aa_files.animate_file(f, out, **kw); done += 1
            _say("@@AA_RESULT", **res)
        except Exception as e:                             # one bad file does not stop the others
            failed += 1; _say("@@AA_ERROR", error=str(e), kind=type(e).__name__, file=os.path.relpath(f, a.src))
    _say("@@AA", share=1.0, what="done", detail=f"{done} animated, {failed} failed")
    return 0 if not failed else 2


def _from_job(path):
    """the options of a job file as a command line"""
    with open(path, encoding="utf-8") as f: job = json.load(f)
    out = []
    for k, v in job.items():
        if v is None or v is False or v == "": continue
        out += [f"--{k}"] if v is True else [f"--{k}={','.join(map(str, v)) if isinstance(v, list) else v}"]
    return out


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if args[:1] == ["--job"]: args = _from_job(args[1])
    try: code = main(args)
    except Exception as e:
        traceback.print_exc(); _say("@@AA_ERROR", error=str(e), kind=type(e).__name__); code = 1
    sys.stdout.flush(); sys.stderr.flush()
    if code: os._exit(code)                                # Blender itself would answer 0
