#!/usr/bin/env python3
"""One-command auto-rig for a T-pose humanoid.

    ./autorig_cli.py character.glb                    # -> character_rigged.blend
    ./autorig_cli.py character.glb --render preview   # + four PNG views
    ./autorig_cli.py character.fbx -o hero.blend --align

This finds Blender for you and re-runs itself inside it, so it works from a
plain shell with no Blender knowledge.  Everything the rigger measures is
printed, including what it had to fall back on.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# finding and re-entering Blender
# ---------------------------------------------------------------------------

def find_blender():
    """Locate a Blender executable.  Respects $AUTORIG_BLENDER / $BLENDER."""
    for env in ("AUTORIG_BLENDER", "BLENDER"):
        p = os.environ.get(env)
        if p and os.path.exists(p):
            return p
    which = shutil.which("blender")
    if which:
        return which
    system = platform.system()
    candidates = []
    if system == "Darwin":
        import glob
        candidates += ["/Applications/Blender.app/Contents/MacOS/Blender"]
        candidates += sorted(glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender"),
                             reverse=True)
    elif system == "Windows":
        import glob
        candidates += sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe"),
                             reverse=True)
    else:
        import glob
        candidates += ["/usr/bin/blender", "/usr/local/bin/blender",
                       "/snap/bin/blender"]
        candidates += sorted(glob.glob("/opt/blender*/blender"), reverse=True)
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def relaunch_in_blender(argv):
    blender = find_blender()
    if blender is None:
        print("error: could not find Blender.\n"
              "  Install Blender, put it on PATH, or set AUTORIG_BLENDER to the "
              "executable path.", file=sys.stderr)
        return 2
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [blender, "--background", "--factory-startup", "--python", __file__,
           "--"] + argv
    print(f"using Blender: {blender}")
    return subprocess.call(cmd, env=env)


# ---------------------------------------------------------------------------
# inside Blender
# ---------------------------------------------------------------------------

def parse_args(argv):
    ap = argparse.ArgumentParser(
        prog="autorig_cli.py",
        description="Automatically rig a T-pose humanoid for Blender.")
    ap.add_argument("source", nargs="?",
                    help=".glb/.gltf/.fbx/.obj/.blend file")
    ap.add_argument("-o", "--out", default="",
                    help="output .blend (default: <source>_rigged.blend)")
    ap.add_argument("--render", default="",
                    help="directory for four rest-pose preview renders")
    ap.add_argument("--armature-name", default="Armature")
    ap.add_argument("--align", action="store_true",
                    help="rotate the character to face -Y with feet on Z=0")
    ap.add_argument("--keep-existing", action="store_true",
                    help="keep existing vertex groups / armature modifiers")
    ap.add_argument("--hop-limit", type=int, default=1,
                    help="how far along the skeleton weights may reach (1-3)")
    ap.add_argument("--smooth", type=int, default=40,
                    help="weight smoothing passes (0-200). The pass count is a "
                         "cap: smoothing stops early wherever the weights are "
                         "already gentle enough")
    ap.add_argument("--json", default="", help="write the full report as JSON here")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--install-addon", action="store_true",
                    help="build the add-on zip, install and enable it in Blender, "
                         "then exit (no source needed)")
    return ap.parse_args(argv)


def _blender_is_running():
    """Best-effort check for a running Blender, so the advice can be specific."""
    import subprocess
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(["pgrep", "-f", "Blender.app/Contents/MacOS/Blender"],
                                 capture_output=True, text=True)
        elif platform.system() == "Windows":
            out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq blender.exe"],
                                 capture_output=True, text=True)
        else:
            out = subprocess.run(["pgrep", "-f", "blender"], capture_output=True,
                                 text=True)
        own = str(os.getpid())
        hits = [p for p in out.stdout.split() if p != own]
        return bool(hits)
    except Exception:
        return False


def install_addon():
    """Build the zip, install it into Blender's add-ons and enable it."""
    import addon_utils
    import bpy
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    import build_addon

    running = _blender_is_running()

    # always rebuild from source: a stale dist/ zip is exactly how an old bug
    # gets reinstalled over a fixed one
    zip_path = build_addon.build()
    print("installing into:", bpy.utils.user_resource("SCRIPTS", path="addons"))
    print("install:", bpy.ops.preferences.addon_install(filepath=zip_path,
                                                        overwrite=True))
    addon_utils.enable("autorig", default_set=True,
                       handle_error=lambda e: print("enable error:", e))
    if "autorig" in sys.modules:
        mod = sys.modules["autorig"]
        print("enabled from:", mod.__file__)
        print("version:", getattr(mod, "__version__", "?"))

    try:
        bpy.ops.wm.save_userpref()
        print("saved preferences so the add-on stays enabled")
    except Exception as exc:      # noqa: BLE001
        print("could not save preferences (enable it by hand):", exc)

    print("\nInstalled. In Blender: 3D Viewport > N sidebar > Auto-Rig tab.")
    if running:
        print("\nIMPORTANT: Blender is running right now, and a running session"
              "\nkeeps the code it loaded in memory — reinstalling files does NOT"
              "\nupdate it. Either restart Blender, or in that session run:")
        print("    import addon_utils, sys")
        print("    addon_utils.disable('autorig')")
        print("    [sys.modules.pop(m) for m in list(sys.modules)"
              " if m == 'autorig' or m.startswith('autorig.')]")
        print("    addon_utils.enable('autorig', default_set=True)")
        print("\nThe panel shows the version it is running, so you can"
              " confirm which build is loaded.")
    else:
        print("Start Blender and open the Auto-Rig tab.")
    return 0


def run_in_blender(argv):
    args = parse_args(argv)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)          # Blender does not always keep PYTHONPATH
    import bpy
    if args.install_addon:
        return install_addon()
    if not args.source:
        raise SystemExit("error: give a model file, or use --install-addon")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = os.path.abspath(args.source)
    if not os.path.exists(src):
        raise SystemExit(f"error: no such file: {src}")
    ext = os.path.splitext(src)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=src)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=src)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=src)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=src)
    else:
        raise SystemExit(f"error: unsupported format '{ext}' "
                         "(use .glb, .gltf, .fbx, .obj or .blend)")

    import autorig
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("error: that file has no mesh objects")
    meshes.sort(key=lambda o: -len(o.data.vertices))
    body = meshes[0]
    for other in meshes[1:]:
        print(f"  note: '{other.name}' ({len(other.data.vertices)} verts) is not "
              f"rigged; '{body.name}' is the main surface")

    print(f"\n=== rigging {os.path.basename(src)} ===")
    report = autorig.rig(
        [body], name=args.armature_name,
        clear_existing=not args.keep_existing,
        hop_limit=args.hop_limit, smooth_iterations=args.smooth,
        align=args.align, verbose=not args.quiet)

    out = args.out or (os.path.splitext(src)[0] + "_rigged.blend")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out))
    print(f"\nsaved: {out}")

    if args.render:
        from autorig.render import render_views
        render_views(args.render, body)

    if args.json:
        def clean(obj):
            if isinstance(obj, dict):
                return {str(k): clean(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [clean(v) for v in obj]
            if isinstance(obj, (str, int, float, bool)) or obj is None:
                return obj
            return str(obj)
        with open(args.json, "w") as fh:
            json.dump(clean(report), fh, indent=2)
        print(f"report: {args.json}")

    ok = bool(report.get("ok"))
    print(f"\nRESULT: {'OK — ready to animate' if ok else 'BUILT WITH PROBLEMS'}")
    return 0 if ok else 1


def main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    try:
        import bpy  # noqa: F401
        inside = True
    except ImportError:
        inside = False
    if not inside:
        return relaunch_in_blender(argv)
    return run_in_blender(argv)


if __name__ == "__main__":
    code = main()
    if "bpy" in sys.modules:
        sys.exit(code)
    raise SystemExit(code)
