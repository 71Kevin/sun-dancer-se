"""Flat-colour views of a built garment on the body at chosen presets, side by side for two builds.

  blender -b --factory-startup --python tools/dev/garment_views.py -- <work> <png> <project> <data_a> [<data_b>]
          --presets "Name @100,Other @50" [--views below,front,back,side]

Reads the ShapeData of <project> from each data folder (as BodySlide does) and the installed presets (mk_preset);
one row per preset, one column per view and build. The skin is UBE's full body at the same preset."""
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
raw = sys.argv[sys.argv.index("--") + 1:]
opts = {}
args = []
i = 0
while i < len(raw):
    if raw[i].startswith("--"):
        opts[raw[i][2:]] = raw[i + 1]
        i += 2
    else:
        args.append(raw[i])
        i += 1
WORK, PNG, PROJECT = args[0], args[1], args[2]
DATAS = args[3:]
sys.argv = sys.argv[:sys.argv.index("--") + 1] + [WORK, DATAS[0], os.path.dirname(PNG) or "."]
import bpy  # noqa: E402

import clip_test as C  # noqa: E402
import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import mk_preset  # noqa: E402

VIEWS = {"below": ((0.0, -0.35, 0.94), (0, -1, 64.5), 20), "front": ((0, -1, 0), (0, 0, 67), 24),
         "back": ((0, 1, 0), (0, -2, 67), 24), "side": ((1, 0, 0), (0, -2, 67), 24),
         "q34": ((0.6, -0.8, -0.05), (0, 0, 67), 24), "chest": ((0.35, -0.94, 0.0), (0, 6, 93), 22),
         "chestside": ((1.0, -0.2, 0.0), (0, 6, 93), 22),
         "neck": ((0.0, -1.0, -0.15), (0, 2, 106), 14), "neckside": ((0.8, -0.6, 0.0), (0, 2, 106), 14)}


BODY3 = os.environ.get("MK_BODY") == "3ba"     # CBBE 3BA projects and body (1.1)
SKIN = ("3BA", "3BA_Vagina", "3BA_Anus") if BODY3 else ("BaseShape",)


def project_at(data, vals):
    C.SD = os.path.join(data, "CalienteTools", "BodySlide", "ShapeData", "Sun Dancer 3BA" if BODY3 else "Sun Dancer")
    out = []
    for project in PROJECT.split("+"):      # several projects worn together: "Wrap+Collar"
        pr = C.load_project(project)
        out += [(n, s.morphed(vals), s.t) for n, s in pr.items() if not n.startswith("EV_") and n not in SKIN]
    return out


def main():
    body = mk_fit.Body(pickle.load(open(os.path.join(WORK, C.REF_NAME, "body.pkl"), "rb")), shape_names=SKIN)
    real, synth, ends = mk_preset.fit_samples(list(body.slider_attrs), WORK, set_filter="CBBE" if BODY3 else "UBE")
    named = {}
    for k, (n, v) in enumerate(real):
        named.setdefault(n, []).append(v)
    wanted = [p.strip() for p in opts.get("presets", "").split(",") if p.strip()]
    configs = [("ref", {})]
    for w in wanted:
        name, _, wt = w.rpartition(" @")
        vals = named.get(name)
        if vals:
            configs.append((w, vals[{"0": 0, "50": 1, "100": 2}.get(wt, 2)] if len(vals) >= 3 else vals[-1]))
        else:
            print("preset not found:", w)
    views = opts.get("views", "below,front,back").split(",")
    full = C.skin_from_body(body, None)[0]
    rows = []
    for tag, vals in configs:
        cells = []
        for data in DATAS:
            for view in views:
                for ob in list(bpy.data.objects):
                    bpy.data.objects.remove(ob)
                sk = mk_blend.mesh_object("body", full.morphed(vals), full.t)
                sk.color = (0.78, 0.62, 0.53, 1)
                for n, v, t in project_at(data, vals):
                    ob = mk_blend.mesh_object(n, v, t)
                    ob.color = (0.85, 0.62, 0.2, 1) if "Gold" in n or "Chains" in n else \
                        ((0.8, 0.8, 0.78, 1) if "Lining" in n else (0.94, 0.92, 0.87, 1))
                mk_blend.setup_render(600, color_type="OBJECT")
                d, c, s = VIEWS[view]
                cam = mk_blend.camera(c, d, s)
                path = "%s_r%02d_c%02d.png" % (PNG[:-4], len(rows), len(cells))
                bpy.context.scene.render.filepath = path
                bpy.ops.render.render(write_still=True)
                bpy.data.objects.remove(cam)
                cells.append((path, "%s | %s | %s" % (tag[:28], os.path.basename(data.rstrip("\\/"))[:18], view)))
        rows.append(cells)
    # (Blender's Python has no OpenCV: the grid is put together by the system's Python)
    import json
    import subprocess
    spec = PNG[:-4] + "_grid.json"
    json.dump({"out": PNG, "rows": rows}, open(spec, "w"))
    subprocess.run(["python", os.path.join(TOOLS, "dev", "grid.py"), spec], check=True)
    print("wrote", PNG)


main()
