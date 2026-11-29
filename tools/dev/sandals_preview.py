"""(round 8) Quick look at the Sandals while shaping the soles (runs inside Blender, builds only the Sandals):
  blender -b --factory-startup --python tools/dev/sandals_preview.py -- <work> <png_prefix>
Prints the soles' height range (rim, footbed, underside) and renders the right foot with its sandal from the side,
the inner side, behind and below, the feet in skin colour, the leather brown, the gold yellow."""
import os
import pickle
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import bpy  # noqa: E402

import mk_blend  # noqa: E402
import mk_fit  # noqa: E402
import piece_sandals  # noqa: E402

argv = [a for a in sys.argv[sys.argv.index("--") + 1:]]
WORK, OUT = argv[0], argv[1]


def main():
    body = mk_fit.Body(pickle.load(open(os.path.join(WORK, "ref", "body.pkl"), "rb")))
    proxy = pickle.load(open(os.path.join(WORK, "proxy.pkl"), "rb"))
    proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
    res = piece_sandals.build(body, proxy)
    feet = res["ref_body"]
    for p in res["parts"]:
        if p.name.startswith("sole"):
            m = len(p.v) // 2
            top, bot = p.v[:m], p.v[m:]
            rim = top[-piece_sandals.SOLE_SEGS:]
            print("%s: footbed z %.3f..%.3f | underside z %.3f..%.3f | rim top z %.3f..%.3f | thickness %.3f..%.3f"
                  % (p.name, top[:, 2].min(), top[:, 2].max(), bot[:, 2].min(), bot[:, 2].max(), rim[:, 2].min(),
                     rim[:, 2].max(), (top[:, 2] - bot[:, 2]).min(), (top[:, 2] - bot[:, 2]).max()), flush=True)
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    sk = mk_blend.mesh_object("feet", feet.v, feet.t)
    sk.color = (0.78, 0.62, 0.53, 1)
    for p in res["parts"]:
        if p.v[:, 0].mean() < 0:
            continue
        ob = mk_blend.mesh_object(p.name, p.v, p.t)
        ob.color = (0.85, 0.62, 0.2, 1) if p.mat in ("gold", "gem") else ((0.32, 0.2, 0.12, 1) if p.mat == "sole"
                                                                             else (0.45, 0.3, 0.18, 1))
    mk_blend.setup_render(1000, color_type="OBJECT")
    fx = float(feet.v[feet.v[:, 0] > 0, 0].mean())
    for view, d, c, s in (("side", (-1, 0, 0), (fx, -1, 3), 22), ("inner", (1, 0, 0), (fx, -1, 3), 22),
                          ("back", (0, 1, 0.05), (fx, -1, 3), 22), ("below", (0.1, 0.25, 0.96), (fx, -1, 1), 24),
                          ("q34", (-0.7, -0.6, -0.25), (fx, -1, 3), 22)):
        cam = mk_blend.camera(c, d, s)
        bpy.context.scene.render.filepath = "%s_%s.png" % (OUT, view)
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam)


main()
